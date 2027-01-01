"""Streaming E8-N8 / E6-N8 RTN packer. MLX is used offline only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download, whoami
from time import perf_counter
from refine import refine

import mlx.core as mx

ROOT = Path(__file__).resolve().parent
REV = '37995d60ea48f31300f43421542dd8cf62be0f58'
REPO = 'Blackfrost-Research/Agnes-3.1-Pro-DERISKED'
URL = f'https://huggingface.co/{REPO}/resolve/{REV}/'
EXPERT_BITS = 8
REFINED = False
PRO = False
OUT = ROOT / ('mlx-e8-n8-' + REV[:8])


def _layer_idx(key):
    if '.layers.' not in key:
        return -1
    try:
        return int(key.split('.layers.')[1].split('.')[0])
    except ValueError:
        return -1


def policy(key):
    if '.mlp.experts.' in key:
        if PRO and _layer_idx(key) >= 32:
            return None  # Keep all 24 deep layers (L32..L55) in pure unquantized BF16!
        return EXPERT_BITS, 64
    if '.ngram_embedding.shard_' in key:
        return 8, 32
    return None


def pack(weights):
    result = {}
    for key, x in weights.items():
        spec = policy(key)
        if not spec:
            result[key] = x
            continue
        bits, group = spec
        if x.dtype != mx.bfloat16 or x.shape[-1] % group:
            raise ValueError((key, x.shape, x.dtype))
        if REFINED and '.mlp.experts.' in key:
            q,s,b = refine(x)
        elif PRO:
            # No-clip FP16-metadata RTN: preserves exact min/max outliers with 10-bit FP16 scale/bias!
            q, s, b = mx.quantize(x.astype(mx.float16), bits=bits, group_size=group, mode='affine')
        else:
            q, s, b = mx.quantize(x, bits=bits, group_size=group, mode='affine')
        result.update({key: q, key+'.scales': s, key+'.biases': b})
    return result


def schema(weights):
    return {k: (tuple(v.shape), v.dtype) for k,v in weights.items()}


def validate(path, keys):
    data = mx.load(str(path))
    expected = set(keys)
    for k in keys:
        if not policy(k):
            continue
        bits, group = policy(k)
        shape = (2500012,160) if '.ngram_embedding.' in k else (
            (512,1280,2560) if k.endswith('gate_up_proj') else (512,2560,640))
        meta = mx.float16 if (PRO or (REFINED and '.mlp.experts.' in k)) else mx.bfloat16
        for suffix, width, dtype in [('', shape[-1]*bits//32, mx.uint32),
                                     ('.scales', shape[-1]//group, meta),
                                     ('.biases', shape[-1]//group, meta)]:
            name = k+suffix
            expected.add(name)
            if data[name].shape != (*shape[:-1], width) or data[name].dtype != dtype:
                raise ValueError(f'wrong packed shape or dtype: {name}')
    if data.keys() != expected:
        raise ValueError(f'wrong keys: {path}')
    return schema(data)


def download(path, sha):
    start = perf_counter()
    hf_hub_download(repo_id=REPO, filename=path.name, revision=REV,
                    token=True, local_dir=path.parent)
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            path.unlink()
            raise ValueError('SHA256 mismatch: '+path.name)
    return perf_counter()-start


def convert(src, keys, dest, elapsed):
    weights = mx.load(str(src))
    if weights.keys() != keys:
        raise ValueError(src.name)
    mx.eval(weights)
    start = perf_counter()
    data = pack(weights)
    mx.eval(data)
    quant = perf_counter()-start
    stage = dest.with_name('.packed.safetensors')
    mx.save_safetensors(str(stage), data)
    if validate(stage, keys) != schema(data):
        raise ValueError('output schema: '+src.name)
    stage.replace(dest)
    print(f'{src.name} fetch+sha={elapsed:.2f}s quant={quant:.3f}s '
          f'quant+save+verify={perf_counter()-start:.2f}s bytes={dest.stat().st_size}', flush=True)


def build(files, hashes, jobs, local):
    pending = []
    for name, keys in files.items():
        if (OUT/name).exists():
            validate(OUT/name, keys)
        elif (REFINED or PRO) and not any(('.mlp.experts.' in k) or (PRO and '.ngram_embedding.shard_' in k) for k in keys) and (baseline := ROOT/f'mlx-e8-n8-{REV[:8]}'/name).exists():
            validate(baseline,keys)
            (OUT/name).hardlink_to(baseline)
        elif local is not None:
            src = local/name
            start = perf_counter()
            with src.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=hashes[name]:
                    raise ValueError('Local BF16 SHA256 mismatch: '+name)
            convert(src,keys,OUT/name,perf_counter()-start)
            mx.clear_cache()
        else:
            pending.append(name)
    if not pending:
        return
    print(f"HF auth: {whoami(token=True)['name']} | workers={jobs} | pending={len(pending)}", flush=True)
    # Keep HF partial downloads across restarts, not a second complete BF16 cache.
    tmp = OUT / '.incoming'
    tmp.mkdir(exist_ok=True)
    started, received = perf_counter(), 0
    with ThreadPoolExecutor(jobs) as pool:
        active = {}
        while pending or active:
            while pending and len(active) < jobs:
                if shutil.disk_usage(OUT).free < ((jobs*5+12) << 30):
                    raise OSError('Low free space; resume after freeing space')
                name = pending.pop(0)
                active[pool.submit(download, tmp/name, hashes[name])] = name
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                name = active.pop(future)
                src = tmp/name
                elapsed = future.result()
                received += src.stat().st_size
                convert(src, files[name], OUT/name, elapsed)
                src.unlink()
                mx.clear_cache()
                print(f'Completed input throughput: {received/1e6/(perf_counter()-started):.1f} MB/s', flush=True)


def main():
    global EXPERT_BITS, OUT, REFINED, PRO
    parser = argparse.ArgumentParser()
    parser.add_argument('--expert-bits', type=int, choices=(6,8), default=8)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--refine',action='store_true',help='E8 FP16 metadata with two local least-squares updates')
    parser.add_argument('--pro',action='store_true',help='Flagship 99.9%+ recipe: L0..31 no-clip Q8-FP16, L32..55 pure BF16, N-gram Q8-FP16')
    parser.add_argument('--local',type=Path,help='read verified BF16 files from here, no downloads or source removal')
    parser.add_argument('--layer-zero', action='store_true', help='only pack shards needed by decoder layer 0')
    parser.add_argument('--jobs', type=int, choices=range(1,9), default=8)
    args = parser.parse_args()
    EXPERT_BITS = args.expert_bits
    REFINED = args.refine
    PRO = args.pro
    if (REFINED or PRO) and EXPERT_BITS!=8:
        parser.error('--refine/--pro requires 8-bit experts')
    if REFINED and PRO:
        parser.error('Choose either --refine or --pro')
    tag = 'pro-' if PRO else ('ls2-' if REFINED else '')
    OUT = ROOT / f'mlx-e{EXPERT_BITS}-n8-{tag}{REV[:8]}'
    index = json.loads((ROOT/'model.safetensors.index.json').read_text())
    weights = index['weight_map']
    specs = {k: policy(k) for k in weights if policy(k)}
    q_layers = 32 if PRO else 56
    experts = q_layers*512*3*640*2560
    ngram = 128*2500012*160
    size = index['metadata']['total_size'] - experts*(2-EXPERT_BITS/8-4/64) - ngram*(2-1-4/32)
    names = sorted(set(weights.values()))
    label = f'E{EXPERT_BITS}-N8' + (' PRO (L0..31 Q8-FP16 + L32..55 BF16)' if PRO else (' LS2' if REFINED else ''))
    print(f'{label}: {len(names)} shards, {len(specs)} quantized tensors, estimated {size/2**30:.2f} GiB', flush=True)
    if not args.build:
        return
    hashes = {p.removeprefix('./'): h for h,p in (line.split(maxsplit=1) for line in (ROOT/'SHA256SUMS').read_text().splitlines() if line.strip())}
    files = {name: {k for k,v in weights.items() if v == name} for name in names}
    if args.layer_zero:
        files = {name: keys for name,keys in files.items() if any(k.startswith('model.language_model.layers.0.') for k in keys)}
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(files, hashes, args.jobs, args.local)
        if not args.layer_zero:
            recipe = 'pro-l32bf16-f16' if PRO else ('ls2-f16' if REFINED else 'rtn-bf16')
            manifest = dict(revision=REV, mode='affine', expert_recipe=recipe,
                            bits_group=specs, original_weight_map=weights)
            tmp = OUT/'archive.tmp'
            tmp.write_text(json.dumps(manifest, indent=2))
            tmp.replace(OUT/'archive.json')
            print('Complete:', sum((OUT/n).stat().st_size for n in names), 'bytes')


if __name__ == '__main__':
    main()
