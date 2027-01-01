"""Streaming layer-by-layer BF16 Oracle for the frozen 32-prompt QuantMark gate.

Uses <12 GiB RAM: dense untouched BF16 weights come from the local packed archive;
only the unique N-gram rows touched by the 32 prompts (~3 MB via HTTP Range) and
one layer of BF16 expert shards at a time are fetched and SHA-256 verified.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from huggingface_hub import hf_hub_download
import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests'))
import fidelity  # noqa: E402

REPO = 'Blackfrost-Research/Agnes-3.1-Pro-DERISKED'
REV = fidelity.REV
URL = f'https://huggingface.co/{REPO}/resolve/{REV}/'
LM = 'model.language_model.'
EOS = 248044
NGRAM_ROWS = 2500012


def sigmoid(x):
    return mx.sigmoid(x)


def silu(x):
    return x * mx.sigmoid(x)


def rms(x):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def softmax(x):
    return mx.softmax(x, axis=-1)


def yarn_rope_tables(max_len):
    freq = np.arange(32, dtype=np.float64)
    bounds = 32 * np.log(262144 / (2 * np.pi * np.array([32, 1]))) / np.log(1e7)
    lo, hi = np.floor(bounds[0]), np.ceil(bounds[1])
    ramp = np.clip((freq - lo) / (hi - lo), 0, 1)
    inv_freq = (1 - ramp + ramp / 4) / (1e7 ** (freq / 32))
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    scale = 1.0 + 0.1 * np.log(4.0)
    cos = (np.cos(angles) * scale).astype(np.float32)
    sin = (np.sin(angles) * scale).astype(np.float32)
    return mx.array(cos), mx.array(sin)


def apply_rope(x, cos, sin):
    # x: [..., D], cos/sin broadcastable to [..., 32]
    x0, x1, x_nope = x[..., :32], x[..., 32:64], x[..., 64:]
    r0 = x0 * cos - x1 * sin
    r1 = x0 * sin + x1 * cos
    return mx.concatenate([r0, r1, x_nope], axis=-1)


def compute_ngram_ids(prompts, dense_dir, weight_map):
    p = LM + 'layers.1.ple.ple_embedding.'
    mul = np.asarray(mx.load(str(dense_dir / weight_map[p + 'layer_multipliers']))[p + 'layer_multipliers'])
    off_file = mx.load(str(dense_dir / weight_map[p + 'ngram_heads_offsets']))
    offsets = np.asarray(off_file[p + 'ngram_heads_offsets'])
    sizes = np.asarray(off_file[p + 'ngram_heads_vocab_sizes'])
    all_ids = []
    for seq in prompts:
        hist = []
        seq_ids = []
        for tok in seq:
            ctx = np.array(([EOS, EOS] + hist + [int(tok)])[-3:][::-1], dtype=np.int64)
            mixed = np.bitwise_xor.accumulate(ctx * mul)
            ids = np.repeat(mixed[1:], 8) % sizes + offsets
            seq_ids.append(ids.astype(np.uint32))
            if int(tok) == EOS:
                hist.clear()
            else:
                hist.append(int(tok))
        all_ids.append(np.stack(seq_ids))
    return all_ids


def fetch_bf16_ngram_rows(all_ids, weight_map, hashes, cache_path, tmp_dir):
    if cache_path.is_file():
        data = np.load(cache_path)
        return dict(zip(data['ids'].tolist(), data['rows']))
    unique = sorted({int(i) for seq in all_ids for i in seq.ravel()})
    by_shard = {}
    for gid in unique:
        part, row = divmod(gid, NGRAM_ROWS)
        key = f'{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{part}.weight'
        by_shard.setdefault(weight_map[key], []).append((gid, key, row))
    print(f'Extracting {len(unique)} unique BF16 N-gram rows across {len(by_shard)} shards via HF Hub (Xet)...', flush=True)
    t0 = perf_counter()

    def extract_shard(item):
        shard_name, entries = item
        path = Path(hf_hub_download(repo_id=REPO, filename=shard_name, revision=REV,
                                    token=True, local_dir=tmp_dir))
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != hashes[shard_name]:
                path.unlink(missing_ok=True)
                raise ValueError('SHA256 mismatch: ' + shard_name)
            f.seek(0)
            hdr_len = int.from_bytes(f.read(8), 'little')
            hdr = json.loads(f.read(hdr_len))
            base = 8 + hdr_len
            out = {}
            for gid, key, row in entries:
                f.seek(base + hdr[key]['data_offsets'][0] + row * 160 * 2)
                raw = f.read(320)
                assert len(raw) == 320
                out[gid] = np.frombuffer(raw, dtype='<u2').copy()
        path.unlink(missing_ok=True)
        return out

    rows = {}
    with ThreadPoolExecutor(4) as pool:
        for i, part in enumerate(pool.map(extract_shard, sorted(by_shard.items())), 1):
            rows.update(part)
            if i % 8 == 0 or i == len(by_shard):
                print(f'  N-gram shards extracted: {i}/{len(by_shard)} ({perf_counter() - t0:.1f}s)', flush=True)
    ids_arr = np.array(unique, dtype=np.uint32)
    rows_arr = np.stack([rows[i] for i in unique])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    stage = cache_path.with_suffix('.tmp.npz')
    np.savez(stage, ids=ids_arr, rows=rows_arr)
    stage.replace(cache_path)
    print(f'Cached {len(unique)} BF16 N-gram rows ({rows_arr.nbytes / 1e6:.2f} MB) in {perf_counter() - t0:.1f}s', flush=True)
    return rows


def load_bf16_experts(layer_idx, weight_map, hashes, local_bf16, tmp_dir):
    p = f'{LM}layers.{layer_idx}.mlp.experts.'
    files = sorted({weight_map[p + 'gate_up_proj'], weight_map[p + 'down_proj']})
    paths = []
    downloaded = []
    for name in files:
        if local_bf16 and (local_bf16 / name).is_file():
            path = local_bf16 / name
        else:
            path = Path(hf_hub_download(repo_id=REPO, filename=name, revision=REV,
                                        token=True, local_dir=tmp_dir))
            downloaded.append(path)
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != hashes[name]:
                raise ValueError('SHA256 mismatch: ' + name)
        paths.append(path)
    out = {}
    for path in paths:
        data = mx.load(str(path))
        for proj in ('gate_up_proj', 'down_proj'):
            if p + proj in data:
                out[proj] = data[p + proj]
    return out, downloaded


def load_dense_layer(layer_idx, dense_dir, weight_map):
    prefix = f'{LM}layers.{layer_idx}.'
    files = sorted({v for k, v in weight_map.items()
                    if k.startswith(prefix) and '.mlp.experts.' not in k and 'ngram_embedding.shard_' not in k})
    w = {}
    for name in files:
        for k, v in mx.load(str(dense_dir / name)).items():
            if k.startswith(prefix) and '.mlp.experts.' not in k and 'ngram_embedding.shard_' not in k:
                w[k[len(prefix):]] = v.astype(mx.float32) if v.dtype == mx.bfloat16 else v
    return w


def run_hyper(h, w, p):
    # h: [T, 4, 2560]
    n = rms(h) * (1.0 + w[p + 'hc_norm.weight'].reshape(4, 2560))
    nf = n.reshape(-1, 10240)
    low = silu((nf @ w[p + 'input_mix_weight_down.weight'].T) * 0.25)
    mix = sigmoid(low @ w[p + 'input_mix_weight_up.weight'].T).reshape(-1, 4, 2560)
    inj = 2.0 * sigmoid((nf @ w[p + 'block_inject_weight.weight'].T) * 0.25)
    return mx.mean(n * mix, axis=1), inj[:, :, None]


def run_ple(h_list, all_ids, ngram_rows, w):
    out = []
    taps = w['ple.conv1d.weight'].reshape(4, 2560, 4)
    for h, seq_ids in zip(h_list, all_ids):
        T = h.shape[0]
        raw = np.stack([np.concatenate([ngram_rows[int(i)] for i in row]) for row in seq_ids])
        emb = mx.array((raw.astype(np.uint32) << 16).view(np.float32))
        key = rms((emb @ w['ple.key_proj.weight'].T).reshape(T, 4, 2560)) * (1.0 + w['ple.norm_key.weight'].reshape(4, 2560))
        val = emb @ w['ple.value_proj.weight'].T
        q = rms(h) * (1.0 + w['ple.norm_query.weight'].reshape(4, 2560))
        gate = mx.sum(key * q, axis=-1, keepdims=True) / np.sqrt(2560.0)
        gate = sigmoid(mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)))
        gated = gate * val[:, None, :]
        gn = rms(gated) * (1.0 + w['ple.norm_conv.weight'].reshape(4, 2560))
        # Causal dilated conv1d (kernel=4, dilation=3)
        pad = mx.zeros((9, 4, 2560), dtype=mx.float32)
        seq_pad = mx.concatenate([pad, gn], axis=0)
        conv = (seq_pad[0:T] * taps[:, :, 0] + seq_pad[3:T + 3] * taps[:, :, 1] +
                seq_pad[6:T + 6] * taps[:, :, 2] + seq_pad[9:T + 9] * taps[:, :, 3])
        out.append(h + gated + silu(conv))
    return out


def run_delta(x_list, w):
    out = []
    conv_w = w['linear_attn.conv1d.weight'][:, 0, :]  # [10240, 4]
    a_exp = mx.exp(w['linear_attn.A_log'])
    dt_bias = w['linear_attn.dt_bias']
    norm_w = w['linear_attn.norm.weight']
    for x in x_list:
        T = x.shape[0]
        qkv_raw = x @ w['linear_attn.in_proj_qkv.weight'].T
        z = x @ w['linear_attn.in_proj_z.weight'].T
        a = x @ w['linear_attn.in_proj_a.weight'].T
        b = x @ w['linear_attn.in_proj_b.weight'].T
        pad = mx.zeros((3, 10240), dtype=mx.float32)
        qp = mx.concatenate([pad, qkv_raw], axis=0)
        qkv = silu(qp[0:T] * conv_w[:, 0] + qp[1:T + 1] * conv_w[:, 1] +
                   qp[2:T + 2] * conv_w[:, 2] + qp[3:T + 3] * conv_w[:, 3])
        q = qkv[:, :2048].reshape(T, 16, 128)
        k = qkv[:, 2048:4096].reshape(T, 16, 128)
        v = qkv[:, 4096:].reshape(T, 48, 128)
        q = (q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)) / np.sqrt(128.0)
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        q = mx.repeat(q, 3, axis=1)
        k = mx.repeat(k, 3, axis=1)
        t_val = a + dt_bias
        softplus = mx.maximum(t_val, 0.0) + mx.log(1.0 + mx.exp(-mx.abs(t_val)))
        decay = mx.exp(-a_exp * softplus)
        beta = sigmoid(b)
        state = mx.zeros((48, 128, 128), dtype=mx.float32)
        ys = []
        for step in range(T):
            state = state * decay[step, :, None, None]
            kt, vt, qt = k[step], v[step], q[step]
            kv_mem = mx.sum(state * kt[:, :, None], axis=1)
            upd = (vt - kv_mem) * beta[step, :, None]
            state = state + kt[:, :, None] * upd[:, None, :]
            ys.append(mx.sum(state * qt[:, :, None], axis=1))
        y = mx.stack(ys, axis=0)
        y = (rms(y) * norm_w).reshape(T, 6144) * sigmoid(z)
        out.append(y @ w['linear_attn.out_proj.weight'].T)
    return out


def run_global(x_list, w, cos, sin):
    out = []
    for x in x_list:
        T = x.shape[0]
        qg = (x @ w['self_attn.q_proj.weight'].T).reshape(T, 24, 512)
        q, gate = qg[:, :, :256], qg[:, :, 256:]
        k = (x @ w['self_attn.k_proj.weight'].T).reshape(T, 2, 256)
        v = (x @ w['self_attn.v_proj.weight'].T).reshape(T, 2, 256)
        q = apply_rope(rms(q) * (1.0 + w['self_attn.q_norm.weight']), cos[:T, None, :], sin[:T, None, :])
        k = apply_rope(rms(k) * (1.0 + w['self_attn.k_norm.weight']), cos[:T, None, :], sin[:T, None, :])
        # Prompt lengths <= 58 << 2048 so QSA indexer selects all causal tokens.
        q = q.reshape(T, 2, 12, 256).transpose(1, 2, 0, 3)  # [2, 12, T, 256]
        k = k.transpose(1, 0, 2)[:, None, :, :]             # [2, 1, T, 256]
        v = v.transpose(1, 0, 2)[:, None, :, :]             # [2, 1, T, 256]
        scores = (q @ k.transpose(0, 1, 3, 2)) / 16.0
        mask = mx.triu(mx.full((T, T), -1e9, dtype=mx.float32), k=1)
        probs = softmax(scores + mask)
        y = (probs @ v).transpose(2, 0, 1, 3).reshape(T, 6144)
        y = y * sigmoid(gate.reshape(T, 6144))
        out.append(y @ w['self_attn.o_proj.weight'].T)
    return out


def run_moe(x_cat, w, experts):
    T = x_cat.shape[0]
    logits = x_cat @ w['mlp.gate.weight'].T
    # Match exact top-10 routing in FP32
    logits_np = np.asarray(logits)
    ids_np = np.argsort(-logits_np, axis=-1, kind='stable')[:, :10]
    top_l = np.take_along_axis(logits_np, ids_np, axis=-1)
    top_p = np.exp(top_l - top_l.max(axis=-1, keepdims=True))
    top_p = (top_p / top_p.sum(axis=-1, keepdims=True)).astype(np.float32)

    shared = silu(x_cat @ w['mlp.shared_expert.gate_proj.weight'].T) * (x_cat @ w['mlp.shared_expert.up_proj.weight'].T)
    moe = (shared @ w['mlp.shared_expert.down_proj.weight'].T) * sigmoid(x_cat @ w['mlp.shared_expert_gate.weight'].T)

    # Evaluate only active experts per layer in FP32 from original BF16 weights.
    moe_np = np.asarray(moe).copy()
    gu_all, dn_all = experts['gate_up_proj'], experts['down_proj']
    for eid in sorted(set(ids_np.ravel().tolist())):
        tok_idx, slot_idx = np.where(ids_np == eid)
        xs = x_cat[mx.array(tok_idx)]
        gu = xs @ gu_all[eid].astype(mx.float32).T
        g, u = gu[:, :640], gu[:, 640:]
        y = (silu(g) * u) @ dn_all[eid].astype(mx.float32).T
        y_np = np.asarray(y) * top_p[tok_idx, slot_idx, None]
        np.add.at(moe_np, tok_idx, y_np)
    return mx.array(moe_np)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dense-dir', type=Path, default=ROOT / 'mlx-e8-n8-37995d60')
    cli.add_argument('--local-bf16', type=Path, help='optional dir with already-downloaded BF16 expert shards')
    cli.add_argument('--work-dir', type=Path, default=ROOT / 'build/oracle')
    cli.add_argument('--output', type=Path, default=ROOT / 'build/bf16.npz')
    cli.add_argument('--max-layer', type=int, default=56, help='stop after this many layers (default 56 = full)')
    args = cli.parse_args()

    ids = fidelity.inputs()
    prompts = [row[row >= 0].tolist() for row in ids]
    lengths = [len(s) for s in prompts]
    splits = np.cumsum(lengths)[:-1].tolist()
    weight_map = json.loads((ROOT / 'model.safetensors.index.json').read_text())['weight_map']
    hashes = {p.removeprefix('./'): h for h, p in
              (line.split(maxsplit=1) for line in (ROOT / 'SHA256SUMS').read_text().splitlines() if line.strip())}

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cos, sin = yarn_rope_tables(max(lengths))

    # Find highest completed layer checkpoint
    start_layer = 0
    for i in range(args.max_layer):
        if (args.work_dir / f'state_L{i:02d}.npy').is_file():
            start_layer = i + 1
        else:
            break

    if start_layer == 0:
        emb_w = mx.load(str(args.dense_dir / weight_map[LM + 'embed_tokens.weight']))[LM + 'embed_tokens.weight']
        flat_ids = mx.array([t for s in prompts for t in s])
        h_cat = mx.repeat(emb_w[flat_ids].astype(mx.float32)[:, None, :], 4, axis=1)
        mx.eval(h_cat)
    else:
        h_cat = mx.array(np.load(args.work_dir / f'state_L{start_layer - 1:02d}.npy'))
        print(f'Resuming BF16 Oracle from layer {start_layer}', flush=True)

    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        tmp_dir = Path(tmp)
        for layer_idx in range(start_layer, args.max_layer):
            t0 = perf_counter()
            h_list = [mx.array(a) for a in np.split(np.asarray(h_cat), splits)]
            w = load_dense_layer(layer_idx, args.dense_dir, weight_map)
            if layer_idx == 1:
                all_ids = compute_ngram_ids(prompts, args.dense_dir, weight_map)
                ngram_rows = fetch_bf16_ngram_rows(all_ids, weight_map, hashes, args.work_dir / 'ngram_bf16.npz', tmp_dir)
                h_list = run_ple(h_list, all_ids, ngram_rows, w)
                h_cat = mx.concatenate(h_list, axis=0)
            x_cat, inj = run_hyper(h_cat, w, 'attn_hyper_connection.')
            x_list = [mx.array(a) for a in np.split(np.asarray(x_cat), splits)]
            attn_list = run_global(x_list, w, cos, sin) if layer_idx % 4 == 3 else run_delta(x_list, w)
            attn_cat = mx.concatenate(attn_list, axis=0)
            h_cat = h_cat + inj * attn_cat[:, None, :]

            x_cat, inj = run_hyper(h_cat, w, 'mlp_hyper_connection.')
            experts, downloaded = load_bf16_experts(layer_idx, weight_map, hashes, args.local_bf16, tmp_dir)
            moe_cat = run_moe(x_cat, w, experts)
            h_cat = h_cat + inj * moe_cat[:, None, :]
            mx.eval(h_cat)

            ckpt = args.work_dir / f'state_L{layer_idx:02d}.npy'
            stage = ckpt.with_suffix('.tmp.npy')
            np.save(stage, np.asarray(h_cat, dtype=np.float32))
            stage.replace(ckpt)
            for p_del in downloaded:
                p_del.unlink(missing_ok=True)
            del experts, w
            mx.clear_cache()
            print(f'Layer {layer_idx:02d}/{args.max_layer} BF16 done in {perf_counter() - t0:.2f}s', flush=True)

    if args.max_layer == 56:
        last_idx = mx.array(np.cumsum(lengths) - 1)
        h_last = h_cat[last_idx]  # [32, 4, 2560]
        p = LM + 'hyper_connection_mixer.'
        final_file = mx.load(str(args.dense_dir / weight_map['lm_head.weight']))
        norm_w = final_file[p + 'hc_norm.weight'].astype(mx.float32).reshape(4, 2560)
        down_w = final_file[p + 'input_mix_weight_down.weight'].astype(mx.float32)
        up_w = final_file[p + 'input_mix_weight_up.weight'].astype(mx.float32)
        lm_w = final_file['lm_head.weight'].astype(mx.float32)
        n = rms(h_last) * (1.0 + norm_w)
        low = silu((n.reshape(-1, 10240) @ down_w.T) * 0.25)
        mix = sigmoid(low @ up_w.T).reshape(-1, 4, 2560)
        x_final = mx.mean(n * mix, axis=1)
        logits = x_final @ lm_w.T
        mx.eval(logits)
        out_stage = args.output.with_suffix('.tmp.npz')
        np.savez(out_stage, revision=REV, variant='BF16', input_ids=ids,
                 logits=np.asarray(logits, dtype=np.float32))
        out_stage.replace(args.output)
        print(f'Wrote exact BF16 Oracle logits {logits.shape} -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
