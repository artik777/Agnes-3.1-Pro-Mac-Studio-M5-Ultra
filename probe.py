"""Probe first 128 real rows per matrix, without downloading a full shard."""
import json, tempfile, subprocess
from pathlib import Path
import numpy as np
import mlx.core as mx
from pack import ROOT, URL, pack, policy

weights = json.loads((ROOT/'model.safetensors.index.json').read_text())['weight_map']
with tempfile.TemporaryDirectory() as tmp:
    def fetch(name, start, length):
        path = Path(tmp)/'range'
        subprocess.run(['curl','-fsSL','--max-filesize',str(length),'-r',f'{start}-{start+length-1}',URL+name,'-o',path], check=True)
        raw = path.read_bytes()
        assert len(raw) == length
        return raw

    for suffix in ['ngram_embedding.shard_0.weight','layers.0.mlp.experts.gate_up_proj','layers.0.mlp.experts.down_proj']:
        key = next(k for k in weights if k.endswith(suffix))
        name = weights[key]
        header = fetch(name, 0, 16384)
        end = 8+int.from_bytes(header[:8],'little')
        entry = json.loads(header[8:end])[key]
        width = entry['shape'][-1]
        raw = fetch(name, end+entry['data_offsets'][0], 128*width*2)
        x = mx.array(np.frombuffer(raw, dtype='<u2').copy()).view(mx.bfloat16).reshape(128,width)
        if 'experts' in key:
            x = x.reshape(2,64,width)
        packed = pack({key:x})
        path = str(Path(tmp)/'probe.safetensors')
        mx.save_safetensors(path, packed)
        p = mx.load(path)
        bits, group = policy(key)
        y = mx.dequantize(p[key], p[key+'.scales'], p[key+'.biases'], bits=bits, group_size=group)
        x = x.astype(mx.float32)
        err = mx.sqrt(mx.sum((x-y)**2)/mx.sum(x**2)).item()
        print(suffix, entry['shape'], f'relative L2 {err:.3%}')
        assert y.shape == x.shape and 0 <= err < .1
