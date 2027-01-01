"""Build only L0 E8 G64 with FP16 affine metadata; never modify the baseline."""
import hashlib
from pathlib import Path
import sys
import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
raw = Path(sys.argv[1])
base = ROOT/'mlx-e8-n8-37995d60'
out = ROOT/'build/e8-fp16-trial'
out.mkdir(exist_ok=True)
embed = 'model-00034-of-00139.safetensors'
if not (out/embed).exists():
    (out/embed).hardlink_to(base/embed)
checksums = {line.split()[1]:line.split()[0] for line in (ROOT/'SHA256SUMS').read_text().splitlines() if line.strip()}
for i in [35,36]:
    name = f'model-{i:05d}-of-00139.safetensors'
    with (raw/name).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != checksums[name]:
            raise ValueError('Wrong source: '+name)
    source = mx.load(str(raw/name))
    packed = {}
    for key,w in source.items():
        if '.mlp.experts.' not in key:
            packed[key] = w
            continue
        x = w.astype(mx.float16)
        if not mx.all(mx.isfinite(x)).item():
            raise ValueError('FP16 overflow in '+key)
        q,s,b = mx.quantize(x,bits=8,group_size=64)
        if not (mx.all(mx.isfinite(s)) & mx.all(mx.isfinite(b))).item():
            raise ValueError('nonfinite metadata: '+key)
        packed.update({key:q,key+'.scales':s,key+'.biases':b})
    mx.save_safetensors(str(out/name),packed)
    print(name,'delta bytes:',(out/name).stat().st_size-(base/name).stat().st_size)
