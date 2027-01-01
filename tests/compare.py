"""Independent layer-0 reference, using the same quantized checkpoint, not a BF16 quality score."""
from pathlib import Path
from time import perf_counter
import subprocess
import sys
import mlx.core as mx
import numpy as np

TOKENS = [248044, 42, 100, 101, 42, 12345]
base = Path(sys.argv[1])
subprocess.run(['build/agnes_metal', str(base), 'trace', *map(str,TOKENS)], check=True)
weights = {}
for i in [34,35,36]:
    weights.update(mx.load(str(base/f'model-{i:05d}-of-00139.safetensors')))
layer = {k.removeprefix('model.language_model.layers.0.'):v for k,v in weights.items()
         if k.startswith('model.language_model.layers.0.')}
f = {k:np.asarray(v.astype(mx.float32)) for k,v in layer.items() if '.experts.' not in k}


def sigmoid(x):
    return np.exp(-np.logaddexp(np.float32(0),-x))


def silu(x):
    return x*sigmoid(x)


def rms(x):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))


def hyper(h,p):
    n = rms(h)*(1+f[p+'hc_norm.weight'].reshape(4,-1))
    low = silu((f[p+'input_mix_weight_down.weight'] @ n.ravel())/4)
    mix = sigmoid(f[p+'input_mix_weight_up.weight'] @ low).reshape(4,-1)
    inject = 2*sigmoid((f[p+'block_inject_weight.weight'] @ n.ravel())/4)
    return (n*mix).mean(0), inject[:,None]


def unpack(q,s,b,bits,group):
    return np.asarray(mx.dequantize(q,s.astype(mx.float32),b.astype(mx.float32),
                                    bits=bits,group_size=group))


def expert(name,idx):
    key = 'mlp.experts.'+name
    bits = layer[key].shape[-1]*32//(2560 if name=='gate_up_proj' else 640)
    return unpack(layer[key][idx],layer[key+'.scales'][idx],layer[key+'.biases'][idx],bits,64)


# Optional quality sweep against raw BF16. Compute the routed branch before
# adding the shared expert or residual, which could hide quantization drift.
inputs = []

def sweep(raw):
    matrices = []
    for i,proj in [(35,'gate_up_proj'),(36,'down_proj')]:
        data = mx.load(str(raw/f'model-{i:05d}-of-00139.safetensors'))
        matrices.append(data['model.language_model.layers.0.mlp.experts.'+proj])
    mx.eval(matrices)
    def symmetric(t, group):
        rows = t.reshape(-1,group)
        scales = np.maximum(np.max(np.abs(rows),axis=1,keepdims=True)/127,1e-20)
        return (np.clip(np.rint(rows/scales),-127,127)*scales).reshape(t.shape)

    modes = [(16,0,'fp32'),(0,0,'archive'),(6,64,'fp32'),(6,32,'fp32'),(8,64,'fp32'),(8,32,'fp32'),
             (8,64,'fp16-meta'),(8,32,'fp16-meta'),(8,64,'affine8'),(8,64,'row8')]
    for bits,group,mode in modes:
        t = perf_counter()
        packed = [mx.quantize(w.astype(mx.float16) if mode=='fp16-meta' else w,
                              bits=bits,group_size=group) for w in matrices] if group else []
        if packed:
            mx.eval(packed)
        elapsed = perf_counter()-t
        def activate(x):
            if mode in ('fp32','fp16-meta','archive'):
                return x
            return symmetric(x,64 if mode=='affine8' else x.size)
        def get(j,idx):
            if mode=='archive':
                return expert(('gate_up_proj','down_proj')[j],idx)
            if not group:
                return np.asarray(matrices[j][idx].astype(mx.float32))
            q,s,b = packed[j]
            w = unpack(q[idx],s[idx],b[idx],bits,group)
            return symmetric(w,w.shape[-1]) if mode=='row8' else w
        ys = []
        for x,ids,probs in inputs:
            y = np.zeros_like(x)
            xq = activate(x)
            for i,p in zip(ids,probs):
                g,u = np.split(get(0,int(i)) @ xq,2)
                y += p*(get(1,int(i)) @ activate(silu(g)*u))
            ys.append(y)
        ys = np.stack(ys)
        if bits==16:
            baseline = ys
            continue
        drift = np.linalg.norm(ys-baseline,axis=1)/np.linalg.norm(baseline,axis=1)
        label = str(base) if mode=='archive' else f'E{bits} G{group} {mode}: L0 weight pack only {elapsed:.3f}s'
        print(f'{label}, routed relL2 mean={drift.mean():.4%} max={drift.max():.4%}')


history = np.zeros((10240,4),np.float32)
state = np.zeros((48,128,128),np.float32)


def reference(token):
    embedding = weights['model.language_model.embed_tokens.weight'][token]
    h = np.tile(np.asarray(embedding.astype(mx.float32)),(4,1))
    x,inject = hyper(h,'attn_hyper_connection.')
    def projection(name):
        return f['linear_attn.in_proj_'+name+'.weight'] @ x
    history[:,:-1] = history[:,1:].copy()
    history[:,-1] = projection('qkv')
    qkv = silu(np.sum(history*f['linear_attn.conv1d.weight'][:,0,:],axis=1))
    q,k,v = np.split(qkv.reshape(-1,128),[16,32])
    def expand(t):
        return np.repeat(t/np.sqrt(np.sum(t*t,axis=1,keepdims=True)+1e-6),3,axis=0)
    q,k = expand(q)/np.sqrt(np.float32(128)),expand(k)
    decay = -np.exp(f['linear_attn.A_log'])*np.logaddexp(0,projection('a')+f['linear_attn.dt_bias'])
    state[:] *= np.exp(decay)[:,None,None]
    update = (v-np.einsum('hk,hkv->hv',k,state))*sigmoid(projection('b'))[:,None]
    state[:] += k[:,:,None]*update[:,None,:]
    y = rms(np.einsum('hk,hkv->hv',q,state))*f['linear_attn.norm.weight']
    attention = f['linear_attn.out_proj.weight'] @ (y.ravel()*sigmoid(projection('z')))
    h += inject*attention
    x,inject = hyper(h,'mlp_hyper_connection.')
    logits = f['mlp.gate.weight'] @ x
    ids = np.argsort(-logits,kind='stable')[:10]
    probs = np.exp(logits[ids]-logits.max())
    probs /= probs.sum()
    inputs.append((x,ids,probs))
    shared = silu(f['mlp.shared_expert.gate_proj.weight'] @ x)*(f['mlp.shared_expert.up_proj.weight'] @ x)
    moe = (f['mlp.shared_expert.down_proj.weight'] @ shared)*sigmoid(f['mlp.shared_expert_gate.weight'] @ x)
    for i,p in zip(ids,probs):
        gate,up = np.split(expert('gate_up_proj',int(i)) @ x,2)
        moe += p*(expert('down_proj',int(i)) @ (silu(gate)*up))
    return attention,ids,probs,moe,(h+inject*moe).ravel()


with open('build/layer0.bin','rb') as trace:
    for t in TOKENS:
        errors = {}
        for name,expected in zip(['delta','ids','prob','moe','hc'],reference(t)):
            actual = np.fromfile(trace,np.uint32 if name=='ids' else np.float32,expected.size)
            if name=='ids':
                np.testing.assert_array_equal(actual,expected)
            else:
                err = np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-12)
                if not err < 5e-4:
                    raise AssertionError((t,name,err,actual[:4],expected[:4]))
                errors[name] = f'{err:.2e}'
        print(t,'top10 match, relative L2:',errors)
    assert not trace.read(1)

if len(sys.argv) == 3:
    sweep(Path(sys.argv[2]))
