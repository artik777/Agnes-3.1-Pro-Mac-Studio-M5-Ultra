"""Independent NumPy reference for a short E8 prefix, including PLE and global attention."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np

TOKENS = [248044,42,100,101,42,12345,248044,1,7,111,2500,222]
LM = 'model.language_model.'


def bf16(a):
    return (a.astype(np.uint32)<<16).view(np.float32)


def load(base,depth):
    tensors = {}
    index = json.loads(Path('model.safetensors.index.json').read_text())['weight_map']
    def needed(k):
        return k == LM+'embed_tokens.weight' or (k.startswith(LM+'layers.') and int(k.split('.')[3])<depth)
    files = sorted({v for k,v in index.items() if needed(k)})
    for name in files:
        path = base/name
        with path.open('rb') as f:
            header = json.loads(f.read(int.from_bytes(f.read(8),'little')))
            offset = f.tell()
        for k,d in header.items():
            if not needed(k):
                continue
            dtype = {'U32':'<u4','BF16':'<u2','I64':'<i8','F16':'<f2'}[d['dtype']]
            tensors[k] = np.memmap(path,mode='r',dtype=dtype,shape=tuple(d['shape']),
                                    offset=offset+d['data_offsets'][0])
    return tensors


def row8(data,key,i,group):
    def meta(suffix):
        a = data[key+suffix][i]
        return a.astype(np.float32) if a.dtype.kind=='f' else bf16(a)
    q = data[key][i].view(np.uint8)
    w = q.reshape(-1,group)*meta('.scales').reshape(-1,1)+meta('.biases').reshape(-1,1)
    return w.reshape(q.shape)


def sigmoid(x):
    return np.exp(-np.logaddexp(np.float32(0),-x))


def silu(x):
    return x*sigmoid(x)


def rms(x):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))


def softmax(x):
    p = np.exp(x-x.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def rope(x,pos):
    # Text has identical T/H/W coordinates. Compute the correction endpoints
    # independently from the checkpoint YaRN parameters.
    freq = np.arange(32,dtype=np.float64)
    bounds = 32*np.log(262144/(2*np.pi*np.array([32,1])))/np.log(1e7)
    lo,hi = np.floor(bounds[0]),np.ceil(bounds[1])
    ramp = np.clip((freq-lo)/(hi-lo),0,1)
    angle = pos*(1-ramp+ramp/4)/(1e7**(freq/32))
    phase = (1+.1*np.log(4))*np.exp(1j*angle)
    z = (x[:,:32]+1j*x[:,32:64])*phase
    return np.concatenate([z.real,z.imag,x[:,64:]],axis=1).astype(np.float32)


class Layer:
    def __init__(self,data,i):
        prefix = LM+f'layers.{i}.'
        self.data = {k[len(prefix):]:v for k,v in data.items() if k.startswith(prefix)}
        self.f = {k:bf16(v) for k,v in self.data.items() if '.experts.' not in k and 'ple_embedding' not in k}
        self.i = i
        self.hist = np.zeros((4,10240),np.float32)
        self.state = np.zeros((48,128,128),np.float32)
        self.lex = [np.zeros((4,2560),np.float32) for _ in range(9)]
        self.keys,self.values = [],[]

    def hyper(self,h,p):
        f = self.f
        n = rms(h)*(1+f[p+'hc_norm.weight'].reshape(4,-1))
        low = silu((f[p+'input_mix_weight_down.weight'] @ n.ravel())/4)
        mix = sigmoid(f[p+'input_mix_weight_up.weight'] @ low).reshape(4,-1)
        inject = 2*sigmoid((f[p+'block_inject_weight.weight'] @ n.ravel())/4)
        return (n*mix).mean(0),inject[:,None]

    def lexical(self,h,tokens,actual_ids):
        p = 'ple.ple_embedding.'
        eos = 248044
        history = []
        for token in tokens[:-1]:
            if token==eos:
                history.clear()
            else:
                history.append(token)
        context = np.array(([eos,eos]+history+[tokens[-1]])[-3:][::-1],dtype=np.int64)
        mixed = np.bitwise_xor.accumulate(context*self.data[p+'layer_multipliers'])
        ids = np.repeat(mixed[1:],8)%self.data[p+'ngram_heads_vocab_sizes']+self.data[p+'ngram_heads_offsets']
        np.testing.assert_array_equal(actual_ids,ids)
        rows = []
        for idx in ids:
            part,row = divmod(int(idx),2500012)
            rows.append(row8(self.data,p+f'ngram_embedding.shard_{part}.weight',row,32))
        embedding = np.concatenate(rows)
        def norm(x,name):
            return rms(x.reshape(4,-1))*(1+self.f['ple.norm_'+name+'.weight'].reshape(4,-1))
        key = norm(self.f['ple.key_proj.weight'] @ embedding,'key')
        value = self.f['ple.value_proj.weight'] @ embedding
        gate = (key*norm(h,'query')).sum(axis=1)/np.sqrt(np.float32(2560))
        gated = sigmoid(np.sign(gate)*np.sqrt(np.maximum(abs(gate),1e-6)))[:,None]*value
        self.lex.append(norm(gated,'conv'))
        taps = np.stack(self.lex[-10::3],axis=-1)
        conv = (taps*self.f['ple.conv1d.weight'].reshape(4,2560,4)).sum(axis=-1)
        return h+(gated+silu(conv))

    def delta(self,x):
        f = self.f
        def proj(name):
            return f['linear_attn.in_proj_'+name+'.weight'] @ x
        self.hist = np.concatenate([self.hist[1:],proj('qkv')[None,:]])
        qkv = silu(np.sum(self.hist.T*f['linear_attn.conv1d.weight'][:,0,:],axis=1))
        q,k,v = np.split(qkv.reshape(-1,128),[16,32])
        def expand(t):
            return np.repeat(t/np.sqrt(np.sum(t*t,axis=1,keepdims=True)+1e-6),3,axis=0)
        q,k = expand(q)/np.sqrt(np.float32(128)),expand(k)
        decay = -np.exp(f['linear_attn.A_log'])*np.logaddexp(0,proj('a')+f['linear_attn.dt_bias'])
        self.state *= np.exp(decay)[:,None,None]
        update = (v-np.einsum('hk,hkv->hv',k,self.state))*sigmoid(proj('b'))[:,None]
        self.state += k[:,:,None]*update[:,None,:]
        y = rms(np.einsum('hk,hkv->hv',q,self.state))*f['linear_attn.norm.weight']
        return f['linear_attn.out_proj.weight'] @ (y.ravel()*sigmoid(proj('z')))

    def global_attn(self,x):
        def proj(name):
            return self.f['self_attn.'+name+'_proj.weight'] @ x
        def rotate(y,name):
            return rope(rms(y)*(1+self.f['self_attn.'+name+'_norm.weight']),len(self.keys))
        q,gate = np.split(proj('q').reshape(24,512),2,axis=1)
        q = rotate(q,'q')
        self.keys.append(rotate(proj('k').reshape(2,256),'k'))
        self.values.append(proj('v').reshape(2,256))
        scores = np.einsum('hgd,thd->hgt',q.reshape(2,12,256),np.stack(self.keys))/16
        y = np.einsum('hgt,thd->hgd',softmax(scores),np.stack(self.values))
        return self.f['self_attn.o_proj.weight'] @ (y.ravel()*sigmoid(gate.ravel()))

    def step(self,h,tokens,ngram_ids):
        f = self.f
        if self.i==1:
            h = self.lexical(h,tokens,ngram_ids)
        x,inject = self.hyper(h,'attn_hyper_connection.')
        a = self.global_attn(x) if self.i%4==3 else self.delta(x)
        h = h+inject*a
        x,inject = self.hyper(h,'mlp_hyper_connection.')
        logits = f['mlp.gate.weight'] @ x
        ids = np.argsort(-logits,kind='stable')[:10]
        probs = softmax(logits[ids])
        shared = silu(f['mlp.shared_expert.gate_proj.weight'] @ x)*(f['mlp.shared_expert.up_proj.weight'] @ x)
        moe = (f['mlp.shared_expert.down_proj.weight'] @ shared)*sigmoid(f['mlp.shared_expert_gate.weight'] @ x)
        for i,p in zip(ids,probs):
            gate,up = np.split(row8(self.data,'mlp.experts.gate_up_proj',i,64) @ x,2)
            moe += p*(row8(self.data,'mlp.experts.down_proj',i,64) @ (silu(gate)*up))
        return h+inject*moe, (a,ids,probs,moe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--depth',type=int,default=4,choices=range(2,57))
    args = parser.parse_args()
    subprocess.run(['build/agnes_metal',str(args.base),'stack',str(args.depth),*map(str,TOKENS)],check=True)
    data = load(args.base,args.depth)
    layers = [Layer(data,i) for i in range(args.depth)]
    errors = {}
    with open('build/stack.bin','rb') as trace:
        def check(name,y):
            actual = np.fromfile(trace,np.float32,y.size)
            err = np.linalg.norm(actual-y.ravel())/max(np.linalg.norm(y),1e-12)
            if not err < 5e-4:
                raise AssertionError((pos,layer.i,name,err))
            errors[name] = max(errors.get(name,0.),float(err))
        for pos,t in enumerate(TOKENS):
            h = np.tile(bf16(data[LM+'embed_tokens.weight'][t]),(4,1))
            ids = np.fromfile(trace,np.uint32,16)
            # The index record precedes all per-layer activations.
            for layer in layers:
                h,(a,router,p,moe) = layer.step(h,TOKENS[:pos+1],ids)
                check('global' if layer.i%4==3 else 'delta',a)
                np.testing.assert_array_equal(np.fromfile(trace,np.uint32,10),router,err_msg=f'{pos=} L{layer.i}')
                check('prob',p)
                check('moe',moe)
            check('hidden',h)
        if trace.read(1):
            raise AssertionError('trailing trace data')
    print(f'{len(TOKENS)} tokens, {args.depth} layers, exact N-gram and top-10 IDs, maximum relative L2:',errors)


if __name__=='__main__':
    main()
