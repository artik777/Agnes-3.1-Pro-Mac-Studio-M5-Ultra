"""Calibration-free E8 G64 refinement. Same packed layout and runtime as FP16 metadata RTN."""
import mlx.core as mx


def _chunk(w):
    fp16 = w.astype(mx.float16)
    q,scale,bias = mx.quantize(fp16,bits=8,group_size=64)
    codes = q.view(mx.uint8).reshape(-1,64).astype(mx.float32)
    x = w.reshape(-1,64).astype(mx.float32)
    s = scale.reshape(-1,1).astype(mx.float32)
    b = bias.reshape(-1,1).astype(mx.float32)
    def mean(t):
        return mx.mean(t,axis=1,keepdims=True)
    def rounded(t):
        return t.astype(mx.float16).astype(mx.float32)
    def error(c,step,offset):
        return mean(mx.square(x-(c*step+offset)))
    # Fit the reconstructed values against the original BF16 data, not a
    # previously quantized model. Re-evaluate after rounding both coefficients.
    best = error(codes,s,b)
    center = mean(x)
    for _ in range(2):
        c0 = mean(codes)
        z = codes-c0
        var = mean(mx.square(z))
        slope = rounded(mean(z*(x-center))/mx.maximum(var,1e-12))
        offset = rounded(center-slope*c0)
        valid = (var>0) & (slope!=0) & mx.isfinite(slope) & mx.isfinite(offset)
        trial = mx.clip(mx.round((x-offset)/mx.where(valid,slope,1.)),0,255)
        loss = error(trial,slope,offset)
        use = valid & (loss<best)
        best = mx.where(use,loss,best)
        codes = mx.where(use,trial,codes)
        s,b = mx.where(use,slope,s),mx.where(use,offset,b)
    packed = codes.astype(mx.uint8).reshape(w.shape).view(mx.uint32)
    return packed,s.reshape(scale.shape).astype(mx.float16),b.reshape(bias.shape).astype(mx.float16)


def refine(w):
    if w.dtype!=mx.bfloat16 or w.ndim!=3 or w.shape[-1]%64:
        raise ValueError('Expected BF16 [experts,rows,64*groups]')
    if not mx.all(mx.isfinite(w.astype(mx.float16))).item():
        raise ValueError('Expert weights outside FP16 range')
    # Limit the live working set independently of the size of the checkpoint.
    parts = []
    for start in range(0,w.shape[0],16):
        block = _chunk(w[start:start+16])
        mx.eval(block)
        parts.append(block)
    q,s,b = (mx.concatenate(seq,axis=0) for seq in zip(*parts))
    if not (mx.all(mx.isfinite(s)) & mx.all(mx.isfinite(b))).item():
        raise ValueError('Nonfinite Q8 coefficients')
    return q,s,b
