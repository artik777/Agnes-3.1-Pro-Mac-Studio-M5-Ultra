#include <metal_stdlib>
using namespace metal;

// Batch 1. One 32-lane SIMD group per reduction, FP32 accumulation throughout.
#define ROW uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
#define row (gid >> 5)
#define IDX uint i [[thread_position_in_grid]]
inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * logistic(x); }

kernel void embed(device const bfloat *table, device float *h, constant uint &token, IDX) {
    h[i] = float(table[token * 2560 + i % 2560]);
}

kernel void linear(device const bfloat *w, device const float *x, device float *y,
                   constant uint &width, ROW) {
    device const bfloat4 *wr = (device const bfloat4 *)(w+row*width);
    device const float4 *input = (device const float4 *)x;
    float4 acc = 0;
    for (uint j=lane; j<width/4; j+=32) acc = fma(float4(wr[j]),input[j],acc);
    float sum = simd_sum((acc.x+acc.z)+(acc.y+acc.w));
    if (!lane) y[row] = sum;
}

kernel void hc_norm(device const float *h, device const bfloat *w, device float *out, ROW) {
    uint start = row * 2560 + lane;
    float sum = 0;
    for (uint j = start; j < start + 2560; j += 32) sum += h[j] * h[j];
    float inv = rsqrt(simd_sum(sum) / 2560.f + 1e-6f);
    for (uint j = start; j < start + 2560; j += 32) out[j] = h[j] * inv * (1.f + float(w[j]));
}

kernel void hc_act(device float *a, IDX) { a[i] = silu(a[i] * .25f); }

kernel void hc_mix(device const float *norm, device const float *gate, device float *x, IDX) {
    float s = 0;
    for (uint j = i; j < 10240; j += 2560) s += norm[j] * logistic(gate[j]);
    x[i] = .25f * s;
}

// PLE: a signed square-root gate for each residual stream.
kernel void ple_gate(device const float *key, device const float *query,
                     device const float *value, device float *gated, ROW) {
    uint start = row*2560 + lane;
    float sum = 0;
    for (uint j=start; j<start+2560; j+=32) sum += key[j]*query[j];
    float v = simd_sum(sum)*rsqrt(2560.f);
    float gate = logistic(sign(v)*sqrt(max(abs(v),1e-6f)));
    for (uint j=lane; j<2560; j+=32) gated[row*2560+j]=gate*value[j];
}

// Four taps with dilation 3, so slot t%9 holds exactly the oldest input.
kernel void ple_add(device float *h, device const float *gated, device const float *norm,
                    device const bfloat *w, device float *ring, constant uint &pos, IDX) {
    uint slot=(pos%9)*10240+i;
    float v=ring[slot]*float(w[4*i]) + ring[((pos+3)%9)*10240+i]*float(w[4*i+1])
           +ring[((pos+6)%9)*10240+i]*float(w[4*i+2]) + norm[i]*float(w[4*i+3]);
    ring[slot]=norm[i];
    h[i]+=gated[i]+silu(v);
}

// Text-only YaRN, partial RoPE on the first 64 dimensions. Each lane owns
// both halves of a rotary pair. Q and gate are interleaved by head.
kernel void global_qk(device float *qg, device const float *k, device const float *v,
                      device const bfloat *qw, device const bfloat *kw,
                      device float *keys, device float *values, constant uint &pos, ROW) {
    bool isQ = row < 24;
    uint base = isQ ? row*512 : (row-24)*256;
    device const float *src = isQ ? qg+base : k+base;
    device const bfloat *gain = isQ ? qw : kw;
    device float *dst = isQ ? qg+base : keys+pos*512+base;
    float t[8], sum=0;
    for (uint j=0;j<8;++j) {
        t[j]=src[lane+32*j];
        sum+=t[j]*t[j];
    }
    float inv=rsqrt(simd_sum(sum)/256.f+1e-6f);
    for (uint j=0;j<8;++j) t[j]*=inv*(1.f+float(gain[lane+32*j]));
    // floor/ceil correction dimensions at beta_fast=32, beta_slow=1, original 262144.
    float ramp=clamp((float(lane)-14.f)/8.f,0.f,1.f);
    float phase=float(pos)*pow(1e7f,-float(lane)/32.f)*(1.f-.75f*ramp);
    float c=cos(phase)*1.138629436f, s=sin(phase)*1.138629436f;
    dst[lane]=c*t[0]-s*t[1];
    dst[lane+32]=s*t[0]+c*t[1];
    for (uint j=2;j<8;++j) dst[lane+32*j]=t[j];
    if (!isQ) for (uint j=lane;j<256;j+=32) values[pos*512+base+j]=v[base+j];
}

kernel void global_scores(device const float *qg, device const float *keys,
                          device float *scores, constant uint &count, ROW) {
    uint h=row/count, t=row%count;
    float sum=0;
    for (uint j=lane;j<256;j+=32) sum+=qg[h*512+j]*keys[t*512+(h/12)*256+j];
    float d=simd_sum(sum);
    if (!lane) scores[row]=d*(1.f/16.f);
}

kernel void global_softmax(device float *scores, constant uint &count, ROW) {
    device float *s=scores+row*count;
    float peak=-INFINITY;
    for (uint j=lane;j<count;j+=32) peak=max(peak,s[j]);
    peak=simd_max(peak);
    float sum=0;
    for (uint j=lane;j<count;j+=32) { float p=exp(s[j]-peak); s[j]=p; sum+=p; }
    float inv=1.f/simd_sum(sum);
    for (uint j=lane;j<count;j+=32) s[j]*=inv;
}

kernel void global_value(device const float *scores, device const float *values,
                         device const float *qg, device float *out, constant uint &count, IDX) {
    uint h=i/256, j=i%256;
    float sum=0;
    for (uint t=0;t<count;++t) sum+=scores[h*count+t]*values[t*512+(h/12)*256+j];
    out[i]=sum*logistic(qg[h*512+256+j]);
}

kernel void inject(device float *h, device const float *y, device const float *g, IDX) {
    h[i] += y[i % 2560] * (2.f * logistic(g[i / 2560] * .25f));
}

// Four taps, oldest first; keep three previous projections, not activated values.
kernel void conv(device float *qkv, device float *history, device const bfloat *w, IDX) {
    uint j = i * 3;
    float a = history[j], b = history[j+1], c = history[j+2], d = qkv[i];
    history[j] = b; history[j+1] = c; history[j+2] = d;
    qkv[i] = silu(a*float(w[4*i]) + b*float(w[4*i+1]) + c*float(w[4*i+2]) + d*float(w[4*i+3]));
}

// One SIMD group per (value head, value channel). Store S transposed [48,V,K].
kernel void delta(device const float *qkv, device const float *a, device const float *b,
                  device const bfloat *alog, device const bfloat *bias,
                  device float *state, device float *y, ROW) {
    uint head = row / 128;
    uint j = (head / 3) * 128 + lane * 4;
    float4 q = ((device const float4 *)qkv)[j/4];
    float4 k = ((device const float4 *)qkv)[(2048+j)/4];
    q *= rsqrt(simd_sum(dot(q,q)) + 1e-6f) * rsqrt(128.f);
    k *= rsqrt(simd_sum(dot(k,k)) + 1e-6f);
    float t = a[head] + float(bias[head]);
    float softplus = t < -10.f ? exp(t) : max(t, 0.f) + log(1.f + exp(-abs(t)));
    float decay = exp(-exp(float(alog[head])) * softplus);
    device float4 *slot = (device float4 *)state + row * 32 + lane;
    float4 s = *slot * decay;
    float diff = (qkv[4096+row] - simd_sum(dot(k,s))) * logistic(b[head]);
    s += k * diff;
    *slot = s;
    float z = simd_sum(dot(q,s));
    if (!lane) y[row] = z;
}

kernel void gated_norm(device float *y, device const float *z, device const bfloat *w, ROW) {
    uint j = row * 128 + lane * 4;
    float4 r = ((device float4 *)y)[j/4];
    float inv = rsqrt(simd_sum(dot(r,r)) / 128.f + 1e-6f);
    for (uint d=0; d<4; ++d) y[j+d] = r[d] * inv * float(w[4*lane+d]) * logistic(z[j+d]);
}

// Top-10 by logits, softmax restricted to winners (norm_topk_prob=true).
kernel void route(device const float *logits, device uint *ids, device float *p, ROW) {
    float local[16];
    for (uint j=0; j<16; ++j) local[j] = logits[32*j+lane];
    float scores[10];
    for (uint r=0; r<10; ++r) {
        uint best = 0;
        for (uint j=1; j<16; ++j) if (local[j] > local[best]) best = j;
        scores[r] = simd_max(local[best]);
        uint id = simd_min(local[best] == scores[r] ? best*32+lane : 512u);
        if (!lane) ids[r] = id;
        if (id % 32 == lane) local[best] = -INFINITY;
    }
    if (!lane) {
        float den = 0;
        for (uint j=0; j<10; ++j) den += exp(scores[j]-scores[0]);
        for (uint j=0; j<10; ++j) p[j] = exp(scores[j]-scores[0])/den;
    }
}

// MLX affine G64. Q8 uses aligned byte vectors, Q6 packs four values into 24 bits.
template <uint N, uint M, uint Bits, typename Scale>
inline float qdot(device const uchar *packed, device const Scale *scales,
                   device const Scale *bias, device const float *x,
                   uint expert, uint r, uint lane) {
    uint base = (expert * M + r) * N;
    float acc = 0;
    for (uint col=4*lane; col<N; col+=128) {
        float4 w;
        if constexpr (Bits == 8) {
            w = float4(((device const uchar4 *)packed)[(base+col)/4]);
        } else {
            uint off = ((base+col)/4)*3;
            uint v = uint(packed[off]) | (uint(packed[off+1])<<8) | (uint(packed[off+2])<<16);
            w = float4(uint4(v,v>>6,v>>12,v>>18) & 63u);
        }
        uint group = (base+col)/64;
        acc += dot(w * float(scales[group]) + float(bias[group]), ((device const float4 *)x)[col/4]);
    }
    return simd_sum(acc);
}

template <uint Bits, typename Scale>
kernel void expert_up(device const uchar *w, device const Scale *s, device const Scale *b,
                      device const uint *ids, device const float *x, device float *out, ROW) {
    uint id = ids[row/640], r = row%640;
    float gate = qdot<2560,1280,Bits>(w,s,b,x,id,r,lane);
    float up = qdot<2560,1280,Bits>(w,s,b,x,id,r+640,lane);
    if (!lane) out[row] = silu(gate)*up;
}

template <uint Bits, typename Scale>
kernel void expert_down(device const uchar *w, device const Scale *s, device const Scale *b,
                        device const uint *ids, device const float *x, device float *out, ROW) {
    uint slot = row/2560;
    float v = qdot<640,2560,Bits>(w,s,b,x+slot*640,ids[slot],row%2560,lane);
    if (!lane) out[row] = v;
}

#define SPECIALIZE(F, B, T) template [[host_name(#F #B #T)]] kernel void F<B,T>( \
    device const uchar *, device const T *, device const T *, \
    device const uint *, device const float *, device float *, uint, uint);
SPECIALIZE(expert_up, 6, bfloat)
SPECIALIZE(expert_down, 6, bfloat)
SPECIALIZE(expert_up, 8, bfloat)
SPECIALIZE(expert_down, 8, bfloat)
SPECIALIZE(expert_up, 8, half)
SPECIALIZE(expert_down, 8, half)

kernel void swiglu(device float *x, device const float *up, IDX) { x[i] = silu(x[i])*up[i]; }

kernel void combine(device const float *experts, device const float *p,
                    device const float *gate, device float *shared, IDX) {
    float v = shared[i]*logistic(gate[0]);
    for (uint j=0; j<10; ++j) v += p[j]*experts[j*2560+i];
    shared[i] = v;
}
