#include <metal_stdlib>
using namespace metal;

// Batch 1. One 32-lane SIMD group per reduction, FP32 accumulation throughout.
#define ROW uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
#define IDX uint i [[thread_position_in_grid]]
inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * logistic(x); }

kernel void embed(device const bfloat *table, device float *h, constant uint &token, IDX) {
    h[i] = float(table[token * 2560 + i % 2560]);
}

kernel void linear(device const bfloat *w, device const float *x, device float *y,
                   constant uint &width, ROW) {
    float sum = 0;
    for (uint j = lane; j < width; j += 32) sum += float(w[row * width + j]) * x[j];
    sum = simd_sum(sum);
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
