#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define ROW uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
#define row (gid >> 5)
#define IDX uint i [[thread_position_in_grid]]
inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * logistic(x); }
inline float q8_dot4(uint w, float4 x) { return dot(float4(as_type<uchar4>(w)), x); }
inline float s8_dot4(uint w, float4 x) { return dot(float4(as_type<char4>(w)), x); }
inline int i8_dot4_pf(uint w, uint x) {
    char4 a = as_type<char4>(w), b = as_type<char4>(x);
    return int(a.x)*int(b.x) + int(a.y)*int(b.y) + int(a.z)*int(b.z) + int(a.w)*int(b.w);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_embed(device const bfloat *table, device float *h, device const uint *tokens,
              constant uint &M, IDX) {
    if (i >= M * 10240u) return;
    uint m = i / 10240u, r = i % 2560u;
    h[i] = float(table[ulong(tokens[m]) * 2560u + r]);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_f32_to_bf16(device const float *src, device bfloat *dst, constant uint3 &mkp, IDX) {
    // mkp = {M, K, M_pad}
    uint total = mkp.z * mkp.y;
    if (i >= total) return;
    uint m = i / mkp.y;
    dst[i] = m < mkp.x ? bfloat(src[i]) : bfloat(0.f);
}

// Dynamic per-group-64 symmetric INT8 activation quantizer (FP32 or BF16 -> int8_t + group-major float2 {sx, sx*sum(q)}).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_act_i8_f32(device const float2 *src, device char2 *dst_q, device float2 *dst_meta,
                   constant uint3 &mkp, ROW) {
    // mkp = {M, K, M_pad}
    uint M = mkp.x, K = mkp.y, Mpad = mkp.z, G = K >> 6;
    if (row >= Mpad * G) return;
    uint m = row / G, g = row % G;
    ulong idx2 = ulong(m) * (K >> 1) + ulong(g) * 32u + lane;
    if (m < M) {
        float2 x = src[idx2];
        float am = simd_max(max(abs(x.x), abs(x.y)));
        float s = am > 0.f ? am * (1.f / 127.f) : 1.f;
        float inv = am > 0.f ? 127.f / am : 0.f;
        float2 q = clamp(rint(x * inv), -127.f, 127.f);
        dst_q[idx2] = char2(q);
        float sum = simd_sum(q.x + q.y);
        if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(s, s * sum);
    } else {
        dst_q[idx2] = char2(0);
        if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(0.f, 0.f);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_act_i8_bf16(device const bfloat2 *src, device char2 *dst_q, device float2 *dst_meta,
                    constant uint3 &mkp, ROW) {
    uint M = mkp.x, K = mkp.y, Mpad = mkp.z, G = K >> 6;
    if (row >= Mpad * G) return;
    uint m = row / G, g = row % G;
    ulong idx2 = ulong(m) * (K >> 1) + ulong(g) * 32u + lane;
    if (m < M) {
        float2 x = float2(src[idx2]);
        float am = simd_max(max(abs(x.x), abs(x.y)));
        float s = am > 0.f ? am * (1.f / 127.f) : 1.f;
        float inv = am > 0.f ? 127.f / am : 0.f;
        float2 q = clamp(rint(x * inv), -127.f, 127.f);
        dst_q[idx2] = char2(q);
        float sum = simd_sum(q.x + q.y);
        if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(s, s * sum);
    } else {
        dst_q[idx2] = char2(0);
        if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(0.f, 0.f);
    }
}

inline uint rht_mix(uint x) { x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; return x; }
inline float2 rht64_simd(float2 v, uint lane) {
    if (rht_mix(lane * 2u) & 1u) v.x = -v.x;
    if (rht_mix(lane * 2u + 1u) & 1u) v.y = -v.y;
    float a = v.x + v.y, b = v.x - v.y;
    v = float2(a, b);
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1) {
        float2 o = simd_shuffle_xor(v, mask);
        v = (lane & mask) ? (o - v) : (v + o);
    }
    return v * 0.125f;
}

// Fused pf_hc_norm + block_inject4 + dynamic G64 int8 quantization for q8==1 (eliminates 336 kernels + 336 barriers!).
// Grid: (M_pad * 4) TGs x 256 threads? Better: M_pad TGs x 256 threads (or 4*M for norm + 1 pass G64 quant!).
// Using M_pad TGs x 256 threads: 1-pass per stream, writes norm, inj, aI8, aMeta (group-major [G, M_pad]).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_norm_inj_i8(device const float *h, device const bfloat *w, device const bfloat *wInj,
                       device float *normOut, device float *injOut,
                       device char2 *dst_q, device float2 *dst_meta,
                       constant uint2 &mp, // {M, M_pad}
                       uint m [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8];
    threadgroup float4 sg_inj[8];
    uint M = mp.x, Mpad = mp.y;
    if (m >= Mpad) return;
    ulong row2 = ulong(m) * 5120u;
    if (m >= M) {
        for (uint g = sg; g < 160u; g += 8u) {
            dst_q[row2 + ulong(g) * 32u + lane] = char2(0);
            if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(0.f, 0.f);
        }
        return;
    }
    device const bfloat2 *wi0 = (device const bfloat2 *)wInj;
    device const bfloat2 *wi1 = (device const bfloat2 *)(wInj + 10240u);
    device const bfloat2 *wi2 = (device const bfloat2 *)(wInj + 20480u);
    device const bfloat2 *wi3 = (device const bfloat2 *)(wInj + 30720u);
    float4 injAcc = 0.f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        device const float2 *h2 = (device const float2 *)(h + (ulong(m) * 4u + s) * 2560u);
        device const bfloat2 *w2 = (device const bfloat2 *)(w + s * 2560u);
        device float2 *o2 = (device float2 *)(normOut + (ulong(m) * 4u + s) * 2560u);
        float2 hv[5];
        float ss = 0.f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx2 = (sg + k * 8u) * 32u + lane;
            float2 v = h2[idx2];
            hv[k] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (!lane) sg_s[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum(lane < 8u ? sg_s[lane] : 0.f) / 2560.f + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong sOff2 = ulong(s) * 1280u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint gLoc = sg + k * 8u;
            uint idx2 = gLoc * 32u + lane;
            float2 nv = hv[k] * inv * (1.f + float2(w2[idx2]));
            o2[idx2] = nv;
            ulong gIdx2 = sOff2 + idx2;
            injAcc.x += dot(nv, float2(wi0[gIdx2]));
            injAcc.y += dot(nv, float2(wi1[gIdx2]));
            injAcc.z += dot(nv, float2(wi2[gIdx2]));
            injAcc.w += dot(nv, float2(wi3[gIdx2]));
            float am = simd_max(max(abs(nv.x), abs(nv.y)));
            float sc = am > 0.f ? am * (1.f / 127.f) : 1.f;
            float qinv = am > 0.f ? 127.f / am : 0.f;
            float2 q = clamp(rint(nv * qinv), -127.f, 127.f);
            dst_q[row2 + gIdx2] = char2(q);
            float qsum = simd_sum(q.x + q.y);
            if (!lane) dst_meta[ulong(s * 40u + gLoc) * Mpad + m] = float2(sc, sc * qsum);
        }
    }
    injAcc = float4(simd_sum(injAcc.x), simd_sum(injAcc.y), simd_sum(injAcc.z), simd_sum(injAcc.w));
    if (!lane) sg_inj[sg] = injAcc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float4 t = lane < 8u ? sg_inj[lane] : float4(0.f);
        float4 tot = float4(simd_sum(t.x), simd_sum(t.y), simd_sum(t.z), simd_sum(t.w));
        if (!lane) ((device float4 *)injOut)[m] = tot;
    }
}

// Fused pf_hc_act (silu(0.25*x)) + G64 int8 quantization for low[M, 320] (saves 112 kernels + 112 barriers!).
[[kernel, max_total_threads_per_threadgroup(160)]]
void pf_hc_act_i8(device const float2 *low, device char2 *dst_q, device float2 *dst_meta,
                  constant uint2 &mp, // {M, M_pad}
                  uint m [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint M = mp.x, Mpad = mp.y;
    if (m >= Mpad) return;
    ulong idx2 = ulong(m) * 160u + ulong(sg) * 32u + lane;
    if (m >= M) {
        dst_q[idx2] = char2(0);
        if (!lane) dst_meta[ulong(sg) * Mpad + m] = float2(0.f, 0.f);
        return;
    }
    float2 raw = low[idx2];
    float2 act = float2(silu(raw.x * 0.25f), silu(raw.y * 0.25f));
    float am = simd_max(max(abs(act.x), abs(act.y)));
    float sc = am > 0.f ? am * (1.f / 127.f) : 1.f;
    float qinv = am > 0.f ? 127.f / am : 0.f;
    float2 q = clamp(rint(act * qinv), -127.f, 127.f);
    dst_q[idx2] = char2(q);
    float qsum = simd_sum(q.x + q.y);
    if (!lane) dst_meta[ulong(sg) * Mpad + m] = float2(sc, sc * qsum);
}

// Fused pf_hc_mix + G64 int8 quantization (+ optional bfloat mirror) for x[M, 2560] (saves 112 kernels + 112 barriers!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_mix_i8(device const float2 *norm, device const float2 *gate,
                  device float2 *xOut, device bfloat2 *xBfOut,
                  device char2 *dst_q, device float2 *dst_meta,
                  constant uint3 &mpf, // {M, M_pad, writeBf16}
                  uint m [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint M = mpf.x, Mpad = mpf.y;
    if (m >= Mpad) return;
    ulong row2 = ulong(m) * 1280u;
    if (m >= M) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint g = sg + k * 8u;
            uint idx2 = g * 32u + lane;
            dst_q[row2 + idx2] = char2(0);
            if (mpf.z) xBfOut[row2 + idx2] = bfloat2(bfloat(0.f));
            if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(0.f, 0.f);
        }
        return;
    }
    ulong base2 = ulong(m) * 5120u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        uint g = sg + k * 8u;
        uint idx2 = g * 32u + lane;
        float2 s = 0.f;
        #pragma clang loop unroll(full)
        for (uint st = 0u; st < 4u; ++st) {
            ulong o = base2 + ulong(st) * 1280u + idx2;
            float2 gv = gate[o];
            s += norm[o] * float2(logistic(gv.x), logistic(gv.y));
        }
        float2 xv = 0.25f * s;
        xOut[row2 + idx2] = xv;
        if (mpf.z) xBfOut[row2 + idx2] = bfloat2(xv);
        float am = simd_max(max(abs(xv.x), abs(xv.y)));
        float sc = am > 0.f ? am * (1.f / 127.f) : 1.f;
        float qinv = am > 0.f ? 127.f / am : 0.f;
        float2 q = clamp(rint(xv * qinv), -127.f, 127.f);
        dst_q[row2 + idx2] = char2(q);
        float qsum = simd_sum(q.x + q.y);
        if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(sc, sc * qsum);
    }
}

// Fused (optional attn pf_inject) + pf_hc_norm + block_inject4 + 1-pass RHT-64 int8 quantization!
// Stores norm as bfloat2 (-50% norm DRAM traffic!) and optionally fuses attn pf_inject (-9 GB h reads!).
// Grid: M_pad TGs x 256 threads (8 SIMD groups; each SG owns 5 groups of 64 per stream = 20 float2 regs).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_norm_inj_rht64(device float *h, device const bfloat *w, device const bfloat *wInj,
                          device bfloat *normOut, device float *injBuf,
                          device char2 *dst_q, device float *dst_sc,
                          device const float *prevY,
                          constant uint3 &mpf, // {M, M_pad, doInject}
                          uint m [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8];
    threadgroup float4 sg_inj[8];
    if (m >= mpf.y) return;
    ulong row2 = ulong(m) * 5120u;
    if (m >= mpf.x) {
        if (!sg && !lane) dst_sc[m] = 0.f;
        for (uint g = sg; g < 160u; g += 8u) dst_q[row2 + ulong(g) * 32u + lane] = char2(0);
        return;
    }
    bool doInj = (mpf.z != 0u);
    float4 prevG = doInj ? ((device const float4 *)injBuf)[m] : float4(0.f);
    float4 prevScale = doInj ? float4(2.f * logistic(prevG.x * 0.25f), 2.f * logistic(prevG.y * 0.25f),
                                      2.f * logistic(prevG.z * 0.25f), 2.f * logistic(prevG.w * 0.25f)) : float4(0.f);
    device const float2 *py2 = doInj ? (device const float2 *)(prevY + ulong(m) * 2560u) : nullptr;
    float2 yv[5];
    if (doInj) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) yv[k] = py2[(sg + k * 8u) * 32u + lane];
    }
    device const bfloat2 *wi0 = (device const bfloat2 *)wInj;
    device const bfloat2 *wi1 = (device const bfloat2 *)(wInj + 10240u);
    device const bfloat2 *wi2 = (device const bfloat2 *)(wInj + 20480u);
    device const bfloat2 *wi3 = (device const bfloat2 *)(wInj + 30720u);
    float4 injAcc = 0.f;
    float am = 0.f;
    float2 rv[20];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        device float2 *h2 = (device float2 *)(h + (ulong(m) * 4u + s) * 2560u);
        device const bfloat2 *w2 = (device const bfloat2 *)(w + s * 2560u);
        device bfloat2 *o2 = (device bfloat2 *)(normOut + (ulong(m) * 4u + s) * 2560u);
        float psc = prevScale[s];
        float2 hv[5];
        float ss = 0.f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx2 = (sg + k * 8u) * 32u + lane;
            float2 v = h2[idx2];
            if (doInj) {
                v = fma(yv[k], float2(psc), v);
                h2[idx2] = v;
            }
            hv[k] = v;
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (!lane) sg_s[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum(lane < 8u ? sg_s[lane] : 0.f) / 2560.f + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong sOff2 = ulong(s) * 1280u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx2 = (sg + k * 8u) * 32u + lane;
            float2 nv = hv[k] * inv * (1.f + float2(w2[idx2]));
            o2[idx2] = bfloat2(nv);
            ulong gIdx2 = sOff2 + idx2;
            injAcc.x += dot(nv, float2(wi0[gIdx2]));
            injAcc.y += dot(nv, float2(wi1[gIdx2]));
            injAcc.z += dot(nv, float2(wi2[gIdx2]));
            injAcc.w += dot(nv, float2(wi3[gIdx2]));
            float2 r = rht64_simd(nv, lane);
            rv[s * 5u + k] = r;
            am = max(am, max(abs(r.x), abs(r.y)));
        }
    }
    injAcc = float4(simd_sum(injAcc.x), simd_sum(injAcc.y), simd_sum(injAcc.z), simd_sum(injAcc.w));
    am = simd_max(am);
    if (!lane) { sg_inj[sg] = injAcc; sg_s[sg] = am; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float4 t = lane < 8u ? sg_inj[lane] : float4(0.f);
        float4 tot = float4(simd_sum(t.x), simd_sum(t.y), simd_sum(t.z), simd_sum(t.w));
        if (!lane) ((device float4 *)injBuf)[m] = tot;
    }
    float rmax = simd_max(lane < 8u ? sg_s[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[m] = sc;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        ulong sOff2 = row2 + ulong(s) * 1280u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx2 = (sg + k * 8u) * 32u + lane;
            dst_q[sOff2 + idx2] = char2(clamp(rint(rv[s * 5u + k] * inv), -127.f, 127.f));
        }
    }
}

// Fused pf_hc_mix (reading bfloat2 norm!) + 1-pass RHT-64 per-token int8 quantization (+ optional bfloat mirror)!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_mix_rht64(device const bfloat2 *norm, device const float2 *gate,
                     device float2 *xOut, device bfloat2 *xBfOut,
                     device char2 *dst_q, device float *dst_sc,
                     constant uint3 &mpf, // {M, M_pad, writeBf16}
                     uint m [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    if (m >= mpf.y) return;
    ulong row2 = ulong(m) * 1280u;
    if (m >= mpf.x) {
        if (!sg && !lane) dst_sc[m] = 0.f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx2 = (sg + k * 8u) * 32u + lane;
            dst_q[row2 + idx2] = char2(0);
            if (mpf.z) xBfOut[row2 + idx2] = bfloat2(bfloat(0.f));
        }
        return;
    }
    ulong base2 = ulong(m) * 5120u;
    float2 rv[5];
    float am = 0.f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        uint idx2 = (sg + k * 8u) * 32u + lane;
        float2 s = 0.f;
        #pragma clang loop unroll(full)
        for (uint st = 0u; st < 4u; ++st) {
            ulong o = base2 + ulong(st) * 1280u + idx2;
            float2 g = gate[o];
            s += float2(norm[o]) * float2(logistic(g.x), logistic(g.y));
        }
        float2 xv = 0.25f * s;
        xOut[row2 + idx2] = xv;
        if (mpf.z) xBfOut[row2 + idx2] = bfloat2(xv);
        float2 r = rht64_simd(xv, lane);
        rv[k] = r;
        am = max(am, max(abs(r.x), abs(r.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[m] = sc;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        uint idx2 = (sg + k * 8u) * 32u + lane;
        dst_q[row2 + idx2] = char2(clamp(rint(rv[k] * inv), -127.f, 127.f));
    }
}

// Fused pf_hc_norm + RHT-64 per-token int8 quantization (legacy helper kept for compatibility).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_norm_rht64(device const float *h, device const bfloat *w,
                      device float *normOut, device char2 *dst_q, device float *dst_sc,
                      constant uint2 &mp, // {M, M_pad}
                      uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8];
    if (m >= mp.y) return;
    ulong row2 = ulong(m) * 5120u;
    if (m >= mp.x) {
        if (!sg && !lane) dst_sc[m] = 0.f;
        for (uint g = sg; g < 160u; g += 8u) dst_q[row2 + ulong(g) * 32u + lane] = char2(0);
        return;
    }
    // Pass 1: normalize each of the 4 streams, write normOut, and compute RHT-64 absmax across all 10240 elems.
    float am = 0.f;
    for (uint s = 0u; s < 4u; ++s) {
        device const float4 *h4 = (device const float4 *)(h + (ulong(m) * 4u + s) * 2560u);
        device const bfloat4 *w4 = (device const bfloat4 *)(w + s * 2560u);
        device float4 *o4 = (device float4 *)(normOut + (ulong(m) * 4u + s) * 2560u);
        float ss = 0.f;
        for (uint j = tid; j < 640u; j += 256u) { float4 v = h4[j]; ss += dot(v, v); }
        ss = simd_sum(ss);
        if (!lane) sg_s[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum(lane < 8u ? sg_s[lane] : 0.f) / 2560.f + 1e-6f);
        for (uint j = tid; j < 640u; j += 256u) o4[j] = h4[j] * inv * (1.f + float4(w4[j]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float2 *n2 = (device const float2 *)(normOut + (ulong(m) * 4u + s) * 2560u);
        for (uint g = sg; g < 40u; g += 8u) {
            float2 v = rht64_simd(n2[ulong(g) * 32u + lane], lane);
            am = max(am, max(abs(v.x), abs(v.y)));
        }
    }
    am = simd_max(am);
    if (!lane) sg_s[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_s[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[m] = sc;
    device const float2 *n2all = (device const float2 *)(normOut + ulong(m) * 10240u);
    for (uint g = sg; g < 160u; g += 8u) {
        ulong idx2 = ulong(g) * 32u + lane;
        float2 v = rht64_simd(n2all[idx2], lane);
        dst_q[row2 + idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}

// Fused pf_hc_act (silu(0.25*x)) + RHT-64 per-token int8 quantization for low[M, 320] (saves 112 barriers!).
[[kernel, max_total_threads_per_threadgroup(160)]]
void pf_hc_act_rht64(device const float2 *low, device char2 *dst_q, device float *dst_sc,
                     constant uint2 &mp, // {M, M_pad}
                     uint m [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[5];
    if (m >= mp.y) return;
    ulong row2 = ulong(m) * 160u;
    if (m >= mp.x) {
        if (!sg && !lane) dst_sc[m] = 0.f;
        dst_q[row2 + ulong(sg) * 32u + lane] = char2(0);
        return;
    }
    // 5 SIMD groups = 5 groups of 64 = exact 320 elements! Keep transformed values in registers (1 pass!).
    float2 raw = low[row2 + ulong(sg) * 32u + lane];
    float2 act = float2(silu(raw.x * 0.25f), silu(raw.y * 0.25f));
    float2 v = rht64_simd(act, lane);
    float am = simd_max(max(abs(v.x), abs(v.y)));
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 5u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[m] = sc;
    dst_q[row2 + ulong(sg) * 32u + lane] = char2(clamp(rint(v * inv), -127.f, 127.f));
}

// Batched RHT-64 + per-token symmetric int8 quantization (1-pass register-resident for K<=6144!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_rht64_act_f32(device const float2 *src, device char2 *dst_q, device float *dst_sc,
                      constant uint3 &mkp, uint m [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    uint M = mkp.x, K = mkp.y, G = K >> 6;
    if (m >= mkp.z) return;
    ulong row2 = ulong(m) * (K >> 1);
    if (m >= M) {
        if (!sg && !lane) dst_sc[m] = 0.f;
        for (uint g = sg; g < G; g += 8u) dst_q[row2 + ulong(g) * 32u + lane] = char2(0);
        return;
    }
    if (G <= 96u) {
        float2 rv[12];
        float am = 0.f;
        uint cnt = 0u;
        for (uint g = sg; g < G; g += 8u) {
            float2 v = rht64_simd(src[row2 + ulong(g) * 32u + lane], lane);
            rv[cnt++] = v;
            am = max(am, max(abs(v.x), abs(v.y)));
        }
        am = simd_max(am);
        if (!lane) sg_am[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
        float sc = max(rmax * (1.f / 127.f), 1e-20f);
        float inv = rmax > 0.f ? 127.f / rmax : 0.f;
        if (!sg && !lane) dst_sc[m] = sc;
        cnt = 0u;
        for (uint g = sg; g < G; g += 8u) {
            dst_q[row2 + ulong(g) * 32u + lane] = char2(clamp(rint(rv[cnt++] * inv), -127.f, 127.f));
        }
        return;
    }
    float am = 0.f;
    for (uint g = sg; g < G; g += 8u) {
        float2 v = rht64_simd(src[row2 + ulong(g) * 32u + lane], lane);
        am = max(am, max(abs(v.x), abs(v.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[m] = sc;
    for (uint g = sg; g < G; g += 8u) {
        ulong idx2 = row2 + ulong(g) * 32u + lane;
        float2 v = rht64_simd(src[idx2], lane);
        dst_q[idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_rht64_act_bf16(device const bfloat2 *src, device char2 *dst_q, device float *dst_sc,
                       constant uint3 &mkp, uint m [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    uint M = mkp.x, K = mkp.y, G = K >> 6;
    if (m >= mkp.z) return;
    ulong row2 = ulong(m) * (K >> 1);
    if (m >= M) {
        if (!sg && !lane) dst_sc[m] = 0.f;
        for (uint g = sg; g < G; g += 8u) dst_q[row2 + ulong(g) * 32u + lane] = char2(0);
        return;
    }
    float am = 0.f;
    for (uint g = sg; g < G; g += 8u) {
        float2 v = rht64_simd(float2(src[row2 + ulong(g) * 32u + lane]), lane);
        am = max(am, max(abs(v.x), abs(v.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[m] = sc;
    for (uint g = sg; g < G; g += 8u) {
        ulong idx2 = row2 + ulong(g) * 32u + lane;
        float2 v = rht64_simd(float2(src[idx2]), lane);
        dst_q[idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}

// 200-224 TOPS single-call full-K dynamic_extent Hardware Metal 4 NAX W8A8 Per-Channel GEMM (0 K-loop, SWIZ=4)!
template <int BM, int BN, int SG>
[[kernel, max_total_threads_per_threadgroup(SG * 32)]]
void pf_pc_nax(device int8_t *A, device int8_t *W,
               device const float *As, device const float *Ws,
               device float *C, constant uint4 &mnkp,
               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_as[BM], s_ws[BN];
    uint gridN = (mnkp.y + uint(BN - 1)) / uint(BN), gridM = (mnkp.x + uint(BM - 1)) / uint(BM);
    uint lid = tg.y * gridN + tg.x;
    constexpr uint G_SWIZ = 4u;
    uint grp_sz = G_SWIZ * gridM;
    uint grp = lid / grp_sz, rem = lid - grp * grp_sz;
    uint n_base = grp * G_SWIZ, g_eff = min(G_SWIZ, gridN - n_base);
    uint mt = rem / g_eff, nt = n_base + (rem - mt * g_eff);
    int m0 = int(mt) * BM, n0 = int(nt) * BN;
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z), Mpad = int(mnkp.w);
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A, D(K, Mpad)), tW(W, D(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA = tA.template slice<dynamic_extent, BM>(0, m0);
    auto sW0 = tW.template slice<dynamic_extent, BN>(0, n0);
    auto dots = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW0), int32_t>();
    if (n0 + BN <= int(mnkp.y)) { op.run(sA, sW0, dots); }
    else { auto sW = tW.slice(0, n0); op.run(sA, sW, dots); }
    if (tid < uint(BM)) s_as[tid] = As[min(uint(m0) + tid, mnkp.w - 1u)];
    if (tid < uint(BN)) s_ws[tid] = Ws[min(uint(n0) + tid, mnkp.y - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
        auto idx = dots.get_multidimensional_index(i);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) C[ulong(cm) * mnkp.y + cn] = float(dots[i]) * s_as[idx[1]] * s_ws[idx[0]];
    }
}

// Split-K 16x64 dynamic_extent Per-Channel NAX for low-N M<=8 verify matrices (hc_down/out_proj/shared).
[[kernel, max_total_threads_per_threadgroup(64)]]
void pf_pc_nax16x64_sk(device int8_t *A, device int8_t *W,
                       device const float *As, device const float *Ws,
                       device float *partial, constant uint4 &mnkp, constant uint &sk,
                       uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_as[16], s_ws[64];
    int m0 = int(tg.y) * 16, n0 = int(tg.x) * 64, sp = int(tg.z);
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z), G = K >> 6, Mpad = int(mnkp.w);
    int k0 = ((sp * G) / int(sk)) * 64, k1 = (((sp + 1) * G) / int(sk)) * 64;
    int klen = k1 - k0;
    if (klen <= 0) return;
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A, D(K, Mpad)), tW(W, D(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(16, 64, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sA = tA.slice(k0, m0);
    auto sW = tW.slice(k0, n0);
    // Bound slice extent to klen via sub-tensor with stride K!
    tensor<device int8_t, D, tensor_inline> subA(A + ulong(m0) * K + k0, D(klen, min(16, Mpad - m0)), array<int32_t, 2>({1, K}));
    tensor<device int8_t, D, tensor_inline> subW(W + ulong(n0) * K + k0, D(klen, min(64, int(mnkp.y) - n0)), array<int32_t, 2>({1, K}));
    auto dots = op.get_destination_cooperative_tensor<decltype(subA), decltype(subW), int32_t>();
    op.run(subA, subW, dots);
    if (tid < 16u) s_as[tid] = As[min(uint(m0) + tid, mnkp.w - 1u)];
    if (tid < 64u) s_ws[tid] = Ws[min(uint(n0) + tid, mnkp.y - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *dst = partial + ulong(sp) * mnkp.x * mnkp.y;
    #pragma clang loop unroll(full)
    for (int i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
        auto idx = dots.get_multidimensional_index(i);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) dst[ulong(cm) * mnkp.y + cn] = float(dots[i]) * s_as[idx[1]] * s_ws[idx[0]];
    }
}

template [[host_name("pf_pc_nax16x64")]]  kernel void pf_pc_nax<16, 64, 2>(device int8_t*, device int8_t*, device const float*, device const float*, device float*, constant uint4&, uint2, uint);
template [[host_name("pf_pc_nax64x64")]]  kernel void pf_pc_nax<64, 64, 4>(device int8_t*, device int8_t*, device const float*, device const float*, device float*, constant uint4&, uint2, uint);
template [[host_name("pf_pc_nax64x128")]] kernel void pf_pc_nax<64, 128, 4>(device int8_t*, device int8_t*, device const float*, device const float*, device float*, constant uint4&, uint2, uint);

// Wave 7: 64x64x64 Hardware Metal 4 NAX W8A8 with 2D tile swizzle (SWIZ=4) & 1 KB SRAM scale cache!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_w8a8_nax64(device int8_t *A, device int8_t *W,
                   device const float2 *Am, device const half2 *Wm,
                   device float *C, constant uint4 &mnkp,
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 s_am[64], s_wm[64];
    // 2D N-outer / M-inner grouped tile swizzle (SWIZ=4) keeps W tiles hot in M5 Ultra SLC across M-tiles!
    uint gridN = (mnkp.y + 63u) >> 6, gridM = (mnkp.x + 63u) >> 6;
    uint lid = tg.y * gridN + tg.x;
    constexpr uint G_SWIZ = 4u;
    uint grp_sz = G_SWIZ * gridM;
    uint grp = lid / grp_sz, rem = lid - grp * grp_sz;
    uint n_base = grp * G_SWIZ, g_eff = min(G_SWIZ, gridN - n_base);
    uint mt = rem / g_eff, nt = n_base + (rem - mt * g_eff);
    int m0 = int(mt) * 64, n0 = int(nt) * 64;
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z), G = K >> 6, Mpad = int(mnkp.w);
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A, D(K, Mpad)), tW(W, D(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 64>(0, m0);
    auto sW0 = tW.slice<64, 64>(0, n0);
    auto part = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int32_t>();
    auto acc  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.f;
    bool fullN = (n0 + 64 <= int(mnkp.y));
    for (int g = 0; g < G; ++g) {
        if (tid < 64u) {
            s_am[tid] = Am[ulong(g) * Mpad + m0 + tid];
            uint cn = min(uint(n0) + tid, mnkp.y - 1u);
            s_wm[tid] = float2(Wm[ulong(g) * mnkp.y + cn]);
        }
        auto sA = tA.slice<64, 64>(g * 64, m0);
        if (fullN) { auto sW = tW.slice<64, 64>(g * 64, n0); op.run(sA, sW, part); }
        else       { auto sW = tW.slice(g * 64, n0);         op.run(sA, sW, part); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            float2 u = s_am[idx[1]], v = s_wm[idx[0]];
            acc[i] += fma(float(part[i]), u.x * v.x, u.y * v.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) C[ulong(cm) * mnkp.y + cn] = acc[i];
    }
}

// Native Hardware Metal 4 NAX W8A8 G64 GEMM (16x64x64, SG=4, 0B SRAM, 0 barriers, ~793 GB/s!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_w8a8_nax16(device int8_t *A, device int8_t *W,
                   device const float2 *Am, device const half2 *Wm,
                   device float *C, constant uint4 &mnkp,
                   uint2 tg [[threadgroup_position_in_grid]]) {
    // mnkp = {M, N, K, M_pad}
    int m0 = int(tg.y) * 16, n0 = int(tg.x) * 64;
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z), G = K >> 6, Mpad = int(mnkp.w);
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A, D(K, Mpad)), tW(W, D(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sW0 = tW.slice<64, 64>(0, n0);
    auto part = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int32_t>();
    auto acc  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.f;
    bool fullN = (n0 + 64 <= int(mnkp.y));
    for (int g = 0; g < G; ++g) {
        auto sA = tA.slice<64, 16>(g * 64, m0);
        if (fullN) {
            auto sW = tW.slice<64, 64>(g * 64, n0);
            op.run(sA, sW, part);
        } else {
            auto sW = tW.slice(g * 64, n0);
            op.run(sA, sW, part);
        }
        device const float2 *ar = Am + g * Mpad + m0;
        device const half2 *wr = Wm + ulong(g) * mnkp.y + n0;
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint cn = uint(n0) + idx[0];
            if (cn < mnkp.y) {
                float2 u = ar[idx[1]], v = float2(wr[idx[0]]);
                acc[i] += fma(float(part[i]), u.x * v.x, u.y * v.y);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) C[ulong(cm) * mnkp.y + cn] = acc[i];
    }
}

// Split-K Hardware Metal 4 NAX W8A8 G64 (fills all 80 M5 Ultra cores on low-N matrices like hc_down/out_proj!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_w8a8_nax16_sk(device int8_t *A, device int8_t *W,
                      device const float2 *Am, device const half2 *Wm,
                      device float *partial, constant uint4 &mnkp, constant uint &sk,
                      uint3 tg [[threadgroup_position_in_grid]]) {
    int m0 = int(tg.y) * 16, n0 = int(tg.x) * 64, sp = int(tg.z);
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z), G = K >> 6, Mpad = int(mnkp.w);
    int g0 = (sp * G) / int(sk), g1 = ((sp + 1) * G) / int(sk);
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A, D(K, Mpad)), tW(W, D(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sW0 = tW.slice<64, 64>(0, n0);
    auto part = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int32_t>();
    auto acc  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.f;
    bool fullN = (n0 + 64 <= int(mnkp.y));
    for (int g = g0; g < g1; ++g) {
        auto sA = tA.slice<64, 16>(g * 64, m0);
        if (fullN) { auto sW = tW.slice<64, 64>(g * 64, n0); op.run(sA, sW, part); }
        else       { auto sW = tW.slice(g * 64, n0);         op.run(sA, sW, part); }
        device const float2 *ar = Am + g * Mpad + m0;
        device const half2 *wr = Wm + ulong(g) * mnkp.y + n0;
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint cn = uint(n0) + idx[0];
            if (cn < mnkp.y) {
                float2 u = ar[idx[1]], v = float2(wr[idx[0]]);
                acc[i] += fma(float(part[i]), u.x * v.x, u.y * v.y);
            }
        }
    }
    device float *dst = partial + ulong(sp) * mnkp.x * mnkp.y;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) dst[ulong(cm) * mnkp.y + cn] = acc[i];
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_sk_reduce(device const float *partial, device float *out,
                  constant uint2 &ns, IDX) {
    // ns = {total_elems (M*N), sk}
    if (i >= ns.x) return;
    float s = 0.f;
    for (uint sp = 0u; sp < ns.y; ++sp) s += partial[ulong(sp) * ns.x + i];
    out[i] = s;
}

// Native Metal 4 NAX BF16xBF16 -> FP32 GEMM (C[M,N] = A_bf16[M_pad,K] @ W_bf16[N,K]^T).
template <int BM>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_bf16_nax(device const bfloat *A, device const bfloat *W, device float *C,
                 constant uint4 &mnkp, uint2 tg [[threadgroup_position_in_grid]]) {
    // mnkp = {M, N, K, M_pad}
    int m0 = int(tg.y) * BM, n0 = int(tg.x) * 64;
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)A, dextents<int32_t, 2>(K, int(mnkp.w)));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)W, dextents<int32_t, 2>(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.template slice<64, BM>(0, m0);
    auto sW0 = tW.template slice<64, 64>(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) acc[j] = 0.f;
    bool fullN = (n0 + 64 <= int(mnkp.y));
    for (int k = 0; k < K; k += 64) {
        auto sA = tA.template slice<64, BM>(k, m0);
        if (fullN) {
            auto sW = tW.template slice<64, 64>(k, n0);
            op.run(sA, sW, acc);
        } else {
            auto sW = tW.slice(k, n0);
            op.run(sA, sW, acc);
        }
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
        auto idx = acc.get_multidimensional_index(j);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) C[ulong(cm) * mnkp.y + cn] = acc[j];
    }
}

// Native Metal 4 NAX Q8-G64 (half2) -> Threadgroup BF16 -> matmul2d -> FP32 GEMM.
// Dequantizes 64x64 Q8 tile into 8 KB SRAM once per BM tokens (zero A8 activation error!).
template <int BM>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_q8_nax(device const bfloat *A, device const uchar *Wq, device const half2 *Wsb,
               device float *C, constant uint4 &mnkp,
               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat sw[64 * 64];
    int m0 = int(tg.y) * BM, n0 = int(tg.x) * 64;
    if (m0 >= int(mnkp.x) || n0 >= int(mnkp.y)) return;
    int K = int(mnkp.z), G = K >> 6;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat *)A, dextents<int32_t, 2>(K, int(mnkp.w)));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sw, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.template slice<64, BM>(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) acc[j] = 0.f;
    uint r_loc = tid >> 1, half_k = (tid & 1u) * 32u;
    uint gr = uint(n0) + r_loc;
    for (int g = 0; g < G; ++g) {
        threadgroup bfloat *dst = sw + r_loc * 64u + half_k;
        if (gr < mnkp.y) {
            float2 sb = float2(Wsb[ulong(gr) * G + g]);
            device const uchar4 *qp = (device const uchar4 *)(Wq + ulong(gr) * K + g * 64 + half_k);
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                float4 v = float4(qp[u]) * sb.x + sb.y;
                dst[u*4u] = bfloat(v.x); dst[u*4u+1u] = bfloat(v.y);
                dst[u*4u+2u] = bfloat(v.z); dst[u*4u+3u] = bfloat(v.w);
            }
        } else {
            for (uint u = 0u; u < 32u; ++u) dst[u] = bfloat(0.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.template slice<64, BM>(g * 64, m0);
        op.run(sA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
        auto idx = acc.get_multidimensional_index(j);
        uint cm = uint(m0) + idx[1], cn = uint(n0) + idx[0];
        if (cm < mnkp.x && cn < mnkp.y) C[ulong(cm) * mnkp.y + cn] = acc[j];
    }
}

// 16x128 hardware NAX W8A8 G64 for M<=16 (2x fewer A loads on wide N>=2560!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_w8a8_nax16x128(device int8_t *A, device int8_t *W,
                       device const float2 *Am, device const half2 *Wm,
                       device float *C, constant uint4 &mnkp,
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 s_am[16], s_wm[128];
    int n0 = int(tg.x) * 128, m0 = int(tg.y) * 16;
    int K = int(mnkp.z), G = K >> 6;
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A, D(K, int(mnkp.w)));
    tensor<device int8_t, D, tensor_inline> tW(W, D(K, int(mnkp.y)));
    constexpr auto desc = matmul2d_descriptor(16, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sW0 = tW.slice<64, 128>(0, n0);
    auto part = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int32_t>();
    auto acc  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.f;
    for (int g = 0; g < G; ++g) {
        auto sA = tA.slice<64, 16>(g * 64, m0);
        auto sW = tW.slice<64, 128>(g * 64, n0);
        op.run(sA, sW, part);
        if (tid < 16u) s_am[tid] = Am[ulong(g) * mnkp.w + uint(m0) + tid];
        s_wm[tid] = float2(Wm[ulong(g) * mnkp.y + uint(n0) + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < part.get_capacity(); ++i) if (part.is_valid_element(i)) {
            auto idx = part.get_multidimensional_index(i);
            float2 am = s_am[idx[1]], wm = s_wm[idx[0]];
            acc[i] = fma(float(part[i]), am.x * wm.x, fma(am.y, wm.y, acc[i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        uint gm = uint(m0 + idx[1]), gn = uint(n0 + idx[0]);
        if (gm < mnkp.x && gn < mnkp.y) C[ulong(gm) * mnkp.y + gn] = acc[i];
    }
}

template [[host_name("pf_bf16_nax16")]] kernel void pf_bf16_nax<16>(device const bfloat*, device const bfloat*, device float*, constant uint4&, uint2);
template [[host_name("pf_bf16_nax64")]] kernel void pf_bf16_nax<64>(device const bfloat*, device const bfloat*, device float*, constant uint4&, uint2);
template [[host_name("pf_q8_nax16")]] kernel void pf_q8_nax<16>(device const bfloat*, device const uchar*, device const half2*, device float*, constant uint4&, uint2, uint);
template [[host_name("pf_q8_nax64")]] kernel void pf_q8_nax<64>(device const bfloat*, device const uchar*, device const half2*, device float*, constant uint4&, uint2, uint);

// Fused pf_hc_mix + G64 int8 quant for small M (1 SIMD group per (m, g) -> M*40 SGs = 320 SGs @ M=8!).
// Eliminates 56 pf_act_i8_f32 dispatches + 56 barriers on attn_hyper_connection!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_mix_i8_g(device const float2 *norm, device const float2 *gate,
                    device float2 *xOut, device char2 *dst_q, device float2 *dst_meta,
                    constant uint2 &mp, ROW) { // {M, M_pad}
    uint M = mp.x, Mpad = mp.y;
    if (row >= Mpad * 40u) return;
    uint m = row / 40u, g = row % 40u;
    uint idx2 = g * 32u + lane;
    ulong out2 = ulong(m) * 1280u + idx2;
    if (m >= M) {
        dst_q[out2] = char2(0);
        if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(0.f, 0.f);
        return;
    }
    ulong base2 = ulong(m) * 5120u + idx2;
    float2 s = 0.f;
    #pragma clang loop unroll(full)
    for (uint st = 0u; st < 4u; ++st) {
        ulong o = base2 + ulong(st) * 1280u;
        float2 gv = gate[o];
        s += norm[o] * float2(logistic(gv.x), logistic(gv.y));
    }
    float2 xv = 0.25f * s;
    xOut[out2] = xv;
    float am = simd_max(max(abs(xv.x), abs(xv.y)));
    float sc = am > 0.f ? am * (1.f / 127.f) : 1.f;
    float qinv = am > 0.f ? 127.f / am : 0.f;
    float2 q = clamp(rint(xv * qinv), -127.f, 127.f);
    dst_q[out2] = char2(q);
    float qsum = simd_sum(q.x + q.y);
    if (!lane) dst_meta[ulong(g) * Mpad + m] = float2(sc, sc * qsum);
}

// Fused pf_gated_norm + G64 int8 quantization for DeltaNet out_proj (eliminates 42 pf_act_i8_f32 + 42 barriers!).
// 1 SIMD group per (m, head): lanes 0..15 = group 2*h, lanes 16..31 = group 2*h+1 (16-lane xor reduction!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_gated_norm_i8(device float *y, device const float *z, device const bfloat *w,
                      device char4 *dst_q, device float2 *dst_meta,
                      constant uint2 &mp, ROW) { // {M, M_pad}
    uint M = mp.x, Mpad = mp.y;
    if (row >= Mpad * 48u) return;
    uint m = row / 48u, h = row % 48u;
    ulong q4Idx = ulong(m) * 1536u + ulong(h) * 32u + lane;
    uint g = h * 2u + (lane >> 4);
    if (m >= M) {
        dst_q[q4Idx] = char4(0);
        if ((lane & 15u) == 0u) dst_meta[ulong(g) * Mpad + m] = float2(0.f, 0.f);
        return;
    }
    uint j = row * 128u + lane * 4u;
    float4 r = ((device float4 *)y)[j >> 2];
    float inv = rsqrt(simd_sum(dot(r, r)) / 128.f + 1e-6f);
    float4 z4 = ((device const float4 *)z)[j >> 2];
    float4 w4 = float4(((device const bfloat4 *)w)[lane]);
    float4 v = r * inv * w4 * float4(logistic(z4.x), logistic(z4.y), logistic(z4.z), logistic(z4.w));
    ((device float4 *)y)[j >> 2] = v;
    float am = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    am = max(am, simd_shuffle_xor(am, 1u));
    am = max(am, simd_shuffle_xor(am, 2u));
    am = max(am, simd_shuffle_xor(am, 4u));
    am = max(am, simd_shuffle_xor(am, 8u));
    float sc = am > 0.f ? am * (1.f / 127.f) : 1.f;
    float qinv = am > 0.f ? 127.f / am : 0.f;
    float4 q = clamp(rint(v * qinv), -127.f, 127.f);
    dst_q[q4Idx] = char4(q);
    float qsum = (q.x + q.z) + (q.y + q.w);
    qsum += simd_shuffle_xor(qsum, 1u);
    qsum += simd_shuffle_xor(qsum, 2u);
    qsum += simd_shuffle_xor(qsum, 4u);
    qsum += simd_shuffle_xor(qsum, 8u);
    if ((lane & 15u) == 0u) dst_meta[ulong(g) * Mpad + m] = float2(sc, sc * qsum);
}

// Exact M=8 compile-time-unrolled register-GEMM (8 explicit scalar accumulators -> ZERO stack spill!).
// Reads Q8 G64 weights ONCE across all 8 tokens directly against FP32 X (zero prepAct, ~850 GB/s!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_q8_gemm_exact8(device const uchar *Wq, device const half2 *Wsb, device const float *X,
                       device float *C, constant uint3 &mnk, ROW) {
    uint N = mnk.y, K = mnk.z;
    if (row >= N) return;
    uint G = K >> 6, K4 = K >> 2;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(row) * K);
    device const float4 *x4 = (device const float4 *)X;
    uint sub = lane & 3u, g0 = lane >> 2;
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (uint gb = 0u; gb < G; gb += 8u) {
        uint g = gb + g0;
        if (g < G) {
            uint c = (g << 2) + sub;
            uint4 wv = w16[c];
            float2 sc = float2(Wsb[ulong(g) * N + row]);
            uint xb = c << 2;
            #define ACC8(M_IDX, ACC) { \
                device const float4 *xm = x4 + ulong(M_IDX) * K4 + xb; \
                float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3]; \
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3); \
                float d = s8_dot4(wv.x, xf0) + s8_dot4(wv.y, xf1) + s8_dot4(wv.z, xf2) + s8_dot4(wv.w, xf3); \
                ACC = fma(d, sc.x, fma((xs4.x + xs4.z) + (xs4.y + xs4.w), sc.y, ACC)); \
            }
            ACC8(0u, a0); ACC8(1u, a1); ACC8(2u, a2); ACC8(3u, a3);
            ACC8(4u, a4); ACC8(5u, a5); ACC8(6u, a6); ACC8(7u, a7);
            #undef ACC8
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (!lane) {
        C[ulong(0u)*N + row] = a0; C[ulong(1u)*N + row] = a1;
        C[ulong(2u)*N + row] = a2; C[ulong(3u)*N + row] = a3;
        C[ulong(4u)*N + row] = a4; C[ulong(5u)*N + row] = a5;
        C[ulong(6u)*N + row] = a6; C[ulong(7u)*N + row] = a7;
    }
}

// Single-TG 8-SIMD Split-K exact M=8 register-GEMM (8 explicit scalars -> ZERO stack spill!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_q8_gemm_exact8_sk(device const uchar *Wq, device const half2 *Wsb, device const float *X,
                          device float *C, constant uint3 &mnk,
                          uint r [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8][8];
    uint N = mnk.y, K = mnk.z;
    if (r >= N) return;
    uint G = K >> 6, K4 = K >> 2;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(r) * K);
    device const float4 *x4 = (device const float4 *)X;
    uint sub = lane & 3u, g0 = lane >> 2;
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (uint gb = sg * 8u; gb < G; gb += 64u) {
        uint g = gb + g0;
        if (g < G) {
            uint c = (g << 2) + sub;
            uint4 wv = w16[c];
            float2 sc = float2(Wsb[ulong(g) * N + r]);
            uint xb = c << 2;
            #define ACC8(M_IDX, ACC) { \
                device const float4 *xm = x4 + ulong(M_IDX) * K4 + xb; \
                float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3]; \
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3); \
                float d = s8_dot4(wv.x, xf0) + s8_dot4(wv.y, xf1) + s8_dot4(wv.z, xf2) + s8_dot4(wv.w, xf3); \
                ACC = fma(d, sc.x, fma((xs4.x + xs4.z) + (xs4.y + xs4.w), sc.y, ACC)); \
            }
            ACC8(0u, a0); ACC8(1u, a1); ACC8(2u, a2); ACC8(3u, a3);
            ACC8(4u, a4); ACC8(5u, a5); ACC8(6u, a6); ACC8(7u, a7);
            #undef ACC8
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (!lane) {
        sg_s[sg][0]=a0; sg_s[sg][1]=a1; sg_s[sg][2]=a2; sg_s[sg][3]=a3;
        sg_s[sg][4]=a4; sg_s[sg][5]=a5; sg_s[sg][6]=a6; sg_s[sg][7]=a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < 8u) {
        float tot = sg_s[0][lane] + sg_s[1][lane] + sg_s[2][lane] + sg_s[3][lane]
                  + sg_s[4][lane] + sg_s[5][lane] + sg_s[6][lane] + sg_s[7][lane];
        C[ulong(lane) * N + r] = tot;
    }
}

// Ultra-fast M<=8 register-GEMM for Q8 G64 (group-major half2 {s, b_c}) x FP32 X!
// Zero prepAct, zero NAX padding waste -> ~850-950 GB/s across all M=1..8 tokens!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_q8_gemm_m8(device const uchar *Wq, device const half2 *Wsb, device const float *X,
                   device float *C, constant uint3 &mnk, ROW) {
    uint M = mnk.x, N = mnk.y, K = mnk.z;
    if (row >= N) return;
    uint G = K >> 6;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(row) * K);
    device const float4 *x4 = (device const float4 *)X;
    uint K4 = K >> 2;
    uint sub = lane & 3u, g0 = lane >> 2;
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint gb = 0u; gb < G; gb += 8u) {
        uint g = gb + g0;
        if (g < G) {
            uint c = (g << 2) + sub;
            uint4 wv = w16[c];
            float2 sc = float2(Wsb[ulong(g) * N + row]);
            uint xb = c << 2;
            for (uint m = 0u; m < M; ++m) {
                device const float4 *xm = x4 + ulong(m) * K4 + xb;
                float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                float d = s8_dot4(wv.x, xf0) + s8_dot4(wv.y, xf1) + s8_dot4(wv.z, xf2) + s8_dot4(wv.w, xf3);
                acc[m] = fma(d, sc.x, fma((xs4.x + xs4.z) + (xs4.y + xs4.w), sc.y, acc[m]));
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (!lane) C[ulong(m) * N + row] = s;
    }
}

// Single-TG 8-SIMD Split-K Q8 G64 register-GEMM for small-N matrices (N<=640, K>=2560, M<=8)!
// 1 TG (256 threads) per output row -> zero skPart DRAM write, zero pf_sk_reduce dispatch!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_q8_gemm_m8_sk(device const uchar *Wq, device const half2 *Wsb, device const float *X,
                      device float *C, constant uint3 &mnk,
                      uint r [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8][8]; // [sg][m]
    uint M = mnk.x, N = mnk.y, K = mnk.z;
    if (r >= N) return;
    uint G = K >> 6, K4 = K >> 2;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(r) * K);
    device const float4 *x4 = (device const float4 *)X;
    uint sub = lane & 3u, g0 = lane >> 2;
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint gb = sg * 8u; gb < G; gb += 64u) {
        uint g = gb + g0;
        if (g < G) {
            uint c = (g << 2) + sub;
            uint4 wv = w16[c];
            float2 sc = float2(Wsb[ulong(g) * N + r]);
            uint xb = c << 2;
            for (uint m = 0u; m < M; ++m) {
                device const float4 *xm = x4 + ulong(m) * K4 + xb;
                float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                float d = s8_dot4(wv.x, xf0) + s8_dot4(wv.y, xf1) + s8_dot4(wv.z, xf2) + s8_dot4(wv.w, xf3);
                acc[m] = fma(d, sc.x, fma((xs4.x + xs4.z) + (xs4.y + xs4.w), sc.y, acc[m]));
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (!lane) sg_s[sg][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < M) {
        float tot = sg_s[0][lane] + sg_s[1][lane] + sg_s[2][lane] + sg_s[3][lane]
                  + sg_s[4][lane] + sg_s[5][lane] + sg_s[6][lane] + sg_s[7][lane];
        C[ulong(lane) * N + r] = tot;
    }
}

// Pure integer i8_u4 M<=8 register-GEMM for RHT-64 Per-Channel W8A8 (~950-1100 GB/s!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_pc_gemm_m8(device const char *Wq, device const float *Wsc, device const char *A,
                   device const float *Asc, device float *C, constant uint3 &mnk, ROW) {
    uint M = mnk.x, N = mnk.y, K = mnk.z;
    if (row >= N) return;
    uint K16 = K >> 4;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(row) * K);
    device const uint4 *a16 = (device const uint4 *)A;
    int acc[8] = {0,0,0,0,0,0,0,0};
    for (uint c = lane; c < K16; c += 32u) {
        uint4 wv = w16[c];
        for (uint m = 0u; m < M; ++m) {
            uint4 xv = a16[ulong(m) * K16 + c];
            acc[m] += i8_dot4_pf(wv.x, xv.x) + i8_dot4_pf(wv.y, xv.y) + i8_dot4_pf(wv.z, xv.z) + i8_dot4_pf(wv.w, xv.w);
        }
    }
    float ws = Wsc[row];
    for (uint m = 0u; m < M; ++m) {
        float s = float(simd_sum(acc[m])) * ws * Asc[m];
        if (!lane) C[ulong(m) * N + row] = s;
    }
}

// Exact M=8 compile-time-unrolled single-TG 8-SIMD Split-K pure integer i8_u4 GEMM (ZERO stack spill!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_pc_gemm_exact8_sk(device const char *Wq, device const float *Wsc, device const char *A,
                          device const float *Asc, device float *C, constant uint3 &mnk,
                          uint r [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int sg_s[8][8];
    uint N = mnk.y, K = mnk.z;
    if (r >= N) return;
    uint K16 = K >> 4;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(r) * K);
    device const uint4 *a16 = (device const uint4 *)A;
    int a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint c = sg * 32u + lane; c < K16; c += 256u) {
        uint4 wv = w16[c];
        #define PC8(M_IDX, ACC) { \
            uint4 xv = a16[ulong(M_IDX) * K16 + c]; \
            ACC += i8_dot4_pf(wv.x, xv.x) + i8_dot4_pf(wv.y, xv.y) + i8_dot4_pf(wv.z, xv.z) + i8_dot4_pf(wv.w, xv.w); \
        }
        PC8(0u, a0); PC8(1u, a1); PC8(2u, a2); PC8(3u, a3);
        PC8(4u, a4); PC8(5u, a5); PC8(6u, a6); PC8(7u, a7);
        #undef PC8
    }
    a0=simd_sum(a0); a1=simd_sum(a1); a2=simd_sum(a2); a3=simd_sum(a3);
    a4=simd_sum(a4); a5=simd_sum(a5); a6=simd_sum(a6); a7=simd_sum(a7);
    if (!lane) {
        sg_s[sg][0]=a0; sg_s[sg][1]=a1; sg_s[sg][2]=a2; sg_s[sg][3]=a3;
        sg_s[sg][4]=a4; sg_s[sg][5]=a5; sg_s[sg][6]=a6; sg_s[sg][7]=a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < 8u) {
        int tot = sg_s[0][lane] + sg_s[1][lane] + sg_s[2][lane] + sg_s[3][lane]
                + sg_s[4][lane] + sg_s[5][lane] + sg_s[6][lane] + sg_s[7][lane];
        C[ulong(lane) * N + r] = float(tot) * Wsc[r] * Asc[lane];
    }
}

// Single-TG 8-SIMD Split-K pure integer i8_u4 register-GEMM for small-N RHT-64 PC matrices (M<=8)!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_pc_gemm_m8_sk(device const char *Wq, device const float *Wsc, device const char *A,
                      device const float *Asc, device float *C, constant uint3 &mnk,
                      uint r [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int sg_s[8][8];
    uint M = mnk.x, N = mnk.y, K = mnk.z;
    if (r >= N) return;
    uint K16 = K >> 4;
    device const uint4 *w16 = (device const uint4 *)(Wq + ulong(r) * K);
    device const uint4 *a16 = (device const uint4 *)A;
    int acc[8] = {0,0,0,0,0,0,0,0};
    for (uint c = sg * 32u + lane; c < K16; c += 256u) {
        uint4 wv = w16[c];
        for (uint m = 0u; m < M; ++m) {
            uint4 xv = a16[ulong(m) * K16 + c];
            acc[m] += i8_dot4_pf(wv.x, xv.x) + i8_dot4_pf(wv.y, xv.y) + i8_dot4_pf(wv.z, xv.z) + i8_dot4_pf(wv.w, xv.w);
        }
    }
    for (uint m = 0u; m < M; ++m) {
        int s = simd_sum(acc[m]);
        if (!lane) sg_s[sg][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < M) {
        int tot = sg_s[0][lane] + sg_s[1][lane] + sg_s[2][lane] + sg_s[3][lane]
                + sg_s[4][lane] + sg_s[5][lane] + sg_s[6][lane] + sg_s[7][lane];
        C[ulong(lane) * N + r] = float(tot) * Wsc[r] * Asc[lane];
    }
}

// Zero-barrier, zero-spill register-GEMM for small M (1..8): reads W ONCE at ~900 GB/s.
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_q8_gemm_m(device const uchar *Wq, device const half2 *Wsb, device const float *X,
                  device float *C, constant uint3 &mnk, ROW) {
    if (row >= mnk.y) return;
    uint M = mnk.x, K = mnk.z, K4 = K >> 2, K16 = K >> 4, G = K >> 6;
    device const uint4 *q = (device const uint4 *)(Wq + ulong(row) * K);
    device const half2 *sb = Wsb + ulong(row) * G;
    device const float4 *x4 = (device const float4 *)X;
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint c = lane; c < K16; c += 32u) {
        uint4 u = q[c];
        float2 p = float2(sb[c >> 2]);
        uint xb = c << 2;
        for (uint m = 0u; m < M; ++m) {
            device const float4 *xm = x4 + ulong(m) * K4 + xb;
            float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float d = q8_dot4(u.x, xf0) + q8_dot4(u.y, xf1) + q8_dot4(u.z, xf2) + q8_dot4(u.w, xf3);
            acc[m] = fma(d, p.x, fma((xs4.x + xs4.z) + (xs4.y + xs4.w), p.y, acc[m]));
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (!lane) C[ulong(m) * mnk.y + row] = s;
    }
}

// 4-row-per-TG BF16 GEMM for block_inject_weight [4, 10240]: reads norm[m] ONCE instead of 4x (-35 ms on 2K!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_inject4(device const bfloat *W, device const float *X, device float *C,
                   constant uint &M,
                   uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[4][8];
    if (m >= M) return;
    device const float4 *x4 = (device const float4 *)(X + ulong(m) * 10240u);
    device const uint4 *w0 = (device const uint4 *)(W);
    device const uint4 *w1 = (device const uint4 *)(W + 10240u);
    device const uint4 *w2 = (device const uint4 *)(W + 20480u);
    device const uint4 *w3 = (device const uint4 *)(W + 30720u);
    float4 a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 5u; ++it) {
        uint j = it * 256u + tid;
        float4 xa = x4[j * 2u], xb = x4[j * 2u + 1u];
        uint4 u = w0[j]; a0 = fma(float4(as_type<bfloat4>(u.xy)), xa, fma(float4(as_type<bfloat4>(u.zw)), xb, a0));
        u = w1[j];       a1 = fma(float4(as_type<bfloat4>(u.xy)), xa, fma(float4(as_type<bfloat4>(u.zw)), xb, a1));
        u = w2[j];       a2 = fma(float4(as_type<bfloat4>(u.xy)), xa, fma(float4(as_type<bfloat4>(u.zw)), xb, a2));
        u = w3[j];       a3 = fma(float4(as_type<bfloat4>(u.xy)), xa, fma(float4(as_type<bfloat4>(u.zw)), xb, a3));
    }
    float s0 = simd_sum((a0.x+a0.z)+(a0.y+a0.w));
    float s1 = simd_sum((a1.x+a1.z)+(a1.y+a1.w));
    float s2 = simd_sum((a2.x+a2.z)+(a2.y+a2.w));
    float s3 = simd_sum((a3.x+a3.z)+(a3.y+a3.w));
    if (!lane) { sg_s[0][sg] = s0; sg_s[1][sg] = s1; sg_s[2][sg] = s2; sg_s[3][sg] = s3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u) {
        float tot = simd_sum(lane < 8u ? sg_s[sg][lane] : 0.f);
        if (!lane) C[ulong(m) * 4u + sg] = tot;
    }
}

// === WAVE 9: 200 TOPS SINGLE-CALL dynamic_extent RHT-64 PC NAX MoE PREFILL (64x128 tiles!) ===
// (i8_dot4_pf hoisted to top of file)

// Plan 64-row padded tiles across all 512 experts (at M=2048 -> ~1 tile per expert = 1x DRAM read!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_tile_plan64(device const uint *ids, device const float *probs,
                        device uint *tileExp, device uint *tileBase,
                        device uint *bktTok, device float *bktProb,
                        device uint *slotToRow, device uint *metaOut,
                        constant uint2 &mt, uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt[512];
    threadgroup uint padOff[513];
    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cnt[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = mt.x * 10u, maxTiles = mt.y;
    for (uint idx = tid; idx < total; idx += 256u) atomic_fetch_add_explicit(&cnt[ids[idx]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        uint rowOff = 0u, nTiles = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            padOff[e] = rowOff;
            atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
            uint nt = (c + 63u) >> 6;
            for (uint t = 0u; t < nt; ++t) { tileExp[nTiles] = e; tileBase[nTiles] = rowOff + t * 64u; ++nTiles; }
            rowOff += nt * 64u;
        }
        padOff[512] = rowOff; metaOut[0] = nTiles; metaOut[1] = rowOff;
        for (uint t = nTiles; t < maxTiles; ++t) { tileExp[t] = 512u; tileBase[t] = 0u; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint padTotal = padOff[512];
    for (uint r = tid; r < padTotal; r += 256u) { bktTok[r] = 0xFFFFFFFFu; bktProb[r] = 0.f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < total; idx += 256u) {
        uint e = ids[idx];
        uint r = padOff[e] + atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        bktTok[r] = idx / 10u; bktProb[r] = probs[idx]; slotToRow[idx] = r;
    }
}

// Gather already-RHT64-quantized aI8[tok] & aSc[tok] into moeAI8[r] & moeASc[r] (ZERO re-quantization!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_gather_pc(device const uint4 *aI8, device const float *aSc,
                      device const uint *bktTok, device const uint *metaOut,
                      device uint4 *dstQ, device float *dstSc,
                      uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (r >= metaOut[1]) return;
    uint tok = bktTok[r];
    device uint4 *dst = dstQ + ulong(r) * 160u;
    if (tok != 0xFFFFFFFFu) {
        if (!tid) dstSc[r] = aSc[tok];
        if (tid < 160u) dst[tid] = aI8[ulong(tok) * 160u + tid];
    } else {
        if (!tid) dstSc[r] = 0.f;
        if (tid < 160u) dst[tid] = uint4(0u);
    }
}

// 200 TOPS single-call dynamic_extent 32x128 NAX gate+up for ALL 512 RHT-64 PC experts (less MoE padding + 0 spill!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_pc_nax32(device int8_t *A, device const float *As,
                           device int8_t *W, device const float *Ws,
                           device const uint *tileExp, device const uint *tileBase,
                           device bfloat *out, uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_as[32], s_ws[128];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 128; // 10 tiles = 1280 rows
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A + ulong(row0) * 2560u, D(2560, 32));
    tensor<device int8_t, D, tensor_inline> tW(W + ulong(e) * 1280u * 2560u, D(2560, 1280));
    constexpr auto desc = matmul2d_descriptor(32, 128, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice<dynamic_extent, 32>(0, 0);
    auto sW = tW.slice<dynamic_extent, 128>(0, n0);
    auto dots = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
    op.run(sA, sW, dots);
    if (tid < 32u) s_as[tid] = As[row0 + tid];
    s_ws[tid] = Ws[ulong(e) * 1280u + uint(n0) + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat *dst = out + ulong(row0) * 1280u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
        auto idx = dots.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 1280u + uint(n0 + idx[0])] = bfloat(float(dots[i]) * s_as[idx[1]] * s_ws[idx[0]]);
    }
}

// 200 TOPS single-call dynamic_extent 32x128 NAX down_proj * prob for ALL 512 RHT-64 PC experts!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_pc_nax32(device int8_t *A, device const float *As,
                             device int8_t *W, device const float *Ws,
                             device const uint *tileExp, device const uint *tileBase,
                             device const float *bktProb, device bfloat *slotOut,
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_as[32], s_ws[128];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 128; // 20 tiles = 2560 rows
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A + ulong(row0) * 640u, D(640, 32));
    tensor<device int8_t, D, tensor_inline> tW(W + ulong(e) * 2560u * 640u, D(640, 2560));
    constexpr auto desc = matmul2d_descriptor(32, 128, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice<dynamic_extent, 32>(0, 0);
    auto sW = tW.slice<dynamic_extent, 128>(0, n0);
    auto dots = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
    op.run(sA, sW, dots);
    if (tid < 32u) s_as[tid] = As[row0 + tid] * bktProb[row0 + tid];
    s_ws[tid] = Ws[ulong(e) * 2560u + uint(n0) + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat *dst = slotOut + ulong(row0) * 2560u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
        auto idx = dots.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 2560u + uint(n0 + idx[0])] = bfloat(float(dots[i]) * s_as[idx[1]] * s_ws[idx[0]]);
    }
}

// 200 TOPS single-call dynamic_extent 64x128 NAX gate+up for ALL 512 RHT-64 PC experts (0 K-loop, 0 spill!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_pc_nax(device int8_t *A, device const float *As,
                         device int8_t *W, device const float *Ws,
                         device const uint *tileExp, device const uint *tileBase,
                         device bfloat *out, uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_as[64], s_ws[128];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 128; // 10 tiles = 1280 rows
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A + ulong(row0) * 2560u, D(2560, 64));
    tensor<device int8_t, D, tensor_inline> tW(W + ulong(e) * 1280u * 2560u, D(2560, 1280));
    constexpr auto desc = matmul2d_descriptor(64, 128, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice<dynamic_extent, 64>(0, 0);
    auto sW = tW.slice<dynamic_extent, 128>(0, n0);
    auto dots = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
    op.run(sA, sW, dots);
    if (tid < 64u) s_as[tid] = As[row0 + tid];
    s_ws[tid] = Ws[ulong(e) * 1280u + uint(n0) + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat *dst = out + ulong(row0) * 1280u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
        auto idx = dots.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 1280u + uint(n0 + idx[0])] = bfloat(float(dots[i]) * s_as[idx[1]] * s_ws[idx[0]]);
    }
}

// Fused SwiGLU + RHT-64 + per-row int8 quantization (1 TG x 256 threads per padded row r, K=640 -> 10 groups).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_swiglu_rht64_pc(device const bfloat *gateUp, device const uint *bktTok,
                            device const uint *metaOut, device char2 *dstQ, device float *dstSc,
                            uint r [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    if (r >= metaOut[1]) return;
    ulong dstRow2 = ulong(r) * 320u;
    if (bktTok[r] == 0xFFFFFFFFu) {
        if (!sg && !lane) dstSc[r] = 0.f;
        for (uint g = sg; g < 10u; g += 8u) dstQ[dstRow2 + ulong(g) * 32u + lane] = char2(0);
        return;
    }
    ulong guBase = ulong(r) * 1280u;
    float2 v0 = 0.f, v1 = 0.f;
    float am = 0.f;
    {
        uint g = sg;
        ulong gb = guBase + ulong(g) * 64u + lane * 2u;
        float2 act = float2(silu(float(gateUp[gb])) * float(gateUp[gb + 640u]),
                            silu(float(gateUp[gb + 1u])) * float(gateUp[gb + 641u]));
        v0 = rht64_simd(act, lane);
        am = max(abs(v0.x), abs(v0.y));
    }
    if (sg < 2u) {
        uint g = sg + 8u;
        ulong gb = guBase + ulong(g) * 64u + lane * 2u;
        float2 act = float2(silu(float(gateUp[gb])) * float(gateUp[gb + 640u]),
                            silu(float(gateUp[gb + 1u])) * float(gateUp[gb + 641u]));
        v1 = rht64_simd(act, lane);
        am = max(am, max(abs(v1.x), abs(v1.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dstSc[r] = sc;
    dstQ[dstRow2 + ulong(sg) * 32u + lane] = char2(clamp(rint(v0 * inv), -127.f, 127.f));
    if (sg < 2u) dstQ[dstRow2 + ulong(sg + 8u) * 32u + lane] = char2(clamp(rint(v1 * inv), -127.f, 127.f));
}

// 200 TOPS single-call dynamic_extent 64x128 NAX down_proj * prob for ALL 512 RHT-64 PC experts!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_pc_nax(device int8_t *A, device const float *As,
                           device int8_t *W, device const float *Ws,
                           device const uint *tileExp, device const uint *tileBase,
                           device const float *bktProb, device bfloat *slotOut,
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_as[64], s_ws[128];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 128; // 20 tiles = 2560 rows
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A + ulong(row0) * 640u, D(640, 64));
    tensor<device int8_t, D, tensor_inline> tW(W + ulong(e) * 2560u * 640u, D(640, 2560));
    constexpr auto desc = matmul2d_descriptor(64, 128, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice<dynamic_extent, 64>(0, 0);
    auto sW = tW.slice<dynamic_extent, 128>(0, n0);
    auto dots = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), int32_t>();
    op.run(sA, sW, dots);
    if (tid < 64u) s_as[tid] = As[row0 + tid] * bktProb[row0 + tid];
    s_ws[tid] = Ws[ulong(e) * 2560u + uint(n0) + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat *dst = slotOut + ulong(row0) * 2560u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
        auto idx = dots.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 2560u + uint(n0 + idx[0])] = bfloat(float(dots[i]) * s_as[idx[1]] * s_ws[idx[0]]);
    }
}

// Grouped deduplicated integer i8_u4 expert_up for M <= 16 verify (RHT-64 PC experts, zero-spill cnt=1/2 fast paths!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_pc_expert_up_grp(device const char *w, device const float *wsc,
                         device const uint *uniqIds, device const uint *uniqMask,
                         device const uint *uniqSlots, device const char *aI8, device const float *aSc,
                         device float *out, ROW) {
    uint u = row / 640u, r = row % 640u;
    if (u >= 160u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const uint4 *wg = (device const uint4 *)(w + row_g * 2560u);
    device const uint4 *wu = (device const uint4 *)(w + row_u * 2560u);
    device const uint4 *x4 = (device const uint4 *)aI8;
    float sg = wsc[row_g], su = wsc[row_u];
    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint m0 = ctz(mask);
        int ag0 = 0, au0 = 0;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 5u; ++it) {
            uint c = it * 32u + lane;
            uint4 vg = wg[c], vu = wu[c], xv = x4[ulong(m0) * 160u + c];
            ag0 += i8_dot4_pf(vg.x, xv.x) + i8_dot4_pf(vg.y, xv.y) + i8_dot4_pf(vg.z, xv.z) + i8_dot4_pf(vg.w, xv.w);
            au0 += i8_dot4_pf(vu.x, xv.x) + i8_dot4_pf(vu.y, xv.y) + i8_dot4_pf(vu.z, xv.z) + i8_dot4_pf(vu.w, xv.w);
        }
        float asc = aSc[m0];
        float gv = float(simd_sum(ag0)) * sg * asc, uv = float(simd_sum(au0)) * su * asc;
        if (!lane) out[(m0 * 10u + uniqSlots[u * 16u + m0]) * 640u + r] = silu(gv) * uv;
        return;
    }
    if (cnt == 2u) {
        uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));
        int ag0 = 0, au0 = 0, ag1 = 0, au1 = 0;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 5u; ++it) {
            uint c = it * 32u + lane;
            uint4 vg = wg[c], vu = wu[c];
            uint4 xv0 = x4[ulong(m0) * 160u + c], xv1 = x4[ulong(m1) * 160u + c];
            ag0 += i8_dot4_pf(vg.x, xv0.x) + i8_dot4_pf(vg.y, xv0.y) + i8_dot4_pf(vg.z, xv0.z) + i8_dot4_pf(vg.w, xv0.w);
            au0 += i8_dot4_pf(vu.x, xv0.x) + i8_dot4_pf(vu.y, xv0.y) + i8_dot4_pf(vu.z, xv0.z) + i8_dot4_pf(vu.w, xv0.w);
            ag1 += i8_dot4_pf(vg.x, xv1.x) + i8_dot4_pf(vg.y, xv1.y) + i8_dot4_pf(vg.z, xv1.z) + i8_dot4_pf(vg.w, xv1.w);
            au1 += i8_dot4_pf(vu.x, xv1.x) + i8_dot4_pf(vu.y, xv1.y) + i8_dot4_pf(vu.z, xv1.z) + i8_dot4_pf(vu.w, xv1.w);
        }
        float asc0 = aSc[m0], asc1 = aSc[m1];
        float g0 = float(simd_sum(ag0)) * sg * asc0, u0 = float(simd_sum(au0)) * su * asc0;
        float g1 = float(simd_sum(ag1)) * sg * asc1, u1 = float(simd_sum(au1)) * su * asc1;
        if (!lane) {
            out[(m0 * 10u + uniqSlots[u * 16u + m0]) * 640u + r] = silu(g0) * u0;
            out[(m1 * 10u + uniqSlots[u * 16u + m1]) * 640u + r] = silu(g1) * u1;
        }
        return;
    }
    int ag[8] = {0,0,0,0,0,0,0,0};
    int au[8] = {0,0,0,0,0,0,0,0};
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 5u; ++it) {
        uint c = it * 32u + lane;
        uint4 vg = wg[c], vu = wu[c];
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            uint4 xv = x4[ulong(m) * 160u + c];
            ag[m] += i8_dot4_pf(vg.x, xv.x) + i8_dot4_pf(vg.y, xv.y) + i8_dot4_pf(vg.z, xv.z) + i8_dot4_pf(vg.w, xv.w);
            au[m] += i8_dot4_pf(vu.x, xv.x) + i8_dot4_pf(vu.y, xv.y) + i8_dot4_pf(vu.z, xv.z) + i8_dot4_pf(vu.w, xv.w);
        }
    }
    uint mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        float asc = aSc[m];
        float gv = float(simd_sum(ag[m])) * sg * asc;
        float uv = float(simd_sum(au[m])) * su * asc;
        if (!lane) out[(m * 10u + uniqSlots[u * 16u + m]) * 640u + r] = silu(gv) * uv;
    }
}

// Grouped deduplicated integer i8_u4 expert_down for M <= 16 verify (RHT-64 PC experts, zero-spill cnt=1/2!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_pc_expert_down_par(device const char *w, device const float *wsc,
                           device const uint *uniqIds, device const uint *uniqMask,
                           device const uint *uniqSlots, device const float *uniqProbs,
                           device const char *midI8, device const float *midSc,
                           device float *downPart, ROW) {
    uint u = row / 2560u, r = row % 2560u;
    if (u >= 160u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    ulong erow = ulong(id) * 2560u + r;
    device const uint4 *w16 = (device const uint4 *)(w + erow * 640u);
    uint4 wv0 = w16[lane];
    uint4 wv1 = lane < 8u ? w16[32u + lane] : uint4(0u);
    float ws = wsc[erow];
    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint m0 = ctz(mask), slot = uniqSlots[u * 16u + m0];
        device const uint4 *xm = (device const uint4 *)(midI8 + (ulong(m0) * 10u + slot) * 640u);
        uint4 xv0 = xm[lane];
        int d = i8_dot4_pf(wv0.x, xv0.x) + i8_dot4_pf(wv0.y, xv0.y) + i8_dot4_pf(wv0.z, xv0.z) + i8_dot4_pf(wv0.w, xv0.w);
        if (lane < 8u) {
            uint4 xv1 = xm[32u + lane];
            d += i8_dot4_pf(wv1.x, xv1.x) + i8_dot4_pf(wv1.y, xv1.y) + i8_dot4_pf(wv1.z, xv1.z) + i8_dot4_pf(wv1.w, xv1.w);
        }
        float s = float(simd_sum(d)) * ws * midSc[m0 * 10u + slot];
        if (!lane) downPart[(ulong(m0) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m0] * s;
        return;
    }
    if (cnt == 2u) {
        uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));
        uint sl0 = uniqSlots[u * 16u + m0], sl1 = uniqSlots[u * 16u + m1];
        device const uint4 *xm0 = (device const uint4 *)(midI8 + (ulong(m0) * 10u + sl0) * 640u);
        device const uint4 *xm1 = (device const uint4 *)(midI8 + (ulong(m1) * 10u + sl1) * 640u);
        uint4 a0 = xm0[lane], b0 = xm1[lane];
        int d0 = i8_dot4_pf(wv0.x, a0.x) + i8_dot4_pf(wv0.y, a0.y) + i8_dot4_pf(wv0.z, a0.z) + i8_dot4_pf(wv0.w, a0.w);
        int d1 = i8_dot4_pf(wv0.x, b0.x) + i8_dot4_pf(wv0.y, b0.y) + i8_dot4_pf(wv0.z, b0.z) + i8_dot4_pf(wv0.w, b0.w);
        if (lane < 8u) {
            uint4 a1 = xm0[32u + lane], b1 = xm1[32u + lane];
            d0 += i8_dot4_pf(wv1.x, a1.x) + i8_dot4_pf(wv1.y, a1.y) + i8_dot4_pf(wv1.z, a1.z) + i8_dot4_pf(wv1.w, a1.w);
            d1 += i8_dot4_pf(wv1.x, b1.x) + i8_dot4_pf(wv1.y, b1.y) + i8_dot4_pf(wv1.z, b1.z) + i8_dot4_pf(wv1.w, b1.w);
        }
        float s0 = float(simd_sum(d0)) * ws * midSc[m0 * 10u + sl0];
        float s1 = float(simd_sum(d1)) * ws * midSc[m1 * 10u + sl1];
        if (!lane) {
            downPart[(ulong(m0) * 10u + sl0) * 2560u + r] = uniqProbs[u * 16u + m0] * s0;
            downPart[(ulong(m1) * 10u + sl1) * 2560u + r] = uniqProbs[u * 16u + m1] * s1;
        }
        return;
    }
    int acc[8] = {0,0,0,0,0,0,0,0};
    uint mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        uint slot = uniqSlots[u * 16u + m];
        device const uint4 *xm = (device const uint4 *)(midI8 + (ulong(m) * 10u + slot) * 640u);
        uint4 xv0 = xm[lane];
        int d = i8_dot4_pf(wv0.x, xv0.x) + i8_dot4_pf(wv0.y, xv0.y) + i8_dot4_pf(wv0.z, xv0.z) + i8_dot4_pf(wv0.w, xv0.w);
        if (lane < 8u) {
            uint4 xv1 = xm[32u + lane];
            d += i8_dot4_pf(wv1.x, xv1.x) + i8_dot4_pf(wv1.y, xv1.y) + i8_dot4_pf(wv1.z, xv1.z) + i8_dot4_pf(wv1.w, xv1.w);
        }
        acc[m] = d;
    }
    mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        uint slot = uniqSlots[u * 16u + m];
        float s = float(simd_sum(acc[m])) * ws * midSc[m * 10u + slot];
        if (!lane) downPart[(ulong(m) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m] * s;
    }
}

// Split-K 256-thread/TG BF16 GEMM for low-N matrices (block_inject [4,10240], shared_gate [1,2560], in_proj_a/b [48,2560]).
// Launches M*N TGs x 256 threads (1 TG per (m, r) element) -> eliminates 1-TG single-core stalls!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_bf16_small_sk(device const bfloat *W, device const float *X, device float *C,
                      constant uint3 &mnk,
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    uint N = mnk.y, K = mnk.z, K8 = K >> 3;
    uint m = tg / N, r = tg % N;
    if (m >= mnk.x) return;
    device const uint4 *w8 = (device const uint4 *)(W + ulong(r) * K);
    device const float4 *x4 = (device const float4 *)(X + ulong(m) * K);
    float4 acc = 0.f;
    for (uint j = tid; j < K8; j += 256u) {
        uint4 u = w8[j];
        acc = fma(float4(as_type<bfloat4>(u.xy)), x4[j*2u],
                  fma(float4(as_type<bfloat4>(u.zw)), x4[j*2u+1u], acc));
    }
    float s = simd_sum((acc.x + acc.z) + (acc.y + acc.w));
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float total = simd_sum(lane < 8u ? sg_sum[lane] : 0.f);
        if (!lane) C[ulong(m) * N + r] = total;
    }
}

// Exact M=8 compile-time-unrolled BF16 register-GEMM (zero stack spill!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_bf16_gemm_exact8(device const bfloat *W, device const float *X, device float *C,
                         constant uint3 &mnk, ROW) {
    uint N = mnk.y, K = mnk.z;
    if (row >= N) return;
    uint K4 = K >> 2, K8 = K >> 3;
    device const uint4 *w8 = (device const uint4 *)(W + ulong(row) * K);
    device const float4 *x4 = (device const float4 *)X;
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    for (uint c = lane; c < K8; c += 32u) {
        uint4 u = w8[c];
        float4 w0 = float4(as_type<bfloat4>(u.xy)), w1 = float4(as_type<bfloat4>(u.zw));
        uint xb = c * 2u;
        a0 += dot(w0, x4[0u*K4+xb]) + dot(w1, x4[0u*K4+xb+1u]);
        a1 += dot(w0, x4[1u*K4+xb]) + dot(w1, x4[1u*K4+xb+1u]);
        a2 += dot(w0, x4[2u*K4+xb]) + dot(w1, x4[2u*K4+xb+1u]);
        a3 += dot(w0, x4[3u*K4+xb]) + dot(w1, x4[3u*K4+xb+1u]);
        a4 += dot(w0, x4[4u*K4+xb]) + dot(w1, x4[4u*K4+xb+1u]);
        a5 += dot(w0, x4[5u*K4+xb]) + dot(w1, x4[5u*K4+xb+1u]);
        a6 += dot(w0, x4[6u*K4+xb]) + dot(w1, x4[6u*K4+xb+1u]);
        a7 += dot(w0, x4[7u*K4+xb]) + dot(w1, x4[7u*K4+xb+1u]);
    }
    a0=simd_sum(a0); a1=simd_sum(a1); a2=simd_sum(a2); a3=simd_sum(a3);
    a4=simd_sum(a4); a5=simd_sum(a5); a6=simd_sum(a6); a7=simd_sum(a7);
    if (!lane) {
        C[0u*N+row]=a0; C[1u*N+row]=a1; C[2u*N+row]=a2; C[3u*N+row]=a3;
        C[4u*N+row]=a4; C[5u*N+row]=a5; C[6u*N+row]=a6; C[7u*N+row]=a7;
    }
}

// Same zero-barrier register-GEMM for BF16 weights x FP32 X (M=1..8).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_bf16_gemm_m(device const bfloat *W, device const float *X, device float *C,
                    constant uint3 &mnk, ROW) {
    if (row >= mnk.y) return;
    uint M = mnk.x, K = mnk.z, K4 = K >> 2, K8 = K >> 3;
    device const uint4 *w8 = (device const uint4 *)(W + ulong(row) * K);
    device const float4 *x4 = (device const float4 *)X;
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint c = lane; c < K8; c += 32u) {
        uint4 u = w8[c];
        float4 w0 = float4(as_type<bfloat4>(u.xy));
        float4 w1 = float4(as_type<bfloat4>(u.zw));
        uint xb = c << 1;
        for (uint m = 0u; m < M; ++m) {
            device const float4 *xm = x4 + ulong(m) * K4 + xb;
            acc[m] += dot(w0, xm[0]) + dot(w1, xm[1]);
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (!lane) C[ulong(m) * mnk.y + row] = s;
    }
}

// Zero-barrier Q8 LM head for BF16 input rows (used by DFlash-2 draft block M=8!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_q8_gemm_m_bf16in(device const uchar *Wq, device const half2 *Wsb, device const bfloat *X,
                         device float *C, constant uint3 &mnk, ROW) {
    if (row >= mnk.y) return;
    uint M = mnk.x, K = mnk.z, K8 = K >> 3, K16 = K >> 4, G = K >> 6;
    device const uint4 *q = (device const uint4 *)(Wq + ulong(row) * K);
    device const half2 *sb = Wsb + ulong(row) * G;
    device const uint4 *x8 = (device const uint4 *)X;
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint c = lane; c < K16; c += 32u) {
        uint4 u = q[c];
        float2 p = float2(sb[c >> 2]);
        uint xb = c << 1;
        for (uint m = 0u; m < M; ++m) {
            device const uint4 *xm = x8 + ulong(m) * K8 + xb;
            uint4 xa = xm[0], xb_v = xm[1];
            float4 xf0 = float4(as_type<bfloat4>(xa.xy)), xf1 = float4(as_type<bfloat4>(xa.zw));
            float4 xf2 = float4(as_type<bfloat4>(xb_v.xy)), xf3 = float4(as_type<bfloat4>(xb_v.zw));
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float d = q8_dot4(u.x, xf0) + q8_dot4(u.y, xf1) + q8_dot4(u.z, xf2) + q8_dot4(u.w, xf3);
            acc[m] = fma(d, p.x, fma((xs4.x + xs4.z) + (xs4.y + xs4.w), p.y, acc[m]));
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (!lane) C[ulong(m) * mnk.y + row] = s;
    }
}

// Compact the 512 expert masks in ascending ID order using eight SIMD scans.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_group(device const uint *ids, device const float *probs,
                  device uint *uniqIds, device uint *uniqMask,
                  device uint *uniqSlots, device float *uniqProbs,
                  device uint *numUniq, constant uint &M,
                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint expMask[512];
    threadgroup uint expIdx[512];
    threadgroup uint counts[8];
    atomic_store_explicit(&expMask[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&expMask[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = M * 10u;
    if (tid < total) {
        uint e = ids[tid], m = tid / 10u;
        atomic_fetch_or_explicit(&expMask[e], 1u << m, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint e0 = tid * 2u;
    uint mask0 = atomic_load_explicit(&expMask[e0], memory_order_relaxed);
    uint mask1 = atomic_load_explicit(&expMask[e0+1u], memory_order_relaxed);
    uint n = uint(mask0 != 0u) + uint(mask1 != 0u);
    uint local = simd_prefix_exclusive_sum(n);
    uint subtotal = simd_sum(n);
    if (!lane) counts[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count = lane < 8u ? counts[lane] : 0u;
    uint base = simd_broadcast(simd_prefix_exclusive_sum(count), sg) + local;
    uint cnt = simd_sum(count);
    if (!tid) numUniq[0] = cnt;
    if (mask0) {
        expIdx[e0] = base;
        uniqIds[base] = e0;
        uniqMask[base++] = mask0;
    }
    if (mask1) {
        expIdx[e0+1u] = base;
        uniqIds[base] = e0+1u;
        uniqMask[base] = mask1;
    }
    if (tid >= cnt && tid < total) { uniqIds[tid] = 512u; uniqMask[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < total) {
        uint m = tid / 10u, s = tid % 10u;
        uint u = expIdx[ids[tid]];
        uniqSlots[u * 16u + m] = s;
        uniqProbs[u * 16u + m] = probs[tid];
    }
}

// Grouped deduplicated expert_up for M <= 16: zero-spill cnt=1 & cnt=2 register fast paths!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_grp(device const uchar *w, device const Scale2 *sb,
                      device const uint *uniqIds, device const uint *uniqMask,
                      device const uint *uniqSlots, device const float *x,
                      device float *out, ROW) {
    uint u = row / 640u, r = row % 640u;
    if (u >= 160u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const float4 *x4 = (device const float4 *)x;
    if constexpr (Bits == 8) {
        device const uint4 *wg16 = (device const uint4 *)(w + row_g * 2560u);
        device const uint4 *wu16 = (device const uint4 *)(w + row_u * 2560u);
        device const Scale2 *sbg = sb + row_g * 40u, *sbu = sb + row_u * 40u;
        uint cnt = popcount(mask);
        if (cnt == 1u) {
            uint m0 = ctz(mask);
            float ag0 = 0.f, au0 = 0.f;
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 5u; ++it) {
                uint c = it * 32u + lane, g = c >> 2, xb = c << 2;
                uint4 wg = wg16[c], wu = wu16[c];
                float2 pg = float2(sbg[g]), pu = float2(sbu[g]);
                device const float4 *xm = x4 + ulong(m0) * 640u + xb;
                float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
                float dg = s8_dot4(wg.x, xf0) + s8_dot4(wg.y, xf1) + s8_dot4(wg.z, xf2) + s8_dot4(wg.w, xf3);
                float du = s8_dot4(wu.x, xf0) + s8_dot4(wu.y, xf1) + s8_dot4(wu.z, xf2) + s8_dot4(wu.w, xf3);
                ag0 = fma(dg, pg.x, fma(xsum, pg.y, ag0));
                au0 = fma(du, pu.x, fma(xsum, pu.y, au0));
            }
            float gv = simd_sum(ag0), uv = simd_sum(au0);
            if (!lane) out[(m0 * 10u + uniqSlots[u * 16u + m0]) * 640u + r] = silu(gv) * uv;
            return;
        }
        if (cnt == 2u) {
            uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));
            float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 5u; ++it) {
                uint c = it * 32u + lane, g = c >> 2, xb = c << 2;
                uint4 wg = wg16[c], wu = wu16[c];
                float2 pg = float2(sbg[g]), pu = float2(sbu[g]);
                {
                    device const float4 *xm = x4 + ulong(m0) * 640u + xb;
                    float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                    float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                    float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
                    ag0 = fma(s8_dot4(wg.x,xf0)+s8_dot4(wg.y,xf1)+s8_dot4(wg.z,xf2)+s8_dot4(wg.w,xf3), pg.x, fma(xsum, pg.y, ag0));
                    au0 = fma(s8_dot4(wu.x,xf0)+s8_dot4(wu.y,xf1)+s8_dot4(wu.z,xf2)+s8_dot4(wu.w,xf3), pu.x, fma(xsum, pu.y, au0));
                }
                {
                    device const float4 *xm = x4 + ulong(m1) * 640u + xb;
                    float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                    float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                    float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
                    ag1 = fma(s8_dot4(wg.x,xf0)+s8_dot4(wg.y,xf1)+s8_dot4(wg.z,xf2)+s8_dot4(wg.w,xf3), pg.x, fma(xsum, pg.y, ag1));
                    au1 = fma(s8_dot4(wu.x,xf0)+s8_dot4(wu.y,xf1)+s8_dot4(wu.z,xf2)+s8_dot4(wu.w,xf3), pu.x, fma(xsum, pu.y, au1));
                }
            }
            float g0 = simd_sum(ag0), u0 = simd_sum(au0);
            float g1 = simd_sum(ag1), u1 = simd_sum(au1);
            if (!lane) {
                out[(m0 * 10u + uniqSlots[u * 16u + m0]) * 640u + r] = silu(g0) * u0;
                out[(m1 * 10u + uniqSlots[u * 16u + m1]) * 640u + r] = silu(g1) * u1;
            }
            return;
        }
        float ag[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        float au[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        for (uint it = 0u; it < 5u; ++it) {
            uint c = it * 32u + lane, g = c >> 2, xb = c << 2;
            uint4 wg = wg16[c], wu = wu16[c];
            float2 pg = float2(sbg[g]), pu = float2(sbu[g]);
            uint mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                device const float4 *xm = x4 + ulong(m) * 640u + xb;
                float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
                float dg = s8_dot4(wg.x, xf0) + s8_dot4(wg.y, xf1) + s8_dot4(wg.z, xf2) + s8_dot4(wg.w, xf3);
                float du = s8_dot4(wu.x, xf0) + s8_dot4(wu.y, xf1) + s8_dot4(wu.z, xf2) + s8_dot4(wu.w, xf3);
                ag[m] = fma(dg, pg.x, fma(xsum, pg.y, ag[m]));
                au[m] = fma(du, pu.x, fma(xsum, pu.y, au[m]));
            }
        }
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
            if (!lane) out[(m * 10u + uniqSlots[u * 16u + m]) * 640u + r] = silu(gv) * uv;
        }
    } else {
        float ag[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        float au[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ulong base_g = row_g * 2560u, base_u = row_u * 2560u;
        for (uint col = 4u * lane; col < 2560u; col += 128u) {
            ulong og = ((base_g + col) >> 2) * 3u, ou = ((base_u + col) >> 2) * 3u;
            uint vg = uint(w[og]) | (uint(w[og+1u]) << 8) | (uint(w[og+2u]) << 16);
            uint vu = uint(w[ou]) | (uint(w[ou+1u]) << 8) | (uint(w[ou+2u]) << 16);
            float2 pg = float2(sb[(base_g + col) >> 6]), pu = float2(sb[(base_u + col) >> 6]);
            float4 gv = float4(uint4(vg, vg>>6, vg>>12, vg>>18) & 63u) * pg.x + pg.y;
            float4 uv = float4(uint4(vu, vu>>6, vu>>12, vu>>18) & 63u) * pu.x + pu.y;
            uint mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                float4 xv = x4[ulong(m) * 640u + (col >> 2)];
                ag[m] += dot(gv, xv); au[m] += dot(uv, xv);
            }
        }
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
            if (!lane) out[(m * 10u + uniqSlots[u * 16u + m]) * 640u + r] = silu(gv) * uv;
        }
    }
}

// Grouped deduplicated expert_down + combine + inject for M <= 8: zero register spill!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_grp(device const uchar *w, device const Scale2 *sb,
                        device const uint *uniqIds, device const uint *uniqMask,
                        device const uint *uniqSlots, device const float *uniqProbs,
                        device const uint *numUniq, device const float *mid,
                        device const float *sharedGate, device float *moe,
                        device float *h, device const float *inj, constant uint &M, ROW) {
    if (row >= 2560u) return;
    uint nu = numUniq[0];
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    if constexpr (Bits == 8) {
        uint c0 = lane, g0 = c0 >> 2, xb0 = c0 << 2;
        uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
        for (uint u = 0u; u < nu; ++u) {
            uint id = uniqIds[u], mask = uniqMask[u];
            ulong erow = ulong(id) * 2560u + row;
            device const uint4 *w16 = (device const uint4 *)(w + erow * 640u);
            device const Scale2 *sbp = sb + erow * 10u;
            uint4 wv0 = w16[c0]; float2 sc0 = float2(sbp[g0]);
            uint mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                uint slot = uniqSlots[u * 8u + m];
                float p = uniqProbs[u * 8u + m];
                device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                float4 xf0 = xm[xb0], xf1 = xm[xb0+1u], xf2 = xm[xb0+2u], xf3 = xm[xb0+3u];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                float d = fma(q8_dot4(wv0.x,xf0)+q8_dot4(wv0.y,xf1)+q8_dot4(wv0.z,xf2)+q8_dot4(wv0.w,xf3),
                              sc0.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc0.y);
                acc[m] = fma(p, d, acc[m]);
            }
            if (lane < 8u) {
                uint4 wv1 = w16[c1]; float2 sc1 = float2(sbp[g1]);
                mm = mask;
                while (mm) {
                    uint m = ctz(mm); mm &= mm - 1u;
                    uint slot = uniqSlots[u * 8u + m];
                    float p = uniqProbs[u * 8u + m];
                    device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                    float4 xf0 = xm[xb1], xf1 = xm[xb1+1u], xf2 = xm[xb1+2u], xf3 = xm[xb1+3u];
                    float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                    float d = fma(q8_dot4(wv1.x,xf0)+q8_dot4(wv1.y,xf1)+q8_dot4(wv1.z,xf2)+q8_dot4(wv1.w,xf3),
                                  sc1.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc1.y);
                    acc[m] = fma(p, d, acc[m]);
                }
            }
        }
    } else {
        for (uint u = 0u; u < nu; ++u) {
            uint id = uniqIds[u], mask = uniqMask[u];
            ulong base = (ulong(id) * 2560u + row) * 640u;
            for (uint col = 4u * lane; col < 640u; col += 128u) {
                ulong off = ((base + col) >> 2) * 3u;
                uint v = uint(w[off]) | (uint(w[off+1u]) << 8) | (uint(w[off+2u]) << 16);
                float2 sc = float2(sb[(base + col) >> 6]);
                float4 wv = float4(uint4(v, v>>6, v>>12, v>>18) & 63u) * sc.x + sc.y;
                uint mm = mask;
                while (mm) {
                    uint m = ctz(mm); mm &= mm - 1u;
                    uint slot = uniqSlots[u * 8u + m];
                    float p = uniqProbs[u * 8u + m];
                    device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                    acc[m] = fma(p, dot(wv, xm[col >> 2]), acc[m]);
                }
            }
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float total = simd_sum(acc[m]);
        if (!lane) {
            float val = total + moe[m * 2560u + row] * logistic(sharedGate[m]);
            device float *hm = h + ulong(m) * 10240u;
            device const float *im = inj + m * 4u;
            hm[row]         += val * (2.f * logistic(im[0] * 0.25f));
            hm[2560u + row] += val * (2.f * logistic(im[1] * 0.25f));
            hm[5120u + row] += val * (2.f * logistic(im[2] * 0.25f));
            hm[7680u + row] += val * (2.f * logistic(im[3] * 0.25f));
        }
    }
}

// Parallel deduplicated expert_down for M <= 16: zero-spill cnt=1 & cnt=2 register fast paths!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_par(device const uchar *w, device const Scale2 *sb,
                        device const uint *uniqIds, device const uint *uniqMask,
                        device const uint *uniqSlots, device const float *uniqProbs,
                        device const float *mid, device float *downPart, ROW) {
    uint u = row / 2560u, r = row % 2560u;
    if (u >= 160u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    if constexpr (Bits == 8) {
        ulong erow = ulong(id) * 2560u + r;
        device const uint4 *w16 = (device const uint4 *)(w + erow * 640u);
        device const Scale2 *sbp = sb + erow * 10u;
        uint c0 = lane, g0 = c0 >> 2, xb0 = c0 << 2;
        uint4 wv0 = w16[c0]; float2 sc0 = float2(sbp[g0]);
        uint cnt = popcount(mask);
        if (cnt == 1u) {
            uint m0 = ctz(mask), slot = uniqSlots[u * 16u + m0];
            device const float4 *xm = (device const float4 *)(mid + ulong(m0) * 6400u + slot * 640u);
            float4 xf0 = xm[xb0], xf1 = xm[xb0+1u], xf2 = xm[xb0+2u], xf3 = xm[xb0+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float a0 = fma(s8_dot4(wv0.x,xf0)+s8_dot4(wv0.y,xf1)+s8_dot4(wv0.z,xf2)+s8_dot4(wv0.w,xf3),
                           sc0.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc0.y);
            if (lane < 8u) {
                uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
                uint4 wv1 = w16[c1]; float2 sc1 = float2(sbp[g1]);
                float4 yf0 = xm[xb1], yf1 = xm[xb1+1u], yf2 = xm[xb1+2u], yf3 = xm[xb1+3u];
                float4 ys4 = (yf0 + yf1) + (yf2 + yf3);
                a0 = fma(s8_dot4(wv1.x,yf0)+s8_dot4(wv1.y,yf1)+s8_dot4(wv1.z,yf2)+s8_dot4(wv1.w,yf3),
                         sc1.x, fma((ys4.x+ys4.z)+(ys4.y+ys4.w), sc1.y, a0));
            }
            float s = simd_sum(a0);
            if (!lane) downPart[(ulong(m0) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m0] * s;
            return;
        }
        if (cnt == 2u) {
            uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));
            uint sl0 = uniqSlots[u * 16u + m0], sl1 = uniqSlots[u * 16u + m1];
            device const float4 *xm0 = (device const float4 *)(mid + ulong(m0) * 6400u + sl0 * 640u);
            device const float4 *xm1 = (device const float4 *)(mid + ulong(m1) * 6400u + sl1 * 640u);
            float4 xf0 = xm0[xb0], xf1 = xm0[xb0+1u], xf2 = xm0[xb0+2u], xf3 = xm0[xb0+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float a0 = fma(s8_dot4(wv0.x,xf0)+s8_dot4(wv0.y,xf1)+s8_dot4(wv0.z,xf2)+s8_dot4(wv0.w,xf3),
                           sc0.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc0.y);
            float4 zf0 = xm1[xb0], zf1 = xm1[xb0+1u], zf2 = xm1[xb0+2u], zf3 = xm1[xb0+3u];
            float4 zs4 = (zf0 + zf1) + (zf2 + zf3);
            float a1 = fma(s8_dot4(wv0.x,zf0)+s8_dot4(wv0.y,zf1)+s8_dot4(wv0.z,zf2)+s8_dot4(wv0.w,zf3),
                           sc0.x, ((zs4.x+zs4.z)+(zs4.y+zs4.w)) * sc0.y);
            if (lane < 8u) {
                uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
                uint4 wv1 = w16[c1]; float2 sc1 = float2(sbp[g1]);
                float4 yf0 = xm0[xb1], yf1 = xm0[xb1+1u], yf2 = xm0[xb1+2u], yf3 = xm0[xb1+3u];
                float4 ys4 = (yf0 + yf1) + (yf2 + yf3);
                a0 = fma(s8_dot4(wv1.x,yf0)+s8_dot4(wv1.y,yf1)+s8_dot4(wv1.z,yf2)+s8_dot4(wv1.w,yf3),
                         sc1.x, fma((ys4.x+ys4.z)+(ys4.y+ys4.w), sc1.y, a0));
                float4 wf0 = xm1[xb1], wf1 = xm1[xb1+1u], wf2 = xm1[xb1+2u], wf3 = xm1[xb1+3u];
                float4 ws4 = (wf0 + wf1) + (wf2 + wf3);
                a1 = fma(s8_dot4(wv1.x,wf0)+s8_dot4(wv1.y,wf1)+s8_dot4(wv1.z,wf2)+s8_dot4(wv1.w,wf3),
                         sc1.x, fma((ws4.x+ws4.z)+(ws4.y+ws4.w), sc1.y, a1));
            }
            float s0 = simd_sum(a0), s1 = simd_sum(a1);
            if (!lane) {
                downPart[(ulong(m0) * 10u + sl0) * 2560u + r] = uniqProbs[u * 16u + m0] * s0;
                downPart[(ulong(m1) * 10u + sl1) * 2560u + r] = uniqProbs[u * 16u + m1] * s1;
            }
            return;
        }
        float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            uint slot = uniqSlots[u * 16u + m];
            device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
            float4 xf0 = xm[xb0], xf1 = xm[xb0+1u], xf2 = xm[xb0+2u], xf3 = xm[xb0+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            acc[m] = fma(s8_dot4(wv0.x,xf0)+s8_dot4(wv0.y,xf1)+s8_dot4(wv0.z,xf2)+s8_dot4(wv0.w,xf3),
                         sc0.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc0.y);
        }
        if (lane < 8u) {
            uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
            uint4 wv1 = w16[c1]; float2 sc1 = float2(sbp[g1]);
            mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                uint slot = uniqSlots[u * 16u + m];
                device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                float4 xf0 = xm[xb1], xf1 = xm[xb1+1u], xf2 = xm[xb1+2u], xf3 = xm[xb1+3u];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                acc[m] = fma(s8_dot4(wv1.x,xf0)+s8_dot4(wv1.y,xf1)+s8_dot4(wv1.z,xf2)+s8_dot4(wv1.w,xf3),
                             sc1.x, fma((xs4.x+xs4.z)+(xs4.y+xs4.w), sc1.y, acc[m]));
            }
        }
        mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            uint slot = uniqSlots[u * 16u + m];
            float s = simd_sum(acc[m]);
            if (!lane) downPart[(ulong(m) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m] * s;
        }
    } else {
        float acc[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        ulong base = (ulong(id) * 2560u + r) * 640u;
        for (uint col = 4u * lane; col < 640u; col += 128u) {
            ulong off = ((base + col) >> 2) * 3u;
            uint v = uint(w[off]) | (uint(w[off+1u]) << 8) | (uint(w[off+2u]) << 16);
            float2 sc = float2(sb[(base + col) >> 6]);
            float4 wv = float4(uint4(v, v>>6, v>>12, v>>18) & 63u) * sc.x + sc.y;
            uint mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                uint slot = uniqSlots[u * 16u + m];
                device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                acc[m] += dot(wv, xm[col >> 2]);
            }
        }
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            uint slot = uniqSlots[u * 16u + m];
            float s = simd_sum(acc[m]);
            if (!lane) downPart[(ulong(m) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m] * s;
        }
    }
}

// Ultra-fast L2-resident 10-slot reduction of compact downPart[M, 10, 2560] (800 KB!) + shared expert + 4-stream inject!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_expert_down_reduce(device const float *downPart, device const uint *uniqMask,
                           device const uint *numUniq, device const float *sharedGate,
                           device const float *moe, device float *h, device const float *inj,
                           constant uint &M, IDX) {
    (void)uniqMask; (void)numUniq;
    if (i >= M * 2560u) return;
    uint m = i / 2560u, r = i % 2560u;
    float sum = moe[i] * logistic(sharedGate[m]);
    device const float *dp = downPart + ulong(m) * 25600u + r;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 10u; ++s) sum += dp[s * 2560u];
    device float *hm = h + ulong(m) * 10240u;
    device const float *im = inj + m * 4u;
    hm[r]         += sum * (2.f * logistic(im[0] * 0.25f));
    hm[2560u + r] += sum * (2.f * logistic(im[1] * 0.25f));
    hm[5120u + r] += sum * (2.f * logistic(im[2] * 0.25f));
    hm[7680u + r] += sum * (2.f * logistic(im[3] * 0.25f));
}

// === HARDWARE METAL 4 NAX BUCKETED MoE PREFILL (BM=32, BN=64 zero-spill tiles, MaxM=2048!) ===
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_tile_plan(device const uint *ids, device const float *probs,
                      device uint *tileExp, device uint *tileBase,
                      device uint *bktTok, device float *bktProb,
                      device uint *slotToRow, device uint *metaOut,
                      constant uint2 &mt, // {M, maxTiles}
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt[512];
    threadgroup uint padOff[513];
    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cnt[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = mt.x * 10u, maxTiles = mt.y;
    for (uint idx = tid; idx < total; idx += 256u) {
        atomic_fetch_add_explicit(&cnt[ids[idx]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        uint rowOff = 0u, nTiles = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            padOff[e] = rowOff;
            atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
            uint nt = (c + 31u) >> 5;
            for (uint t = 0u; t < nt; ++t) {
                tileExp[nTiles] = e;
                tileBase[nTiles] = rowOff + t * 32u;
                ++nTiles;
            }
            rowOff += nt * 32u;
        }
        padOff[512] = rowOff;
        metaOut[0] = nTiles;
        metaOut[1] = rowOff;
        for (uint t = nTiles; t < maxTiles; ++t) { tileExp[t] = 512u; tileBase[t] = 0u; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint padTotal = padOff[512];
    for (uint r = tid; r < padTotal; r += 256u) { bktTok[r] = 0xFFFFFFFFu; bktProb[r] = 0.f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < total; idx += 256u) {
        uint e = ids[idx];
        uint r = padOff[e] + atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        bktTok[r] = idx / 10u;
        bktProb[r] = probs[idx];
        slotToRow[idx] = r;
    }
}

// Gather x[bktTok[r]] and dynamically quantize to symmetric int8 G64 into moeAI8[r, 2560] + moeAMeta[r, 40].
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_gather_i8(device const float2 *x2, device const uint *bktTok,
                      device const uint *metaOut, device char2 *dstQ, device float2 *dstMeta, ROW) {
    uint padTotal = metaOut[1];
    if (row >= padTotal * 40u) return;
    uint r = row / 40u, g = row % 40u;
    uint tok = bktTok[r];
    ulong dstIdx2 = ulong(r) * 1280u + ulong(g) * 32u + lane;
    if (tok != 0xFFFFFFFFu) {
        float2 v = x2[ulong(tok) * 1280u + ulong(g) * 32u + lane];
        float am = simd_max(max(abs(v.x), abs(v.y)));
        float s = am > 0.f ? am * (1.f / 127.f) : 1.f;
        float inv = am > 0.f ? 127.f / am : 0.f;
        float2 q = clamp(rint(v * inv), -127.f, 127.f);
        dstQ[dstIdx2] = char2(q);
        float sum = simd_sum(q.x + q.y);
        if (!lane) dstMeta[ulong(r) * 40u + g] = float2(s, s * sum);
    } else {
        dstQ[dstIdx2] = char2(0);
        if (!lane) dstMeta[ulong(r) * 40u + g] = float2(0.f, 0.f);
    }
}

// Hardware Metal 4 NAX W8A8 gate+up (32x64x64 zero-spill tiles, fenced SRAM scale cache, bfloat store!).
template <typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_nax(device int8_t *A, device const float2 *Am,
                      device int8_t *W, device const Scale2 *Wsb,
                      device const uint *tileExp, device const uint *tileBase,
                      device bfloat *out, uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 s_am[32], s_wm[64];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 64; // 20 tiles = 1280 rows
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A + ulong(row0) * 2560u, D(2560, 32));
    tensor<device int8_t, D, tensor_inline> tW(W + ulong(e) * 1280u * 2560u, D(2560, 1280));
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 32>(0, 0);
    auto sW0 = tW.slice<64, 64>(0, n0);
    auto part = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int32_t>();
    auto acc  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.f;
    device const Scale2 *eb = Wsb + ulong(e) * 1280u * 40u;
    for (int g = 0; g < 40; ++g) {
        if (tid < 32u) s_am[tid] = Am[ulong(row0 + tid) * 40u + g];
        if (tid < 64u) s_wm[tid] = float2(eb[ulong(n0 + tid) * 40u + g]);
        auto sA = tA.slice<64, 32>(g * 64, 0);
        auto sW = tW.slice<64, 64>(g * 64, n0);
        op.run(sA, sW, part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            float2 u = s_am[idx[1]], v = s_wm[idx[0]];
            acc[i] += fma(float(part[i]), u.x * v.x, u.y * v.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device bfloat *dst = out + ulong(row0) * 1280u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 1280u + uint(n0 + idx[0])] = bfloat(acc[i]);
    }
}

// Fused SwiGLU (from bfloat gateUp) + symmetric int8 G64 quantization for expert_down NAX.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_swiglu_i8(device const bfloat *gateUp, device const uint *bktTok,
                      device const uint *metaOut, device char2 *dstQ, device float2 *dstMeta, ROW) {
    uint padTotal = metaOut[1];
    if (row >= padTotal * 10u) return;
    uint r = row / 10u, g = row % 10u;
    ulong dstIdx2 = ulong(r) * 320u + ulong(g) * 32u + lane;
    if (bktTok[r] != 0xFFFFFFFFu) {
        ulong gb = ulong(r) * 1280u + ulong(g) * 64u + lane * 2u;
        float g0 = float(gateUp[gb]), g1 = float(gateUp[gb + 1u]);
        float u0 = float(gateUp[gb + 640u]), u1 = float(gateUp[gb + 641u]);
        float2 v = float2(silu(g0) * u0, silu(g1) * u1);
        float am = simd_max(max(abs(v.x), abs(v.y)));
        float s = am > 0.f ? am * (1.f / 127.f) : 1.f;
        float inv = am > 0.f ? 127.f / am : 0.f;
        float2 q = clamp(rint(v * inv), -127.f, 127.f);
        dstQ[dstIdx2] = char2(q);
        float sum = simd_sum(q.x + q.y);
        if (!lane) dstMeta[ulong(r) * 10u + g] = float2(s, s * sum);
    } else {
        dstQ[dstIdx2] = char2(0);
        if (!lane) dstMeta[ulong(r) * 10u + g] = float2(0.f, 0.f);
    }
}

// Hardware Metal 4 NAX W8A8 down_proj * prob (32x64x64 zero-spill tiles, fenced SRAM scale cache!).
template <typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_nax(device int8_t *A, device const float2 *Am,
                        device int8_t *W, device const Scale2 *Wsb,
                        device const uint *tileExp, device const uint *tileBase,
                        device const float *bktProb, device bfloat *slotOut,
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 s_am[32], s_wm[64];
    threadgroup float s_pr[32];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 64; // 40 tiles = 2560 rows
    if (tid < 32u) s_pr[tid] = bktProb[row0 + tid];
    using D = dextents<int32_t, 2>;
    tensor<device int8_t, D, tensor_inline> tA(A + ulong(row0) * 640u, D(640, 32));
    tensor<device int8_t, D, tensor_inline> tW(W + ulong(e) * 2560u * 640u, D(640, 2560));
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 32>(0, 0);
    auto sW0 = tW.slice<64, 64>(0, n0);
    auto part = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int32_t>();
    auto acc  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.f;
    device const Scale2 *eb = Wsb + ulong(e) * 2560u * 10u;
    for (int g = 0; g < 10; ++g) {
        if (tid < 32u) s_am[tid] = Am[ulong(row0 + tid) * 10u + g];
        if (tid < 64u) s_wm[tid] = float2(eb[ulong(n0 + tid) * 10u + g]);
        auto sA = tA.slice<64, 32>(g * 64, 0);
        auto sW = tW.slice<64, 64>(g * 64, n0);
        op.run(sA, sW, part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            float2 u = s_am[idx[1]], v = s_wm[idx[0]];
            acc[i] += fma(float(part[i]), u.x * v.x, u.y * v.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device bfloat *dst = slotOut + ulong(row0) * 2560u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 2560u + uint(n0 + idx[0])] = bfloat(acc[i] * s_pr[idx[1]]);
    }
}

// Exact BF16 grouped routed experts for M <= 16 verify (L32..L55 in E8-N8-PRO, zero-spill cnt=1/2 fast paths!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_grp16(device const bfloat *w,
                        device const uint *uniqIds, device const uint *uniqMask,
                        device const uint *uniqSlots, device const float *x,
                        device float *out, ROW) {
    uint u = row / 640u, r = row % 640u;
    if (u >= 160u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const uint4 *wg8 = (device const uint4 *)(w + row_g * 2560u);
    device const uint4 *wu8 = (device const uint4 *)(w + row_u * 2560u);
    device const float4 *x4 = (device const float4 *)x;
    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint m0 = ctz(mask);
        float4 ag0 = 0.f, au0 = 0.f;
        for (uint c = lane; c < 320u; c += 32u) {
            uint4 ug = wg8[c], uu = wu8[c];
            float4 xa = x4[ulong(m0)*640u + c*2u], xb = x4[ulong(m0)*640u + c*2u + 1u];
            ag0 = fma(float4(as_type<bfloat4>(ug.xy)), xa, fma(float4(as_type<bfloat4>(ug.zw)), xb, ag0));
            au0 = fma(float4(as_type<bfloat4>(uu.xy)), xa, fma(float4(as_type<bfloat4>(uu.zw)), xb, au0));
        }
        float gv = simd_sum((ag0.x+ag0.z)+(ag0.y+ag0.w)), uv = simd_sum((au0.x+au0.z)+(au0.y+au0.w));
        if (!lane) out[(m0 * 10u + uniqSlots[u * 16u + m0]) * 640u + r] = silu(gv) * uv;
        return;
    }
    float ag[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float au[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint c = lane; c < 320u; c += 32u) {
        uint4 ug = wg8[c], uu = wu8[c];
        float4 g0 = float4(as_type<bfloat4>(ug.xy)), g1 = float4(as_type<bfloat4>(ug.zw));
        float4 u0 = float4(as_type<bfloat4>(uu.xy)), u1 = float4(as_type<bfloat4>(uu.zw));
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            float4 xa = x4[ulong(m)*640u + c*2u], xb = x4[ulong(m)*640u + c*2u + 1u];
            ag[m] += dot(g0, xa) + dot(g1, xb);
            au[m] += dot(u0, xa) + dot(u1, xb);
        }
    }
    uint mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
        if (!lane) out[(m * 10u + uniqSlots[u * 16u + m]) * 640u + r] = silu(gv) * uv;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_par16(device const bfloat *w,
                          device const uint *uniqIds, device const uint *uniqMask,
                          device const uint *uniqSlots, device const float *uniqProbs,
                          device const float *mid, device float *downPart, ROW) {
    uint u = row / 2560u, r = row % 2560u;
    if (u >= 160u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    device const uint4 *w8 = (device const uint4 *)(w + (ulong(id) * 2560u + r) * 640u);
    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint m0 = ctz(mask), slot = uniqSlots[u * 16u + m0];
        device const float4 *xm = (device const float4 *)(mid + ulong(m0)*6400u + slot*640u);
        float4 a0 = 0.f;
        for (uint c = lane; c < 80u; c += 32u) {
            uint4 u0 = w8[c];
            a0 = fma(float4(as_type<bfloat4>(u0.xy)), xm[c*2u], fma(float4(as_type<bfloat4>(u0.zw)), xm[c*2u+1u], a0));
        }
        float s = simd_sum((a0.x+a0.z)+(a0.y+a0.w));
        if (!lane) downPart[(ulong(m0) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m0] * s;
        return;
    }
    float acc[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint c = lane; c < 80u; c += 32u) {
        uint4 u0 = w8[c];
        float4 w0 = float4(as_type<bfloat4>(u0.xy)), w1 = float4(as_type<bfloat4>(u0.zw));
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            uint slot = uniqSlots[u * 16u + m];
            device const float4 *xm = (device const float4 *)(mid + ulong(m)*6400u + slot*640u);
            acc[m] += dot(w0, xm[c*2u]) + dot(w1, xm[c*2u+1u]);
        }
    }
    uint mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        uint slot = uniqSlots[u * 16u + m];
        float s = simd_sum(acc[m]);
        if (!lane) downPart[(ulong(m) * 10u + slot) * 2560u + r] = uniqProbs[u * 16u + m] * s;
    }
}

// Gather x[bktTok[r]] into bfloat moeAI8 (reused as bfloat buffer!) for BF16 NAX MoE prefill (M > 16).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_gather_bf16(device const float *x, device const uint *bktTok,
                        device const uint *metaOut, device bfloat *dst,
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (r >= metaOut[1]) return;
    uint tok = bktTok[r];
    device bfloat4 *d4 = (device bfloat4 *)(dst + ulong(r) * 2560u);
    if (tok != 0xFFFFFFFFu) {
        device const float4 *s4 = (device const float4 *)(x + ulong(tok) * 2560u);
        for (uint j = tid; j < 640u; j += 256u) d4[j] = bfloat4(s4[j]);
    } else {
        for (uint j = tid; j < 640u; j += 256u) d4[j] = bfloat4(bfloat(0.f));
    }
}

// Hardware 113-TFLOPS Metal 4 NAX BF16 gate+up (32x64x64) for unquantized BF16 expert layers!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_bf16_nax(device bfloat *A, device bfloat *W,
                           device const uint *tileExp, device const uint *tileBase,
                           device bfloat *out, uint2 tg [[threadgroup_position_in_grid]]) {
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 64;
    using D = dextents<int32_t, 2>;
    tensor<device bfloat, D, tensor_inline> tA(A + ulong(row0) * 2560u, D(2560, 32));
    tensor<device bfloat, D, tensor_inline> tW(W + ulong(e) * 1280u * 2560u, D(2560, 1280));
    constexpr auto desc = matmul2d_descriptor(32, 64, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice<dynamic_extent, 32>(0, 0);
    auto sW = tW.slice<dynamic_extent, 64>(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
    op.run(sA, sW, acc);
    device bfloat *dst = out + ulong(row0) * 1280u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 1280u + uint(n0 + idx[0])] = bfloat(acc[i]);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_swiglu_bf16(device const bfloat *gateUp, device const uint *bktTok,
                        device const uint *metaOut, device bfloat *dst,
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (r >= metaOut[1]) return;
    device bfloat *d = dst + ulong(r) * 640u;
    if (bktTok[r] == 0xFFFFFFFFu) {
        for (uint j = tid; j < 640u; j += 256u) d[j] = bfloat(0.f);
        return;
    }
    device const bfloat *gu = gateUp + ulong(r) * 1280u;
    for (uint j = tid; j < 640u; j += 256u) d[j] = bfloat(silu(float(gu[j])) * float(gu[j + 640u]));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_bf16_nax(device bfloat *A, device bfloat *W,
                             device const uint *tileExp, device const uint *tileBase,
                             device const float *bktProb, device bfloat *slotOut,
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_pr[32];
    uint e = tileExp[tg.y];
    if (e >= 512u) return;
    uint row0 = tileBase[tg.y];
    int n0 = int(tg.x) * 64;
    if (tid < 32u) s_pr[tid] = bktProb[row0 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using D = dextents<int32_t, 2>;
    tensor<device bfloat, D, tensor_inline> tA(A + ulong(row0) * 640u, D(640, 32));
    tensor<device bfloat, D, tensor_inline> tW(W + ulong(e) * 2560u * 640u, D(640, 2560));
    constexpr auto desc = matmul2d_descriptor(32, 64, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice<dynamic_extent, 32>(0, 0);
    auto sW = tW.slice<dynamic_extent, 64>(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
    op.run(sA, sW, acc);
    device bfloat *dst = slotOut + ulong(row0) * 2560u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        dst[ulong(idx[1]) * 2560u + uint(n0 + idx[0])] = bfloat(acc[i] * s_pr[idx[1]]);
    }
}

template [[host_name("pf_expert_up_nax8bfloat")]]   kernel void pf_expert_up_nax<bfloat2>(device int8_t*, device const float2*, device int8_t*, device const bfloat2*, device const uint*, device const uint*, device bfloat*, uint2, uint);
template [[host_name("pf_expert_up_nax8half")]]     kernel void pf_expert_up_nax<half2>(device int8_t*, device const float2*, device int8_t*, device const half2*, device const uint*, device const uint*, device bfloat*, uint2, uint);
template [[host_name("pf_expert_down_nax8bfloat")]] kernel void pf_expert_down_nax<bfloat2>(device int8_t*, device const float2*, device int8_t*, device const bfloat2*, device const uint*, device const uint*, device const float*, device bfloat*, uint2, uint);
template [[host_name("pf_expert_down_nax8half")]]   kernel void pf_expert_down_nax<half2>(device int8_t*, device const float2*, device int8_t*, device const half2*, device const uint*, device const uint*, device const float*, device bfloat*, uint2, uint);

// Generalized MoE bucketing across M <= 256 tokens (512 experts): sorts all M*10 assignments by expert ID.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_bucket(device const uint *ids, device const float *probs,
                   device uint *offsets, device uint *bktTok, device float *bktProb,
                   device uint *slotToBkt, constant uint &M,
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt[512];
    threadgroup uint off[513];
    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cnt[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = M * 10u;
    for (uint idx = tid; idx < total; idx += 256u) {
        atomic_fetch_add_explicit(&cnt[ids[idx]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        uint sum = 0u;
        for (uint e = 0u; e < 512u; ++e) {
            off[e] = sum;
            offsets[e] = sum;
            sum += atomic_load_explicit(&cnt[e], memory_order_relaxed);
            atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
        }
        off[512] = sum;
        offsets[512] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < total; idx += 256u) {
        uint e = ids[idx];
        uint k = off[e] + atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        bktTok[k] = idx / 10u;
        bktProb[k] = probs[idx];
        slotToBkt[idx] = k;
    }
}

// Bucketed expert_up for ANY M <= 256: reads each active expert's gate+up weights ONCE per 8-token sub-batch!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_bkt(device const uchar *w, device const Scale2 *sb,
                      device const uint *offsets, device const uint *bktTok,
                      device const float *x, device float *mid, ROW) {
    uint e = row / 640u, r = row % 640u;
    if (e >= 512u) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    ulong row_g = ulong(e) * 1280u + r, row_u = row_g + 640u;
    device const float4 *x4 = (device const float4 *)x;
    for (uint b = start; b < end; b += 8u) {
        uint n = min(8u, end - b);
        uint toks[8];
        for (uint t = 0u; t < n; ++t) toks[t] = bktTok[b + t];
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        if constexpr (Bits == 8) {
            device const uint4 *wg16 = (device const uint4 *)(w + row_g * 2560u);
            device const uint4 *wu16 = (device const uint4 *)(w + row_u * 2560u);
            device const Scale2 *sbg = sb + row_g * 40u, *sbu = sb + row_u * 40u;
            for (uint it = 0u; it < 5u; ++it) {
                uint c = it * 32u + lane, g = c >> 2, xb = c << 2;
                uint4 wg = wg16[c], wu = wu16[c];
                float2 pg = float2(sbg[g]), pu = float2(sbu[g]);
                for (uint t = 0u; t < n; ++t) {
                    device const float4 *xm = x4 + ulong(toks[t]) * 640u + xb;
                    float4 xf0 = xm[0], xf1 = xm[1], xf2 = xm[2], xf3 = xm[3];
                    float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                    float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
                    float dg = q8_dot4(wg.x, xf0) + q8_dot4(wg.y, xf1) + q8_dot4(wg.z, xf2) + q8_dot4(wg.w, xf3);
                    float du = q8_dot4(wu.x, xf0) + q8_dot4(wu.y, xf1) + q8_dot4(wu.z, xf2) + q8_dot4(wu.w, xf3);
                    ag[t] = fma(dg, pg.x, fma(xsum, pg.y, ag[t]));
                    au[t] = fma(du, pu.x, fma(xsum, pu.y, au[t]));
                }
            }
        } else {
            ulong base_g = row_g * 2560u, base_u = row_u * 2560u;
            for (uint col = 4u * lane; col < 2560u; col += 128u) {
                ulong og = ((base_g + col) >> 2) * 3u, ou = ((base_u + col) >> 2) * 3u;
                uint vg = uint(w[og]) | (uint(w[og+1u]) << 8) | (uint(w[og+2u]) << 16);
                uint vu = uint(w[ou]) | (uint(w[ou+1u]) << 8) | (uint(w[ou+2u]) << 16);
                float2 pg = float2(sb[(base_g + col) >> 6]), pu = float2(sb[(base_u + col) >> 6]);
                float4 gv = float4(uint4(vg, vg>>6, vg>>12, vg>>18) & 63u) * pg.x + pg.y;
                float4 uv = float4(uint4(vu, vu>>6, vu>>12, vu>>18) & 63u) * pu.x + pu.y;
                for (uint t = 0u; t < n; ++t) {
                    float4 xv = x4[ulong(toks[t]) * 640u + (col >> 2)];
                    ag[t] += dot(gv, xv); au[t] += dot(uv, xv);
                }
            }
        }
        for (uint t = 0u; t < n; ++t) {
            float gv = simd_sum(ag[t]), uv = simd_sum(au[t]);
            if (!lane) mid[ulong(b + t) * 640u + r] = silu(gv) * uv;
        }
    }
}

// Bucketed expert_down for ANY M <= 256: reads each active expert's down_proj ONCE per 8-token sub-batch!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_expert_down_bkt(device const uchar *w, device const Scale2 *sb,
                        device const uint *offsets, device const float *bktProb,
                        device const float *mid, device float *slotOut, ROW) {
    uint e = row / 2560u, r = row % 2560u;
    if (e >= 512u) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    for (uint b = start; b < end; b += 8u) {
        uint n = min(8u, end - b);
        float acc[8] = {0,0,0,0,0,0,0,0};
        if constexpr (Bits == 8) {
            ulong erow = ulong(e) * 2560u + r;
            device const uint4 *w16 = (device const uint4 *)(w + erow * 640u);
            device const Scale2 *sbp = sb + erow * 10u;
            uint c0 = lane, g0 = c0 >> 2, xb0 = c0 << 2;
            uint4 wv0 = w16[c0]; float2 sc0 = float2(sbp[g0]);
            for (uint t = 0u; t < n; ++t) {
                device const float4 *xm = (device const float4 *)(mid + ulong(b + t) * 640u);
                float4 xf0 = xm[xb0], xf1 = xm[xb0+1u], xf2 = xm[xb0+2u], xf3 = xm[xb0+3u];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                acc[t] = fma(q8_dot4(wv0.x,xf0)+q8_dot4(wv0.y,xf1)+q8_dot4(wv0.z,xf2)+q8_dot4(wv0.w,xf3),
                             sc0.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc0.y);
            }
            if (lane < 8u) {
                uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
                uint4 wv1 = w16[c1]; float2 sc1 = float2(sbp[g1]);
                for (uint t = 0u; t < n; ++t) {
                    device const float4 *xm = (device const float4 *)(mid + ulong(b + t) * 640u);
                    float4 xf0 = xm[xb1], xf1 = xm[xb1+1u], xf2 = xm[xb1+2u], xf3 = xm[xb1+3u];
                    float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                    acc[t] = fma(q8_dot4(wv1.x,xf0)+q8_dot4(wv1.y,xf1)+q8_dot4(wv1.z,xf2)+q8_dot4(wv1.w,xf3),
                                 sc1.x, fma((xs4.x+xs4.z)+(xs4.y+xs4.w), sc1.y, acc[t]));
                }
            }
        } else {
            ulong base = (ulong(e) * 2560u + r) * 640u;
            for (uint col = 4u * lane; col < 640u; col += 128u) {
                ulong off = ((base + col) >> 2) * 3u;
                uint v = uint(w[off]) | (uint(w[off+1u]) << 8) | (uint(w[off+2u]) << 16);
                float2 sc = float2(sb[(base + col) >> 6]);
                float4 wv = float4(uint4(v, v>>6, v>>12, v>>18) & 63u) * sc.x + sc.y;
                for (uint t = 0u; t < n; ++t) {
                    device const float4 *xm = (device const float4 *)(mid + ulong(b + t) * 640u);
                    acc[t] += dot(wv, xm[col >> 2]);
                }
            }
        }
        for (uint t = 0u; t < n; ++t) {
            float s = simd_sum(acc[t]);
            if (!lane) slotOut[ulong(b + t) * 2560u + r] = bktProb[b + t] * s;
        }
    }
}

// Gather 10 bucketed bfloat expert outputs + gated shared expert into moe[M, 2560] (for fused inject into next layer's HC norm!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_scatter_only(device const bfloat *slotOut, device const uint *slotToBkt,
                         device const float *sharedGate, device float *moe,
                         constant uint &M, IDX) {
    if (i >= M * 2560u) return;
    uint m = i / 2560u, r = i % 2560u;
    float sum = moe[i] * logistic(sharedGate[m]);
    device const uint *map = slotToBkt + m * 10u;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 10u; ++s) {
        sum += float(slotOut[ulong(map[s]) * 2560u + r]);
    }
    moe[i] = sum;
}

// Gather 10 bucketed bfloat expert outputs per token + gated shared expert + 4-stream inject (M*2560 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_moe_scatter_inject(device const bfloat *slotOut, device const uint *slotToBkt,
                           device const float *sharedGate, device const float *moe,
                           device float *h, device const float *inj, constant uint &M, IDX) {
    if (i >= M * 2560u) return;
    uint m = i / 2560u, r = i % 2560u;
    float sum = moe[i] * logistic(sharedGate[m]);
    uint sb = m * 10u;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 10u; ++s) sum += float(slotOut[ulong(slotToBkt[sb + s]) * 2560u + r]);
    device float *hm = h + ulong(m) * 10240u;
    device const float *im = inj + m * 4u;
    hm[r]         += sum * (2.f * logistic(im[0] * 0.25f));
    hm[2560u + r] += sum * (2.f * logistic(im[1] * 0.25f));
    hm[5120u + r] += sum * (2.f * logistic(im[2] * 0.25f));
    hm[7680u + r] += sum * (2.f * logistic(im[3] * 0.25f));
}

#define PF_UPB(B, T, N) template [[host_name("pf_expert_up_bkt" #B N)]] kernel void pf_expert_up_bkt<B,T>( \
    device const uchar *, device const T *, device const uint *, device const uint *, \
    device const float *, device float *, uint, uint);
#define PF_DNB(B, T, N) template [[host_name("pf_expert_down_bkt" #B N)]] kernel void pf_expert_down_bkt<B,T>( \
    device const uchar *, device const T *, device const uint *, device const float *, \
    device const float *, device float *, uint, uint);
PF_UPB(6, bfloat2, "bfloat")
PF_DNB(6, bfloat2, "bfloat")
PF_UPB(8, bfloat2, "bfloat")
PF_DNB(8, bfloat2, "bfloat")
PF_UPB(8, half2, "half")
PF_DNB(8, half2, "half")

#define PF_DNP(B, T, N) template [[host_name("pf_expert_down_par" #B N)]] kernel void pf_expert_down_par<B,T>( \
    device const uchar *, device const T *, device const uint *, device const uint *, device const uint *, \
    device const float *, device const float *, device float *, uint, uint);
PF_DNP(6, bfloat2, "bfloat")
PF_DNP(8, bfloat2, "bfloat")
PF_DNP(8, half2, "half")

#define PF_UPG(B, T, N) template [[host_name("pf_expert_up_grp" #B N)]] kernel void pf_expert_up_grp<B,T>( \
    device const uchar *, device const T *, device const uint *, device const uint *, device const uint *, \
    device const float *, device float *, uint, uint);
#define PF_DNG(B, T, N) template [[host_name("pf_expert_down_grp" #B N)]] kernel void pf_expert_down_grp<B,T>( \
    device const uchar *, device const T *, device const uint *, device const uint *, device const uint *, \
    device const float *, device const uint *, device const float *, device const float *, device float *, \
    device float *, device const float *, constant uint &, uint, uint);
PF_UPG(6, bfloat2, "bfloat")
PF_DNG(6, bfloat2, "bfloat")
PF_UPG(8, bfloat2, "bfloat")
PF_DNG(8, bfloat2, "bfloat")
PF_UPG(8, half2, "half")
PF_DNG(8, half2, "half")

// Batched HC norm: 4*M TGs x 256 threads.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_norm(device const float *h, device const bfloat *w, device float *out,
                uint idx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    uint s = idx & 3u;
    device const float4 *h4 = (device const float4 *)(h + ulong(idx) * 2560u);
    device const bfloat4 *w4 = (device const bfloat4 *)(w + s * 2560u);
    device float4 *o4 = (device float4 *)(out + ulong(idx) * 2560u);
    float acc = 0.f;
    for (uint j = tid; j < 640u; j += 256u) { float4 v = h4[j]; acc += dot(v, v); }
    acc = simd_sum(acc);
    if (!lane) sg_sum[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8u ? sg_sum[lane] : 0.f) / 2560.f + 1e-6f);
    for (uint j = tid; j < 640u; j += 256u) o4[j] = h4[j] * inv * (1.f + float4(w4[j]));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_act(device float *a, constant uint &n, IDX) {
    if (i < n) a[i] = silu(a[i] * 0.25f);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_hc_mix(device const float *norm, device const float *gate, device float *x,
               constant uint &M, IDX) {
    if (i >= M * 2560u) return;
    uint m = i / 2560u, d = i % 2560u;
    ulong base = ulong(m) * 10240u + d;
    float s = 0.f;
    for (uint k = 0u; k < 4u; ++k) s += norm[base + k * 2560u] * logistic(gate[base + k * 2560u]);
    x[i] = 0.25f * s;
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_inject(device float *h, device const float *y, device const float *g,
               constant uint &M, IDX) {
    if (i >= M * 10240u) return;
    uint m = i / 10240u, r = i % 10240u;
    h[i] += y[m * 2560u + (r % 2560u)] * (2.f * logistic(g[m * 4u + (r / 2560u)] * 0.25f));
}

// Batched PLE gate: 4*M TGs x 256 threads.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_ple_gate(device const float *key, device const float *query,
                 device const float *value, device float *gated,
                 uint idx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    uint m = idx >> 2;
    device const float4 *k4 = (device const float4 *)(key + ulong(idx) * 2560u);
    device const float4 *q4 = (device const float4 *)(query + ulong(idx) * 2560u);
    device const float4 *v4 = (device const float4 *)(value + ulong(m) * 2560u);
    device float4 *g4 = (device float4 *)(gated + ulong(idx) * 2560u);
    float s = 0.f;
    for (uint j = tid; j < 640u; j += 256u) s += dot(k4[j], q4[j]);
    s = simd_sum(s);
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = simd_sum(lane < 8u ? sg_sum[lane] : 0.f) * rsqrt(2560.f);
    float gate = logistic(sign(v) * sqrt(max(abs(v), 1e-6f)));
    for (uint j = tid; j < 640u; j += 256u) g4[j] = gate * v4[j];
}

// Sequential dilated conv over M tokens per channel (10240 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_ple_add(device float *h, device const float *gated, device const float *norm,
                device const bfloat *w, device float *ring, constant uint2 &pm, IDX) {
    if (i >= 10240u) return;
    float w0 = float(w[4*i]), w1 = float(w[4*i+1]), w2 = float(w[4*i+2]), w3 = float(w[4*i+3]);
    uint pos0 = pm.x, M = pm.y;
    for (uint t = 0u; t < M; ++t) {
        uint pos = pos0 + t;
        uint slot = (pos % 9u) * 10240u + i;
        float cur = norm[ulong(t) * 10240u + i];
        float v = ring[slot] * w0 + ring[((pos + 3u) % 9u) * 10240u + i] * w1
                + ring[((pos + 6u) % 9u) * 10240u + i] * w2 + cur * w3;
        ring[slot] = cur;
        h[ulong(t) * 10240u + i] += gated[ulong(t) * 10240u + i] + silu(v);
    }
}

// In-register causal conv1d across M tokens (reads qkv_in, writes qkv_out; in-place safe).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_conv(device const float *qkv_in, device float *qkv_out, device float *history,
             device const bfloat *w, constant uint &M, IDX) {
    if (i >= 10240u) return;
    uint j = i * 3u;
    float a = history[j], b = history[j+1u], c = history[j+2u];
    float w0 = float(w[4*i]), w1 = float(w[4*i+1]), w2 = float(w[4*i+2]), w3 = float(w[4*i+3]);
    for (uint t = 0u; t < M; ++t) {
        float d = qkv_in[ulong(t) * 10240u + i];
        qkv_out[ulong(t) * 10240u + i] = silu(a * w0 + b * w1 + c * w2 + d * w3);
        a = b; b = c; c = d;
    }
    history[j] = a; history[j+1u] = b; history[j+2u] = c;
}

// Pre-normalize Q & K (16 heads each) and precompute decay & beta (48 heads) ONCE per token (saves 128x redundant work!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_delta_prep(device float *qkv, device float *a, device float *b,
                   device const bfloat *alog, device const bfloat *bias,
                   constant uint &M, ROW) {
    // 32 SIMD groups per token (0..15 = Q heads, 16..31 = K heads); lane 0..15 on row%32==0 also computes decay/beta for 48 heads!
    if (row >= M * 32u) return;
    uint t = row >> 5, sub = row & 31u;
    device float4 *base = (device float4 *)(qkv + ulong(t) * 10240u + ulong(sub) * 128u);
    float4 v = base[lane];
    float inv = rsqrt(simd_sum(dot(v, v)) + 1e-6f);
    if (sub < 16u) inv *= rsqrt(128.f);
    base[lane] = v * inv;
    if (sub == 0u) {
        // Compute decay in-place into a[t*48+h] and beta in-place into b[t*48+h] across 32 lanes (2 passes for 48 heads)
        for (uint h = lane; h < 48u; h += 32u) {
            float tv = a[t * 48u + h] + float(bias[h]);
            float sp = tv < -10.f ? exp(tv) : max(tv, 0.f) + log(1.f + exp(-abs(tv)));
            a[t * 48u + h] = exp(-exp(float(alog[h])) * sp);
            b[t * 48u + h] = logistic(b[t * 48u + h]);
        }
    }
}

// The convolution history is the last three rows of [old history; accepted raw QKV].
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_conv_prefix(device const float *raw, device const float *oldHistory,
                    device float *history, constant uint &accepted, IDX) {
    if (i >= 10240u) return;
    for (uint j = 0; j < 3u; ++j) {
        uint t = accepted + j;
        history[3u*i+j] = t < 3u ? oldHistory[3u*i+t] : raw[(t-3u)*10240u+i];
    }
}

// Four V channels per SIMD. Prefix replay reuses normalized K/V and skips the Q projection.
template <bool Emit>
inline void delta_scan(device const float *qkv, device const float *decayBuf, device const float *betaBuf,
                       device const float *initial, device float *state, device float *y,
                       uint M, uint gid, uint lane) {
    if (row >= 1536u) return; // 48 heads * (128 / 4) = 1536 SIMD groups
    uint head = row >> 5, v0 = (row & 31u) * 4u;
    uint r0 = head * 128u + v0;
    uint j4 = ((head / 3u) * 128u + lane * 4u) >> 2;
    device float4 *st = (device float4 *)state;
    device const float4 *src = (device const float4 *)initial;
    float4 s0 = src[ulong(r0) * 32u + lane];
    float4 s1 = src[ulong(r0 + 1u) * 32u + lane];
    float4 s2 = src[ulong(r0 + 2u) * 32u + lane];
    float4 s3 = src[ulong(r0 + 3u) * 32u + lane];
    for (uint t = 0u; t < M; ++t) {
        device const float *qt = qkv + ulong(t) * 10240u;
        float4 k = ((device const float4 *)(qt + 2048u))[j4];
        float dec = decayBuf[t * 48u + head];
        float bet = betaBuf[t * 48u + head];
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float4 vv = ((device const float4 *)(qt + 4096u))[r0 >> 2];
        float d0 = (vv.x - simd_sum(dot(k, s0))) * bet;
        float d1 = (vv.y - simd_sum(dot(k, s1))) * bet;
        float d2 = (vv.z - simd_sum(dot(k, s2))) * bet;
        float d3 = (vv.w - simd_sum(dot(k, s3))) * bet;
        s0 = fma(k, d0, s0); s1 = fma(k, d1, s1); s2 = fma(k, d2, s2); s3 = fma(k, d3, s3);
        if constexpr (Emit) {
            float4 q = ((device const float4 *)qt)[j4];
            float o0 = simd_sum(dot(q, s0)), o1 = simd_sum(dot(q, s1));
            float o2 = simd_sum(dot(q, s2)), o3 = simd_sum(dot(q, s3));
            if (!lane) ((device float4 *)(y + ulong(t) * 6144u))[r0 >> 2] = float4(o0, o1, o2, o3);
        }
    }
    st[ulong(r0) * 32u + lane] = s0;
    st[ulong(r0 + 1u) * 32u + lane] = s1;
    st[ulong(r0 + 2u) * 32u + lane] = s2;
    st[ulong(r0 + 3u) * 32u + lane] = s3;
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_delta(device const float *qkv, device const float *decayBuf, device const float *betaBuf,
              device float *state, device float *y, constant uint &M, ROW) {
    delta_scan<true>(qkv, decayBuf, betaBuf, state, state, y, M, gid, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_delta_prefix(device const float *qkv, device const float *decay, device const float *beta,
                     device const float *snapshot, device float *state, constant uint &accepted, ROW) {
    delta_scan<false>(qkv, decay, beta, snapshot, state, nullptr, accepted, gid, lane);
}

// === CHUNKED WY-REPRESENTATION GATED DELTANET (C=64, Fused Parallel Conv1d + 113-TFLOPS Half-NAX + FP32 State!) ===
// Step 1a: Fused parallel 4-tap causal conv1d + SiLU + Q/K L2-norm + head-major half Q/K/V + log-decay/beta!
// Eliminates serial 2048-step pf_conv (26.3 ms) + 80 MB qkv writeback! Grid: (Mpad64*80+7)/8 TGs x 256.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_conv_wy_norm(device const float *qkv, device const float *history, device const bfloat *cw,
                     device const float *a, device float *b,
                     device const bfloat *alog, device const bfloat *bias,
                     device half *wyQ, device half *wyK, device half *wyV, device float *wyG,
                     constant uint2 &mp, ROW) { // {M, Mpad64}
    uint M = mp.x, Mpad = mp.y;
    if (row >= Mpad * 80u) return;
    uint t = row / 80u, sub = row % 80u;
    if (t >= M) {
        if (sub < 16u) ((device half4 *)(wyQ + (ulong(sub) * Mpad + t) * 128u))[lane] = half4(0.h);
        else if (sub < 32u) ((device half4 *)(wyK + (ulong(sub - 16u) * Mpad + t) * 128u))[lane] = half4(0.h);
        else ((device half4 *)(wyV + (ulong(sub - 32u) * Mpad + t) * 128u))[lane] = half4(0.h);
        if (sub == 0u) {
            for (uint h = lane; h < 48u; h += 32u) { wyG[t * 48u + h] = 0.f; b[t * 48u + h] = 0.f; }
        }
        return;
    }
    uint ch0 = sub * 128u + lane * 4u;
    float4 t0, t1, t2, t3;
    if (t >= 3u) {
        t0 = ((device const float4 *)(qkv + ulong(t - 3u) * 10240u + ch0))[0];
        t1 = ((device const float4 *)(qkv + ulong(t - 2u) * 10240u + ch0))[0];
        t2 = ((device const float4 *)(qkv + ulong(t - 1u) * 10240u + ch0))[0];
        t3 = ((device const float4 *)(qkv + ulong(t)      * 10240u + ch0))[0];
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint c = ch0 + j;
            t0[j] = history[c * 3u + t];
            t1[j] = (t < 2u) ? history[c * 3u + t + 1u] : qkv[c];
            t2[j] = (t == 0u) ? history[c * 3u + 2u] : qkv[ulong(t - 1u) * 10240u + c];
            t3[j] = qkv[ulong(t) * 10240u + c];
        }
    }
    device const bfloat4 *w4 = (device const bfloat4 *)(cw + ch0 * 4u);
    float4 w0 = float4(w4[0]), w1 = float4(w4[1]), w2 = float4(w4[2]), w3 = float4(w4[3]);
    float4 v;
    v.x = silu(fma(t0.x, w0.x, fma(t1.x, w0.y, fma(t2.x, w0.z, t3.x * w0.w))));
    v.y = silu(fma(t0.y, w1.x, fma(t1.y, w1.y, fma(t2.y, w1.z, t3.y * w1.w))));
    v.z = silu(fma(t0.z, w2.x, fma(t1.z, w2.y, fma(t2.z, w2.z, t3.z * w2.w))));
    v.w = silu(fma(t0.w, w3.x, fma(t1.w, w3.y, fma(t2.w, w3.z, t3.w * w3.w))));
    if (sub < 32u) {
        float inv = rsqrt(simd_sum(dot(v, v)) + 1e-6f);
        if (sub < 16u) {
            inv *= rsqrt(128.f);
            ((device half4 *)(wyQ + (ulong(sub) * Mpad + t) * 128u))[lane] = half4(v * inv);
        } else {
            ((device half4 *)(wyK + (ulong(sub - 16u) * Mpad + t) * 128u))[lane] = half4(v * inv);
        }
        if (sub == 0u) {
            for (uint h = lane; h < 48u; h += 32u) {
                float tv = a[t * 48u + h] + float(bias[h]);
                float sp = tv < -10.f ? exp(tv) : max(tv, 0.f) + log(1.f + exp(-abs(tv)));
                wyG[t * 48u + h] = -exp(float(alog[h])) * sp;
                b[t * 48u + h] = logistic(b[t * 48u + h]);
            }
        }
    } else {
        uint h = sub - 32u;
        ((device half4 *)(wyV + (ulong(h) * Mpad + t) * 128u))[lane] = half4(v);
    }
}

// Step 1b: Save last 3 pre-conv qkv rows into conv1d history (runs concurrently with pf_delta_wy_prep!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_conv_save_hist(device const float *qkv, device float *history, constant uint &M, IDX) {
    if (i >= 10240u) return;
    history[i * 3u + 0u] = qkv[ulong(M - 3u) * 10240u + i];
    history[i * 3u + 1u] = qkv[ulong(M - 2u) * 10240u + i];
    history[i * 3u + 2u] = qkv[ulong(M - 1u) * 10240u + i];
}

// Step 1c: Deduplicated GQA-16 KK^T and QK^T (Grid: (nChunks, 16) = 512 TGs x 128 threads, 0 KB SRAM!).
// Avoids 3x redundant KK^T & QK^T NAX GEMMs across the 48 V heads!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_delta_wy_qk(device half *wyQ, device half *wyK,
                    device half *wyKK, device half *wyQK,
                    constant uint2 &mp, // {M, Mpad64}
                    uint2 tg [[threadgroup_position_in_grid]]) {
    uint Mpad = mp.y, nChunks = Mpad >> 6;
    uint c = tg.x, qh = tg.y, t0 = c * 64u;
    using D = dextents<int32_t, 2>;
    tensor<device half, D, tensor_inline> tK(wyK + (ulong(qh) * Mpad + t0) * 128u, D(128, 64));
    tensor<device half, D, tensor_inline> tQ(wyQ + (ulong(qh) * Mpad + t0) * 128u, D(128, 64));
    constexpr auto d64x64x128 = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d64x64x128, execution_simdgroups<4>> opDot;
    auto kk = opDot.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    opDot.run(tK, tK, kk);
    device half *kkDst = wyKK + (ulong(qh) * nChunks + c) * 4096u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < kk.get_capacity(); ++i) if (kk.is_valid_element(i)) {
        auto idx = kk.get_multidimensional_index(i);
        kkDst[uint(idx[1]) * 64u + uint(idx[0])] = half(kk[i]);
    }
    auto qk = opDot.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    opDot.run(tQ, tK, qk);
    device half *qkDst = wyQK + (ulong(qh) * nChunks + c) * 4096u;
    #pragma clang loop unroll(full)
    for (int i = 0; i < qk.get_capacity(); ++i) if (qk.is_valid_element(i)) {
        auto idx = qk.get_multidimensional_index(i);
        qkDst[uint(idx[1]) * 64u + uint(idx[0])] = half(qk[i]);
    }
}

// Step 2: Per-chunk WY factorization (Grid: (nChunks, 48) TGs x 128 threads, reads deduplicated wyKK/wyQK!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_delta_wy_prep(device half *wyKK, device half *wyQK, device half *wyK, device half *wyV,
                      device const float *wyG, device const float *betaBuf,
                      device half *wyW, device half *wyU, device half *wyM,
                      device float *wyGamma, device float *wyChunkDec,
                      constant uint2 &mp, // {M, Mpad64}
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_T[64 * 64];  // 16 KB exact FP32
    threadgroup half  s_Th[64 * 64]; //  8 KB half NAX operand
    threadgroup float s_gam[64], s_bet[64];
    uint M = mp.x, Mpad = mp.y, nChunks = Mpad >> 6;
    uint c = tg.x, h = tg.y, qh = h / 3u;
    uint t0 = c * 64u;
    uint len = (t0 < M) ? min(64u, M - t0) : 0u;
    if (!tid) {
        float acc = 0.f;
        for (uint i = 0u; i < 64u; ++i) {
            if (i < len) {
                acc += wyG[(t0 + i) * 48u + h];
                s_gam[i] = acc;
                s_bet[i] = betaBuf[(t0 + i) * 48u + h];
            } else {
                s_gam[i] = acc;
                s_bet[i] = 0.f;
            }
            wyGamma[ulong(h) * Mpad + t0 + i] = s_gam[i];
        }
        wyChunkDec[h * nChunks + c] = exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Load precomputed KK^T -> strictly lower-triangular L in FP32 s_T, and precomputed QK^T -> causal wyM!
    device const half *kkSrc = wyKK + (ulong(qh) * nChunks + c) * 4096u;
    device const half *qkSrc = wyQK + (ulong(qh) * nChunks + c) * 4096u;
    device half *mDst = wyM + (ulong(h) * nChunks + c) * 4096u;
    for (uint e = tid; e < 4096u; e += 128u) {
        uint r = e >> 6, col = e & 63u;
        float dec = (r < len && col <= r) ? exp(s_gam[r] - s_gam[col]) : 0.f;
        s_T[e] = (r < len && col < r) ? (s_bet[r] * dec * float(kkSrc[e])) : 0.f;
        mDst[e] = (r < len && col <= r) ? half(dec * float(qkSrc[e])) : half(0.h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact FP32 64x64 unit lower-triangular inversion T = (I + L)^{-1} via 3-level block recursion!
    //    Replaces 128 serial barriers with 7 parallel barriers (0 barriers for the four 16x16 diagonal blocks!).
    //    Level 1: Each of the 4 SIMD groups inverts its 16x16 diagonal block D_sg in parallel.
    {
        uint sg = tid >> 5, lane = tid & 31u;
        uint b0 = sg * 16u;
        for (uint r = 1u; r < 16u; ++r) {
            uint gr = b0 + r;
            float lrc = (lane < r) ? s_T[gr * 64u + (b0 + lane)] : 0.f;
            float acc = -lrc;
            for (uint k = 1u; k < r; ++k) {
                float lrk = simd_shuffle(lrc, k);
                if (lane < k) acc = fma(-lrk, s_T[(b0 + k) * 64u + (b0 + lane)], acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < r) s_T[gr * 64u + (b0 + lane)] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane < 16u) s_T[(b0 + lane) * 64u + (b0 + lane)] = ((b0 + lane) < len) ? 1.f : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    //    Level 2: Merge into two 32x32 inverses: T_10 = -D1^{-1} L_10 D0^{-1} and T_32 = -D3^{-1} L_32 D2^{-1}
    {
        uint halfId = tid >> 6, lt = tid & 63u; // 64 threads per 16x16 block = 4 entries/thread
        uint rBase = halfId * 32u + 16u, cBase = halfId * 32u;
        float tmp[4];
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint idx = lt + u * 64u;
            uint r = idx >> 4, col = idx & 15u;
            float acc = 0.f;
            for (uint k = col; k < 16u; ++k) acc = fma(s_T[(rBase + r) * 64u + (cBase + k)], s_T[(cBase + k) * 64u + (cBase + col)], acc);
            tmp[u] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint idx = lt + u * 64u;
            s_T[(rBase + (idx >> 4)) * 64u + (cBase + (idx & 15u))] = tmp[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint idx = lt + u * 64u;
            uint r = idx >> 4, col = idx & 15u;
            float acc = 0.f;
            for (uint k = 0u; k <= r; ++k) acc = fma(s_T[(rBase + r) * 64u + (rBase + k)], s_T[(rBase + k) * 64u + (cBase + col)], acc);
            tmp[u] = -acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint idx = lt + u * 64u;
            s_T[(rBase + (idx >> 4)) * 64u + (cBase + (idx & 15u))] = tmp[u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    //    Level 3: Merge 32x32 bottom-left block: T_bot = -B^{-1} L_bot A^{-1} (1024 entries / 128 threads = 8/thread)
    {
        float tmp[8];
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) {
            uint idx = tid + u * 128u;
            uint r = idx >> 5, col = idx & 31u;
            float acc = 0.f;
            for (uint k = col; k < 32u; ++k) acc = fma(s_T[(32u + r) * 64u + k], s_T[k * 64u + col], acc);
            tmp[u] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) {
            uint idx = tid + u * 128u;
            s_T[(32u + (idx >> 5)) * 64u + (idx & 31u)] = tmp[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) {
            uint idx = tid + u * 128u;
            uint r = idx >> 5, col = idx & 31u;
            float acc = 0.f;
            for (uint k = 0u; k <= r; ++k) acc = fma(s_T[(32u + r) * 64u + (32u + k)], s_T[(32u + k) * 64u + col], acc);
            tmp[u] = -acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) {
            uint idx = tid + u * 128u;
            s_T[(32u + (idx >> 5)) * 64u + (idx & 31u)] = tmp[u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Scale columns of s_T by beta into s_Th -> wyU = (T * diag(beta)) @ V (half NAX -> half!)
    using D = dextents<int32_t, 2>;
    tensor<device half, D, tensor_inline> tK(wyK + (ulong(qh) * Mpad + t0) * 128u, D(128, 64));
    tensor<device half, D, tensor_inline> tV(wyV + (ulong(h)  * Mpad + t0) * 128u, D(128, 64));
    auto tTh = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(s_Th, extents<int32_t, 64, 64>());
    for (uint e = tid; e < 4096u; e += 128u) {
        float v = s_T[e] * s_bet[e & 63u];
        s_T[e] = v;
        s_Th[e] = half(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto d64x64x64 = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d64x64x64, execution_simdgroups<4>> opMul;
    device half *uDst = wyU + (ulong(h) * Mpad + t0) * 128u;
    for (int d0 = 0; d0 < 128; d0 += 64) {
        auto sV = tV.slice<64, 64>(d0, 0);
        auto res = opMul.get_destination_cooperative_tensor<decltype(tTh), decltype(sV), float>();
        opMul.run(tTh, sV, res);
        #pragma clang loop unroll(full)
        for (int i = 0; i < res.get_capacity(); ++i) if (res.is_valid_element(i)) {
            auto idx = res.get_multidimensional_index(i);
            uDst[uint(idx[1]) * 128u + uint(d0 + idx[0])] = half(res[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Further scale columns by exp(gam) into s_Th -> wyW = (T * diag(beta * exp(gam))) @ K (half NAX!)
    for (uint e = tid; e < 4096u; e += 128u) s_Th[e] = half(s_T[e] * exp(s_gam[e & 63u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half *wDst = wyW + (ulong(h) * Mpad + t0) * 128u;
    for (int d0 = 0; d0 < 128; d0 += 64) {
        auto sK = tK.slice<64, 64>(d0, 0);
        auto res = opMul.get_destination_cooperative_tensor<decltype(tTh), decltype(sK), float>();
        opMul.run(tTh, sK, res);
        #pragma clang loop unroll(full)
        for (int i = 0; i < res.get_capacity(); ++i) if (res.is_valid_element(i)) {
            auto idx = res.get_multidimensional_index(i);
            wDst[uint(idx[1]) * 128u + uint(d0 + idx[0])] = half(res[i]);
        }
    }
}

// Step 3: Inter-chunk recurrence (Grid: (8, 48) = 384 TGs x 128 threads, ONLY 14.25 KB SRAM -> 2x occupancy!, 113-TFLOPS Half-NAX + FP32 State!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_delta_wy_recur(device half *wyQ, device half *wyK, device half *wyW, device half *wyU,
                       device half *wyM, device const float *wyGamma, device const float *wyChunkDec,
                       device float *state, device float *y, constant uint2 &mp,
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_H[128 * 16];  // 8 KB EXACT FP32 state accumulation!
    threadgroup half  s_Hh[128 * 16]; // 4 KB half NAX mirror!
    threadgroup half  s_U[64 * 16];   // 2 KB half NAX U!
    threadgroup float s_gam[64];
    uint M = mp.x, Mpad = mp.y, nChunks = Mpad >> 6;
    uint v0 = tg.x * 16u, h = tg.y, qh = h / 3u;

    for (uint e = tid; e < 2048u; e += 128u) {
        uint k = e >> 4, dv = e & 15u;
        float v = state[(ulong(h) * 128u + v0 + dv) * 128u + k];
        s_H[e] = v;
        s_Hh[e] = half(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using D = dextents<int32_t, 2>;
    auto tHh = tensor<threadgroup half, extents<int32_t, 16, 128>, tensor_inline>(s_Hh, extents<int32_t, 16, 128>());
    auto tU  = tensor<threadgroup half, extents<int32_t, 16, 64>,  tensor_inline>(s_U,  extents<int32_t, 16, 64>());
    constexpr auto d64x16x128 = matmul2d_descriptor(64, 16, 128, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d64x16x64  = matmul2d_descriptor(64, 16, 64,  false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d128x16x64 = matmul2d_descriptor(128, 16, 64, true,  false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d64x16x128, execution_simdgroups<4>> opXH;
    matmul2d<d64x16x64,  execution_simdgroups<4>> opMU;
    matmul2d<d128x16x64, execution_simdgroups<4>> opKU;

    for (uint c = 0u; c < nChunks; ++c) {
        uint t0 = c * 64u;
        uint len = min(64u, M - t0);
        if (tid < 64u) s_gam[tid] = wyGamma[ulong(h) * Mpad + t0 + tid];
        float cDec = wyChunkDec[h * nChunks + c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gLast = s_gam[len - 1u];

        tensor<device half, D, tensor_inline> tW(wyW + (ulong(h)  * Mpad + t0) * 128u, D(128, 64));
        tensor<device half, D, tensor_inline> tQ(wyQ + (ulong(qh) * Mpad + t0) * 128u, D(128, 64));
        tensor<device half, D, tensor_inline> tK(wyK + (ulong(qh) * Mpad + t0) * 128u, D(128, 64));
        tensor<device half, D, tensor_inline> tM(wyM + (ulong(h)  * nChunks + c) * 4096u, D(64, 64));

        // 1. s_U = half(wyU - wyW @ s_Hh)
        auto wh = opXH.get_destination_cooperative_tensor<decltype(tW), decltype(tHh), float>();
        opXH.run(tW, tHh, wh);
        device const half *uSrc = wyU + (ulong(h) * Mpad + t0) * 128u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < wh.get_capacity(); ++i) if (wh.is_valid_element(i)) {
            auto idx = wh.get_multidimensional_index(i);
            uint r = idx[1], dv = idx[0];
            s_U[r * 16u + dv] = (r < len) ? half(float(uSrc[r * 128u + v0 + dv]) - wh[i]) : half(0.h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Output O = diag(exp(gam)) * (wyQ @ s_Hh) + wyM @ s_U
        auto qh_res = opXH.get_destination_cooperative_tensor<decltype(tQ), decltype(tHh), float>();
        opXH.run(tQ, tHh, qh_res);
        #pragma clang loop unroll(full)
        for (int i = 0; i < qh_res.get_capacity(); ++i) if (qh_res.is_valid_element(i)) {
            auto idx = qh_res.get_multidimensional_index(i);
            uint r = idx[1], dv = idx[0];
            if (r < len) y[ulong(t0 + r) * 6144u + h * 128u + v0 + dv] = exp(s_gam[r]) * qh_res[i];
        }
        threadgroup_barrier(mem_flags::mem_device);
        auto mu_res = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tU), float>();
        opMU.run(tM, tU, mu_res);
        #pragma clang loop unroll(full)
        for (int i = 0; i < mu_res.get_capacity(); ++i) if (mu_res.is_valid_element(i)) {
            auto idx = mu_res.get_multidimensional_index(i);
            uint r = idx[1], dv = idx[0];
            if (r < len) y[ulong(t0 + r) * 6144u + h * 128u + v0 + dv] += mu_res[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Scale s_U by exp(gLast - gam[r]) in-place, then FP32 s_H = cDec * s_H + wyK^T @ s_U
        for (uint e = tid; e < 1024u; e += 128u) {
            uint r = e >> 4;
            s_U[e] = (r < len) ? half(float(s_U[e]) * exp(gLast - s_gam[r])) : half(0.h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ku = opKU.get_destination_cooperative_tensor<decltype(tK), decltype(tU), float>();
        opKU.run(tK, tU, ku);
        #pragma clang loop unroll(full)
        for (int i = 0; i < ku.get_capacity(); ++i) if (ku.is_valid_element(i)) {
            auto idx = ku.get_multidimensional_index(i);
            uint e = uint(idx[1]) * 16u + uint(idx[0]);
            float nv = fma(cDec, s_H[e], ku[i]);
            s_H[e] = nv;
            s_Hh[e] = half(nv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint e = tid; e < 2048u; e += 128u) {
        uint k = e >> 4, dv = e & 15u;
        state[(ulong(h) * 128u + v0 + dv) * 128u + k] = s_H[e];
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_gated_norm(device float *y, device const float *z, device const bfloat *w,
                   constant uint &M, ROW) {
    if (row >= M * 48u) return;
    uint j = row * 128u + lane * 4u;
    float4 r = ((device float4 *)y)[j >> 2];
    float inv = rsqrt(simd_sum(dot(r, r)) / 128.f + 1e-6f);
    for (uint d = 0u; d < 4u; ++d) y[j + d] = r[d] * inv * float(w[4u * lane + d]) * logistic(z[j + d]);
}

// Batched global Q/K norm + YaRN RoPE + FP32 KV cache store + contiguous bfloat Q/K/V for 0-copy NAX FlashAttention!
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_global_qk(device float *qg, device const float *k, device const float *v,
                  device const bfloat *qw, device const bfloat *kw,
                  device float *keys, device float *values,
                  device bfloat *q_bf, device bfloat *k_bf, device bfloat *v_bf,
                  constant uint2 &pm, ROW) {
    uint pos0 = pm.x, M = pm.y;
    if (row >= M * 26u) return;
    uint m = row / 26u, sub = row % 26u;
    uint pos = pos0 + m;
    bool isQ = sub < 24u;
    uint base = isQ ? sub * 512u : (sub - 24u) * 256u;
    device const float *src = isQ ? (qg + ulong(m) * 12288u + base) : (k + ulong(m) * 512u + base);
    device const bfloat *gain = isQ ? qw : kw;
    device float *dst = isQ ? (qg + ulong(m) * 12288u + base) : (keys + ulong(pos) * 512u + base);
    float t[8], sum = 0.f;
    for (uint j = 0u; j < 8u; ++j) { t[j] = src[lane + 32u * j]; sum += t[j] * t[j]; }
    float inv = rsqrt(simd_sum(sum) / 256.f + 1e-6f);
    for (uint j = 0u; j < 8u; ++j) t[j] *= inv * (1.f + float(gain[lane + 32u * j]));
    float ramp = clamp((float(lane) - 14.f) / 8.f, 0.f, 1.f);
    float phase = float(pos) * pow(1e7f, -float(lane) / 32.f) * (1.f - 0.75f * ramp);
    float c = cos(phase) * 1.138629436f, s = sin(phase) * 1.138629436f;
    float r0 = c * t[0] - s * t[1], r1 = s * t[0] + c * t[1];
    dst[lane] = r0;
    dst[lane + 32u] = r1;
    for (uint j = 2u; j < 8u; ++j) dst[lane + 32u * j] = t[j];
    if (isQ) {
        if (pos0 != 0u || M < 32u) return;
        // Store head-major [24, M_pad, 256] bfloat for direct 0-SRAM NAX QK^T!
        device bfloat *qb = q_bf + (ulong(sub) * 2048u + m) * 256u;
        qb[lane] = bfloat(r0); qb[lane + 32u] = bfloat(r1);
        for (uint j = 2u; j < 8u; ++j) qb[lane + 32u * j] = bfloat(t[j]);
    } else {
        uint kvh = sub - 24u;
        device const float *vp = v + ulong(m) * 512u + base;
        for (uint j = lane; j < 256u; j += 32u) values[ulong(pos) * 512u + base + j] = vp[j];
        // Only the initial NAX chunk consumes the 2048-row BF16 scratch.
        // Later verification may reach absolute positions 2048..2050.
        if (pos0 == 0u && M >= 32u) {
            device bfloat *kb = k_bf + (ulong(kvh) * 2048u + m) * 256u;
            device bfloat *vb = v_bf + (ulong(kvh) * 2048u + m) * 256u;
            kb[lane] = bfloat(r0); kb[lane + 32u] = bfloat(r1);
            for (uint j = 2u; j < 8u; ++j) kb[lane + 32u * j] = bfloat(t[j]);
            for (uint j = lane; j < 256u; j += 32u) vb[j] = bfloat(vp[j]);
        }
    }
}

// Maintain rolling QSA indexer block_keys across M prefill tokens (1 SIMD group).
kernel void pf_indexer_k(device const float *qk, device const bfloat *kw,
                         device float *raw_buf, device float *block_keys,
                         constant uint2 &pm, uint lane [[thread_index_in_simdgroup]]) {
    float ramp = clamp((float(lane) - 14.f) / 8.f, 0.f, 1.f);
    float freq = pow(1e7f, -float(lane) / 32.f) * (1.f - 0.75f * ramp);
    uint pos0 = pm.x, M = pm.y;
    for (uint m = 0u; m < M; ++m) {
        uint pos = pos0 + m;
        device const float *k = qk + ulong(m) * 640u + 512u;
        uint slot = pos & 3u;
        for (uint j = 0u; j < 4u; ++j) raw_buf[slot * 128u + lane + 32u * j] = k[lane + 32u * j];
        if (slot == 3u) {
            float t[4], sum = 0.f;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + 32u * j;
                float mv = 0.25f * (raw_buf[d] + raw_buf[128u + d] + raw_buf[256u + d] + raw_buf[384u + d]);
                t[j] = mv; sum += mv * mv;
            }
            float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
            for (uint j = 0u; j < 4u; ++j) t[j] *= inv * (1.f + float(kw[lane + 32u * j]));
            float phase = float(pos - 3u) * freq;
            float c = cos(phase) * 1.138629436f, s = sin(phase) * 1.138629436f;
            device float *dst = block_keys + ulong(pos >> 2) * 128u;
            dst[lane] = c * t[0] - s * t[1];
            dst[lane + 32u] = s * t[0] + c * t[1];
            dst[lane + 64u] = t[2];
            dst[lane + 96u] = t[3];
        }
    }
}

// Direct-device 0-copy Metal 4 NAX FlashAttention-2 (32x32 tiles, 4 SIMD groups = 128 threads, ONLY 6 KB SRAM!).
// Reads head-major bfloat Q[24,2048,256] and K/V[2,2048,256] directly via NAX tensor_inline (ZERO SRAM copies!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_global_attn_nax(device const float *qg, device bfloat *q_bf,
                        device bfloat *k_bf, device bfloat *v_bf,
                        device float *out, constant uint2 &pm,
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float  sS[32 * 32];    // 4 KB
    threadgroup bfloat sP[32 * 32];    // 2 KB
    threadgroup float  m_row[32], l_row[32], s_alpha[32];

    uint pos0 = pm.x, M = pm.y;
    uint h = tg.x;
    uint n_mtiles = (M + 31u) >> 5;
    uint m0 = (n_mtiles - 1u - tg.y) * 32u; // Reverse-Y longest-first scheduling!
    if (m0 >= M) return;
    uint kvh = h / 12u;
    uint k_end = min(pos0 + m0 + 32u, pos0 + M);

    if (tid < 32u) { m_row[tid] = -INFINITY; l_row[tid] = 0.f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using D = dextents<int32_t, 2>;
    tensor<device bfloat, D, tensor_inline> tQ(q_bf + ulong(h) * 2048u * 256u, D(256, int(M)));
    tensor<device bfloat, D, tensor_inline> tK(k_bf + ulong(kvh) * 2048u * 256u, D(256, int(pos0 + M)));
    tensor<device bfloat, D, tensor_inline> tV(v_bf + ulong(kvh) * 2048u * 256u, D(256, int(pos0 + M)));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    constexpr auto dQK = matmul2d_descriptor(32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;
    auto sQ0 = tQ.slice<256, 32>(0, int(m0));
    auto sK0 = tK.slice<256, 32>(0, 0);
    auto sV0 = tV.slice<256, 32>(0, 0);
    auto S = opQK.get_destination_cooperative_tensor<decltype(sQ0), decltype(sK0), float>();
    auto O = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) O[i] = 0.f;
    bool fullM = (m0 + 32u <= M);

    for (uint kb = 0u; kb < k_end; kb += 32u) {
        bool fullK = (kb + 32u <= pos0 + M);
        if (fullM && fullK) {
            auto sK = tK.slice<256, 32>(0, int(kb));
            opQK.run(sQ0, sK, S);
        } else {
            auto sQ = tQ.slice(0, int(m0));
            auto sK = tK.slice(0, int(kb));
            opQK.run(sQ, sK, S);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < S.get_capacity(); ++i) if (S.is_valid_element(i)) {
            auto idx = S.get_multidimensional_index(i);
            sS[idx[1] * 32u + idx[0]] = S[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax: 4 SIMD groups x 8 rows each, 32 lanes = 32 K columns!
        for (uint u = 0u; u < 8u; ++u) {
            uint r = sg * 8u + u;
            uint q_pos = pos0 + m0 + r;
            uint k_pos = kb + lane;
            float sc = (m0 + r < M && k_pos <= q_pos && k_pos < k_end) ? (sS[r * 32u + lane] * (1.f / 16.f)) : -INFINITY;
            float rmax = simd_max(sc);
            float m_old = m_row[r], m_new = max(m_old, rmax);
            float alpha = l_row[r] > 0.f ? exp(m_old - m_new) : 0.f;
            float p = (sc > -1e30f) ? exp(sc - m_new) : 0.f;
            l_row[r] = l_row[r] * alpha + simd_sum(p);
            m_row[r] = m_new;
            sP[r * 32u + lane] = bfloat(p);
            if (!lane) s_alpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) {
            auto idx = O.get_multidimensional_index(i);
            O[i] *= s_alpha[idx[1]];
        }
        if (fullK) {
            auto sV = tV.slice<256, 32>(0, int(kb));
            opPV.run(tP, sV, O);
        } else {
            auto sV = tV.slice(0, int(kb));
            opPV.run(tP, sV, O);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < O.get_capacity(); ++i) if (O.is_valid_element(i)) {
        auto idx = O.get_multidimensional_index(i);
        uint r = idx[1], d = idx[0], gm = m0 + r;
        if (gm < M) {
            float gate = logistic(qg[ulong(gm) * 12288u + h * 512u + 256u + d]);
            out[ulong(gm) * 6144u + h * 256u + d] = (O[i] / l_row[r]) * gate;
        }
    }
}

// Batched causal online-softmax global attention + output gate (24*M TGs x 256 threads).
// Caller uses token-by-token sparse decode once pos >= 2051.
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_global_attn(device const float *qg, device const float *keys, device const float *values,
                    device float *out, constant uint2 &pm,
                    uint idx [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], sl[8], so[8][256];
    uint m_idx = idx / 24u, h = idx % 24u;
    uint count = pm.x + m_idx + 1u;
    device const float *qgh = qg + ulong(m_idx) * 12288u + h * 512u;
    float qr[8], acc[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { qr[u] = qgh[lane + 32u * u]; acc[u] = 0.f; }
    uint kv_off = (h / 12u) * 256u;
    float mx = -INFINITY, lv = 0.f;
    for (uint t = sg; t < count; t += 8u) {
        device const float *kt = keys + ulong(t) * 512u + kv_off;
        float d = 0.f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) d = fma(qr[u], kt[lane + 32u * u], d);
        float score = simd_sum(d) * (1.f / 16.f);
        float m_new = max(mx, score);
        float alpha = lv > 0.f ? exp(mx - m_new) : 0.f;
        float beta = exp(score - m_new);
        lv = lv * alpha + beta;
        mx = m_new;
        device const float *vt = values + ulong(t) * 512u + kv_off;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) acc[u] = fma(acc[u], alpha, beta * vt[lane + 32u * u]);
    }
    if (!lane) { sm[sg] = mx; sl[sg] = lv; }
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) so[sg][lane + 32u * u] = acc[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_all = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) if (sl[s] > 0.f) m_all = max(m_all, sm[s]);
    float l_all = 0.f, val = 0.f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
        if (sl[s] > 0.f) {
            float w = exp(sm[s] - m_all);
            l_all += sl[s] * w;
            val = fma(so[s][tid], w, val);
        }
    }
    out[ulong(m_idx) * 6144u + h * 256u + tid] = (val / l_all) * logistic(qgh[256u + tid]);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void pf_route(device const float *logits, device uint *ids, device float *p,
              constant uint &M, uint m_row [[threadgroup_position_in_grid]],
              uint lane [[thread_index_in_simdgroup]]) {
    if (m_row >= M) return;
    device const float *lr = logits + ulong(m_row) * 512u;
    float local[16];
    for (uint j = 0u; j < 16u; ++j) local[j] = lr[32u * j + lane];
    float scores[10];
    for (uint r = 0u; r < 10u; ++r) {
        uint best = 0u;
        for (uint j = 1u; j < 16u; ++j) if (local[j] > local[best]) best = j;
        scores[r] = simd_max(local[best]);
        uint id = simd_min(local[best] == scores[r] ? best * 32u + lane : 512u);
        if (!lane) ids[m_row * 10u + r] = id;
        if (id % 32u == lane) local[best] = -INFINITY;
    }
    if (!lane) {
        float den = 0.f;
        for (uint j = 0u; j < 10u; ++j) den += exp(scores[j] - scores[0]);
        for (uint j = 0u; j < 10u; ++j) p[m_row * 10u + j] = exp(scores[j] - scores[0]) / den;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_swiglu(device float *g, device const float *u, constant uint &n, IDX) {
    if (i < n) g[i] = silu(g[i]) * u[i];
}

// Batched expert_up: M * 6400 SIMD groups.
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_expert_up(device const uchar *w, device const Scale2 *sb,
                  device const uint *ids, device const float *x, device float *out,
                  constant uint &M, ROW) {
    if (row >= M * 6400u) return;
    uint m = row / 6400u, rem = row % 6400u;
    uint id = ids[m * 10u + rem / 640u], r = rem % 640u;
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * 2560u);
    float ag = 0.f, au = 0.f;
    if constexpr (Bits == 8) {
        device const uint4 *wg16 = (device const uint4 *)(w + row_g * 2560u);
        device const uint4 *wu16 = (device const uint4 *)(w + row_u * 2560u);
        device const Scale2 *sbg = sb + row_g * 40u, *sbu = sb + row_u * 40u;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 5u; ++it) {
            uint c = it * 32u + lane, g = c >> 2, xb = c << 2;
            float4 xf0 = x4[xb], xf1 = x4[xb+1u], xf2 = x4[xb+2u], xf3 = x4[xb+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
            uint4 wg = wg16[c], wu = wu16[c];
            float2 pg = float2(sbg[g]), pu = float2(sbu[g]);
            ag = fma(q8_dot4(wg.x,xf0)+q8_dot4(wg.y,xf1)+q8_dot4(wg.z,xf2)+q8_dot4(wg.w,xf3), pg.x, fma(xsum, pg.y, ag));
            au = fma(q8_dot4(wu.x,xf0)+q8_dot4(wu.y,xf1)+q8_dot4(wu.z,xf2)+q8_dot4(wu.w,xf3), pu.x, fma(xsum, pu.y, au));
        }
    } else {
        ulong base_g = row_g * 2560u, base_u = row_u * 2560u;
        for (uint col = 4u * lane; col < 2560u; col += 128u) {
            float4 xv = x4[col >> 2]; float xs = (xv.x + xv.z) + (xv.y + xv.w);
            ulong og = ((base_g + col) >> 2) * 3u;
            uint vg = uint(w[og]) | (uint(w[og+1u]) << 8) | (uint(w[og+2u]) << 16);
            float2 pg = float2(sb[(base_g + col) >> 6]);
            ag = fma(dot(float4(uint4(vg, vg>>6, vg>>12, vg>>18) & 63u), xv), pg.x, fma(xs, pg.y, ag));
            ulong ou = ((base_u + col) >> 2) * 3u;
            uint vu = uint(w[ou]) | (uint(w[ou+1u]) << 8) | (uint(w[ou+2u]) << 16);
            float2 pu = float2(sb[(base_u + col) >> 6]);
            au = fma(dot(float4(uint4(vu, vu>>6, vu>>12, vu>>18) & 63u), xv), pu.x, fma(xs, pu.y, au));
        }
    }
    float g = simd_sum(ag), u = simd_sum(au);
    if (!lane) out[row] = silu(g) * u;
}

// Batched expert_down + combine + inject: M * 2560 SIMD groups.
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down(device const uchar *w, device const Scale2 *sb,
                    device const uint *ids, device const float *probs, device const float *mid,
                    device const float *sharedGate, device float *moe,
                    device float *h, device const float *inj, constant uint &M, ROW) {
    if (row >= M * 2560u) return;
    uint m = row / 2560u, r = row % 2560u;
    float acc = 0.f;
    if constexpr (Bits == 8) {
        uint c0 = lane, g0 = c0 >> 2, xb0 = c0 << 2;
        uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
        for (uint slot = 0u; slot < 10u; slot += 2u) {
            uint idA = ids[m * 10u + slot], idB = ids[m * 10u + slot + 1u];
            float pA = probs[m * 10u + slot], pB = probs[m * 10u + slot + 1u];
            device const float4 *xA = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
            device const float4 *xB = (device const float4 *)(mid + ulong(m) * 6400u + (slot + 1u) * 640u);
            ulong erA = ulong(idA) * 2560u + r, erB = ulong(idB) * 2560u + r;
            device const uint4 *wA = (device const uint4 *)(w + erA * 640u);
            device const uint4 *wB = (device const uint4 *)(w + erB * 640u);
            device const Scale2 *sbA = sb + erA * 10u, *sbB = sb + erB * 10u;
            uint4 wvA = wA[c0], wvB = wB[c0];
            float2 scA = float2(sbA[g0]), scB = float2(sbB[g0]);
            float4 af0 = xA[xb0], af1 = xA[xb0+1u], af2 = xA[xb0+2u], af3 = xA[xb0+3u];
            float4 as4 = (af0 + af1) + (af2 + af3);
            float eA = fma(q8_dot4(wvA.x,af0)+q8_dot4(wvA.y,af1)+q8_dot4(wvA.z,af2)+q8_dot4(wvA.w,af3), scA.x,
                           ((as4.x+as4.z)+(as4.y+as4.w)) * scA.y);
            float4 bf0 = xB[xb0], bf1 = xB[xb0+1u], bf2 = xB[xb0+2u], bf3 = xB[xb0+3u];
            float4 bs4 = (bf0 + bf1) + (bf2 + bf3);
            float eB = fma(q8_dot4(wvB.x,bf0)+q8_dot4(wvB.y,bf1)+q8_dot4(wvB.z,bf2)+q8_dot4(wvB.w,bf3), scB.x,
                           ((bs4.x+bs4.z)+(bs4.y+bs4.w)) * scB.y);
            if (lane < 8u) {
                uint4 tA = wA[c1], tB = wB[c1];
                float2 tscA = float2(sbA[g1]), tscB = float2(sbB[g1]);
                af0 = xA[xb1]; af1 = xA[xb1+1u]; af2 = xA[xb1+2u]; af3 = xA[xb1+3u];
                as4 = (af0 + af1) + (af2 + af3);
                eA = fma(q8_dot4(tA.x,af0)+q8_dot4(tA.y,af1)+q8_dot4(tA.z,af2)+q8_dot4(tA.w,af3), tscA.x,
                         fma(((as4.x+as4.z)+(as4.y+as4.w)), tscA.y, eA));
                bf0 = xB[xb1]; bf1 = xB[xb1+1u]; bf2 = xB[xb1+2u]; bf3 = xB[xb1+3u];
                bs4 = (bf0 + bf1) + (bf2 + bf3);
                eB = fma(q8_dot4(tB.x,bf0)+q8_dot4(tB.y,bf1)+q8_dot4(tB.z,bf2)+q8_dot4(tB.w,bf3), tscB.x,
                         fma(((bs4.x+bs4.z)+(bs4.y+bs4.w)), tscB.y, eB));
            }
            acc = fma(pA, eA, fma(pB, eB, acc));
        }
    } else {
        for (uint slot = 0u; slot < 10u; ++slot) {
            uint id = ids[m * 10u + slot]; float p = probs[m * 10u + slot];
            device const float4 *x4 = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
            ulong base = (ulong(id) * 2560u + r) * 640u;
            float eacc = 0.f;
            for (uint col = 4u * lane; col < 640u; col += 128u) {
                float4 xv = x4[col >> 2]; float xs = (xv.x + xv.z) + (xv.y + xv.w);
                ulong off = ((base + col) >> 2) * 3u;
                uint v = uint(w[off]) | (uint(w[off+1u]) << 8) | (uint(w[off+2u]) << 16);
                float2 sc = float2(sb[(base + col) >> 6]);
                eacc = fma(dot(float4(uint4(v, v>>6, v>>12, v>>18) & 63u), xv), sc.x, fma(xs, sc.y, eacc));
            }
            acc = fma(p, eacc, acc);
        }
    }
    float total = simd_sum(acc);
    if (!lane) {
        float val = total + moe[row] * logistic(sharedGate[m]);
        device float *hm = h + ulong(m) * 10240u;
        device const float *im = inj + m * 4u;
        hm[r]         += val * (2.f * logistic(im[0] * 0.25f));
        hm[2560u + r] += val * (2.f * logistic(im[1] * 0.25f));
        hm[5120u + r] += val * (2.f * logistic(im[2] * 0.25f));
        hm[7680u + r] += val * (2.f * logistic(im[3] * 0.25f));
    }
}

#define PF_UP(B, T, N) template [[host_name("pf_expert_up" #B N)]] kernel void pf_expert_up<B,T>( \
    device const uchar *, device const T *, device const uint *, device const float *, device float *, constant uint &, uint, uint);
#define PF_DN(B, T, N) template [[host_name("pf_expert_down" #B N)]] kernel void pf_expert_down<B,T>( \
    device const uchar *, device const T *, device const uint *, device const float *, device const float *, \
    device const float *, device float *, device float *, device const float *, constant uint &, uint, uint);
PF_UP(6, bfloat2, "bfloat")
PF_DN(6, bfloat2, "bfloat")
PF_UP(8, bfloat2, "bfloat")
PF_DN(8, bfloat2, "bfloat")
PF_UP(8, half2, "half")
PF_DN(8, half2, "half")
