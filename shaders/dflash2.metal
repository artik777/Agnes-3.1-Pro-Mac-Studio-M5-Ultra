#include <metal_stdlib>
using namespace metal;

#define DF_H        2560u
#define DF_INTER    7680u
#define DF_HEADS    32u
#define DF_KV       8u
#define DF_HDIM     128u
#define DF_BLOCK    8u
#define DF_MASK     248077u
#define DF_CONV_K   2u
#define DF_CONV_G   16u
#define DF_GROUPS   160u   // 2560 / 16
#define DF_DYN      640u   // 2 * 2 * 160
#define DF_WIN      2048u
#define DF_RING     4096u
#define DF_RMASK    4095u
#define DF_EPS      1e-6f
#define DF_THETA    10000.f

// 1. Capture unweighted 4-stream mean from Agnes HyperConn residual h[M, 10240] into taps[M, 5, 2560] BF16.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_capture_tap(device const float *h, device bfloat *taps,
                    constant uint2 &mt, uint gid [[thread_position_in_grid]]) {
    // mt = {M, tap_idx (0..4)}
    uint total = mt.x * DF_H;
    if (gid >= total) return;
    uint m = gid / DF_H, d = gid % DF_H;
    ulong hb = ulong(m) * 10240u + d;
    float mean = 0.25f * (h[hb] + h[hb + 2560u] + h[hb + 5120u] + h[hb + 7680u]);
    taps[(ulong(m) * 5u + mt.y) * DF_H + d] = bfloat(mean);
}

// 2. Build M-row (8 or 16) draft block embedding from explicit token array seq[16].
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_block_embed(device const bfloat *table, device bfloat *out,
                    device const uint *seq, constant uint &M,
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= M * DF_H) return;
    uint r = gid / DF_H, d = gid % DF_H;
    uint tok = seq[r];
    out[gid] = table[ulong(tok) * DF_H + d];
}

// 3. Plain RMSNorm (w, NOT 1+w) from FP32 or BF16 -> BF16 (1 TG x 256 threads per row).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_rmsnorm_f32(device const float *src, device const bfloat *w, device bfloat *dst,
                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8];
    device const float4 *x4 = (device const float4 *)(src + ulong(r) * DF_H);
    device const bfloat4 *w4 = (device const bfloat4 *)w;
    device bfloat4 *o4 = (device bfloat4 *)(dst + ulong(r) * DF_H);
    float s = 0.f;
    for (uint j = tid; j < 640u; j += 256u) { float4 v = x4[j]; s += dot(v, v); }
    s = simd_sum(s);
    if (!lane) sg_s[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8u ? sg_s[lane] : 0.f) / float(DF_H) + DF_EPS);
    for (uint j = tid; j < 640u; j += 256u) o4[j] = bfloat4(float4(w4[j]) * float4(bfloat4(x4[j] * inv)));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void df_rmsnorm_bf16(device const bfloat *src, device const bfloat *w, device bfloat *dst,
                     uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_s[8];
    device const bfloat4 *x4 = (device const bfloat4 *)(src + ulong(r) * DF_H);
    device const bfloat4 *w4 = (device const bfloat4 *)w;
    device bfloat4 *o4 = (device bfloat4 *)(dst + ulong(r) * DF_H);
    float s = 0.f;
    for (uint j = tid; j < 640u; j += 256u) { float4 v = float4(x4[j]); s += dot(v, v); }
    s = simd_sum(s);
    if (!lane) sg_s[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8u ? sg_s[lane] : 0.f) / float(DF_H) + DF_EPS);
    for (uint j = tid; j < 640u; j += 256u) o4[j] = bfloat4(float4(w4[j]) * float4(bfloat4(float4(x4[j]) * inv)));
}

// 4. Side-0 dynamic causal conv within M-row block: y = conv0(x, dyn, base[0]).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_conv_prep(device const bfloat *x, device const float *dyn, device const bfloat *base,
                  device bfloat *y, constant uint &M, uint gid [[thread_position_in_grid]]) {
    if (gid >= M * DF_H) return;
    uint r = gid / DF_H, ch = gid % DF_H;
    uint g = ch >> 4;
    device const float *dr = dyn + ulong(r) * DF_DYN;
    float acc = 0.f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < DF_CONV_K; ++t) {
        if (r < t) break;
        float xv = float(x[ulong(r - t) * DF_H + ch]);
        float bv = float(base[ulong(t) * DF_H + ch]);
        float dv = dr[t * DF_GROUPS + g];
        acc += (bv + dv) * xv;
    }
    y[gid] = bfloat(acc);
}

// 5. Side-1 dynamic causal conv + residual add: res += conv1(upd, dyn, base[1]).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_conv_finish_add(device bfloat *res, device const float *upd, device const float *dyn,
                        device const bfloat *base, constant uint &M, uint gid [[thread_position_in_grid]]) {
    if (gid >= M * DF_H) return;
    uint r = gid / DF_H, ch = gid % DF_H;
    uint g = ch >> 4;
    device const float *dr = dyn + ulong(r) * DF_DYN + DF_CONV_K * DF_GROUPS;
    device const bfloat *bs = base + ulong(DF_CONV_K) * DF_H;
    float acc = 0.f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < DF_CONV_K; ++t) {
        if (r < t) break;
        float uv = upd[ulong(r - t) * DF_H + ch];
        float bv = float(bs[ulong(t) * DF_H + ch]);
        float dv = dr[t * DF_GROUPS + g];
        acc += (bv + dv) * uv;
    }
    res[gid] = bfloat(float(res[gid]) + float(bfloat(acc)));
}

// 6. Per-head plain QK RMSNorm + full 128-dim NeoX RoPE (theta=10000) + ring KV write.
//    mode=0: context K/V only (Grid: (8, rows)); mode=1: draft block Q+K+V (Grid: (40, 8)).
[[kernel, max_total_threads_per_threadgroup(64)]]
void df_qk_rope_kv(device const float *q_in, device const float *k_in, device const float *v_in,
                   device const bfloat *qw, device const bfloat *kw,
                   device bfloat *q_out, device bfloat *k_cache, device bfloat *v_cache,
                   constant uint3 &rpm, // {rows, pos0, mode}
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[2];
    uint unit = tg.x, r = tg.y;
    if (r >= rpm.x || tid >= 64u) return;
    bool is_q = (rpm.z == 1u) && (unit < DF_HEADS);
    uint head = (rpm.z == 0u) ? unit : (is_q ? unit : (unit - DF_HEADS));
    uint pos = rpm.y + r;
    float x0, x1;
    if (is_q) {
        device const float *qp = q_in + (ulong(r) * DF_HEADS + head) * DF_HDIM;
        x0 = qp[tid]; x1 = qp[tid + 64u];
    } else {
        device const float *kp = k_in + (ulong(r) * DF_KV + head) * DF_HDIM;
        x0 = kp[tid]; x1 = kp[tid + 64u];
    }
    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (!lane) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = rsqrt((part[0] + part[1]) / float(DF_HDIM) + DF_EPS);
    device const bfloat *w = is_q ? qw : kw;
    float y0 = float(bfloat(float(w[tid]) * float(bfloat(x0 * rstd))));
    float y1 = float(bfloat(float(w[tid + 64u]) * float(bfloat(x1 * rstd))));
    float inv_freq = exp2((-float(2u * tid) / float(DF_HDIM)) * log2(DF_THETA));
    float ang = float(pos) * inv_freq;
    float c = cos(ang), s = sin(ang);
    float ry0 = y0 * c - y1 * s, ry1 = y1 * c + y0 * s;
    if (is_q) {
        device bfloat *qp = q_out + (ulong(r) * DF_HEADS + head) * DF_HDIM;
        qp[tid] = bfloat(ry0); qp[tid + 64u] = bfloat(ry1);
    } else {
        uint cpos = pos & DF_RMASK;
        ulong dst = (ulong(cpos) * DF_KV + head) * DF_HDIM;
        k_cache[dst + tid] = bfloat(ry0);
        k_cache[dst + tid + 64u] = bfloat(ry1);
        device const float *vp = v_in + (ulong(r) * DF_KV + head) * DF_HDIM;
        v_cache[dst + tid] = bfloat(vp[tid]);
        v_cache[dst + tid + 64u] = bfloat(vp[tid + 64u]);
    }
}

// 7. Non-causal sliding-window GQA attention for M-row (8 or 16) draft block (Grid: (32, M), TG: 128).
[[kernel, max_total_threads_per_threadgroup(128)]]
void df_attn(device const bfloat *q, device const bfloat *k_cache, device const bfloat *v_cache,
             device bfloat *out, constant uint2 &pm, // {pos0, M}
             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[4], sl[4], so[4][128];
    uint h = tg.x, r = tg.y;
    uint kvh = h >> 2;
    uint pos0 = pm.x, M = pm.y;
    uint p = pos0 + r;
    uint lo = (p + 1u > DF_WIN) ? (p + 1u - DF_WIN) : 0u;
    uint hi = pos0 + M;
    float sm_scale = rsqrt(float(DF_HDIM));
    device const bfloat4 *qp = (device const bfloat4 *)(q + (ulong(r) * DF_HEADS + h) * DF_HDIM);
    float4 qv = float4(qp[lane]) * sm_scale;
    float4 acc = 0.f;
    float mx = -INFINITY, lv = 0.f;
    for (uint pos = lo + sg; pos < hi; pos += 4u) {
        ulong kv_off = (ulong(pos & DF_RMASK) * DF_KV + kvh) * DF_HDIM;
        device const bfloat4 *kp = (device const bfloat4 *)(k_cache + kv_off);
        device const bfloat4 *vp = (device const bfloat4 *)(v_cache + kv_off);
        float score = simd_sum(dot(qv, float4(kp[lane])));
        float m_new = max(mx, score);
        float alpha = lv > 0.f ? exp(mx - m_new) : 0.f;
        float beta = exp(score - m_new);
        lv = lv * alpha + beta;
        mx = m_new;
        acc = fma(acc, alpha, beta * float4(vp[lane]));
    }
    if (!lane) { sm[sg] = mx; sl[sg] = lv; }
    so[sg][lane * 4u]      = acc.x;
    so[sg][lane * 4u + 1u] = acc.y;
    so[sg][lane * 4u + 2u] = acc.z;
    so[sg][lane * 4u + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_all = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) if (sl[s] > 0.f) m_all = max(m_all, sm[s]);
    float l_all = 0.f, val = 0.f;
    for (uint s = 0u; s < 4u; ++s) {
        if (sl[s] > 0.f) {
            float w = exp(sm[s] - m_all);
            l_all += sl[s] * w;
            val = fma(so[s][tid], w, val);
        }
    }
    out[(ulong(r) * DF_HEADS + h) * DF_HDIM + tid] = bfloat(val / l_all);
}

// 8. SwiGLU from FP32 gate/up -> BF16 (8 * 7680 = 61440 elements).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_swiglu_bf16(device const float *g, device const float *u, device bfloat *out,
                    constant uint &n, uint gid [[thread_position_in_grid]]) {
    if (gid < n) out[gid] = bfloat((g[gid] / (1.f + exp(-g[gid]))) * u[gid]);
}

// 9. Multi-row argmax over M x 248320 logits (M TGs x 256 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_argmax_rows(device const float *logits, device uint *out_ids,
                    constant uint &vocab,
                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    device const float *rowp = logits + ulong(r) * vocab;
    float mv = -INFINITY;
    uint mi = 0u;
    for (uint j = tid; j < vocab; j += 256u) {
        float v = rowp[j];
        if (v > mv || (v == mv && j < mi)) { mv = v; mi = j; }
    }
    float sm = simd_max(mv);
    uint wi = simd_min(mv == sm ? mi : 0xFFFFFFFFu);
    if (!lane) { sg_v[sg] = sm; sg_i[sg] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float fm = -INFINITY; uint fi = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            if (sg_v[s] > fm || (sg_v[s] == fm && sg_i[s] < fi)) { fm = sg_v[s]; fi = sg_i[s]; }
        }
        out_ids[r] = fi;
    }
}

// 10. Replay ONLY the PLE 9-slot dilated conv ring for rollback (does not modify h).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_ple_ring_only(device const float *norm, device float *ring,
                      constant uint2 &pm, uint i [[thread_position_in_grid]]) {
    if (i >= 10240u) return;
    for (uint t = 0u; t < pm.y; ++t) {
        uint slot = ((pm.x + t) % 9u) * 10240u + i;
        ring[slot] = norm[ulong(t) * 10240u + i];
    }
}

// 11. Zero-pad BF16 rows M..M_pad for NAX matmul2d.
[[kernel, max_total_threads_per_threadgroup(256)]]
void df_pad_bf16(device bfloat *buf, constant uint3 &mkp, uint i [[thread_position_in_grid]]) {
    uint start = mkp.x * mkp.y, end = mkp.z * mkp.y;
    if (start + i < end) buf[start + i] = bfloat(0.f);
}
