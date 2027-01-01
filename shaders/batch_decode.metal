#include <metal_stdlib>
using namespace metal;

inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * logistic(x); }

// Copy FP32 KV cache [count * 512] -> bfloat KV cache [count * 512] after per-slot prefill.
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_kv_f32_to_bf16(device const float4 *src, device bfloat4 *dst,
                          constant uint &num_vec4, uint i [[thread_position_in_grid]]) {
    if (i < num_vec4) dst[i] = bfloat4(src[i]);
}

// Batched Layer-1 PLE 4-tap dilated conv (dilation 3) across M active slots.
// Grid: (10240/256, M, 1), threads: 256. Bit-identical to decode.metal::ple_add.
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_ple_add(device float *h, device const float *gated, device const float *norm,
                   device const bfloat *w, device float *pool_ring,
                   device const uint *slot_ids, device const uint *slot_pos,
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    uint i = tg.x * 256u + tid;
    if (i >= 10240u) return;
    uint m = tg.y;
    uint s = slot_ids[m];
    uint pos = slot_pos[m];
    device float *ring = pool_ring + ulong(s) * (9u * 10240u);
    ulong rowOff = ulong(m) * 10240u;
    float cur = norm[rowOff + i];
    uint slot = (pos % 9u) * 10240u + i;
    float v = ring[slot] * float(w[4u * i])
            + ring[((pos + 3u) % 9u) * 10240u + i] * float(w[4u * i + 1u])
            + ring[((pos + 6u) % 9u) * 10240u + i] * float(w[4u * i + 2u])
            + cur * float(w[4u * i + 3u]);
    ring[slot] = cur;
    h[rowOff + i] += gated[rowOff + i] + silu(v);
}

// Batched 4-tap causal conv1d + SiLU across M active slots.
// Grid: (10240/256, M, 1), threads: 256. Bit-identical to decode.metal::conv.
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_conv(device float *qkv, device float *pool_hist, device const bfloat *w,
                device const uint *slot_ids,
                uint2 tg [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]]) {
    uint i = tg.x * 256u + tid;
    if (i >= 10240u) return;
    uint m = tg.y;
    uint s = slot_ids[m];
    device float *history = pool_hist + ulong(s) * (3u * 10240u);
    device float *qm = qkv + ulong(m) * 10240u;
    uint j = i * 3u;
    float a = history[j], b = history[j + 1u], c = history[j + 2u], d = qm[i];
    history[j] = b; history[j + 1u] = c; history[j + 2u] = d;
    qm[i] = silu(a * float(w[4u * i]) + b * float(w[4u * i + 1u])
               + c * float(w[4u * i + 2u]) + d * float(w[4u * i + 3u]));
}

// Batched 1-step Gated DeltaNet recurrence across M active slots.
// Grid: (6144/8, M, 1), threads: 256 (8 SIMD groups/TG). Bit-identical to decode.metal::delta.
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_delta(device const float *qkv, device const float *a, device const float *b,
                 device const bfloat *alog, device const bfloat *bias,
                 device float *pool_state, device float *y,
                 device const uint *slot_ids,
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg.x * 8u + sg;
    if (row >= 6144u) return;
    uint m = tg.y;
    uint s = slot_ids[m];
    device const float *qm = qkv + ulong(m) * 10240u;
    device const float *am = a + ulong(m) * 48u;
    device const float *bm = b + ulong(m) * 48u;
    device float *state = pool_state + ulong(s) * (48ul * 128ul * 128ul);
    device float *ym = y + ulong(m) * 6144u;

    uint head = row >> 7;
    uint j = (head / 3u) * 128u + lane * 4u;
    float4 q = ((device const float4 *)qm)[j >> 2];
    float4 k = ((device const float4 *)qm)[(2048u + j) >> 2];
    q *= rsqrt(simd_sum(dot(q, q)) + 1e-6f) * rsqrt(128.f);
    k *= rsqrt(simd_sum(dot(k, k)) + 1e-6f);
    float t = am[head] + float(bias[head]);
    float softplus = t < -10.f ? exp(t) : max(t, 0.f) + log(1.f + exp(-abs(t)));
    float decay = exp(-exp(float(alog[head])) * softplus);
    device float4 *slot = (device float4 *)state + ulong(row) * 32u + lane;
    float4 sv = *slot * decay;
    float diff = (qm[4096u + row] - simd_sum(dot(k, sv))) * logistic(bm[head]);
    sv += k * diff;
    *slot = sv;
    float z = simd_sum(dot(q, sv));
    if (!lane) ym[row] = z;
}

// Batched global Q/K RMSNorm + YaRN partial RoPE + bfloat KV cache store.
// Grid: (26, M, 1), threads: 32.
[[kernel, max_total_threads_per_threadgroup(32)]]
void batch_global_qk(device float *qg, device const float *k, device const float *v,
                     device const bfloat *qw, device const bfloat *kw,
                     device bfloat *pool_keys, device bfloat *pool_values,
                     device const uint *slot_ids, device const uint *slot_pos,
                     constant uint &slot_ctx,
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint sub = tg.x, m = tg.y;
    uint s = slot_ids[m], pos = slot_pos[m];
    bool isQ = sub < 24u;
    uint base = isQ ? sub * 512u : (sub - 24u) * 256u;
    device float *qgM = qg + ulong(m) * 12288u;
    device const float *kM = k + ulong(m) * 512u;
    device const float *vM = v + ulong(m) * 512u;
    device const float *src = isQ ? (qgM + base) : (kM + base);
    device const bfloat *gain = isQ ? qw : kw;

    float t[8], sum = 0.f;
    for (uint j = 0u; j < 8u; ++j) {
        t[j] = src[lane + 32u * j];
        sum += t[j] * t[j];
    }
    float inv = rsqrt(simd_sum(sum) / 256.f + 1e-6f);
    for (uint j = 0u; j < 8u; ++j) t[j] *= inv * (1.f + float(gain[lane + 32u * j]));
    float ramp = clamp((float(lane) - 14.f) / 8.f, 0.f, 1.f);
    float phase = float(pos) * pow(1e7f, -float(lane) / 32.f) * (1.f - 0.75f * ramp);
    float cs = cos(phase) * 1.138629436f, sn = sin(phase) * 1.138629436f;
    float r0 = cs * t[0] - sn * t[1], r1 = sn * t[0] + cs * t[1];

    if (isQ) {
        device float *dst = qgM + base;
        dst[lane] = r0;
        dst[lane + 32u] = r1;
        for (uint j = 2u; j < 8u; ++j) dst[lane + 32u * j] = t[j];
    } else {
        ulong kvOff = (ulong(s) * slot_ctx + pos) * 512u + base;
        device bfloat *kDst = pool_keys + kvOff;
        device bfloat *vDst = pool_values + kvOff;
        kDst[lane] = bfloat(r0);
        kDst[lane + 32u] = bfloat(r1);
        for (uint j = 2u; j < 8u; ++j) kDst[lane + 32u * j] = bfloat(t[j]);
        for (uint j = lane; j < 256u; j += 32u) vDst[j] = bfloat(vM[base + j]);
    }
}

// Batched QSA sparse indexer Q/K update (Grid: (5, M, 1), threads: 32).
[[kernel, max_total_threads_per_threadgroup(32)]]
void batch_indexer_qk(device float *idx_qk, device const bfloat *qw, device const bfloat *kw,
                      device float *pool_raw, device float *pool_blocks,
                      device const uint *slot_ids, device const uint *slot_pos,
                      constant uint &max_blocks,
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint sub = tg.x, m = tg.y;
    uint s = slot_ids[m], pos = slot_pos[m];
    device float *qk = idx_qk + ulong(m) * 640u;
    float ramp = clamp((float(lane) - 14.f) / 8.f, 0.f, 1.f);
    float freq = pow(1e7f, -float(lane) / 32.f) * (1.f - 0.75f * ramp);
    if (sub < 4u) {
        device float *q = qk + sub * 128u;
        float t[4], sum = 0.f;
        for (uint j = 0u; j < 4u; ++j) { t[j] = q[lane + 32u * j]; sum += t[j] * t[j]; }
        float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
        for (uint j = 0u; j < 4u; ++j) t[j] *= inv * (1.f + float(qw[lane + 32u * j]));
        float phase = float(pos) * freq;
        float cs = cos(phase) * 1.138629436f, sn = sin(phase) * 1.138629436f;
        q[lane] = cs * t[0] - sn * t[1];
        q[lane + 32u] = sn * t[0] + cs * t[1];
        q[lane + 64u] = t[2];
        q[lane + 96u] = t[3];
    } else {
        device const float *k = qk + 512u;
        device float *raw_buf = pool_raw + ulong(s) * 512u;
        uint bslot = pos & 3u;
        for (uint j = 0u; j < 4u; ++j) raw_buf[bslot * 128u + lane + 32u * j] = k[lane + 32u * j];
        if (bslot == 3u) {
            float t[4], sum = 0.f;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + 32u * j;
                float mv = 0.25f * (raw_buf[d] + raw_buf[128u + d] + raw_buf[256u + d] + raw_buf[384u + d]);
                t[j] = mv; sum += mv * mv;
            }
            float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
            for (uint j = 0u; j < 4u; ++j) t[j] *= inv * (1.f + float(kw[lane + 32u * j]));
            float phase = float(pos - 3u) * freq;
            float cs = cos(phase) * 1.138629436f, sn = sin(phase) * 1.138629436f;
            device float *dst = pool_blocks + (ulong(s) * max_blocks + (pos >> 2)) * 128u;
            dst[lane] = cs * t[0] - sn * t[1];
            dst[lane + 32u] = sn * t[0] + cs * t[1];
            dst[lane + 64u] = t[2];
            dst[lane + 96u] = t[3];
        }
    }
}

// Batched QSA sparse block scoring (Grid: ((maxNb+7)/8, M, 1), threads: 256).
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_indexer_score(device const float *idx_qk, device const float *pool_blocks,
                         device float *idx_scores, device const uint *slot_ids,
                         device const uint *slot_pos, constant uint &max_blocks,
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint m = tg.y;
    uint nb = (slot_pos[m] + 1u) >> 2;
    uint blk = tg.x * 8u + sg;
    if (nb <= 512u || blk >= nb) return;
    uint s = slot_ids[m];
    device const float *qk = idx_qk + ulong(m) * 640u;
    device const float *bkPtr = pool_blocks + (ulong(s) * max_blocks + blk) * 128u;
    float4 bk = ((device const float4 *)bkPtr)[lane];
    float total = 0.f;
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
        float4 qh = ((device const float4 *)(qk + h * 128u))[lane];
        total += max(simd_sum(dot(qh, bk)), 0.f);
    }
    if (!lane) idx_scores[ulong(m) * max_blocks + blk] = total * rsqrt(128.f);
}

// Batched QSA exact 4-pass 8-bit radix top-512 (Grid: (1, M, 1), threads: 256).
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_indexer_topk(device const float *idx_scores, device uint *idx_selected,
                        device const uint *slot_pos, constant uint &max_blocks,
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_prefix, shared_need;
    threadgroup atomic_uint shared_cnt;
    uint m = tg.y;
    uint nb = (slot_pos[m] + 1u) >> 2;
    if (nb <= 512u) return;
    device const float *scores = idx_scores + ulong(m) * max_blocks;
    device uint *selected = idx_selected + ulong(m) * 512u;
    if (!tid) {
        shared_prefix = 0u;
        shared_need = 512u;
        atomic_store_explicit(&shared_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - 8u * pass;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pfx = shared_prefix;
        uint mask = pass == 0u ? 0u : (~0u << (shift + 8u));
        for (uint b = tid; b < nb; b += 256u) {
            float sc = scores[b];
            uint v = sc > 0.f ? as_type<uint>(sc) : 0u;
            if ((v & mask) == pfx)
                atomic_fetch_add_explicit(&hist[(v >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tid) {
            uint need = shared_need;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (c >= need) { shared_prefix |= (uint(bin) << shift); break; }
                need -= c;
            }
            shared_need = need;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thresh = shared_prefix;
    for (uint b = tid; b < nb; b += 256u) {
        float sc = scores[b];
        uint v = sc > 0.f ? as_type<uint>(sc) : 0u;
        if (v > thresh) {
            uint idx = atomic_fetch_add_explicit(&shared_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) selected[idx] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        uint cnt = atomic_load_explicit(&shared_cnt, memory_order_relaxed);
        for (uint b = 0u; b < nb && cnt < 512u; ++b) {
            float sc = scores[b];
            uint v = sc > 0.f ? as_type<uint>(sc) : 0u;
            if (v == thresh) selected[cnt++] = b;
        }
    }
}

// Batched fused online-softmax global attention + sigmoid output gate (Grid: (24, M, 1), threads: 256).
// Dense below 2052 tokens; automatically QSA top-512 sparse above.
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_global_attn(device const float *qg, device const bfloat *pool_keys,
                       device const bfloat *pool_values, device const uint *idx_selected,
                       device float *out, device const uint *slot_ids,
                       device const uint *slot_pos, constant uint &slot_ctx,
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], sl[8], so[8][256];
    uint h = tg.x, m = tg.y;
    uint s = slot_ids[m], count = slot_pos[m] + 1u;
    device const float *qgh = qg + ulong(m) * 12288u + h * 512u;
    float qr[8], acc[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) {
        qr[u] = qgh[lane + 32u * u];
        acc[u] = 0.f;
    }
    uint kv_off = (h / 12u) * 256u;
    device const bfloat *keys = pool_keys + ulong(s) * slot_ctx * 512u;
    device const bfloat *values = pool_values + ulong(s) * slot_ctx * 512u;
    device const uint *selected = idx_selected + ulong(m) * 512u;
    bool sparse = (count >> 2) > 512u;
    uint tail = count & 3u;
    uint n_attend = sparse ? (2048u + tail) : count;
    float mx = -INFINITY, lv = 0.f;
    for (uint k_idx = sg; k_idx < n_attend; k_idx += 8u) {
        uint t = !sparse ? k_idx : (k_idx < 2048u ? (selected[k_idx >> 2] * 4u + (k_idx & 3u))
                                                  : (count - tail + (k_idx - 2048u)));
        device const bfloat *kt = keys + ulong(t) * 512u + kv_off;
        float d = 0.f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) d = fma(qr[u], float(kt[lane + 32u * u]), d);
        float score = simd_sum(d) * (1.f / 16.f);
        float m_new = max(mx, score);
        float alpha = lv > 0.f ? exp(mx - m_new) : 0.f;
        float beta = exp(score - m_new);
        lv = lv * alpha + beta;
        mx = m_new;
        device const bfloat *vt = values + ulong(t) * 512u + kv_off;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) acc[u] = fma(acc[u], alpha, beta * float(vt[lane + 32u * u]));
    }
    if (!lane) { sm[sg] = mx; sl[sg] = lv; }
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) so[sg][lane + 32u * u] = acc[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_all = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint si = 0u; si < 8u; ++si) if (sl[si] > 0.f) m_all = max(m_all, sm[si]);
    float l_all = 0.f, val = 0.f;
    #pragma clang loop unroll(full)
    for (uint si = 0u; si < 8u; ++si) {
        if (sl[si] > 0.f) {
            float w = exp(sm[si] - m_all);
            l_all += sl[si] * w;
            val = fma(so[si][tid], w, val);
        }
    }
    out[ulong(m) * 6144u + h * 256u + tid] = (val / l_all) * logistic(qgh[256u + tid]);
}

// Per-row exact argmax over logits[M, vocab] (Grid: (M, 1, 1), threads: 256).
[[kernel, max_total_threads_per_threadgroup(256)]]
void batch_argmax_rows(device const float *logits, device uint *out_ids,
                       constant uint &vocab,
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    device const float *lr = logits + ulong(row) * vocab;
    float mv = -INFINITY;
    uint mi = 0u;
    for (uint v = tid; v < vocab; v += 256u) {
        float x = lr[v];
        if (x > mv || (x == mv && v < mi)) { mv = x; mi = v; }
    }
    float sm = simd_max(mv);
    uint winner = simd_min(mv == sm ? mi : 0xFFFFFFFFu);
    if (!lane) { sg_v[sg] = sm; sg_i[sg] = winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float fm = -INFINITY;
        uint fi = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            if (sg_v[s] > fm || (sg_v[s] == fm && sg_i[s] < fi)) { fm = sg_v[s]; fi = sg_i[s]; }
        }
        out_ids[row] = fi;
    }
}
