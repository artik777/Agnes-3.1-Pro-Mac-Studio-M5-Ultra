#include <metal_stdlib>
using namespace metal;

// Batch 1 decode kernels with 256-thread/TG coalesced reductions and FP32 accumulation.
#define ROW uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
#define row (gid >> 5)
#define IDX uint i [[thread_position_in_grid]]
inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * logistic(x); }

// Touch one word per 16 KiB macOS page across all 80 GPU cores so UltraFusion
// allocates physical pages striped across both memory controllers before pread().
[[kernel, max_total_threads_per_threadgroup(256)]]
void touch_slab(device uint *buf, constant uint &num_pages, IDX) {
    if (i < num_pages) buf[ulong(i) * 4096u] = 0u;
}

kernel void embed(device const bfloat *table, device float *h, constant uint &token, IDX) {
    h[i] = float(table[ulong(token) * 2560u + i % 2560u]);
}

inline float4 bf4(uint2 u) { return float4(as_type<bfloat4>(u)); }
inline float q8_dot4(uint w, float4 x) { return dot(float4(as_type<uchar4>(w)), x); }
inline float s8_dot4(uint w, float4 x) { return dot(float4(as_type<char4>(w)), x); }

inline int i8_dot4(uint w, uint x) {
    char4 a = as_type<char4>(w), b = as_type<char4>(x);
    return int(a.x)*int(b.x) + int(a.y)*int(b.y) + int(a.z)*int(b.z) + int(a.w)*int(b.w);
}
inline uint rht_mix(uint x) {
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; return x;
}
// Exact orthogonal 64-element Randomized Walsh-Hadamard Transform in 1 SIMD group (0B SRAM, 10 cycles).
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

// On-load BF16 -> RHT-64 Per-Channel signed int8_t + float scale[N] (1 TG x 256 threads per row).
[[kernel, max_total_threads_per_threadgroup(256)]]
void quantize_bf16_rht64_pc(device const bfloat2 *src, device char2 *dst_q, device float *dst_sc,
                            constant uint2 &rw,
                            uint r [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    uint rows = rw.x, K = rw.y, G = K >> 6;
    if (r >= rows) return;
    ulong row2 = ulong(r) * (K >> 1);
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
    if (!sg && !lane) dst_sc[r] = sc;
    for (uint g = sg; g < G; g += 8u) {
        ulong idx2 = row2 + ulong(g) * 32u + lane;
        float2 v = rht64_simd(float2(src[idx2]), lane);
        dst_q[idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}

// 1-token RHT-64 activation quantizer (1 TG x 256 threads -> char2 dst[K/2] + float sc[1]).
[[kernel, max_total_threads_per_threadgroup(256)]]
void rht64_act1(device const float2 *src, device char2 *dst, device float *dst_sc,
                constant uint &K, uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    uint G = K >> 6;
    float am = 0.f;
    for (uint g = sg; g < G; g += 8u) {
        float2 v = rht64_simd(src[ulong(g) * 32u + lane], lane);
        am = max(am, max(abs(v.x), abs(v.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[0] = sc;
    for (uint g = sg; g < G; g += 8u) {
        ulong idx2 = ulong(g) * 32u + lane;
        float2 v = rht64_simd(src[idx2], lane);
        dst[idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}

// 1,170 GB/s integer int8xint8 -> int32 2-row GEMV for RHT-64 Per-Channel W8A8 decode!
template <int Mode, int RowsPerTG>
inline void pc_linear2_impl(device const char *wq, device const float *wsc,
                            device const char *xi, device const float *xsc,
                            device float *y, device float *h, device const float *inj, uint2 rw,
                            uint tg_id, uint sg, uint lane) {
    uint r0 = tg_id * uint(RowsPerTG) + sg * 2u;
    if (r0 >= rw.x) return;
    uint r1 = min(r0 + 1u, rw.x - 1u);
    uint K16 = rw.y >> 4;
    device const uint4 *x4 = (device const uint4 *)xi;
    device const uint4 *q0 = (device const uint4 *)(wq + ulong(r0) * rw.y);
    device const uint4 *q1 = (device const uint4 *)(wq + ulong(r1) * rw.y);
    int a0 = 0, a1 = 0;
    for (uint c = lane; c < K16; c += 32u) {
        uint4 xv = x4[c];
        uint4 u0 = q0[c], u1 = q1[c];
        a0 += i8_dot4(u0.x, xv.x) + i8_dot4(u0.y, xv.y) + i8_dot4(u0.z, xv.z) + i8_dot4(u0.w, xv.w);
        a1 += i8_dot4(u1.x, xv.x) + i8_dot4(u1.y, xv.y) + i8_dot4(u1.z, xv.z) + i8_dot4(u1.w, xv.w);
    }
    float asc = xsc[0];
    float res0 = float(simd_sum(a0)) * wsc[r0] * asc;
    float res1 = float(simd_sum(a1)) * wsc[r1] * asc;
    if (!lane) {
        if constexpr (Mode == 1) {
            y[r0] = silu(res0 * 0.25f);
            if (r0 + 1u < rw.x) y[r0 + 1u] = silu(res1 * 0.25f);
        } else {
            y[r0] = res0;
            if (r0 + 1u < rw.x) y[r0 + 1u] = res1;
            if constexpr (Mode == 2) {
                float g0 = 2.f * logistic(inj[0] * 0.25f);
                float g1 = 2.f * logistic(inj[1] * 0.25f);
                float g2 = 2.f * logistic(inj[2] * 0.25f);
                float g3 = 2.f * logistic(inj[3] * 0.25f);
                h[r0] += res0 * g0; h[2560u+r0] += res0 * g1; h[5120u+r0] += res0 * g2; h[7680u+r0] += res0 * g3;
                if (r0 + 1u < rw.x) {
                    uint r = r0 + 1u;
                    h[r] += res1 * g0; h[2560u+r] += res1 * g1; h[5120u+r] += res1 * g2; h[7680u+r] += res1 * g3;
                }
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pc_linear2(device const char *wq, device const float *wsc, device const char *xi,
                device const float *xsc, device float *y, constant uint2 &rw,
                uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    pc_linear2_impl<0, 16>(wq, wsc, xi, xsc, y, nullptr, nullptr, rw, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void pc_linear2_inject(device const char *wq, device const float *wsc, device const char *xi,
                       device const float *xsc, device float *y, device float *h,
                       device const float *inj, constant uint2 &rw,
                       uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    pc_linear2_impl<2, 8>(wq, wsc, xi, xsc, y, h, inj, rw, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pc_hc_down_inject(device const char *wq_down, device const float *wsc_down,
                       device const bfloat *w_inj, device const char *xi,
                       device const float *xsc, device const float *norm,
                       device float *low, device float *inj,
                       uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    float s = 0.f;
    if (r < 320u) {
        device const uint4 *q = (device const uint4 *)(wq_down + ulong(r) * 10240u);
        device const uint4 *x4 = (device const uint4 *)xi;
        int isum = 0;
        for (uint c = tid; c < 640u; c += 256u) {
            uint4 u = q[c], xv = x4[c];
            isum += i8_dot4(u.x, xv.x) + i8_dot4(u.y, xv.y) + i8_dot4(u.z, xv.z) + i8_dot4(u.w, xv.w);
        }
        s = float(simd_sum(isum)) * wsc_down[r] * xsc[0];
    } else {
        device const uint4 *w8 = (device const uint4 *)(w_inj + ulong(r - 320u) * 10240u);
        device const float4 *x4 = (device const float4 *)norm;
        float4 acc = 0.f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 5u; ++it) {
            uint j = it * 256u + tid;
            uint4 u = w8[j];
            acc = fma(bf4(u.xy), x4[j*2u], fma(bf4(u.zw), x4[j*2u+1u], acc));
        }
        s = simd_sum((acc.x + acc.z) + (acc.y + acc.w));
    }
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float total = simd_sum(lane < 8u ? sg_sum[lane] : 0.f);
        if (!lane) {
            if (r >= 320u) inj[r - 320u] = total;
            else low[r] = silu(total * 0.25f);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pc_hc_up_mix(device const char *wq, device const float *wsc,
                  device const char *xi, device const float *xsc,
                  device const float *norm, device float *x, ROW) {
    device const uint4 *x4 = (device const uint4 *)xi;
    uint4 xv = lane < 20u ? x4[lane] : uint4(0u);
    float asc = xsc[0];
    float g[4];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        int d = 0;
        ulong rr = ulong(s * 2560u + row);
        if (lane < 20u) {
            uint4 u = ((device const uint4 *)(wq + rr * 320u))[lane];
            d = i8_dot4(u.x, xv.x) + i8_dot4(u.y, xv.y) + i8_dot4(u.z, xv.z) + i8_dot4(u.w, xv.w);
        }
        g[s] = float(simd_sum(d)) * wsc[rr] * asc;
    }
    if (!lane) {
        x[row] = 0.25f * (norm[row] * logistic(g[0]) +
                          norm[2560u + row] * logistic(g[1]) +
                          norm[5120u + row] * logistic(g[2]) +
                          norm[7680u + row] * logistic(g[3]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pc_linear_swiglu(device const char *wg, device const float *sgw,
                      device const char *wu, device const float *suw,
                      device const char *xi, device const float *xsc,
                      device float *out, ROW) {
    device const uint4 *x4 = (device const uint4 *)xi;
    device const uint4 *qg = (device const uint4 *)(wg + ulong(row) * 2560u);
    device const uint4 *qu = (device const uint4 *)(wu + ulong(row) * 2560u);
    int ag = 0, au = 0;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 5u; ++it) {
        uint c = it * 32u + lane;
        uint4 xv = x4[c], vg = qg[c], vu = qu[c];
        ag += i8_dot4(vg.x, xv.x) + i8_dot4(vg.y, xv.y) + i8_dot4(vg.z, xv.z) + i8_dot4(vg.w, xv.w);
        au += i8_dot4(vu.x, xv.x) + i8_dot4(vu.y, xv.y) + i8_dot4(vu.z, xv.z) + i8_dot4(vu.w, xv.w);
    }
    float asc = xsc[0];
    float g = float(simd_sum(ag)) * sgw[row] * asc;
    float u = float(simd_sum(au)) * suw[row] * asc;
    if (!lane) out[row] = silu(g) * u;
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void pc_lm_argmax_p1(device const char *wq, device const float *wsc,
                     device const char *xi, device const float *xsc,
                     device float *tile_val, device uint *tile_id, constant uint2 &rw,
                     uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    uint r0 = tg_id * 16u + sg * 2u;
    float best_v = -INFINITY; uint best_i = 0u;
    if (r0 < rw.x) {
        uint r1 = min(r0 + 1u, rw.x - 1u);
        uint K16 = rw.y >> 4;
        device const uint4 *x4 = (device const uint4 *)xi;
        device const uint4 *q0 = (device const uint4 *)(wq + ulong(r0) * rw.y);
        device const uint4 *q1 = (device const uint4 *)(wq + ulong(r1) * rw.y);
        int a0 = 0, a1 = 0;
        for (uint c = lane; c < K16; c += 32u) {
            uint4 xv = x4[c], u0 = q0[c], u1 = q1[c];
            a0 += i8_dot4(u0.x, xv.x) + i8_dot4(u0.y, xv.y) + i8_dot4(u0.z, xv.z) + i8_dot4(u0.w, xv.w);
            a1 += i8_dot4(u1.x, xv.x) + i8_dot4(u1.y, xv.y) + i8_dot4(u1.z, xv.z) + i8_dot4(u1.w, xv.w);
        }
        float asc = xsc[0];
        float res0 = float(simd_sum(a0)) * wsc[r0] * asc;
        float res1 = float(simd_sum(a1)) * wsc[r1] * asc;
        if (!isfinite(res0) || (r0 + 1u < rw.x && !isfinite(res1))) best_v = NAN;
        else if (r0 + 1u < rw.x && res1 > res0) { best_v = res1; best_i = r0 + 1u; }
        else { best_v = res0; best_i = r0; }
    }
    if (!lane) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float mv = -INFINITY; uint mi = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            float v = sg_v[s];
            if (isnan(v)) { mv = NAN; break; }
            if (v > mv || (v == mv && sg_i[s] < mi)) { mv = v; mi = sg_i[s]; }
        }
        tile_val[tg_id] = mv; tile_id[tg_id] = mi;
    }
}

// In-place repack G64 expert weights (centered s8 + Scale2) -> RHT-64 Per-Channel signed int8 + float scale[512*rows].
// 1 TG x 256 threads per row (completely disjoint rows -> 100% race-free in-place, saves 8.8 GiB RAM!).
template <typename Scale2>
[[kernel, max_total_threads_per_threadgroup(256)]]
void repack_expert_rht64_pc(device char2 *w, device const Scale2 *sb, device float *dst_sc,
                            constant uint2 &rg, // {total_rows (512*rows), G (K/64)}
                            uint r [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    uint total_rows = rg.x, G = rg.y;
    if (r >= total_rows) return;
    ulong row2 = ulong(r) * (G * 32u);
    device const Scale2 *rsb = sb + ulong(r) * G;
    float am = 0.f;
    for (uint g = sg; g < G; g += 8u) {
        float2 p = float2(rsb[g]);
        float2 v = float2(w[row2 + ulong(g) * 32u + lane]) * p.x + p.y;
        v = rht64_simd(v, lane);
        am = max(am, max(abs(v.x), abs(v.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[r] = sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = sg; g < G; g += 8u) {
        ulong idx2 = row2 + ulong(g) * 32u + lane;
        float2 p = float2(rsb[g]);
        float2 v = float2(w[idx2]) * p.x + p.y;
        v = rht64_simd(v, lane);
        w[idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}
template [[host_name("repack_expert_rht64_pcbfloat")]] kernel void repack_expert_rht64_pc<bfloat2>(device char2*, device const bfloat2*, device float*, constant uint2&, uint, uint, uint);
template [[host_name("repack_expert_rht64_pchalf")]]   kernel void repack_expert_rht64_pc<half2>(device char2*, device const half2*, device float*, constant uint2&, uint, uint, uint);

// 10-slot RHT-64 activation quantizer for pc_expert_down_combine (10 TGs x 256 threads, K=640).
[[kernel, max_total_threads_per_threadgroup(256)]]
void rht64_act10(device const float2 *mid, device char2 *dst, device float *dst_sc,
                 uint slot [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_am[8];
    ulong base2 = ulong(slot) * 320u;
    float am = 0.f;
    for (uint g = sg; g < 10u; g += 8u) {
        float2 v = rht64_simd(mid[base2 + ulong(g) * 32u + lane], lane);
        am = max(am, max(abs(v.x), abs(v.y)));
    }
    am = simd_max(am);
    if (!lane) sg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = simd_max(lane < 8u ? sg_am[lane] : 0.f);
    float sc = max(rmax * (1.f / 127.f), 1e-20f);
    float inv = rmax > 0.f ? 127.f / rmax : 0.f;
    if (!sg && !lane) dst_sc[slot] = sc;
    for (uint g = sg; g < 10u; g += 8u) {
        ulong idx2 = base2 + ulong(g) * 32u + lane;
        float2 v = rht64_simd(mid[idx2], lane);
        dst[idx2] = char2(clamp(rint(v * inv), -127.f, 127.f));
    }
}

// Pure integer i8_u4 expert_up for RHT-64 PC experts (1,170 GB/s path!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pc_expert_up(device const char *w, device const float *wsc,
                  device const uint *ids, device const char *xi, device const float *xsc,
                  device float *out, ROW) {
    uint id = ids[row / 640u], r = row % 640u;
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const uint4 *x4 = (device const uint4 *)xi;
    device const uint4 *wg = (device const uint4 *)(w + row_g * 2560u);
    device const uint4 *wu = (device const uint4 *)(w + row_u * 2560u);
    int ag = 0, au = 0;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 5u; ++it) {
        uint c = it * 32u + lane;
        uint4 xv = x4[c], vg = wg[c], vu = wu[c];
        ag += i8_dot4(vg.x, xv.x) + i8_dot4(vg.y, xv.y) + i8_dot4(vg.z, xv.z) + i8_dot4(vg.w, xv.w);
        au += i8_dot4(vu.x, xv.x) + i8_dot4(vu.y, xv.y) + i8_dot4(vu.z, xv.z) + i8_dot4(vu.w, xv.w);
    }
    float asc = xsc[0];
    float g = float(simd_sum(ag)) * wsc[row_g] * asc;
    float u = float(simd_sum(au)) * wsc[row_u] * asc;
    if (!lane) out[row] = silu(g) * u;
}

// Pure integer i8_u4 10-expert down_proj + combine + inject for RHT-64 PC experts!
[[kernel, max_total_threads_per_threadgroup(128)]]
void pc_expert_down_combine(device const char *w, device const float *wsc,
                            device const uint *ids, device const float *probs,
                            device const char *midI8, device const float *midSc,
                            device const float *sharedGate, device float *moe,
                            device float *h, device const float *inj, ROW) {
    float total = 0.f;
    for (uint slot = 0u; slot < 10u; ++slot) {
        uint id = ids[slot];
        ulong erow = ulong(id) * 2560u + row;
        device const uint4 *w16 = (device const uint4 *)(w + erow * 640u);
        device const uint4 *x16 = (device const uint4 *)(midI8 + slot * 640u);
        uint4 wv = w16[lane], xv = x16[lane];
        int d = i8_dot4(wv.x, xv.x) + i8_dot4(wv.y, xv.y) + i8_dot4(wv.z, xv.z) + i8_dot4(wv.w, xv.w);
        if (lane < 8u) {
            uint4 wv2 = w16[32u + lane], xv2 = x16[32u + lane];
            d += i8_dot4(wv2.x, xv2.x) + i8_dot4(wv2.y, xv2.y) + i8_dot4(wv2.z, xv2.z) + i8_dot4(wv2.w, xv2.w);
        }
        total = fma(float(simd_sum(d)), probs[slot] * wsc[erow] * midSc[slot], total);
    }
    if (!lane) {
        float val = total + moe[row] * logistic(sharedGate[0]);
        moe[row] = val;
        h[row] += val * (2.f * logistic(inj[0] * 0.25f));
        h[2560u + row] += val * (2.f * logistic(inj[1] * 0.25f));
        h[5120u + row] += val * (2.f * logistic(inj[2] * 0.25f));
        h[7680u + row] += val * (2.f * logistic(inj[3] * 0.25f));
    }
}

// In-place XOR 0x80 flips uint8 [0..255] -> centered signed int8 [-128..127] for Metal 4 NAX!
[[kernel, max_total_threads_per_threadgroup(256)]]
void flip_u8_to_s8(device uint *w, constant uint &n_u32, IDX) {
    if (i < n_u32) w[i] ^= 0x80808080u;
}

// Interleave separate 16-bit scales and biases into one coalesced {scale, bias} buffer on load.
// mode=0: raw copy (Q6); mode=1: bfloat center (b+128*s); mode=2: half center (b+128*s).
[[kernel, max_total_threads_per_threadgroup(256)]]
void interleave_sb(device const ushort *s, device const ushort *b, device ushort2 *out,
                   constant uint2 &nm, IDX) {
    if (i >= nm.x) return;
    if (nm.y == 0u) {
        out[i] = ushort2(s[i], b[i]);
    } else if (nm.y == 1u) {
        float sf = float(as_type<bfloat>(s[i])), bf = float(as_type<bfloat>(b[i]));
        out[i] = ushort2(s[i], as_type<ushort>(bfloat(bf + 128.f * sf)));
    } else {
        float sf = float(as_type<half>(s[i])), bf = float(as_type<half>(b[i]));
        out[i] = ushort2(s[i], as_type<ushort>(half(bf + 128.f * sf)));
    }
}

// On-load BF16 -> centered signed int8 Q8 G64 with LS1 refinement & group-major half2 {scale, bias+128*scale}.
// Group-major metadata [G, rows] is 100% coalesced for BOTH 1-token decode and Metal 4 NAX W8A8!
[[kernel, max_total_threads_per_threadgroup(256)]]
void quantize_bf16_q8(device const bfloat2 *src, device char *dst_q, device half2 *dst_sb,
                      constant uint2 &rg, ROW) {
    uint rows = rg.x, G = rg.y;
    if (row >= rows * G) return;
    uint base = row * 32u + lane;
    float2 v = float2(src[base]);
    float lo = simd_min(min(v.x, v.y));
    float hi = simd_max(max(v.x, v.y));
    half h_bi = half(lo);
    float fb = float(h_bi);
    float span = max(hi - fb, 0.f);
    half h_sc = span > 0.f ? half(span / 255.f) : half(0.f);
    float fs = float(h_sc);
    float inv = fs > 0.f ? 1.f / fs : 0.f;
    float q0 = clamp(rint((v.x - fb) * inv), 0.f, 255.f);
    float q1 = clamp(rint((v.y - fb) * inv), 0.f, 255.f);
    float e0 = (q0 * fs + fb) - v.x, e1 = (q1 * fs + fb) - v.y;
    float best_mse = simd_sum(e0 * e0 + e1 * e1);
    float mx = simd_sum(v.x + v.y) * (1.f / 64.f);
    float mq = simd_sum(q0 + q1) * (1.f / 64.f);
    float dq0 = q0 - mq, dq1 = q1 - mq;
    float vq = simd_sum(dq0 * dq0 + dq1 * dq1);
    float cov = simd_sum(dq0 * (v.x - mx) + dq1 * (v.y - mx));
    if (vq > 0.f) {
        half n_sc = half(cov / vq);
        float nfs = float(n_sc);
        half n_bi = half(mx - nfs * mq);
        float nfb = float(n_bi);
        if (nfs > 0.f && isfinite(nfs) && isfinite(nfb)) {
            float ninv = 1.f / nfs;
            float nq0 = clamp(rint((v.x - nfb) * ninv), 0.f, 255.f);
            float nq1 = clamp(rint((v.y - nfb) * ninv), 0.f, 255.f);
            float ne0 = (nq0 * nfs + nfb) - v.x, ne1 = (nq1 * nfs + nfb) - v.y;
            float nmse = simd_sum(ne0 * ne0 + ne1 * ne1);
            if (nmse < best_mse) {
                h_sc = n_sc; h_bi = n_bi; q0 = nq0; q1 = nq1;
            }
        }
    }
    uint ob = row * 64u + lane * 2u;
    dst_q[ob]      = char(int(q0) - 128);
    dst_q[ob + 1u] = char(int(q1) - 128);
    if (!lane) {
        uint r = row / G, g = row % G;
        half h_bic = half(float(h_bi) + 128.f * float(h_sc));
        dst_sb[ulong(g) * rows + r] = half2(h_sc, h_bic);
    }
}

// 128-bit uint4 coalesced 2-row signed Q8 G64 GEMV (group-major half2 {scale, bias_centered}).
template <int Mode, int RowsPerTG>
inline void q8_linear2_impl(device const char *wq, device const half2 *wsb,
                            device const float *x, device float *y,
                            device float *h, device const float *inj, uint2 rw,
                            uint tg_id, uint sg, uint lane) {
    uint r0 = tg_id * uint(RowsPerTG) + sg * 2u;
    if (r0 >= rw.x) return;
    uint r1 = min(r0 + 1u, rw.x - 1u);
    uint K16 = rw.y >> 4;
    device const float4 *x4 = (device const float4 *)x;
    device const uint4 *q0 = (device const uint4 *)(wq + ulong(r0) * rw.y);
    device const uint4 *q1 = (device const uint4 *)(wq + ulong(r1) * rw.y);
    float a0 = 0.f, a1 = 0.f;
    for (uint c = lane; c < K16; c += 32u) {
        uint g = c >> 2, xb = c << 2;
        float4 xf0 = x4[xb], xf1 = x4[xb+1u], xf2 = x4[xb+2u], xf3 = x4[xb+3u];
        float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
        float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
        uint4 u0 = q0[c], u1 = q1[c];
        ulong gm = ulong(g) * rw.x;
        float2 sb0 = float2(wsb[gm + r0]), sb1 = float2(wsb[gm + r1]);
        float d0 = s8_dot4(u0.x, xf0) + s8_dot4(u0.y, xf1) + s8_dot4(u0.z, xf2) + s8_dot4(u0.w, xf3);
        float d1 = s8_dot4(u1.x, xf0) + s8_dot4(u1.y, xf1) + s8_dot4(u1.z, xf2) + s8_dot4(u1.w, xf3);
        a0 = fma(d0, sb0.x, fma(xsum, sb0.y, a0));
        a1 = fma(d1, sb1.x, fma(xsum, sb1.y, a1));
    }
    float res0 = simd_sum(a0), res1 = simd_sum(a1);
    if (!lane) {
        y[r0] = res0;
        if (r0 + 1u < rw.x) y[r0 + 1u] = res1;
        if constexpr (Mode == 2) {
            float g0 = 2.f * logistic(inj[0] * 0.25f);
            float g1 = 2.f * logistic(inj[1] * 0.25f);
            float g2 = 2.f * logistic(inj[2] * 0.25f);
            float g3 = 2.f * logistic(inj[3] * 0.25f);
            h[r0] += res0 * g0; h[2560u+r0] += res0 * g1; h[5120u+r0] += res0 * g2; h[7680u+r0] += res0 * g3;
            if (r0 + 1u < rw.x) {
                uint r = r0 + 1u;
                h[r] += res1 * g0; h[2560u+r] += res1 * g1; h[5120u+r] += res1 * g2; h[7680u+r] += res1 * g3;
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void q8_linear2(device const char *wq, device const half2 *wsb, device const float *x,
                device float *y, constant uint2 &rw,
                uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    q8_linear2_impl<0, 16>(wq, wsb, x, y, nullptr, nullptr, rw, tg_id, sg, lane);
}

// Fused Q8 LM head + per-TG tile-argmax (15520 TGs -> eliminates 993 KB logit write + CPU scan).
[[kernel, max_total_threads_per_threadgroup(256)]]
void q8_lm_argmax_p1(device const char *wq, device const half2 *wsb, device const float *x,
                     device float *tile_val, device uint *tile_id, constant uint2 &rw,
                     uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    uint r0 = tg_id * 16u + sg * 2u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    if (r0 < rw.x) {
        uint r1 = min(r0 + 1u, rw.x - 1u);
        uint K16 = rw.y >> 4;
        device const float4 *x4 = (device const float4 *)x;
        device const uint4 *q0 = (device const uint4 *)(wq + ulong(r0) * rw.y);
        device const uint4 *q1 = (device const uint4 *)(wq + ulong(r1) * rw.y);
        float a0 = 0.f, a1 = 0.f;
        for (uint c = lane; c < K16; c += 32u) {
            uint g = c >> 2, xb = c << 2;
            float4 xf0 = x4[xb], xf1 = x4[xb+1u], xf2 = x4[xb+2u], xf3 = x4[xb+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
            uint4 u0 = q0[c], u1 = q1[c];
            ulong gm = ulong(g) * rw.x;
            float2 sb0 = float2(wsb[gm + r0]), sb1 = float2(wsb[gm + r1]);
            float d0 = s8_dot4(u0.x, xf0) + s8_dot4(u0.y, xf1) + s8_dot4(u0.z, xf2) + s8_dot4(u0.w, xf3);
            float d1 = s8_dot4(u1.x, xf0) + s8_dot4(u1.y, xf1) + s8_dot4(u1.z, xf2) + s8_dot4(u1.w, xf3);
            a0 = fma(d0, sb0.x, fma(xsum, sb0.y, a0));
            a1 = fma(d1, sb1.x, fma(xsum, sb1.y, a1));
        }
        float res0 = simd_sum(a0), res1 = simd_sum(a1);
        if (!isfinite(res0) || (r0 + 1u < rw.x && !isfinite(res1))) {
            best_v = NAN;
        } else if (r0 + 1u < rw.x && res1 > res0) {
            best_v = res1; best_i = r0 + 1u;
        } else {
            best_v = res0; best_i = r0;
        }
    }
    if (!lane) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float mv = -INFINITY; uint mi = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            float v = sg_v[s];
            if (isnan(v)) { mv = NAN; break; }
            if (v > mv || (v == mv && sg_i[s] < mi)) { mv = v; mi = sg_i[s]; }
        }
        tile_val[tg_id] = mv;
        tile_id[tg_id] = mi;
    }
}

// Fused BF16 LM head + per-TG tile-argmax.
[[kernel, max_total_threads_per_threadgroup(256)]]
void bf16_lm_argmax_p1(device const bfloat *w, device const float *x,
                       device float *tile_val, device uint *tile_id, constant uint2 &rw,
                       uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    uint r0 = tg_id * 16u + sg * 2u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    if (r0 < rw.x) {
        uint r1 = min(r0 + 1u, rw.x - 1u);
        uint K8 = rw.y >> 3;
        device const float4 *x4 = (device const float4 *)x;
        device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * rw.y);
        device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * rw.y);
        float4 a0 = 0.f, a1 = 0.f;
        uint j = lane;
        for (; j + 32u < K8; j += 64u) {
            uint j1 = j + 32u;
            float4 x0a = x4[j*2u], x0b = x4[j*2u+1u];
            uint4 u0 = w0[j], v0 = w1[j];
            a0 = fma(bf4(u0.xy), x0a, fma(bf4(u0.zw), x0b, a0));
            a1 = fma(bf4(v0.xy), x0a, fma(bf4(v0.zw), x0b, a1));
            float4 x1a = x4[j1*2u], x1b = x4[j1*2u+1u];
            uint4 u1 = w0[j1], v1 = w1[j1];
            a0 = fma(bf4(u1.xy), x1a, fma(bf4(u1.zw), x1b, a0));
            a1 = fma(bf4(v1.xy), x1a, fma(bf4(v1.zw), x1b, a1));
        }
        for (; j < K8; j += 32u) {
            float4 xa = x4[j*2u], xb = x4[j*2u+1u];
            uint4 u0 = w0[j], v0 = w1[j];
            a0 = fma(bf4(u0.xy), xa, fma(bf4(u0.zw), xb, a0));
            a1 = fma(bf4(v0.xy), xa, fma(bf4(v0.zw), xb, a1));
        }
        float res0 = simd_sum((a0.x + a0.z) + (a0.y + a0.w));
        float res1 = simd_sum((a1.x + a1.z) + (a1.y + a1.w));
        if (!isfinite(res0) || (r0 + 1u < rw.x && !isfinite(res1))) {
            best_v = NAN;
        } else if (r0 + 1u < rw.x && res1 > res0) {
            best_v = res1; best_i = r0 + 1u;
        } else {
            best_v = res0; best_i = r0;
        }
    }
    if (!lane) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float mv = -INFINITY; uint mi = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            float v = sg_v[s];
            if (isnan(v)) { mv = NAN; break; }
            if (v > mv || (v == mv && sg_i[s] < mi)) { mv = v; mi = sg_i[s]; }
        }
        tile_val[tg_id] = mv;
        tile_id[tg_id] = mi;
    }
}

// Phase 2 argmax reduction across 15520 tiles (1 TG x 256 threads -> out[0]=id, out[1]=finite_ok).
[[kernel, max_total_threads_per_threadgroup(256)]]
void argmax_p2(device const float *tile_val, device const uint *tile_id,
               device uint *out, constant uint &num_tiles,
               uint tid [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    float mv = -INFINITY;
    uint mi = 0u;
    bool ok = true;
    for (uint t = tid; t < num_tiles; t += 256u) {
        float v = tile_val[t];
        if (!isfinite(v)) { ok = false; }
        else if (v > mv || (v == mv && tile_id[t] < mi)) { mv = v; mi = tile_id[t]; }
    }
    if (!ok) mv = NAN;
    float sm = simd_max(mv);
    bool any_nan = simd_any(isnan(mv));
    uint winner = simd_min((!any_nan && mv == sm) ? mi : 0xFFFFFFFFu);
    if (!lane) { sg_v[sg] = any_nan ? NAN : sm; sg_i[sg] = winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float fm = -INFINITY; uint fi = 0u; uint fok = 1u;
        for (uint s = 0u; s < 8u; ++s) {
            float v = sg_v[s];
            if (!isfinite(v)) { fok = 0u; break; }
            if (v > fm || (v == fm && sg_i[s] < fi)) { fm = v; fi = sg_i[s]; }
        }
        out[0] = fi;
        out[1] = fok;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void q8_linear2_inject(device const char *wq, device const half2 *wsb, device const float *x,
                       device float *y, device float *h, device const float *inj, constant uint2 &rw,
                       uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    q8_linear2_impl<2, 8>(wq, wsb, x, y, h, inj, rw, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void q8_hc_down_inject(device const char *wq_down, device const half2 *wsb_down,
                       device const bfloat *w_inj, device const float *norm,
                       device float *low, device float *inj,
                       uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    device const float4 *x4 = (device const float4 *)norm;
    float s = 0.f;
    if (r < 320u) {
        device const uint4 *q = (device const uint4 *)(wq_down + ulong(r) * 10240u);
        for (uint c = tid; c < 640u; c += 256u) {
            uint g = c >> 2, xb = c << 2;
            float4 xf0 = x4[xb], xf1 = x4[xb+1u], xf2 = x4[xb+2u], xf3 = x4[xb+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
            uint4 u = q[c];
            float2 p = float2(wsb_down[ulong(g) * 320u + r]);
            float d = s8_dot4(u.x, xf0) + s8_dot4(u.y, xf1) + s8_dot4(u.z, xf2) + s8_dot4(u.w, xf3);
            s = fma(d, p.x, fma(xsum, p.y, s));
        }
    } else {
        device const uint4 *w8 = (device const uint4 *)(w_inj + ulong(r - 320u) * 10240u);
        float4 acc = 0.f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 5u; ++it) {
            uint j = it * 256u + tid;
            uint4 u = w8[j];
            acc = fma(bf4(u.xy), x4[j*2u], fma(bf4(u.zw), x4[j*2u+1u], acc));
        }
        s = (acc.x + acc.z) + (acc.y + acc.w);
    }
    s = simd_sum(s);
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float total = simd_sum(lane < 8u ? sg_sum[lane] : 0.f);
        if (!lane) {
            if (r >= 320u) inj[r - 320u] = total;
            else low[r] = silu(total * 0.25f);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void q8_hc_up_mix(device const char *wq, device const half2 *wsb,
                  device const float *low, device const float *norm, device float *x, ROW) {
    device const float4 *x4 = (device const float4 *)low;
    float4 xf0 = 0.f, xf1 = 0.f, xf2 = 0.f, xf3 = 0.f;
    float xsum = 0.f;
    if (lane < 20u) {
        uint xb = lane << 2;
        xf0 = x4[xb]; xf1 = x4[xb+1u]; xf2 = x4[xb+2u]; xf3 = x4[xb+3u];
        float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
        xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
    }
    float g[4];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        float v = 0.f;
        if (lane < 20u) {
            ulong rr = ulong(s * 2560u + row);
            uint4 u = ((device const uint4 *)(wq + rr * 320u))[lane];
            float2 sb = float2(wsb[ulong(lane >> 2) * 10240u + rr]);
            float d = s8_dot4(u.x, xf0) + s8_dot4(u.y, xf1) + s8_dot4(u.z, xf2) + s8_dot4(u.w, xf3);
            v = fma(d, sb.x, xsum * sb.y);
        }
        g[s] = simd_sum(v);
    }
    if (!lane) {
        x[row] = 0.25f * (norm[row] * logistic(g[0]) +
                          norm[2560u + row] * logistic(g[1]) +
                          norm[5120u + row] * logistic(g[2]) +
                          norm[7680u + row] * logistic(g[3]));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void q8_linear_swiglu(device const char *wg, device const half2 *sbg,
                      device const char *wu, device const half2 *sbu,
                      device const float *x, device float *out, ROW) {
    device const float4 *x4 = (device const float4 *)x;
    device const uint4 *qg = (device const uint4 *)(wg + ulong(row) * 2560u);
    device const uint4 *qu = (device const uint4 *)(wu + ulong(row) * 2560u);
    float ag = 0.f, au = 0.f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 5u; ++it) {
        uint c = it * 32u + lane, g = c >> 2, xb = c << 2;
        float4 xf0 = x4[xb], xf1 = x4[xb+1u], xf2 = x4[xb+2u], xf3 = x4[xb+3u];
        float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
        float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
        uint4 vg = qg[c], vu = qu[c];
        ulong gm = ulong(g) * 640u + row;
        float2 pg = float2(sbg[gm]), pu = float2(sbu[gm]);
        float dg = s8_dot4(vg.x, xf0) + s8_dot4(vg.y, xf1) + s8_dot4(vg.z, xf2) + s8_dot4(vg.w, xf3);
        float du = s8_dot4(vu.x, xf0) + s8_dot4(vu.y, xf1) + s8_dot4(vu.z, xf2) + s8_dot4(vu.w, xf3);
        ag = fma(dg, pg.x, fma(xsum, pg.y, ag));
        au = fma(du, pu.x, fma(xsum, pu.y, au));
    }
    float g = simd_sum(ag), u = simd_sum(au);
    if (!lane) out[row] = silu(g) * u;
}

// 128-bit uint4 coalesced 2-row BF16 GEMV (8 bfloats = 16B/load, 256 threads = 16 rows/TG).
template <int Mode, int RowsPerTG>
inline void linear2_impl(device const bfloat *w, device const float *x, device float *y,
                         device float *h, device const float *inj, uint2 rw,
                         uint tg_id, uint sg, uint lane) {
    uint r0 = tg_id * uint(RowsPerTG) + sg * 2u;
    if (r0 >= rw.x) return;
    uint r1 = min(r0 + 1u, rw.x - 1u);
    uint K8 = rw.y >> 3;
    device const float4 *x4 = (device const float4 *)x;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * rw.y);
    device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * rw.y);
    float4 a0 = 0.f, a1 = 0.f;
    uint j = lane;
    for (; j + 32u < K8; j += 64u) {
        uint j1 = j + 32u;
        float4 x0a = x4[j*2u], x0b = x4[j*2u+1u];
        uint4 u0 = w0[j], v0 = w1[j];
        a0 = fma(bf4(u0.xy), x0a, fma(bf4(u0.zw), x0b, a0));
        a1 = fma(bf4(v0.xy), x0a, fma(bf4(v0.zw), x0b, a1));
        float4 x1a = x4[j1*2u], x1b = x4[j1*2u+1u];
        uint4 u1 = w0[j1], v1 = w1[j1];
        a0 = fma(bf4(u1.xy), x1a, fma(bf4(u1.zw), x1b, a0));
        a1 = fma(bf4(v1.xy), x1a, fma(bf4(v1.zw), x1b, a1));
    }
    for (; j < K8; j += 32u) {
        float4 xa = x4[j*2u], xb = x4[j*2u+1u];
        uint4 u0 = w0[j], v0 = w1[j];
        a0 = fma(bf4(u0.xy), xa, fma(bf4(u0.zw), xb, a0));
        a1 = fma(bf4(v0.xy), xa, fma(bf4(v0.zw), xb, a1));
    }
    float s0 = simd_sum((a0.x + a0.z) + (a0.y + a0.w));
    float s1 = simd_sum((a1.x + a1.z) + (a1.y + a1.w));
    if (!lane) {
        if constexpr (Mode == 1) {
            y[r0] = silu(s0 * 0.25f);
            if (r0 + 1u < rw.x) y[r0 + 1u] = silu(s1 * 0.25f);
        } else {
            y[r0] = s0;
            if (r0 + 1u < rw.x) y[r0 + 1u] = s1;
            if constexpr (Mode == 2) {
                float g0 = 2.f * logistic(inj[0] * 0.25f);
                float g1 = 2.f * logistic(inj[1] * 0.25f);
                float g2 = 2.f * logistic(inj[2] * 0.25f);
                float g3 = 2.f * logistic(inj[3] * 0.25f);
                h[r0] += s0 * g0; h[2560u+r0] += s0 * g1; h[5120u+r0] += s0 * g2; h[7680u+r0] += s0 * g3;
                if (r0 + 1u < rw.x) {
                    uint r = r0 + 1u;
                    h[r] += s1 * g0; h[2560u+r] += s1 * g1; h[5120u+r] += s1 * g2; h[7680u+r] += s1 * g3;
                }
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void linear2(device const bfloat *w, device const float *x, device float *y, constant uint2 &rw,
             uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
             uint lane [[thread_index_in_simdgroup]]) {
    linear2_impl<0, 16>(w, x, y, nullptr, nullptr, rw, tg_id, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void linear2_hc_down(device const bfloat *w, device const float *x, device float *y, constant uint2 &rw,
                     uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    linear2_impl<1, 16>(w, x, y, nullptr, nullptr, rw, tg_id, sg, lane);
}

// Split-K 256-thread/TG 128-bit uint4 kernel for wide, low-row HC projections (324 TGs).
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_down_inject(device const bfloat *w_down, device const bfloat *w_inj,
                    device const float *norm, device float *low, device float *inj,
                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    bool is_inj = r >= 320u;
    device const uint4 *w8 = (device const uint4 *)((is_inj ? w_inj + ulong(r - 320u) * 10240u
                                                            : w_down + ulong(r) * 10240u));
    device const float4 *x4 = (device const float4 *)norm;
    float4 acc = 0.f;
    // 1280 uint4s / 256 threads = 5 iterations per thread (fully unrolled).
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 5u; ++it) {
        uint j = it * 256u + tid;
        uint4 u = w8[j];
        acc = fma(bf4(u.xy), x4[j*2u], fma(bf4(u.zw), x4[j*2u+1u], acc));
    }
    float s = simd_sum((acc.x + acc.z) + (acc.y + acc.w));
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float total = simd_sum(lane < 8u ? sg_sum[lane] : 0.f);
        if (!lane) {
            if (is_inj) inj[r - 320u] = total;
            else low[r] = silu(total * 0.25f);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void linear2_inject(device const bfloat *w, device const float *x, device float *y,
                    device float *h, device const float *inj, constant uint2 &rw,
                    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    linear2_impl<2, 8>(w, x, y, h, inj, rw, tg_id, sg, lane);
}

// Fused shared-expert gate + up + SwiGLU; 128-bit uint4 loads, reads x[2560] once per row.
[[kernel, max_total_threads_per_threadgroup(256)]]
void linear_swiglu(device const bfloat *wg, device const bfloat *wu, device const float *x,
                   device float *out, ROW) {
    device const float4 *x4 = (device const float4 *)x;
    device const uint4 *g8 = (device const uint4 *)(wg + ulong(row) * 2560u);
    device const uint4 *u8 = (device const uint4 *)(wu + ulong(row) * 2560u);
    float4 ag = 0.f, au = 0.f;
    // 320 uint4s / 32 lanes = 10 iterations (2x unrolled = 5 steps).
    for (uint j = lane; j < 320u; j += 64u) {
        uint j1 = j + 32u;
        float4 x0a = x4[j*2u], x0b = x4[j*2u+1u];
        float4 x1a = x4[j1*2u], x1b = x4[j1*2u+1u];
        uint4 wg0 = g8[j], wg1 = g8[j1], wu0 = u8[j], wu1 = u8[j1];
        ag = fma(bf4(wg0.xy), x0a, fma(bf4(wg0.zw), x0b, ag));
        au = fma(bf4(wu0.xy), x0a, fma(bf4(wu0.zw), x0b, au));
        ag = fma(bf4(wg1.xy), x1a, fma(bf4(wg1.zw), x1b, ag));
        au = fma(bf4(wu1.xy), x1a, fma(bf4(wu1.zw), x1b, au));
    }
    float g = simd_sum((ag.x + ag.z) + (ag.y + ag.w));
    float u = simd_sum((au.x + au.z) + (au.y + au.w));
    if (!lane) out[row] = silu(g) * u;
}

// 4 threadgroups of 256 threads (1 TG per hyper-connection stream).
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_norm(device const float *h, device const bfloat *w, device float *out,
             uint stream [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    device const float4 *h4 = (device const float4 *)(h + stream * 2560u);
    device const bfloat4 *w4 = (device const bfloat4 *)(w + stream * 2560u);
    device float4 *o4 = (device float4 *)(out + stream * 2560u);
    float s = 0.f;
    for (uint j = tid; j < 640u; j += 256u) {
        float4 v = h4[j];
        s += dot(v, v);
    }
    s = simd_sum(s);
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = lane < 8u ? sg_sum[lane] : 0.f;
    float inv = rsqrt(simd_sum(total) / 2560.f + 1e-6f);
    for (uint j = tid; j < 640u; j += 256u) o4[j] = h4[j] * inv * (1.f + float4(w4[j]));
}

// Fuses input_mix_weight_up [10240, 320] with sigmoid + 4-stream average into x[2560].
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_up_mix(device const bfloat *w, device const float *low, device const float *norm,
               device float *x, ROW) {
    device const float4 *low4 = (device const float4 *)low;
    float4 l0 = low4[lane];
    float4 l1 = low4[lane + 32u];
    float4 l2 = lane < 16u ? low4[lane + 64u] : float4(0.f);
    float g[4];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        device const bfloat4 *ws = (device const bfloat4 *)(w + ulong(s * 2560u + row) * 320u);
        float4 acc = fma(float4(ws[lane]), l0, float4(ws[lane + 32u]) * l1);
        if (lane < 16u) acc = fma(float4(ws[lane + 64u]), l2, acc);
        g[s] = simd_sum((acc.x + acc.z) + (acc.y + acc.w));
    }
    if (!lane) {
        x[row] = 0.25f * (norm[row] * logistic(g[0]) +
                          norm[2560u + row] * logistic(g[1]) +
                          norm[5120u + row] * logistic(g[2]) +
                          norm[7680u + row] * logistic(g[3]));
    }
}

// PLE: a signed square-root gate for each residual stream (4 TGs x 256 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ple_gate(device const float *key, device const float *query,
              device const float *value, device float *gated,
              uint stream [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sg_sum[8];
    device const float4 *k4 = (device const float4 *)(key + stream * 2560u);
    device const float4 *q4 = (device const float4 *)(query + stream * 2560u);
    device const float4 *v4 = (device const float4 *)value;
    device float4 *g4 = (device float4 *)(gated + stream * 2560u);
    float s = 0.f;
    for (uint j = tid; j < 640u; j += 256u) s += dot(k4[j], q4[j]);
    s = simd_sum(s);
    if (!lane) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = simd_sum(lane < 8u ? sg_sum[lane] : 0.f) * rsqrt(2560.f);
    float gate = logistic(sign(v) * sqrt(max(abs(v), 1e-6f)));
    for (uint j = tid; j < 640u; j += 256u) g4[j] = gate * v4[j];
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
    device float *dst = isQ ? qg+base : keys+ulong(pos)*512u+base;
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
    if (!isQ) for (uint j=lane;j<256;j+=32) values[ulong(pos)*512u+base+j]=v[base+j];
}

// QSA sparse indexer: 4 Q heads + 1 rolling 4-token pooled K block (5 TGs x 32 threads).
kernel void indexer_qk(device float *qk, device const bfloat *qw, device const bfloat *kw,
                       device float *raw_buf, device float *block_keys, constant uint &pos, ROW) {
    float ramp = clamp((float(lane) - 14.f) / 8.f, 0.f, 1.f);
    float freq = pow(1e7f, -float(lane) / 32.f) * (1.f - 0.75f * ramp);
    if (row < 4u) {
        device float *q = qk + row * 128u;
        float t[4], sum = 0.f;
        for (uint j = 0u; j < 4u; ++j) { t[j] = q[lane + 32u * j]; sum += t[j] * t[j]; }
        float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
        for (uint j = 0u; j < 4u; ++j) t[j] *= inv * (1.f + float(qw[lane + 32u * j]));
        float phase = float(pos) * freq;
        float c = cos(phase) * 1.138629436f, s = sin(phase) * 1.138629436f;
        q[lane] = c * t[0] - s * t[1];
        q[lane + 32u] = s * t[0] + c * t[1];
        q[lane + 64u] = t[2];
        q[lane + 96u] = t[3];
    } else {
        device const float *k = qk + 512u;
        uint slot = pos & 3u;
        for (uint j = 0u; j < 4u; ++j) raw_buf[slot * 128u + lane + 32u * j] = k[lane + 32u * j];
        if (slot == 3u) {
            float t[4], sum = 0.f;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + 32u * j;
                float m = 0.25f * (raw_buf[d] + raw_buf[128u + d] + raw_buf[256u + d] + raw_buf[384u + d]);
                t[j] = m;
                sum += m * m;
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

// Score every complete 4-token key block against the 4 indexer Q heads (1 SIMD group per block).
[[kernel, max_total_threads_per_threadgroup(256)]]
void indexer_score(device const float *qk, device const float *block_keys,
                   device float *scores, constant uint &nb, ROW) {
    if (row >= nb) return;
    float4 bk = ((device const float4 *)(block_keys + ulong(row) * 128u))[lane];
    float total = 0.f;
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
        float4 qh = ((device const float4 *)(qk + h * 128u))[lane];
        float d = simd_sum(dot(qh, bk));
        total += max(d, 0.f);
    }
    if (!lane) scores[row] = total * rsqrt(128.f);
}

// Exact 4-pass 8-bit radix top-512 over non-negative block scores (1 TG x 256 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void indexer_topk(device const float *scores, device uint *selected, constant uint &nb,
                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_prefix, shared_need;
    threadgroup atomic_uint shared_cnt;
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

// Fused online-softmax global decode attention + sigmoid output gate (24 TGs x 256 threads).
// Dense below 2052 tokens; automatically sparse (top-512 4-token blocks + tail) above.
[[kernel, max_total_threads_per_threadgroup(256)]]
void global_attn(device const float *qg, device const float *keys, device const float *values,
                 device const uint *selected, device float *out, constant uint &count,
                 uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8], sl[8], so[8][256];
    float qr[8], acc[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) {
        qr[u] = qg[h * 512u + lane + 32u * u];
        acc[u] = 0.f;
    }
    uint kv_off = (h / 12u) * 256u;
    bool sparse = (count >> 2) > 512u;
    uint tail = count & 3u;
    uint n_attend = sparse ? (2048u + tail) : count;
    float m = -INFINITY, l = 0.f;
    for (uint k_idx = sg; k_idx < n_attend; k_idx += 8u) {
        uint t = !sparse ? k_idx : (k_idx < 2048u ? (selected[k_idx >> 2] * 4u + (k_idx & 3u))
                                                  : (count - tail + (k_idx - 2048u)));
        device const float *kt = keys + ulong(t) * 512u + kv_off;
        float d = 0.f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) d = fma(qr[u], kt[lane + 32u * u], d);
        float score = simd_sum(d) * (1.f / 16.f);
        float m_new = max(m, score);
        float alpha = l > 0.f ? exp(m - m_new) : 0.f;
        float beta = exp(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        device const float *vt = values + ulong(t) * 512u + kv_off;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) acc[u] = fma(acc[u], alpha, beta * vt[lane + 32u * u]);
    }
    if (!lane) { sm[sg] = m; sl[sg] = l; }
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
    out[h * 256u + tid] = (val / l_all) * logistic(qg[h * 512u + 256u + tid]);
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

// Fused gate + up Q8/Q6 G64 expert projection; interleaved Scale2 {scale, bias} + 128-bit uint4.
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(256)]]
void expert_up(device const uchar *w, device const Scale2 *sb,
               device const uint *ids, device const float *x, device float *out, ROW) {
    uint id = ids[row / 640u], r = row % 640u;
    ulong row_g = ulong(id) * 1280u + r;
    ulong row_u = row_g + 640u;
    device const float4 *x4 = (device const float4 *)x;
    float ag = 0.f, au = 0.f;
    if constexpr (Bits == 8) {
        device const uint4 *wg16 = (device const uint4 *)(w + row_g * 2560u);
        device const uint4 *wu16 = (device const uint4 *)(w + row_u * 2560u);
        device const Scale2 *sbg = sb + row_g * 40u;
        device const Scale2 *sbu = sb + row_u * 40u;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 5u; ++it) {
            uint c = it * 32u + lane;
            uint g = c >> 2;
            uint xb = c << 2;
            float4 xf0 = x4[xb], xf1 = x4[xb+1u], xf2 = x4[xb+2u], xf3 = x4[xb+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            float xsum = (xs4.x + xs4.z) + (xs4.y + xs4.w);
            uint4 wg = wg16[c], wu = wu16[c];
            float2 pg = float2(sbg[g]), pu = float2(sbu[g]);
            float dg = s8_dot4(wg.x, xf0) + s8_dot4(wg.y, xf1) + s8_dot4(wg.z, xf2) + s8_dot4(wg.w, xf3);
            float du = s8_dot4(wu.x, xf0) + s8_dot4(wu.y, xf1) + s8_dot4(wu.z, xf2) + s8_dot4(wu.w, xf3);
            ag = fma(dg, pg.x, fma(xsum, pg.y, ag));
            au = fma(du, pu.x, fma(xsum, pu.y, au));
        }
    } else {
        ulong base_g = row_g * 2560u, base_u = row_u * 2560u;
        for (uint col = 4u * lane; col < 2560u; col += 128u) {
            float4 xv = x4[col >> 2];
            float xs = (xv.x + xv.z) + (xv.y + xv.w);
            ulong og = ((base_g + col) >> 2) * 3u;
            uint vg = uint(w[og]) | (uint(w[og+1u]) << 8) | (uint(w[og+2u]) << 16);
            float4 wg = float4(uint4(vg, vg >> 6, vg >> 12, vg >> 18) & 63u);
            float2 pg = float2(sb[(base_g + col) >> 6]);
            ag = fma(dot(wg, xv), pg.x, fma(xs, pg.y, ag));
            ulong ou = ((base_u + col) >> 2) * 3u;
            uint vu = uint(w[ou]) | (uint(w[ou+1u]) << 8) | (uint(w[ou+2u]) << 16);
            float4 wu = float4(uint4(vu, vu >> 6, vu >> 12, vu >> 18) & 63u);
            float2 pu = float2(sb[(base_u + col) >> 6]);
            au = fma(dot(wu, xv), pu.x, fma(xs, pu.y, au));
        }
    }
    float g = simd_sum(ag), u = simd_sum(au);
    if (!lane) out[row] = silu(g) * u;
}

// Fuses 10-expert down_proj + probability combine + gated shared expert + 4-stream inject.
// Interleaved Scale2 + 2-slot pipelined loads hide random expert DRAM latency.
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void expert_down_combine(device const uchar *w, device const Scale2 *sb,
                         device const uint *ids, device const float *probs, device const float *mid,
                         device const float *sharedGate, device float *moe,
                         device float *h, device const float *inj, ROW) {
    float acc = 0.f;
    if constexpr (Bits == 8) {
        uint c0 = lane, g0 = c0 >> 2, xb0 = c0 << 2;
        uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
        for (uint slot = 0u; slot < 10u; slot += 2u) {
            uint idA = ids[slot], idB = ids[slot + 1u];
            float pA = probs[slot], pB = probs[slot + 1u];
            device const float4 *xA = (device const float4 *)(mid + slot * 640u);
            device const float4 *xB = (device const float4 *)(mid + (slot + 1u) * 640u);
            ulong erA = ulong(idA) * 2560u + row, erB = ulong(idB) * 2560u + row;
            device const uint4 *wA = (device const uint4 *)(w + erA * 640u);
            device const uint4 *wB = (device const uint4 *)(w + erB * 640u);
            device const Scale2 *sbA = sb + erA * 10u, *sbB = sb + erB * 10u;
            uint4 wvA = wA[c0], wvB = wB[c0];
            float2 scA = float2(sbA[g0]), scB = float2(sbB[g0]);
            float4 af0 = xA[xb0], af1 = xA[xb0+1u], af2 = xA[xb0+2u], af3 = xA[xb0+3u];
            float4 as4 = (af0 + af1) + (af2 + af3);
            float eA = fma(s8_dot4(wvA.x,af0)+s8_dot4(wvA.y,af1)+s8_dot4(wvA.z,af2)+s8_dot4(wvA.w,af3), scA.x,
                           ((as4.x+as4.z)+(as4.y+as4.w)) * scA.y);
            float4 bf0 = xB[xb0], bf1 = xB[xb0+1u], bf2 = xB[xb0+2u], bf3 = xB[xb0+3u];
            float4 bs4 = (bf0 + bf1) + (bf2 + bf3);
            float eB = fma(s8_dot4(wvB.x,bf0)+s8_dot4(wvB.y,bf1)+s8_dot4(wvB.z,bf2)+s8_dot4(wvB.w,bf3), scB.x,
                           ((bs4.x+bs4.z)+(bs4.y+bs4.w)) * scB.y);
            if (lane < 8u) {
                uint4 tA = wA[c1], tB = wB[c1];
                float2 tscA = float2(sbA[g1]), tscB = float2(sbB[g1]);
                af0 = xA[xb1]; af1 = xA[xb1+1u]; af2 = xA[xb1+2u]; af3 = xA[xb1+3u];
                as4 = (af0 + af1) + (af2 + af3);
                eA = fma(s8_dot4(tA.x,af0)+s8_dot4(tA.y,af1)+s8_dot4(tA.z,af2)+s8_dot4(tA.w,af3), tscA.x,
                         fma(((as4.x+as4.z)+(as4.y+as4.w)), tscA.y, eA));
                bf0 = xB[xb1]; bf1 = xB[xb1+1u]; bf2 = xB[xb1+2u]; bf3 = xB[xb1+3u];
                bs4 = (bf0 + bf1) + (bf2 + bf3);
                eB = fma(s8_dot4(tB.x,bf0)+s8_dot4(tB.y,bf1)+s8_dot4(tB.z,bf2)+s8_dot4(tB.w,bf3), tscB.x,
                         fma(((bs4.x+bs4.z)+(bs4.y+bs4.w)), tscB.y, eB));
            }
            acc = fma(pA, eA, fma(pB, eB, acc));
        }
    } else {
        for (uint slot = 0u; slot < 10u; ++slot) {
            uint id = ids[slot];
            float p = probs[slot];
            device const float4 *x4 = (device const float4 *)(mid + slot * 640u);
            ulong base = (ulong(id) * 2560u + row) * 640u;
            float eacc = 0.f;
            #pragma clang loop unroll(full)
            for (uint col = 4u * lane; col < 640u; col += 128u) {
                float4 xv = x4[col >> 2];
                float xs = (xv.x + xv.z) + (xv.y + xv.w);
                ulong off = ((base + col) >> 2) * 3u;
                uint v = uint(w[off]) | (uint(w[off+1u]) << 8) | (uint(w[off+2u]) << 16);
                float4 wv = float4(uint4(v, v >> 6, v >> 12, v >> 18) & 63u);
                float2 sc = float2(sb[(base + col) >> 6]);
                eacc = fma(dot(wv, xv), sc.x, fma(xs, sc.y, eacc));
            }
            acc = fma(p, eacc, acc);
        }
    }
    float total = simd_sum(acc);
    if (!lane) {
        float val = total + moe[row] * logistic(sharedGate[0]);
        moe[row] = val;
        h[row] += val * (2.f * logistic(inj[0] * 0.25f));
        h[2560u + row] += val * (2.f * logistic(inj[1] * 0.25f));
        h[5120u + row] += val * (2.f * logistic(inj[2] * 0.25f));
        h[7680u + row] += val * (2.f * logistic(inj[3] * 0.25f));
    }
}

#define SPEC_UP(B, T, N) template [[host_name("expert_up" #B N)]] kernel void expert_up<B,T>( \
    device const uchar *, device const T *, \
    device const uint *, device const float *, device float *, uint, uint);
#define SPEC_DN(B, T, N) template [[host_name("expert_down" #B N)]] kernel void expert_down_combine<B,T>( \
    device const uchar *, device const T *, \
    device const uint *, device const float *, device const float *, \
    device const float *, device float *, device float *, device const float *, uint, uint);
// Exact unquantized BF16 routed experts for flagship hybrid layers (L32..L55 in E8-N8-PRO -> 0.000% quant error!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void expert_up16(device const bfloat *w, device const uint *ids, device const float *x,
                 device float *out, ROW) {
    uint id = ids[row / 640u], r = row % 640u;
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const float4 *x4 = (device const float4 *)x;
    device const uint4 *wg8 = (device const uint4 *)(w + row_g * 2560u);
    device const uint4 *wu8 = (device const uint4 *)(w + row_u * 2560u);
    float4 ag = 0.f, au = 0.f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 10u; ++it) {
        uint c = it * 32u + lane;
        float4 xa = x4[c * 2u], xb = x4[c * 2u + 1u];
        uint4 ug = wg8[c], uu = wu8[c];
        ag = fma(bf4(ug.xy), xa, fma(bf4(ug.zw), xb, ag));
        au = fma(bf4(uu.xy), xa, fma(bf4(uu.zw), xb, au));
    }
    float g = simd_sum((ag.x + ag.z) + (ag.y + ag.w));
    float u = simd_sum((au.x + au.z) + (au.y + au.w));
    if (!lane) out[row] = silu(g) * u;
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void expert_down16(device const bfloat *w, device const uint *ids, device const float *probs,
                   device const float *mid, device const float *sharedGate, device float *moe,
                   device float *h, device const float *inj, ROW) {
    float acc = 0.f;
    for (uint slot = 0u; slot < 10u; ++slot) {
        uint id = ids[slot];
        float p = probs[slot];
        device const float4 *x4 = (device const float4 *)(mid + slot * 640u);
        device const uint4 *w8 = (device const uint4 *)(w + (ulong(id) * 2560u + row) * 640u);
        float4 e = 0.f;
        for (uint c = lane; c < 80u; c += 32u) {
            uint4 u = w8[c];
            e = fma(bf4(u.xy), x4[c * 2u], fma(bf4(u.zw), x4[c * 2u + 1u], e));
        }
        acc = fma(p, (e.x + e.z) + (e.y + e.w), acc);
    }
    float total = simd_sum(acc);
    if (!lane) {
        float val = total + moe[row] * logistic(sharedGate[0]);
        moe[row] = val;
        h[row] += val * (2.f * logistic(inj[0] * 0.25f));
        h[2560u + row] += val * (2.f * logistic(inj[1] * 0.25f));
        h[5120u + row] += val * (2.f * logistic(inj[2] * 0.25f));
        h[7680u + row] += val * (2.f * logistic(inj[3] * 0.25f));
    }
}

SPEC_UP(6, bfloat2, "bfloat")
SPEC_DN(6, bfloat2, "bfloat")
SPEC_UP(8, bfloat2, "bfloat")
SPEC_DN(8, bfloat2, "bfloat")
SPEC_UP(8, half2, "half")
SPEC_DN(8, half2, "half")
