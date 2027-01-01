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

template [[host_name("pf_bf16_nax16")]] kernel void pf_bf16_nax<16>(device const bfloat*, device const bfloat*, device float*, constant uint4&, uint2);
template [[host_name("pf_bf16_nax64")]] kernel void pf_bf16_nax<64>(device const bfloat*, device const bfloat*, device float*, constant uint4&, uint2);
template [[host_name("pf_q8_nax16")]] kernel void pf_q8_nax<16>(device const bfloat*, device const uchar*, device const half2*, device float*, constant uint4&, uint2, uint);
template [[host_name("pf_q8_nax64")]] kernel void pf_q8_nax<64>(device const bfloat*, device const uchar*, device const half2*, device float*, constant uint4&, uint2, uint);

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

// Deduplicate expert IDs across M <= 8 verify tokens (1 thread, <=80 entries -> <2 us).
kernel void pf_moe_group(device const uint *ids, device const float *probs,
                         device uint *uniqIds, device uint *uniqMask,
                         device uint *uniqSlots, device float *uniqProbs,
                         device uint *numUniq, constant uint &M,
                         uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    uint count = 0u;
    for (uint m = 0u; m < M; ++m) {
        for (uint s = 0u; s < 10u; ++s) {
            uint id = ids[m * 10u + s];
            float p = probs[m * 10u + s];
            uint u = 0u;
            for (; u < count; ++u) if (uniqIds[u] == id) break;
            if (u == count) {
                uniqIds[count] = id;
                uniqMask[count] = 0u;
                for (uint k = 0u; k < 8u; ++k) { uniqSlots[count * 8u + k] = 0u; uniqProbs[count * 8u + k] = 0.f; }
                ++count;
            }
            uniqMask[u] |= (1u << m);
            uniqSlots[u * 8u + m] = s;
            uniqProbs[u * 8u + m] = p;
        }
    }
    numUniq[0] = count;
    for (uint u = count; u < 80u; ++u) { uniqIds[u] = 512u; uniqMask[u] = 0u; }
}

// Grouped deduplicated expert_up for M <= 8: zero register spill, loads each unique expert ONCE!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_up_grp(device const uchar *w, device const Scale2 *sb,
                      device const uint *uniqIds, device const uint *uniqMask,
                      device const uint *uniqSlots, device const float *x,
                      device float *out, ROW) {
    uint u = row / 640u, r = row % 640u;
    if (u >= 80u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    ulong row_g = ulong(id) * 1280u + r, row_u = row_g + 640u;
    device const float4 *x4 = (device const float4 *)x;
    float ag[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float au[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    if constexpr (Bits == 8) {
        device const uint4 *wg16 = (device const uint4 *)(w + row_g * 2560u);
        device const uint4 *wu16 = (device const uint4 *)(w + row_u * 2560u);
        device const Scale2 *sbg = sb + row_g * 40u, *sbu = sb + row_u * 40u;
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
                float dg = q8_dot4(wg.x, xf0) + q8_dot4(wg.y, xf1) + q8_dot4(wg.z, xf2) + q8_dot4(wg.w, xf3);
                float du = q8_dot4(wu.x, xf0) + q8_dot4(wu.y, xf1) + q8_dot4(wu.z, xf2) + q8_dot4(wu.w, xf3);
                ag[m] = fma(dg, pg.x, fma(xsum, pg.y, ag[m]));
                au[m] = fma(du, pu.x, fma(xsum, pu.y, au[m]));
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
            uint mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                float4 xv = x4[ulong(m) * 640u + (col >> 2)];
                ag[m] += dot(gv, xv); au[m] += dot(uv, xv);
            }
        }
    }
    uint mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
        if (!lane) out[(m * 10u + uniqSlots[u * 8u + m]) * 640u + r] = silu(gv) * uv;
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

// Parallel deduplicated expert_down for M <= 8: 1 SIMD group per (unique expert u, row r) -> ~950 GB/s!
template <uint Bits, typename Scale2>
[[kernel, max_total_threads_per_threadgroup(128)]]
void pf_expert_down_par(device const uchar *w, device const Scale2 *sb,
                        device const uint *uniqIds, device const uint *uniqMask,
                        device const uint *uniqSlots, device const float *uniqProbs,
                        device const float *mid, device float *downPart, ROW) {
    uint u = row / 2560u, r = row % 2560u;
    if (u >= 80u) return;
    uint id = uniqIds[u];
    if (id >= 512u) return;
    uint mask = uniqMask[u];
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    if constexpr (Bits == 8) {
        ulong erow = ulong(id) * 2560u + r;
        device const uint4 *w16 = (device const uint4 *)(w + erow * 640u);
        device const Scale2 *sbp = sb + erow * 10u;
        uint c0 = lane, g0 = c0 >> 2, xb0 = c0 << 2;
        uint4 wv0 = w16[c0]; float2 sc0 = float2(sbp[g0]);
        uint mm = mask;
        while (mm) {
            uint m = ctz(mm); mm &= mm - 1u;
            uint slot = uniqSlots[u * 8u + m];
            device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
            float4 xf0 = xm[xb0], xf1 = xm[xb0+1u], xf2 = xm[xb0+2u], xf3 = xm[xb0+3u];
            float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
            acc[m] = fma(q8_dot4(wv0.x,xf0)+q8_dot4(wv0.y,xf1)+q8_dot4(wv0.z,xf2)+q8_dot4(wv0.w,xf3),
                         sc0.x, ((xs4.x+xs4.z)+(xs4.y+xs4.w)) * sc0.y);
        }
        if (lane < 8u) {
            uint c1 = 32u + lane, g1 = c1 >> 2, xb1 = c1 << 2;
            uint4 wv1 = w16[c1]; float2 sc1 = float2(sbp[g1]);
            mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                uint slot = uniqSlots[u * 8u + m];
                device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                float4 xf0 = xm[xb1], xf1 = xm[xb1+1u], xf2 = xm[xb1+2u], xf3 = xm[xb1+3u];
                float4 xs4 = (xf0 + xf1) + (xf2 + xf3);
                acc[m] = fma(q8_dot4(wv1.x,xf0)+q8_dot4(wv1.y,xf1)+q8_dot4(wv1.z,xf2)+q8_dot4(wv1.w,xf3),
                             sc1.x, fma((xs4.x+xs4.z)+(xs4.y+xs4.w), sc1.y, acc[m]));
            }
        }
    } else {
        ulong base = (ulong(id) * 2560u + r) * 640u;
        for (uint col = 4u * lane; col < 640u; col += 128u) {
            ulong off = ((base + col) >> 2) * 3u;
            uint v = uint(w[off]) | (uint(w[off+1u]) << 8) | (uint(w[off+2u]) << 16);
            float2 sc = float2(sb[(base + col) >> 6]);
            float4 wv = float4(uint4(v, v>>6, v>>12, v>>18) & 63u) * sc.x + sc.y;
            uint mm = mask;
            while (mm) {
                uint m = ctz(mm); mm &= mm - 1u;
                uint slot = uniqSlots[u * 8u + m];
                device const float4 *xm = (device const float4 *)(mid + ulong(m) * 6400u + slot * 640u);
                acc[m] += dot(wv, xm[col >> 2]);
            }
        }
    }
    uint mm = mask;
    while (mm) {
        uint m = ctz(mm); mm &= mm - 1u;
        float s = simd_sum(acc[m]);
        if (!lane) downPart[(ulong(u) * 8u + m) * 2560u + r] = uniqProbs[u * 8u + m] * s;
    }
}

// Fast SLC reduction of downPart + shared expert + 4-stream inject (M*2560 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_expert_down_reduce(device const float *downPart, device const uint *uniqMask,
                           device const uint *numUniq, device const float *sharedGate,
                           device const float *moe, device float *h, device const float *inj,
                           constant uint &M, IDX) {
    if (i >= M * 2560u) return;
    uint m = i / 2560u, r = i % 2560u;
    uint nu = numUniq[0], bit = 1u << m;
    float sum = moe[i] * logistic(sharedGate[m]);
    for (uint u = 0u; u < nu; ++u) {
        if (uniqMask[u] & bit) sum += downPart[(ulong(u) * 8u + m) * 2560u + r];
    }
    device float *hm = h + ulong(m) * 10240u;
    device const float *im = inj + m * 4u;
    hm[r]         += sum * (2.f * logistic(im[0] * 0.25f));
    hm[2560u + r] += sum * (2.f * logistic(im[1] * 0.25f));
    hm[5120u + r] += sum * (2.f * logistic(im[2] * 0.25f));
    hm[7680u + r] += sum * (2.f * logistic(im[3] * 0.25f));
}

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

// In-register chunked Gated Delta recurrence (6144 SIMD groups -> loads/stores state ONCE per M tokens!).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_delta(device const float *qkv, device const float *a, device const float *b,
              device const bfloat *alog, device const bfloat *bias,
              device float *state, device float *y, constant uint &M, ROW) {
    if (row >= 6144u) return;
    uint head = row / 128u;
    uint j = (head / 3u) * 128u + lane * 4u;
    float a_exp = exp(float(alog[head]));
    float dt_b = float(bias[head]);
    device float4 *slot = (device float4 *)state + ulong(row) * 32u + lane;
    float4 s = *slot;
    for (uint t = 0u; t < M; ++t) {
        device const float *qt_base = qkv + ulong(t) * 10240u;
        float4 q = ((device const float4 *)qt_base)[j >> 2];
        float4 k = ((device const float4 *)(qt_base + 2048u))[j >> 2];
        q *= rsqrt(simd_sum(dot(q, q)) + 1e-6f) * rsqrt(128.f);
        k *= rsqrt(simd_sum(dot(k, k)) + 1e-6f);
        float tv = a[t * 48u + head] + dt_b;
        float softplus = tv < -10.f ? exp(tv) : max(tv, 0.f) + log(1.f + exp(-abs(tv)));
        float decay = exp(-a_exp * softplus);
        s *= decay;
        float diff = (qt_base[4096u + row] - simd_sum(dot(k, s))) * logistic(b[t * 48u + head]);
        s += k * diff;
        float out_v = simd_sum(dot(q, s));
        if (!lane) y[ulong(t) * 6144u + row] = out_v;
    }
    *slot = s;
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

// Batched global Q/K norm + YaRN RoPE + KV cache store (26*M SIMD groups).
[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_global_qk(device float *qg, device const float *k, device const float *v,
                  device const bfloat *qw, device const bfloat *kw,
                  device float *keys, device float *values, constant uint2 &pm, ROW) {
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
    dst[lane] = c * t[0] - s * t[1];
    dst[lane + 32u] = s * t[0] + c * t[1];
    for (uint j = 2u; j < 8u; ++j) dst[lane + 32u * j] = t[j];
    if (!isQ) {
        device const float *vp = v + ulong(m) * 512u + base;
        for (uint j = lane; j < 256u; j += 32u) values[ulong(pos) * 512u + base + j] = vp[j];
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

[[kernel, max_total_threads_per_threadgroup(256)]]
void pf_route(device const float *logits, device uint *ids, device float *p,
              constant uint &M, ROW) {
    if (row >= M) return;
    device const float *lr = logits + ulong(row) * 512u;
    float local[16];
    for (uint j = 0u; j < 16u; ++j) local[j] = lr[32u * j + lane];
    float scores[10];
    for (uint r = 0u; r < 10u; ++r) {
        uint best = 0u;
        for (uint j = 1u; j < 16u; ++j) if (local[j] > local[best]) best = j;
        scores[r] = simd_max(local[best]);
        uint id = simd_min(local[best] == scores[r] ? best * 32u + lane : 512u);
        if (!lane) ids[row * 10u + r] = id;
        if (id % 32u == lane) local[best] = -INFINITY;
    }
    if (!lane) {
        float den = 0.f;
        for (uint j = 0u; j < 10u; ++j) den += exp(scores[j] - scores[0]);
        for (uint j = 0u; j < 10u; ++j) p[row * 10u + j] = exp(scores[j] - scores[0]) / den;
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
