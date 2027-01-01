#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// A contiguous batch of tokens assigned to one expert's gate/up projection.
constant int K = 2560, N = 1280, G = K/64;
using Dims = dextents<int32_t,2>;
using I8 = tensor<device int8_t, Dims, tensor_inline>;

// Metadata is group-major so adjacent rows/columns share cache lines.
// [(q_u8 - 128) * scale + (bias + 128 * scale)] is exact, no requantization.
kernel void prepare_weight(device const uchar *src, device const bfloat *scale,
                           device const bfloat *bias, device char *dst, device float2 *meta,
                           uint i [[thread_position_in_grid]]) {
    dst[i] = char(int(src[i])-128);
    if (i < N*G) {
        float s = float(scale[i]);
        meta[(i%G)*N+i/G] = float2(s, float(bias[i])+128.f*s);
    }
}

kernel void activate8(device const float2 *src, device char2 *dst, device float2 *meta,
                      constant uint &m, uint g [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    uint i = 32*g+lane;
    float2 x = src[i];
    float absmax = simd_max(max(abs(x.x),abs(x.y)));
    float s = absmax > 0 ? absmax/127.f : 1.f;
    float2 q = clamp(rint(x/s),-127.f,127.f);
    dst[i] = char2(q);
    float sum = simd_sum(q.x+q.y);
    if (!lane) meta[(g%G)*m+g/G] = float2(s,s*sum);
}

// Optional speed experiment. Repack one expert once from E8-G64 to symmetric
// per-row W8. This loses precision and does not replace the source archive.
kernel void row_weight(device const char *w, device const float2 *wm, device char *out,
                       device float *scale, uint r [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    float peak = 0;
    for (uint j=lane; j<K; j+=32) {
        float2 p = wm[(j/64)*N+r];
        peak = max(peak,abs(float(w[r*K+j])*p.x+p.y));
    }
    float s = max(simd_max(peak)/127.f,1e-20f);
    if (!lane) scale[r] = s;
    for (uint j=lane; j<K; j+=32) {
        float2 p = wm[(j/64)*N+r];
        out[r*K+j] = char(clamp(rint((float(w[r*K+j])*p.x+p.y)/s),-127.f,127.f));
    }
}

kernel void row_activate(device const float4 *x, device char4 *out, device float *scale,
                         uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint start = r*(K/4)+lane;
    float4 peak = 0, values[K/128];
    #pragma clang loop unroll(full)
    for (uint i=0; i<K/128; ++i) {
        values[i] = x[start+32*i];
        peak = max(peak,abs(values[i]));
    }
    float s = max(simd_max(max(max(peak.x,peak.y),max(peak.z,peak.w)))/127.f,1e-20f);
    if (!lane) scale[r] = s;
    float inv = 1.f/s;
    #pragma clang loop unroll(full)
    for (uint i=0; i<K/128; ++i) out[start+32*i] = char4(clamp(rint(values[i]*inv),-127.f,127.f));
}

// Roofline control, signed INT8 x INT8 -> INT32 with one full-K NAX operation.
// The unscaled product is *not* an affine model output.
template<int BM, int BN>
kernel void peak(device int8_t *a, device int8_t *w, device int32_t *y,
                 constant int &m, uint2 tile [[threadgroup_position_in_grid]]) {
    int r = tile.y*BM, c = tile.x*BN;
    I8 A(a,Dims(K,m)), B(w,Dims(K,N));
    auto x = A.slice<dynamic_extent,BM>(0,r);
    auto b = B.slice<dynamic_extent,BN>(0,c);
    constexpr auto desc = matmul2d_descriptor(BM,BN,int(dynamic_extent),false,true,true,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto out = op.template get_destination_cooperative_tensor<decltype(x),decltype(b),int32_t>();
    op.run(x,b,out);
    tensor<device int32_t,Dims,tensor_inline> Y(y,Dims(N,m));
    out.store(Y.slice<BN,BM>(c,r));
}

// Whole-row INT8 multiply and fused per-token/per-channel scaling.
template<int BM, int BN>
kernel void row8(device int8_t *a, device int8_t *w, device float *y, constant int &m,
                 device const float *as, device const float *ws,
                 uint2 tile [[threadgroup_position_in_grid]]) {
    int r = tile.y*BM, c = tile.x*BN;
    I8 A(a,Dims(K,m)), B(w,Dims(K,N));
    auto x = A.slice<dynamic_extent,BM>(0,r);
    auto b = B.slice<dynamic_extent,BN>(0,c);
    constexpr auto desc = matmul2d_descriptor(BM,BN,int(dynamic_extent),false,true,true,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto dots = op.template get_destination_cooperative_tensor<decltype(x),decltype(b),int32_t>();
    auto out = op.template get_destination_cooperative_tensor<decltype(x),decltype(b),float>();
    op.run(x,b,dots);
    #pragma clang loop unroll(full)
    for (int j=0; j<out.get_capacity(); ++j) if (out.is_valid_element(j)) {
        auto pos = out.get_multidimensional_index(j);
        out[j] = float(dots[j]) * as[r+pos[1]] * ws[c+pos[0]];
    }
    tensor<device float,Dims,tensor_inline> Y(y,Dims(N,m));
    out.store(Y.slice<BN,BM>(c,r));
}

// Complete affine projection, including the zero point correction for each group.
template<int BM, int BN>
kernel void affine8(device int8_t *a, device int8_t *w, device float *y, constant int &m,
                    device const float2 *am, device const float2 *wm,
                    uint2 tile [[threadgroup_position_in_grid]]) {
    int r = tile.y*BM, c = tile.x*BN;
    I8 A(a,Dims(K,m)), B(w,Dims(K,N));
    constexpr auto desc = matmul2d_descriptor(BM,BN,64,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroups<4>> op;
    using X = decltype(A.slice<64,BM>(0,r));
    using W = decltype(B.slice<64,BN>(0,c));
    auto part = op.template get_destination_cooperative_tensor<X,W,int32_t>();
    auto acc = op.template get_destination_cooperative_tensor<X,W,float>();
    for (int j=0; j<acc.get_capacity(); ++j) if (acc.is_valid_element(j)) acc[j] = 0;
    for (int g=0; g<G; ++g) {
        auto x = A.slice<64,BM>(64*g,r);
        auto b = B.slice<64,BN>(64*g,c);
        op.run(x,b,part);
        #pragma clang loop unroll(full)
        for (int j=0; j<acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
            auto pos = acc.get_multidimensional_index(j);
            float2 u = am[g*m+r+pos[1]], v = wm[g*N+c+pos[0]];
            acc[j] += fma(float(part[j]),u.x*v.x,u.y*v.y);
        }
    }
    tensor<device float,Dims,tensor_inline> Y(y,Dims(N,m));
    acc.store(Y.slice<BN,BM>(c,r));
}
#define PEAK(R,C) template [[host_name("peak" #R "x" #C)]] kernel void peak<R,C>(device int8_t*,device int8_t*,device int32_t*,constant int&,uint2);
#define AFF(R,C) template [[host_name("aff" #R "x" #C)]] kernel void affine8<R,C>(device int8_t*,device int8_t*,device float*,constant int&,device const float2*,device const float2*,uint2);
#define ROW8(R,C) template [[host_name("row" #R "x" #C)]] kernel void row8<R,C>(device int8_t*,device int8_t*,device float*,constant int&,device const float*,device const float*,uint2);
ROW8(64,128)
ROW8(64,64)
ROW8(16,64)
PEAK(64,64)
PEAK(128,64)
PEAK(64,128)
AFF(16,64)
AFF(32,32)
AFF(64,64)
