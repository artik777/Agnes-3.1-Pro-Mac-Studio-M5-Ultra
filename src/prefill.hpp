#pragma once
#include "layer.hpp"
#include "ngram.hpp"
#include <memory>
#include <vector>

namespace agnes {
struct VerifyState {
    struct DeltaSave { Buffer stateSnap, histSnap, qkv, a, b; };
    struct GlobalSave { Buffer idxRawSnap, idxQk; };
    std::vector<DeltaSave> delta;
    std::vector<GlobalSave> global;
    Buffer pleSnap = nil, pleNorm = nil;
};

// Batched Metal 4 NAX prefill (chunks of M <= 64 tokens) sharing exact weights & state
// with DecoderLayer. Zero weight duplication (~24 MB scratch workspace only).
struct PrefillEngine {
    static constexpr unsigned MaxM = 2048, MaxTiles = 1280, MaxPadRows = 840 * 64;
    Metal &gpu;
    Weights &weights;
    Buffer h, norm, low, mix, inj, x, aBf16, aI8, aMeta, pleEmb;
    Buffer qkv, z, a, b, qg, k, v, idxQk, recurrent, attn;
    Buffer logits, ids, probs, gate, up, sharedGate, mid, moe, tokBuf;
    Buffer lmOut, argmaxIds, skPart, downPart;
    Buffer uniqIds, uniqMask, uniqSlots, uniqProbs, numUniq;
    Buffer tileExp, tileBase, bktTok, bktProb, slotToRow, tileMeta;
    Buffer moeAI8, moeAMeta, moeGateUp, moeMidI8, moeMidMeta, slotOut;
    Buffer qBf16, kBf16, vBf16;
    Buffer wyG, wyQ, wyK, wyV, wyKK, wyQK, wyW, wyU, wyM, wyGamma, wyChunkDec;

    PrefillEngine(Metal &m, Weights &w)
        : gpu(m), weights(w),
          h(m.floats(MaxM*10240)), norm(m.floats(MaxM*10240)), low(m.floats(MaxM*320)),
          mix(m.floats(MaxM*10240)), inj(m.floats(MaxM*4)), x(m.floats(MaxM*2560)),
          aBf16([m.device newBufferWithLength:size_t(MaxM)*12800*2 options:MTLResourceStorageModeShared]),
          aI8([m.device newBufferWithLength:size_t(MaxM)*12800 options:MTLResourceStorageModeShared]),
          aMeta(m.floats(size_t(MaxM)*200*2)),
          pleEmb(m.floats(MaxM*2560)),
          qkv(m.floats(MaxM*10240)), z(m.floats(MaxM*6144)), a(m.floats(MaxM*48)), b(m.floats(MaxM*48)),
          qg(m.floats(MaxM*12288)), k(m.floats(MaxM*512)), v(m.floats(MaxM*512)),
          idxQk(m.floats(MaxM*640)), recurrent(m.floats(MaxM*6144)), attn(m.floats(MaxM*2560)),
          logits(m.floats(MaxM*512)), ids(m.floats(MaxM*10)), probs(m.floats(MaxM*10)),
          gate(m.floats(MaxM*640)), up(m.floats(MaxM*640)), sharedGate(m.floats(MaxM)),
          mid(m.floats(16*6400)), moe(m.floats(MaxM*2560)), tokBuf(m.floats(MaxM)),
          lmOut(m.floats(16*248320)), argmaxIds(m.floats(16)), skPart(m.floats(16*64*2560)),
          downPart(m.floats(160*16*2560)),
          uniqIds(m.floats(160)), uniqMask(m.floats(160)), uniqSlots(m.floats(160*16)),
          uniqProbs(m.floats(160*16)), numUniq(m.floats(1)),
          tileExp(m.floats(MaxTiles)), tileBase(m.floats(MaxTiles)),
          bktTok(m.floats(MaxPadRows)), bktProb(m.floats(MaxPadRows)),
          slotToRow(m.floats(MaxM*10)), tileMeta(m.floats(2)),
          moeAI8([m.device newBufferWithLength:size_t(MaxPadRows)*2560u*2u options:MTLResourceStorageModeShared]),
          moeAMeta(m.floats(size_t(MaxPadRows)*40u*2u)),
          moeGateUp([m.device newBufferWithLength:size_t(MaxPadRows)*1280u*2u options:MTLResourceStorageModeShared]),
          moeMidI8([m.device newBufferWithLength:size_t(MaxPadRows)*640u*2u options:MTLResourceStorageModeShared]),
          moeMidMeta(m.floats(size_t(MaxPadRows)*10u*2u)),
          slotOut([m.device newBufferWithLength:size_t(MaxPadRows)*2560u*2u options:MTLResourceStorageModeShared]),
          qBf16([m.device newBufferWithLength:24ul*2048ul*256ul*2ul options:MTLResourceStorageModeShared]),
          kBf16([m.device newBufferWithLength:2ul*2048ul*256ul*2ul options:MTLResourceStorageModeShared]),
          vBf16([m.device newBufferWithLength:2ul*2048ul*256ul*2ul options:MTLResourceStorageModeShared]),
          wyG(m.floats(MaxM*48)),
          wyQ([m.device newBufferWithLength:16ul*MaxM*128*2 options:MTLResourceStorageModeShared]),
          wyK([m.device newBufferWithLength:16ul*MaxM*128*2 options:MTLResourceStorageModeShared]),
          wyV([m.device newBufferWithLength:48ul*MaxM*128*2 options:MTLResourceStorageModeShared]),
          wyKK([m.device newBufferWithLength:16ul*(MaxM/64)*64*64*2 options:MTLResourceStorageModeShared]),
          wyQK([m.device newBufferWithLength:16ul*(MaxM/64)*64*64*2 options:MTLResourceStorageModeShared]),
          wyW([m.device newBufferWithLength:48ul*MaxM*128*2 options:MTLResourceStorageModeShared]),
          wyU([m.device newBufferWithLength:48ul*MaxM*128*2 options:MTLResourceStorageModeShared]),
          wyM([m.device newBufferWithLength:48ul*(MaxM/64)*64*64*2 options:MTLResourceStorageModeShared]),
          wyGamma(m.floats(48ul*MaxM)), wyChunkDec(m.floats(48ul*(MaxM/64))) {
        require(aBf16 != nil && moeAI8 != nil && moeGateUp != nil && moeMidI8 != nil && slotOut != nil,
                "Prefill workspace allocation failed");
        gpu.loadLibrary(@"shaders/prefill_engine.metal");
    }

    void barrier(Encoder e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

    void dispatch1D(Encoder e, const char *name, unsigned groups, unsigned threads,
                    std::initializer_list<Ref> args, const void *bytes=nullptr, size_t len=0) {
        [e setComputePipelineState:gpu.pipelines.at(name)];
        unsigned i = 0;
        for (Ref r : args) { [e setBuffer:r.buf offset:r.off atIndex:i++]; }
        if (bytes) [e setBytes:bytes length:len atIndex:i];
        [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    }

    void prepAct(Encoder e, Buffer src, unsigned M, unsigned K, unsigned Mpad, int q8Mode, bool needBf16) {
        uint32_t mkp[3] = {M, K, Mpad};
        if (q8Mode == 3) {
            dispatch1D(e, "pf_rht64_act_f32", Mpad, 256, {src, aI8, aMeta}, mkp, 12);
        } else if (q8Mode > 0) {
            unsigned ng = Mpad * (K >> 6);
            dispatch1D(e, "pf_act_i8_f32", (ng+7u)/8u, 256, {src, aI8, aMeta}, mkp, 12);
        }
        if (needBf16 && M > 8u) {
            dispatch1D(e, "pf_f32_to_bf16", (Mpad*K+255u)/256u, 256, {src, aBf16}, mkp, 12);
        }
        if (q8Mode > 0 || (needBf16 && M > 8u)) barrier(e);
    }

    void gemm(Encoder e, const std::string &fullKey, unsigned M, unsigned N, unsigned K,
              unsigned Mpad, Buffer inF32, Buffer out, int useQ8Mode, bool allowSK=false) {
        if (useQ8Mode == 3) {
            // 200-224 TOPS single-call dynamic_extent RHT-64 Per-Channel W8A8 NAX (M>8)
            // + ~950 GB/s pure integer i8_u4 register-GEMM (M<=8)!
            auto [q, sc] = weights.q8Refs.at(fullKey);
            if (M <= 8u && N <= 640u && K >= 2560u) {
                uint32_t mnk[3] = {M, N, K};
                dispatch1D(e, M == 8u ? "pf_pc_gemm_exact8_sk" : "pf_pc_gemm_m8_sk", N, 256, {q, sc, aI8, aMeta, out}, mnk, 12);
                return;
            }
            uint32_t mnkp[4] = {M, N, K, Mpad};
            if (M >= 64u) {
                bool wideN = (N >= 2560u && N % 128u == 0u);
                unsigned bn = wideN ? 128u : 64u;
                [e setComputePipelineState:gpu.pipelines.at(wideN ? "pf_pc_nax64x128" : "pf_pc_nax64x64")];
                [e setBuffer:aI8 offset:0 atIndex:0]; [e setBuffer:q.buf offset:q.off atIndex:1];
                [e setBuffer:aMeta offset:0 atIndex:2]; [e setBuffer:sc.buf offset:sc.off atIndex:3];
                [e setBuffer:out offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((N+bn-1u)/bn, (M+63u)/64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                unsigned G = K >> 6, tilesN = (N + 63u) / 64u, tilesM = (M + 15u) / 16u;
                unsigned sk = 1u;
                if (allowSK && M <= 64u && N <= 2560u && tilesN * tilesM < 80u && G >= 10u) {
                    sk = std::min(16u, std::min(G / 2u, (160u + tilesN * tilesM - 1u) / (tilesN * tilesM)));
                    if (sk < 2u) sk = 1u;
                }
                if (sk > 1u) {
                    [e setComputePipelineState:gpu.pipelines.at("pf_pc_nax16x64_sk")];
                    [e setBuffer:aI8 offset:0 atIndex:0]; [e setBuffer:q.buf offset:q.off atIndex:1];
                    [e setBuffer:aMeta offset:0 atIndex:2]; [e setBuffer:sc.buf offset:sc.off atIndex:3];
                    [e setBuffer:skPart offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5];
                    [e setBytes:&sk length:4 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(tilesN, tilesM, sk) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    barrier(e);
                    uint32_t ns[2] = {M * N, sk};
                    dispatch1D(e, "pf_sk_reduce", (M*N+255u)/256u, 256, {skPart, out}, ns, 8);
                } else {
                    [e setComputePipelineState:gpu.pipelines.at("pf_pc_nax16x64")];
                    [e setBuffer:aI8 offset:0 atIndex:0]; [e setBuffer:q.buf offset:q.off atIndex:1];
                    [e setBuffer:aMeta offset:0 atIndex:2]; [e setBuffer:sc.buf offset:sc.off atIndex:3];
                    [e setBuffer:out offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(tilesN, tilesM, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            return;
        }
        if (useQ8Mode > 0) {
            auto [q, sb] = weights.q8Refs.at(fullKey);
            if (M == 8u && N <= 640u && K >= 2560u) {
                uint32_t mnk[3] = {M, N, K};
                dispatch1D(e, "pf_q8_gemm_exact8_sk", N, 256, {q, sb, inF32, out}, mnk, 12);
                return;
            }
            if (M <= 8u && N <= 640u && K >= 2560u) {
                uint32_t mnk[3] = {M, N, K};
                dispatch1D(e, "pf_q8_gemm_m8_sk", N, 256, {q, sb, inF32, out}, mnk, 12);
                return;
            }
            uint32_t mnkp[4] = {M, N, K, Mpad};
            unsigned G = K >> 6, tilesN = (N + 63u) / 64u, tilesM = (M + 15u) / 16u;
            unsigned sk = 1u;
            if (allowSK && M <= 64u && N <= 2560u && tilesN * tilesM < 80u && G >= 10u) {
                sk = std::min(16u, std::min(G / 2u, (160u + tilesN * tilesM - 1u) / (tilesN * tilesM)));
                if (sk < 2u) sk = 1u;
            }
            if (sk > 1u) {
                [e setComputePipelineState:gpu.pipelines.at("pf_w8a8_nax16_sk")];
                [e setBuffer:aI8 offset:0 atIndex:0];
                [e setBuffer:q.buf offset:q.off atIndex:1];
                [e setBuffer:aMeta offset:0 atIndex:2];
                [e setBuffer:sb.buf offset:sb.off atIndex:3];
                [e setBuffer:skPart offset:0 atIndex:4];
                [e setBytes:mnkp length:16 atIndex:5];
                [e setBytes:&sk length:4 atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(tilesN, tilesM, sk)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                uint32_t ns[2] = {M * N, sk};
                dispatch1D(e, "pf_sk_reduce", (M*N+255u)/256u, 256, {skPart, out}, ns, 8);
            } else if (M >= 64u) {
                [e setComputePipelineState:gpu.pipelines.at("pf_w8a8_nax64")];
                [e setBuffer:aI8 offset:0 atIndex:0];
                [e setBuffer:q.buf offset:q.off atIndex:1];
                [e setBuffer:aMeta offset:0 atIndex:2];
                [e setBuffer:sb.buf offset:sb.off atIndex:3];
                [e setBuffer:out offset:0 atIndex:4];
                [e setBytes:mnkp length:16 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(tilesN, (M+63u)/64u, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [e setComputePipelineState:gpu.pipelines.at("pf_w8a8_nax16")];
                [e setBuffer:aI8 offset:0 atIndex:0];
                [e setBuffer:q.buf offset:q.off atIndex:1];
                [e setBuffer:aMeta offset:0 atIndex:2];
                [e setBuffer:sb.buf offset:sb.off atIndex:3];
                [e setBuffer:out offset:0 atIndex:4];
                [e setBytes:mnkp length:16 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(tilesN, tilesM, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (N <= 64u) {
            uint32_t mnk[3] = {M, N, K};
            Ref w = weights.refs.at(fullKey);
            dispatch1D(e, "pf_bf16_small_sk", M * N, 256, {w, inF32, out}, mnk, 12);
            return;
        }
        if (M <= 8u) {
            uint32_t mnk[3] = {M, N, K};
            Ref w = weights.refs.at(fullKey);
            dispatch1D(e, M == 8u ? "pf_bf16_gemm_exact8" : "pf_bf16_gemm_m", (N+3u)/4u, 128, {w, inF32, out}, mnk, 12);
            return;
        }
        bool big = M > 16u;
        unsigned bm = big ? 64u : 16u;
        uint32_t mnkp[4] = {M, N, K, Mpad};
        Ref w = weights.refs.at(fullKey);
        [e setComputePipelineState:gpu.pipelines.at(big ? "pf_bf16_nax64" : "pf_bf16_nax16")];
        [e setBuffer:aBf16 offset:0 atIndex:0];
        [e setBuffer:w.buf offset:w.off atIndex:1];
        [e setBuffer:out offset:0 atIndex:2];
        [e setBytes:mnkp length:16 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((N+63u)/64u, (M+bm-1u)/bm, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void hyper(Encoder e, const DecoderLayer &l, const std::string &p, unsigned M, unsigned Mpad,
               bool writeBf16=false, bool fuseInject=false, Buffer prevYBuf=nil) {
        int q8 = (l.q8Mode == 1 || l.q8Mode == 3) ? l.q8Mode : 0;
        Ref nw = weights.refs.at(l.prefix + p + "hc_norm.weight");
        if (q8 == 3) {
            uint32_t mp[2] = {M, Mpad};
            uint32_t mpfInj[3] = {M, Mpad, fuseInject ? 1u : 0u};
            Ref wi = weights.refs.at(l.prefix + p + "block_inject_weight.weight");
            dispatch1D(e, "pf_hc_norm_inj_rht64", Mpad, 256, {h, nw, wi, norm, inj, aI8, aMeta, prevYBuf ? prevYBuf : attn}, mpfInj, 12);
            barrier(e);
            gemm(e, l.prefix + p + "input_mix_weight_down.weight", M, 320, 10240, Mpad, norm, low, q8, true);
            barrier(e);
            dispatch1D(e, "pf_hc_act_rht64", Mpad, 160, {low, aI8, aMeta}, mp, 8);
            barrier(e);
            gemm(e, l.prefix + p + "input_mix_weight_up.weight", M, 10240, 320, Mpad, low, mix, q8);
            barrier(e);
            uint32_t mpf[3] = {M, Mpad, writeBf16 ? 1u : 0u};
            dispatch1D(e, "pf_hc_mix_rht64", Mpad, 256, {norm, mix, x, aBf16, aI8, aMeta}, mpf, 12);
            barrier(e);
            return;
        }
        if (q8 == 1 && M >= 32u) {
            uint32_t mp[2] = {M, Mpad};
            Ref wi = weights.refs.at(l.prefix + p + "block_inject_weight.weight");
            dispatch1D(e, "pf_hc_norm_inj_i8", Mpad, 256, {h, nw, wi, norm, inj, aI8, aMeta}, mp, 8);
            barrier(e);
            gemm(e, l.prefix + p + "input_mix_weight_down.weight", M, 320, 10240, Mpad, norm, low, q8, true);
            barrier(e);
            dispatch1D(e, "pf_hc_act_i8", Mpad, 160, {low, aI8, aMeta}, mp, 8);
            barrier(e);
            gemm(e, l.prefix + p + "input_mix_weight_up.weight", M, 10240, 320, Mpad, low, mix, q8);
            barrier(e);
            uint32_t mpf[3] = {M, Mpad, (writeBf16 && M > 8u) ? 1u : 0u};
            dispatch1D(e, "pf_hc_mix_i8", Mpad, 256, {norm, mix, x, aBf16, aI8, aMeta}, mpf, 12);
            barrier(e);
            return;
        }
        dispatch1D(e, "pf_hc_norm", 4u * M, 256, {h, nw, norm});
        barrier(e);
        // When M <= 8 and q8 == 1, input_mix_weight_down (N=320) uses pf_q8_gemm_exact8_sk reading FP32 norm directly!
        if (!(q8 == 1 && M <= 8u)) prepAct(e, norm, M, 10240, Mpad, q8, q8==0);
        gemm(e, l.prefix + p + "block_inject_weight.weight", M, 4, 10240, Mpad, norm, inj, 0);
        gemm(e, l.prefix + p + "input_mix_weight_down.weight", M, 320, 10240, Mpad, norm, low, q8, true);
        barrier(e);
        if (q8 == 1) {
            uint32_t mp[2] = {M, Mpad};
            dispatch1D(e, "pf_hc_act_i8", Mpad, 160, {low, aI8, aMeta}, mp, 8);
            barrier(e);
        } else {
            uint32_t nlow = M * 320u;
            dispatch1D(e, "pf_hc_act", (nlow+255u)/256u, 256, {low}, &nlow, 4);
            barrier(e);
            prepAct(e, low, M, 320, Mpad, q8, q8==0);
        }
        gemm(e, l.prefix + p + "input_mix_weight_up.weight", M, 10240, 320, Mpad, low, mix, q8);
        barrier(e);
        if (q8 == 1 && M <= 8u && p == "attn_hyper_connection.") {
            uint32_t mp[2] = {M, Mpad};
            dispatch1D(e, "pf_hc_mix_i8_g", (Mpad*40u+7u)/8u, 256, {norm, mix, x, aI8, aMeta}, mp, 8);
        } else {
            dispatch1D(e, "pf_hc_mix", (M*2560u+255u)/256u, 256, {norm, mix, x}, &M, 4);
        }
        barrier(e);
    }

    void lexical(Encoder e, const DecoderLayer &l, unsigned pos0, unsigned M, unsigned Mpad,
                 VerifyState *vs=nullptr) {
        int q8 = (l.q8Mode == 1 || l.q8Mode == 3) ? l.q8Mode : 0;
        auto gain = [&](const char *n) { return weights.refs.at(l.prefix + "ple.norm_" + n + ".weight"); };
        prepAct(e, pleEmb, M, 2560, Mpad, q8, q8==0);
        gemm(e, l.prefix + "ple.key_proj.weight", M, 10240, 2560, Mpad, pleEmb, mix, q8);
        gemm(e, l.prefix + "ple.value_proj.weight", M, 2560, 2560, Mpad, pleEmb, x, q8);
        dispatch1D(e, "pf_hc_norm", 4u * M, 256, {h, gain("query"), qkv});
        barrier(e);
        dispatch1D(e, "pf_hc_norm", 4u * M, 256, {mix, gain("key"), norm});
        barrier(e);
        dispatch1D(e, "pf_ple_gate", 4u * M, 256, {norm, qkv, x, mix});
        barrier(e);
        dispatch1D(e, "pf_hc_norm", 4u * M, 256, {mix, gain("conv"), norm});
        barrier(e);
        Ref taps = weights.refs.at(l.prefix + "ple.conv1d.weight");
        uint32_t pm[2] = {pos0, M};
        dispatch1D(e, "pf_ple_add", (10240u+255u)/256u, 256, {h, mix, norm, taps, l.pleHistory}, pm, 8);
        if (vs && vs->pleNorm) {
            dispatch1D(e, "pf_hc_norm", 4u * M, 256, {mix, gain("conv"), vs->pleNorm});
        }
        barrier(e);
    }

    void encodeLayer(Encoder e, const DecoderLayer &l, unsigned pos0, unsigned M, unsigned Mpad,
                     Buffer tapBuf=nil, VerifyState *vs=nullptr, unsigned deltaIdx=0, unsigned globalIdx=0,
                     bool prevMoEDeferred=false, bool deferMoEInject=false) {
        if (tapBuf) {
            static constexpr unsigned tapLayers[5] = {5, 15, 33, 43, 53};
            for (unsigned ti = 0; ti < 5u; ++ti) {
                if (l.index == tapLayers[ti]) {
                    if (prevMoEDeferred) {
                        dispatch1D(e, "pf_inject", (M*10240u+255u)/256u, 256, {h, moe, inj}, &M, 4);
                        barrier(e);
                        prevMoEDeferred = false;
                    }
                    uint32_t mt[2] = {M, ti};
                    dispatch1D(e, "df_capture_tap", (M*2560u+255u)/256u, 256, {h, tapBuf}, mt, 8);
                    break;
                }
            }
        }
        if (l.index == 1) lexical(e, l, pos0, M, Mpad, vs);
        int q8 = l.q8Mode;
        hyper(e, l, "attn_hyper_connection.", M, Mpad, l.global, prevMoEDeferred, moe);
        if (q8 != 3 && !(q8 == 1 && (M >= 32u || M <= 8u))) prepAct(e, x, M, 2560, Mpad, q8, l.global || q8==0);
        if (l.global) {
            int q8kv = (l.q8Mode == 1 || l.q8Mode == 3) ? l.q8Mode : 0;
            Buffer iqkOut = (vs ? vs->global[globalIdx].idxQk : idxQk);
            gemm(e, l.prefix + "self_attn.q_proj.weight", M, 12288, 2560, Mpad, x, qg, q8);
            gemm(e, l.prefix + "self_attn.k_proj.weight", M, 512, 2560, Mpad, x, k, q8kv);
            gemm(e, l.prefix + "self_attn.v_proj.weight", M, 512, 2560, Mpad, x, v, q8kv);
            gemm(e, l.prefix + "self_attn.indexer.index_qk_proj.weight", M, 640, 2560, Mpad, x, iqkOut, 0);
            barrier(e);
            Ref qw = weights.refs.at(l.prefix + "self_attn.q_norm.weight");
            Ref kw = weights.refs.at(l.prefix + "self_attn.k_norm.weight");
            Ref ikw = weights.refs.at(l.prefix + "self_attn.indexer.k_layernorm.weight");
            uint32_t pm[2] = {pos0, M};
            dispatch1D(e, "pf_global_qk", (M*26u+7u)/8u, 256, {qg, k, v, qw, kw, l.keys, l.values, qBf16, kBf16, vBf16}, pm, 8);
            dispatch1D(e, "pf_indexer_k", 1, 32, {iqkOut, ikw, l.idxRaw, l.idxBlocks}, pm, 8);
            barrier(e);
            if (M >= 32u && pos0 == 0u) {
                [e setComputePipelineState:gpu.pipelines.at("pf_global_attn_nax")];
                [e setBuffer:qg offset:0 atIndex:0];
                [e setBuffer:qBf16 offset:0 atIndex:1];
                [e setBuffer:kBf16 offset:0 atIndex:2];
                [e setBuffer:vBf16 offset:0 atIndex:3];
                [e setBuffer:recurrent offset:0 atIndex:4];
                [e setBytes:pm length:8 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(24u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                dispatch1D(e, "pf_global_attn", 24u * M, 256, {qg, l.keys, l.values, recurrent}, pm, 8);
            }
            barrier(e);
            prepAct(e, recurrent, M, 6144, Mpad, q8, q8==0);
            gemm(e, l.prefix + "self_attn.o_proj.weight", M, 2560, 6144, Mpad, recurrent, attn, q8, true);
            barrier(e);
        } else {
            const std::string p = l.prefix + "linear_attn.";
            Buffer qkvOut = (vs ? vs->delta[deltaIdx].qkv : qkv);
            Buffer aOut = (vs ? vs->delta[deltaIdx].a : a);
            Buffer bOut = (vs ? vs->delta[deltaIdx].b : b);
            gemm(e, p + "in_proj_qkv.weight", M, 10240, 2560, Mpad, x, qkvOut, q8);
            gemm(e, p + "in_proj_z.weight", M, 6144, 2560, Mpad, x, z, q8);
            gemm(e, p + "in_proj_a.weight", M, 48, 2560, Mpad, x, aOut, 0);
            gemm(e, p + "in_proj_b.weight", M, 48, 2560, Mpad, x, bOut, 0);
            barrier(e);
            Ref taps = weights.refs.at(p + "conv1d.weight");
            Ref alog = weights.refs.at(p + "A_log");
            Ref bias = weights.refs.at(p + "dt_bias");
            Ref gain = weights.refs.at(p + "norm.weight");
            if (M >= 64u && !vs && !getenv("AGNES_NO_WY")) {
                unsigned nChunks = (M + 63u) >> 6, Mpad64 = nChunks << 6;
                uint32_t mp[2] = {M, Mpad64};
                dispatch1D(e, "pf_conv_wy_norm", (Mpad64*80u+7u)/8u, 256,
                           {qkvOut, l.history, taps, aOut, bOut, alog, bias, wyQ, wyK, wyV, wyG}, mp, 8);
                barrier(e);
                // Save conv history + deduplicated GQA-16 KK^T & QK^T in parallel!
                dispatch1D(e, "pf_conv_save_hist", (10240u+255u)/256u, 256, {qkvOut, l.history}, &M, 4);
                [e setComputePipelineState:gpu.pipelines.at("pf_delta_wy_qk")];
                [e setBuffer:wyQ offset:0 atIndex:0]; [e setBuffer:wyK offset:0 atIndex:1];
                [e setBuffer:wyKK offset:0 atIndex:2]; [e setBuffer:wyQK offset:0 atIndex:3];
                [e setBytes:mp length:8 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(nChunks, 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("pf_delta_wy_prep")];
                [e setBuffer:wyKK offset:0 atIndex:0]; [e setBuffer:wyQK offset:0 atIndex:1];
                [e setBuffer:wyK offset:0 atIndex:2]; [e setBuffer:wyV offset:0 atIndex:3];
                [e setBuffer:wyG offset:0 atIndex:4]; [e setBuffer:bOut offset:0 atIndex:5];
                [e setBuffer:wyW offset:0 atIndex:6]; [e setBuffer:wyU offset:0 atIndex:7];
                [e setBuffer:wyM offset:0 atIndex:8]; [e setBuffer:wyGamma offset:0 atIndex:9];
                [e setBuffer:wyChunkDec offset:0 atIndex:10]; [e setBytes:mp length:8 atIndex:11];
                [e dispatchThreadgroups:MTLSizeMake(nChunks, 48u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("pf_delta_wy_recur")];
                [e setBuffer:wyQ offset:0 atIndex:0]; [e setBuffer:wyK offset:0 atIndex:1];
                [e setBuffer:wyW offset:0 atIndex:2]; [e setBuffer:wyU offset:0 atIndex:3];
                [e setBuffer:wyM offset:0 atIndex:4]; [e setBuffer:wyGamma offset:0 atIndex:5];
                [e setBuffer:wyChunkDec offset:0 atIndex:6]; [e setBuffer:l.state offset:0 atIndex:7];
                [e setBuffer:recurrent offset:0 atIndex:8]; [e setBytes:mp length:8 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(8u, 48u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
            } else {
                dispatch1D(e, "pf_conv", (10240u+255u)/256u, 256, {qkvOut, qkv, l.history, taps}, &M, 4);
                barrier(e);
                dispatch1D(e, "pf_delta_prep", (M*32u+7u)/8u, 256, {qkv, aOut, bOut, alog, bias}, &M, 4);
                barrier(e);
                dispatch1D(e, "pf_delta", 1536u/8u, 256, {qkv, aOut, bOut, l.state, recurrent}, &M, 4);
                barrier(e);
            }
            if (q8 == 1) {
                uint32_t mp[2] = {M, Mpad};
                dispatch1D(e, "pf_gated_norm_i8", (Mpad*48u+7u)/8u, 256, {recurrent, z, gain, aI8, aMeta}, mp, 8);
                barrier(e);
            } else {
                dispatch1D(e, "pf_gated_norm", (M*48u+7u)/8u, 256, {recurrent, z, gain}, &M, 4);
                barrier(e);
                prepAct(e, recurrent, M, 6144, Mpad, q8, q8==0);
            }
            gemm(e, p + "out_proj.weight", M, 2560, 6144, Mpad, recurrent, attn, q8, true);
            barrier(e);
        }
        if (q8 != 3) {
            dispatch1D(e, "pf_inject", (M*10240u+255u)/256u, 256, {h, attn, inj}, &M, 4);
            barrier(e);
        }

        hyper(e, l, "mlp_hyper_connection.", M, Mpad, true, q8 == 3);
        // On M <= 8 and q8 == 1, ALL MLP projections (gate, shared_gate, shared_up/gate, experts) read FP32 x directly!
        if (q8 != 3 && !(q8 == 1 && (M >= 32u || M <= 8u))) prepAct(e, x, M, 2560, Mpad, q8, true);
        gemm(e, l.prefix + "mlp.gate.weight", M, 512, 2560, Mpad, x, logits, 0);
        gemm(e, l.prefix + "mlp.shared_expert_gate.weight", M, 1, 2560, Mpad, x, sharedGate, 0);
        gemm(e, l.prefix + "mlp.shared_expert.gate_proj.weight", M, 640, 2560, Mpad, x, gate, q8);
        gemm(e, l.prefix + "mlp.shared_expert.up_proj.weight", M, 640, 2560, Mpad, x, up, q8);
        barrier(e);
        uint32_t ngate = M * 640u;
        dispatch1D(e, "pf_route", (M+7u)/8u, 256, {logits, ids, probs}, &M, 4);
        dispatch1D(e, "pf_swiglu", (ngate+255u)/256u, 256, {gate, up}, &ngate, 4);
        barrier(e);
        std::string ep = l.prefix + "mlp.experts.";
        if (q8 == 3 && (l.expBits[0] == 8u || l.expBits[0] == 16u) && (l.expBits[1] == 8u || l.expBits[1] == 16u)) {
            // Wave 9-11: 200 TOPS single-call dynamic_extent RHT-64 PC NAX MoE (M>16) + zero-spill grouped verify (M<=16)!
            auto [wUp, scUp] = weights.q8Refs.at(ep + "gate_up_proj.__pc");
            auto [wDn, scDn] = weights.q8Refs.at(ep + "down_proj.__pc");
            if (M <= 8u) {
                unsigned maxU = M * 10u;
                // aI8 & aMeta STILL hold x from prepAct(x)! Run pf_pc_expert_up_grp BEFORE prepAct(gate)!
                dispatch1D(e, "pf_moe_group", 1, 256, {ids, probs, uniqIds, uniqMask, uniqSlots, uniqProbs, numUniq}, &M, 4);
                barrier(e);
                dispatch1D(e, "pf_pc_expert_up_grp", (maxU*640u)/4u, 128, {wUp, scUp, uniqIds, uniqMask, uniqSlots, aI8, aMeta, mid});
                barrier(e);
                // Now quantize mid[M*10, 640] into moeMidI8/moeMidMeta AND quantize gate[M, 640] for shared_down!
                uint32_t mkpMid[3] = {M * 10u, 640u, M * 10u};
                dispatch1D(e, "pf_rht64_act_f32", M * 10u, 256, {mid, moeMidI8, moeMidMeta}, mkpMid, 12);
                prepAct(e, gate, M, 640, Mpad, q8, false);
                gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, gate, moe, q8, true);
                dispatch1D(e, "pf_pc_expert_down_par", (maxU*2560u)/4u, 128, {wDn, scDn, uniqIds, uniqMask, uniqSlots, uniqProbs, moeMidI8, moeMidMeta, downPart});
                barrier(e);
                dispatch1D(e, "pf_expert_down_reduce", (M*2560u+255u)/256u, 256, {downPart, uniqMask, numUniq, sharedGate, moe, h, inj}, &M, 4);
                barrier(e);
            } else {
                // aI8 & aMeta STILL hold RHT-64-quantized x! 32x128 dynamic_extent NAX minimizes MoE bucket padding!
                unsigned maxT = std::min(MaxTiles, 512u + (M * 10u + 31u) / 32u);
                uint32_t mt[2] = {M, maxT};
                dispatch1D(e, "pf_moe_tile_plan", 1, 256, {ids, probs, tileExp, tileBase, bktTok, bktProb, slotToRow, tileMeta}, mt, 8);
                barrier(e);
                unsigned maxRows = maxT * 32u;
                dispatch1D(e, "pf_moe_gather_pc", maxRows, 160, {aI8, aMeta, bktTok, tileMeta, moeAI8, moeAMeta});
                barrier(e);
                prepAct(e, gate, M, 640, Mpad, q8, false);
                gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, gate, moe, q8);
                [e setComputePipelineState:gpu.pipelines.at("pf_expert_up_pc_nax32")];
                [e setBuffer:moeAI8 offset:0 atIndex:0]; [e setBuffer:moeAMeta offset:0 atIndex:1];
                [e setBuffer:wUp.buf offset:wUp.off atIndex:2]; [e setBuffer:scUp.buf offset:scUp.off atIndex:3];
                [e setBuffer:tileExp offset:0 atIndex:4]; [e setBuffer:tileBase offset:0 atIndex:5];
                [e setBuffer:moeGateUp offset:0 atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(10, maxT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                dispatch1D(e, "pf_moe_swiglu_rht64_pc", maxRows, 256, {moeGateUp, bktTok, tileMeta, moeMidI8, moeMidMeta});
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("pf_expert_down_pc_nax32")];
                [e setBuffer:moeMidI8 offset:0 atIndex:0]; [e setBuffer:moeMidMeta offset:0 atIndex:1];
                [e setBuffer:wDn.buf offset:wDn.off atIndex:2]; [e setBuffer:scDn.buf offset:scDn.off atIndex:3];
                [e setBuffer:tileExp offset:0 atIndex:4]; [e setBuffer:tileBase offset:0 atIndex:5];
                [e setBuffer:bktProb offset:0 atIndex:6]; [e setBuffer:slotOut offset:0 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(20, maxT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                if (deferMoEInject) {
                    dispatch1D(e, "pf_moe_scatter_only", (M*2560u+255u)/256u, 256, {slotOut, slotToRow, sharedGate, moe}, &M, 4);
                } else {
                    dispatch1D(e, "pf_moe_scatter_inject", (M*2560u+255u)/256u, 256, {slotOut, slotToRow, sharedGate, moe, h, inj}, &M, 4);
                }
                barrier(e);
            }
            return;
        }
        prepAct(e, gate, M, 640, Mpad, q8, q8==0);
        if (l.expBits[0] == 16u && l.expBits[1] == 16u) {
            Ref wUp = weights.refs.at(ep + "gate_up_proj");
            Ref wDn = weights.refs.at(ep + "down_proj");
            if (M <= 8u) {
                unsigned maxU = M * 10u;
                dispatch1D(e, "pf_moe_group", 1, 256, {ids, probs, uniqIds, uniqMask, uniqSlots, uniqProbs, numUniq}, &M, 4);
                gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, gate, moe, q8, true);
                barrier(e);
                dispatch1D(e, "pf_expert_up_grp16", (maxU*640u)/4u, 128, {wUp, uniqIds, uniqMask, uniqSlots, x, mid});
                barrier(e);
                dispatch1D(e, "pf_expert_down_par16", (maxU*2560u)/4u, 128, {wDn, uniqIds, uniqMask, uniqSlots, uniqProbs, mid, downPart});
                barrier(e);
                dispatch1D(e, "pf_expert_down_reduce", (M*2560u+255u)/256u, 256, {downPart, uniqMask, numUniq, sharedGate, moe, h, inj}, &M, 4);
                barrier(e);
            } else {
                unsigned maxT = std::min(MaxTiles, 512u + (M * 10u + 31u) / 32u);
                uint32_t mt[2] = {M, maxT};
                dispatch1D(e, "pf_moe_tile_plan", 1, 256, {ids, probs, tileExp, tileBase, bktTok, bktProb, slotToRow, tileMeta}, mt, 8);
                gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, gate, moe, q8);
                barrier(e);
                unsigned maxRows = maxT * 32u;
                dispatch1D(e, "pf_moe_gather_bf16", maxRows, 256, {x, bktTok, tileMeta, moeAI8});
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("pf_expert_up_bf16_nax")];
                [e setBuffer:moeAI8 offset:0 atIndex:0]; [e setBuffer:wUp.buf offset:wUp.off atIndex:1];
                [e setBuffer:tileExp offset:0 atIndex:2]; [e setBuffer:tileBase offset:0 atIndex:3];
                [e setBuffer:moeGateUp offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(20, maxT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                dispatch1D(e, "pf_moe_swiglu_bf16", maxRows, 256, {moeGateUp, bktTok, tileMeta, moeMidI8});
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("pf_expert_down_bf16_nax")];
                [e setBuffer:moeMidI8 offset:0 atIndex:0]; [e setBuffer:wDn.buf offset:wDn.off atIndex:1];
                [e setBuffer:tileExp offset:0 atIndex:2]; [e setBuffer:tileBase offset:0 atIndex:3];
                [e setBuffer:bktProb offset:0 atIndex:4]; [e setBuffer:slotOut offset:0 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(40, maxT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(e);
                dispatch1D(e, "pf_moe_scatter_inject", (M*2560u+255u)/256u, 256, {slotOut, slotToRow, sharedGate, moe, h, inj}, &M, 4);
                barrier(e);
            }
            return;
        }
        Ref wUp = weights.refs.at(ep + "gate_up_proj");
        Ref sbUp = weights.refs.at(ep + "gate_up_proj.__sb");
        Ref wDn = weights.refs.at(ep + "down_proj");
        Ref sbDn = weights.refs.at(ep + "down_proj.__sb");
        if (M <= 8u) {
            unsigned maxU = M * 10u;
            dispatch1D(e, "pf_moe_group", 1, 256, {ids, probs, uniqIds, uniqMask, uniqSlots, uniqProbs, numUniq}, &M, 4);
            gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, gate, moe, q8, true);
            barrier(e);
            std::string nUp = "pf_expert_up_grp"s + std::to_string(l.expBits[0]) + (l.expFp16[0] ? "half" : "bfloat");
            dispatch1D(e, nUp.c_str(), (maxU*640u)/4u, 128, {wUp, sbUp, uniqIds, uniqMask, uniqSlots, x, mid});
            barrier(e);
            std::string nDn = "pf_expert_down_par"s + std::to_string(l.expBits[1]) + (l.expFp16[1] ? "half" : "bfloat");
            dispatch1D(e, nDn.c_str(), (maxU*2560u)/4u, 128, {wDn, sbDn, uniqIds, uniqMask, uniqSlots, uniqProbs, mid, downPart});
            barrier(e);
            dispatch1D(e, "pf_expert_down_reduce", (M*2560u+255u)/256u, 256, {downPart, uniqMask, numUniq, sharedGate, moe, h, inj}, &M, 4);
            barrier(e);
        } else {
            // Hardware Metal 4 NAX W8A8 MoE for M=9..2048 (32x64x64 zero-spill tiles!).
            require(l.expBits[0] == 8u && l.expBits[1] == 8u, "NAX MoE prefill requires 8-bit experts");
            unsigned maxT = std::min(MaxTiles, 512u + (M * 10u + 31u) / 32u);
            uint32_t mt[2] = {M, maxT};
            dispatch1D(e, "pf_moe_tile_plan", 1, 256, {ids, probs, tileExp, tileBase, bktTok, bktProb, slotToRow, tileMeta}, mt, 8);
            gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, gate, moe, q8);
            barrier(e);
            unsigned maxRows = maxT * 32u;
            dispatch1D(e, "pf_moe_gather_i8", (maxRows*40u+7u)/8u, 256, {x, bktTok, tileMeta, moeAI8, moeAMeta});
            barrier(e);
            std::string nUp = "pf_expert_up_nax8"s + (l.expFp16[0] ? "half" : "bfloat");
            [e setComputePipelineState:gpu.pipelines.at(nUp)];
            [e setBuffer:moeAI8 offset:0 atIndex:0];
            [e setBuffer:moeAMeta offset:0 atIndex:1];
            [e setBuffer:wUp.buf offset:wUp.off atIndex:2];
            [e setBuffer:sbUp.buf offset:sbUp.off atIndex:3];
            [e setBuffer:tileExp offset:0 atIndex:4];
            [e setBuffer:tileBase offset:0 atIndex:5];
            [e setBuffer:moeGateUp offset:0 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(20, maxT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(e);
            dispatch1D(e, "pf_moe_swiglu_i8", (maxRows*10u+7u)/8u, 256, {moeGateUp, bktTok, tileMeta, moeMidI8, moeMidMeta});
            barrier(e);
            std::string nDn = "pf_expert_down_nax8"s + (l.expFp16[1] ? "half" : "bfloat");
            [e setComputePipelineState:gpu.pipelines.at(nDn)];
            [e setBuffer:moeMidI8 offset:0 atIndex:0];
            [e setBuffer:moeMidMeta offset:0 atIndex:1];
            [e setBuffer:wDn.buf offset:wDn.off atIndex:2];
            [e setBuffer:sbDn.buf offset:sbDn.off atIndex:3];
            [e setBuffer:tileExp offset:0 atIndex:4];
            [e setBuffer:tileBase offset:0 atIndex:5];
            [e setBuffer:bktProb offset:0 atIndex:6];
            [e setBuffer:slotOut offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(40, maxT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(e);
            dispatch1D(e, "pf_moe_scatter_inject", (M*2560u+255u)/256u, 256, {slotOut, slotToRow, sharedGate, moe, h, inj}, &M, 4);
            barrier(e);
        }
    }

    // Run a chunk of 1..64 tokens at pos0, copying the final token's residual into dstH.
    double runChunk(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                    NGram *ple, Ref table, Buffer dstH,
                    const unsigned *tokens, unsigned M, unsigned pos0,
                    size_t headStart=0, size_t headEnd=0, Buffer tapBuf=nil, double *outNgramUs=nullptr) {
        require(M >= 1 && M <= MaxM && pos0 + M <= 2051, "Prefill chunk out of dense bounds");
        auto ng0 = std::chrono::steady_clock::now();
        if (ple) ple->lookupBatch(tokens, M, pleEmb);
        if (outNgramUs) *outNgramUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ng0).count();
        memcpy(tokBuf.contents, tokens, M * 4u);
        unsigned Mpad = (M > 16u) ? ((M + 63u) & ~63u) : 16u;
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            require(e != nil, "Cannot create Metal prefill encoder");
            dispatch1D(e, "pf_embed", (M*10240u+255u)/256u, 256, {table, h, tokBuf}, &M, 4);
            barrier(e);
            bool prevDef = false;
            for (size_t li = 0; li < layers.size(); ++li) {
                const auto &l = *layers[li];
                bool canDefer = (M > 8u && l.q8Mode == 3 && (l.expBits[0] == 8u || l.expBits[0] == 16u) && (l.expBits[1] == 8u || l.expBits[1] == 16u)
                                 && li + 1 < layers.size() && layers[li + 1]->index != 1 && layers[li + 1]->q8Mode == 3);
                encodeLayer(e, l, pos0, M, Mpad, tapBuf, nullptr, 0, 0, prevDef, canDefer);
                prevDef = canDefer;
            }
            [e endEncoding];
            auto blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:h sourceOffset:size_t(M-1u)*10240u*4u
                        toBuffer:dstH destinationOffset:0 size:10240u*4u];
            [blit endEncoding];
            if (headEnd > headStart) {
                auto he = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                gpu.replayRange(he, pos0 + M - 1u, headStart, headEnd);
                [he endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        }
    }

    // Verify a block of M<=16 speculative tokens, capturing target taps & computing argmax for ALL M rows.
    // Snapshots persistent recurrent/conv/PLE/indexer state before execution for lossless rollback.
    double verifyBlock(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                       NGram *ple, Ref table, VerifyState &vs, Buffer tapBuf,
                       const unsigned *tokens, unsigned M, unsigned pos0, uint32_t *outArgmax) {
        require(M >= 1 && M <= 16 && pos0 + M <= 2051, "Verify block out of dense bounds");
        if (ple) ple->lookupBatch(tokens, M, pleEmb);
        memcpy(tokBuf.contents, tokens, M * 4u);
        unsigned Mpad = 16u;
        int headMode = (layers.back()->q8Mode == 1 || layers.back()->q8Mode == 3) ? layers.back()->q8Mode : 0;
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            // 1. Snapshot persistent states (~138 MB GPU blit, ~0.15 ms)
            auto bsnap = [cb blitCommandEncoder];
            unsigned di = 0, gi = 0;
            for (auto &l : layers) {
                if (l->index == 1 && l->pleHistory)
                    [bsnap copyFromBuffer:l->pleHistory sourceOffset:0 toBuffer:vs.pleSnap destinationOffset:0 size:l->pleHistory.length];
                if (l->global) {
                    [bsnap copyFromBuffer:l->idxRaw sourceOffset:0 toBuffer:vs.global[gi].idxRawSnap destinationOffset:0 size:l->idxRaw.length];
                    ++gi;
                } else {
                    [bsnap copyFromBuffer:l->state sourceOffset:0 toBuffer:vs.delta[di].stateSnap destinationOffset:0 size:l->state.length];
                    [bsnap copyFromBuffer:l->history sourceOffset:0 toBuffer:vs.delta[di].histSnap destinationOffset:0 size:l->history.length];
                    ++di;
                }
            }
            [bsnap endEncoding];

            // 2. Run all 56 layers on M=8 tokens + final hyper_connection_mixer + LM head argmax for all M rows
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            dispatch1D(e, "pf_embed", (M*10240u+255u)/256u, 256, {table, h, tokBuf}, &M, 4);
            barrier(e);
            di = 0; gi = 0;
            for (auto &l : layers) {
                encodeLayer(e, *l, pos0, M, Mpad, tapBuf, &vs, di, gi);
                if (l->global) ++gi; else ++di;
            }
            // Final hyper_connection_mixer for all M rows
            std::string fp = "model.language_model.hyper_connection_mixer.";
            Ref fgain = weights.refs.at(fp + "hc_norm.weight");
            dispatch1D(e, "pf_hc_norm", 4u * M, 256, {h, fgain, norm});
            barrier(e);
            prepAct(e, norm, M, 10240, Mpad, headMode, headMode==0);
            gemm(e, fp + "input_mix_weight_down.weight", M, 320, 10240, Mpad, norm, low, headMode, true);
            barrier(e);
            uint32_t nlow = M * 320u;
            dispatch1D(e, "pf_hc_act", (nlow+255u)/256u, 256, {low}, &nlow, 4);
            barrier(e);
            prepAct(e, low, M, 320, Mpad, headMode, headMode==0);
            gemm(e, fp + "input_mix_weight_up.weight", M, 10240, 320, Mpad, low, mix, headMode);
            barrier(e);
            dispatch1D(e, "pf_hc_mix", (M*2560u+255u)/256u, 256, {norm, mix, x}, &M, 4);
            barrier(e);
            prepAct(e, x, M, 2560, Mpad, headMode, headMode==0);
            gemm(e, "lm_head.weight", M, 248320, 2560, Mpad, x, lmOut, headMode);
            barrier(e);
            uint32_t vocab = 248320u;
            dispatch1D(e, "df_argmax_rows", M, 256, {lmOut, argmaxIds}, &vocab, 4);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            memcpy(outArgmax, argmaxIds.contents, M * 4u);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        }
    }

    // Exact lossless rollback to `accepted` tokens (1..M-1) without recomputing any GEMM/MoE.
    void rollback(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                  VerifyState &vs, unsigned pos0, unsigned accepted) {
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto br = [cb blitCommandEncoder];
            unsigned di = 0, gi = 0;
            for (auto &l : layers) {
                if (l->index == 1 && l->pleHistory)
                    [br copyFromBuffer:vs.pleSnap sourceOffset:0 toBuffer:l->pleHistory destinationOffset:0 size:l->pleHistory.length];
                if (l->global) {
                    [br copyFromBuffer:vs.global[gi].idxRawSnap sourceOffset:0 toBuffer:l->idxRaw destinationOffset:0 size:l->idxRaw.length];
                    ++gi;
                } else {
                    [br copyFromBuffer:vs.delta[di].stateSnap sourceOffset:0 toBuffer:l->state destinationOffset:0 size:l->state.length];
                    [br copyFromBuffer:vs.delta[di].histSnap sourceOffset:0 toBuffer:l->history destinationOffset:0 size:l->history.length];
                    ++di;
                }
            }
            [br endEncoding];
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            di = 0; gi = 0;
            uint32_t pm[2] = {pos0, accepted};
            for (auto &l : layers) {
                if (l->index == 1 && l->pleHistory)
                    dispatch1D(e, "pf_ple_ring_only", (10240u+255u)/256u, 256, {vs.pleNorm, l->pleHistory}, pm, 8);
                if (l->global) {
                    Ref ikw = weights.refs.at(l->prefix + "self_attn.indexer.k_layernorm.weight");
                    dispatch1D(e, "pf_indexer_k", 1, 32, {vs.global[gi].idxQk, ikw, l->idxRaw, l->idxBlocks}, pm, 8);
                    ++gi;
                } else {
                    const std::string p = l->prefix + "linear_attn.";
                    Ref taps = weights.refs.at(p + "conv1d.weight");
                    Ref alog = weights.refs.at(p + "A_log");
                    Ref bias = weights.refs.at(p + "dt_bias");
                    // Replay conv + delta_prep (note: vs.delta[di].a/b already converted to decay/beta during verifyBlock!)
                    dispatch1D(e, "pf_conv", (10240u+255u)/256u, 256, {vs.delta[di].qkv, qkv, l->history, taps}, &accepted, 4);
                    barrier(e);
                    dispatch1D(e, "pf_delta_prep", (accepted*32u+7u)/8u, 256, {qkv, a, b, alog, bias}, &accepted, 4);
                    barrier(e);
                    dispatch1D(e, "pf_delta", 1536u/8u, 256, {qkv, vs.delta[di].a, vs.delta[di].b, l->state, recurrent}, &accepted, 4);
                    barrier(e);
                    ++di;
                }
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
    }
};
} // namespace agnes
