#pragma once
#include "layer.hpp"
#include "ngram.hpp"
#include <memory>
#include <vector>

namespace agnes {
// Batched Metal 4 NAX prefill (chunks of M <= 64 tokens) sharing exact weights & state
// with DecoderLayer. Zero weight duplication (~24 MB scratch workspace only).
struct PrefillEngine {
    static constexpr unsigned MaxM = 64;
    Metal &gpu;
    Weights &weights;
    Buffer h, norm, low, mix, inj, x, aBf16, pleEmb;
    Buffer qkv, z, a, b, qg, k, v, idxQk, recurrent, attn;
    Buffer logits, ids, probs, gate, up, sharedGate, mid, moe, tokBuf;

    PrefillEngine(Metal &m, Weights &w)
        : gpu(m), weights(w),
          h(m.floats(MaxM*10240)), norm(m.floats(MaxM*10240)), low(m.floats(MaxM*320)),
          mix(m.floats(MaxM*10240)), inj(m.floats(MaxM*4)), x(m.floats(MaxM*2560)),
          aBf16([m.device newBufferWithLength:MaxM*10240*2 options:MTLResourceStorageModeShared]),
          pleEmb(m.floats(MaxM*2560)),
          qkv(m.floats(MaxM*10240)), z(m.floats(MaxM*6144)), a(m.floats(MaxM*48)), b(m.floats(MaxM*48)),
          qg(m.floats(MaxM*12288)), k(m.floats(MaxM*512)), v(m.floats(MaxM*512)),
          idxQk(m.floats(MaxM*640)), recurrent(m.floats(MaxM*6144)), attn(m.floats(MaxM*2560)),
          logits(m.floats(MaxM*512)), ids(m.floats(MaxM*10)), probs(m.floats(MaxM*10)),
          gate(m.floats(MaxM*640)), up(m.floats(MaxM*640)), sharedGate(m.floats(MaxM)),
          mid(m.floats(MaxM*6400)), moe(m.floats(MaxM*2560)), tokBuf(m.floats(MaxM)) {
        require(aBf16 != nil, "Prefill aBf16 allocation failed");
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

    void toBf16(Encoder e, Buffer src, unsigned M, unsigned K, unsigned Mpad) {
        uint32_t mkp[3] = {M, K, Mpad};
        dispatch1D(e, "pf_f32_to_bf16", (Mpad*K+255u)/256u, 256, {src, aBf16}, mkp, 12);
        barrier(e);
    }

    void gemm(Encoder e, const std::string &fullKey, unsigned M, unsigned N, unsigned K,
              unsigned Mpad, Buffer out, bool useQ8) {
        bool big = M > 16u;
        unsigned bm = big ? 64u : 16u;
        uint32_t mnkp[4] = {M, N, K, Mpad};
        if (useQ8) {
            auto [q, sb] = weights.q8Refs.at(fullKey);
            [e setComputePipelineState:gpu.pipelines.at(big ? "pf_q8_nax64" : "pf_q8_nax16")];
            [e setBuffer:aBf16 offset:0 atIndex:0];
            [e setBuffer:q.buf offset:q.off atIndex:1];
            [e setBuffer:sb.buf offset:sb.off atIndex:2];
            [e setBuffer:out offset:0 atIndex:3];
            [e setBytes:mnkp length:16 atIndex:4];
        } else {
            Ref w = weights.refs.at(fullKey);
            [e setComputePipelineState:gpu.pipelines.at(big ? "pf_bf16_nax64" : "pf_bf16_nax16")];
            [e setBuffer:aBf16 offset:0 atIndex:0];
            [e setBuffer:w.buf offset:w.off atIndex:1];
            [e setBuffer:out offset:0 atIndex:2];
            [e setBytes:mnkp length:16 atIndex:3];
        }
        [e dispatchThreadgroups:MTLSizeMake((N+63u)/64u, (M+bm-1u)/bm, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void hyper(Encoder e, const DecoderLayer &l, const std::string &p, unsigned M, unsigned Mpad) {
        bool q8 = (l.q8Mode == 1);
        Ref nw = weights.refs.at(l.prefix + p + "hc_norm.weight");
        dispatch1D(e, "pf_hc_norm", 4u * M, 256, {h, nw, norm});
        barrier(e);
        toBf16(e, norm, M, 10240, Mpad);
        gemm(e, l.prefix + p + "input_mix_weight_down.weight", M, 320, 10240, Mpad, low, q8);
        gemm(e, l.prefix + p + "block_inject_weight.weight", M, 4, 10240, Mpad, inj, false);
        barrier(e);
        uint32_t nlow = M * 320u;
        dispatch1D(e, "pf_hc_act", (nlow+255u)/256u, 256, {low}, &nlow, 4);
        barrier(e);
        toBf16(e, low, M, 320, Mpad);
        gemm(e, l.prefix + p + "input_mix_weight_up.weight", M, 10240, 320, Mpad, mix, q8);
        barrier(e);
        dispatch1D(e, "pf_hc_mix", (M*2560u+255u)/256u, 256, {norm, mix, x}, &M, 4);
        barrier(e);
    }

    void lexical(Encoder e, const DecoderLayer &l, unsigned pos0, unsigned M, unsigned Mpad) {
        bool q8 = (l.q8Mode == 1);
        auto gain = [&](const char *n) { return weights.refs.at(l.prefix + "ple.norm_" + n + ".weight"); };
        toBf16(e, pleEmb, M, 2560, Mpad);
        gemm(e, l.prefix + "ple.key_proj.weight", M, 10240, 2560, Mpad, mix, q8);
        gemm(e, l.prefix + "ple.value_proj.weight", M, 2560, 2560, Mpad, x, q8);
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
        barrier(e);
    }

    void encodeLayer(Encoder e, const DecoderLayer &l, unsigned pos0, unsigned M, unsigned Mpad) {
        if (l.index == 1) lexical(e, l, pos0, M, Mpad);
        hyper(e, l, "attn_hyper_connection.", M, Mpad);
        toBf16(e, x, M, 2560, Mpad);
        if (l.global) {
            bool q8 = (l.q8Mode > 0), q8kv = (l.q8Mode == 1);
            gemm(e, l.prefix + "self_attn.q_proj.weight", M, 12288, 2560, Mpad, qg, q8);
            gemm(e, l.prefix + "self_attn.k_proj.weight", M, 512, 2560, Mpad, k, q8kv);
            gemm(e, l.prefix + "self_attn.v_proj.weight", M, 512, 2560, Mpad, v, q8kv);
            gemm(e, l.prefix + "self_attn.indexer.index_qk_proj.weight", M, 640, 2560, Mpad, idxQk, false);
            barrier(e);
            Ref qw = weights.refs.at(l.prefix + "self_attn.q_norm.weight");
            Ref kw = weights.refs.at(l.prefix + "self_attn.k_norm.weight");
            Ref ikw = weights.refs.at(l.prefix + "self_attn.indexer.k_layernorm.weight");
            uint32_t pm[2] = {pos0, M};
            dispatch1D(e, "pf_global_qk", (M*26u+7u)/8u, 256, {qg, k, v, qw, kw, l.keys, l.values}, pm, 8);
            dispatch1D(e, "pf_indexer_k", 1, 32, {idxQk, ikw, l.idxRaw, l.idxBlocks}, pm, 8);
            barrier(e);
            dispatch1D(e, "pf_global_attn", 24u * M, 256, {qg, l.keys, l.values, recurrent}, pm, 8);
            barrier(e);
            toBf16(e, recurrent, M, 6144, Mpad);
            gemm(e, l.prefix + "self_attn.o_proj.weight", M, 2560, 6144, Mpad, attn, q8);
            barrier(e);
        } else {
            bool q8 = (l.q8Mode > 0);
            const std::string p = l.prefix + "linear_attn.";
            gemm(e, p + "in_proj_qkv.weight", M, 10240, 2560, Mpad, qkv, q8);
            gemm(e, p + "in_proj_z.weight", M, 6144, 2560, Mpad, z, q8);
            gemm(e, p + "in_proj_a.weight", M, 48, 2560, Mpad, a, false);
            gemm(e, p + "in_proj_b.weight", M, 48, 2560, Mpad, b, false);
            barrier(e);
            Ref taps = weights.refs.at(p + "conv1d.weight");
            Ref alog = weights.refs.at(p + "A_log");
            Ref bias = weights.refs.at(p + "dt_bias");
            Ref gain = weights.refs.at(p + "norm.weight");
            dispatch1D(e, "pf_conv", (10240u+255u)/256u, 256, {qkv, l.history, taps}, &M, 4);
            barrier(e);
            dispatch1D(e, "pf_delta", 6144u/8u, 256, {qkv, a, b, alog, bias, l.state, recurrent}, &M, 4);
            barrier(e);
            dispatch1D(e, "pf_gated_norm", (M*48u+7u)/8u, 256, {recurrent, z, gain}, &M, 4);
            barrier(e);
            toBf16(e, recurrent, M, 6144, Mpad);
            gemm(e, p + "out_proj.weight", M, 2560, 6144, Mpad, attn, q8);
            barrier(e);
        }
        dispatch1D(e, "pf_inject", (M*10240u+255u)/256u, 256, {h, attn, inj}, &M, 4);
        barrier(e);

        hyper(e, l, "mlp_hyper_connection.", M, Mpad);
        toBf16(e, x, M, 2560, Mpad);
        bool q8 = (l.q8Mode > 0);
        gemm(e, l.prefix + "mlp.gate.weight", M, 512, 2560, Mpad, logits, false);
        gemm(e, l.prefix + "mlp.shared_expert_gate.weight", M, 1, 2560, Mpad, sharedGate, false);
        gemm(e, l.prefix + "mlp.shared_expert.gate_proj.weight", M, 640, 2560, Mpad, gate, q8);
        gemm(e, l.prefix + "mlp.shared_expert.up_proj.weight", M, 640, 2560, Mpad, up, q8);
        barrier(e);
        uint32_t ngate = M * 640u;
        dispatch1D(e, "pf_route", (M+7u)/8u, 256, {logits, ids, probs}, &M, 4);
        dispatch1D(e, "pf_swiglu", (ngate+255u)/256u, 256, {gate, up}, &ngate, 4);
        barrier(e);
        toBf16(e, gate, M, 640, Mpad);
        gemm(e, l.prefix + "mlp.shared_expert.down_proj.weight", M, 2560, 640, Mpad, moe, q8);
        std::string ep = l.prefix + "mlp.experts.";
        Ref wUp = weights.refs.at(ep + "gate_up_proj");
        Ref sbUp = weights.refs.at(ep + "gate_up_proj.__sb");
        std::string nUp = "pf_expert_up"s + std::to_string(l.expBits[0]) + (l.expFp16[0] ? "half" : "bfloat");
        dispatch1D(e, nUp.c_str(), (M*6400u+7u)/8u, 256, {wUp, sbUp, ids, x, mid}, &M, 4);
        barrier(e);
        Ref wDn = weights.refs.at(ep + "down_proj");
        Ref sbDn = weights.refs.at(ep + "down_proj.__sb");
        std::string nDn = "pf_expert_down"s + std::to_string(l.expBits[1]) + (l.expFp16[1] ? "half" : "bfloat");
        dispatch1D(e, nDn.c_str(), (M*2560u+3u)/4u, 128, {wDn, sbDn, ids, probs, mid, sharedGate, moe, h, inj}, &M, 4);
        barrier(e);
    }

    // Run a chunk of 1..64 tokens at pos0, copying the final token's residual into dstH.
    double runChunk(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                    NGram *ple, Ref table, Buffer dstH,
                    const unsigned *tokens, unsigned M, unsigned pos0,
                    size_t headStart=0, size_t headEnd=0) {
        require(M >= 1 && M <= MaxM && pos0 + M <= 2051, "Prefill chunk out of dense bounds");
        if (ple) ple->lookupBatch(tokens, M, pleEmb);
        memcpy(tokBuf.contents, tokens, M * 4u);
        unsigned Mpad = M > 16u ? 64u : 16u;
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            require(e != nil, "Cannot create Metal prefill encoder");
            dispatch1D(e, "pf_embed", (M*10240u+255u)/256u, 256, {table, h, tokBuf}, &M, 4);
            barrier(e);
            for (auto &l : layers) encodeLayer(e, *l, pos0, M, Mpad);
            [e endEncoding];
            // Copy final token's 4-stream residual into decode h buffer for LM head / hidden output.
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
};
} // namespace agnes
