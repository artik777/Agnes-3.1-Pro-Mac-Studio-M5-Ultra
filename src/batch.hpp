#pragma once
#include "prefill.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

namespace agnes {

// Multi-slot C=1..32 batched decode pool sharing PrefillEngine's batched dense/MoE/LM-head NAX pipelines.
// Lazily allocated on first BATCH call so single-stream C=1 uses zero extra memory.
// Global KV is stored in bfloat (2 B/elem, matching pf_global_attn_nax): 32 slots x 36K ctx = ~40 GiB total!
struct BatchDecoder {
    static constexpr unsigned MaxSlots = 32u;
    Metal &gpu;
    Weights &weights;
    PrefillEngine &pf;
    unsigned poolSlots = 0;
    unsigned slotCtx = 0;
    unsigned maxBlocks = 0;
    bool loaded = false;

    Buffer pleRing = nil;
    std::vector<Buffer> deltaHist;   // 42 x [poolSlots, 3 * 10240] float
    std::vector<Buffer> deltaState;  // 42 x [poolSlots, 48 * 128 * 128] float
    std::vector<Buffer> globalKeys;  // 14 x [poolSlots, slotCtx, 512] bfloat
    std::vector<Buffer> globalVals;  // 14 x [poolSlots, slotCtx, 512] bfloat
    std::vector<Buffer> idxRaw;      // 14 x [poolSlots, 512] float
    std::vector<Buffer> idxBlocks;   // 14 x [poolSlots, maxBlocks, 128] float
    Buffer idxScores = nil;          // [MaxSlots, maxBlocks] float (scratch)
    Buffer idxSelected = nil;        // [MaxSlots, 512] uint (scratch)
    Buffer slotIdBuf = nil;          // [MaxSlots] uint
    Buffer slotPosBuf = nil;         // [MaxSlots] uint

    BatchDecoder(Metal &m, Weights &w, PrefillEngine &prefill)
        : gpu(m), weights(w), pf(prefill) {}

    void ensurePool(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                    unsigned needSlots, unsigned needCtx) {
        if (!loaded) {
            gpu.loadLibrary(@"shaders/batch_decode.metal");
            slotIdBuf = gpu.floats(MaxSlots);
            slotPosBuf = gpu.floats(MaxSlots);
            idxSelected = gpu.floats(MaxSlots * 512u);
            loaded = true;
        }
        unsigned reqSlots = std::min(MaxSlots, std::max(needSlots, poolSlots));
        unsigned reqCtx = std::max(4096u, ((needCtx + 4095u) & ~4095u));
        if (poolSlots >= reqSlots && slotCtx >= reqCtx) return;

        // Release old pool before reallocating so peak RSS stays bounded.
        pleRing = nil;
        deltaHist.clear(); deltaState.clear();
        globalKeys.clear(); globalVals.clear();
        idxRaw.clear(); idxBlocks.clear();
        idxScores = nil;

        poolSlots = reqSlots;
        slotCtx = reqCtx;
        maxBlocks = std::max(1u, (slotCtx + 3u) >> 2);

        unsigned nDelta = 0, nGlobal = 0;
        for (const auto &l : layers) {
            if (l->global) ++nGlobal; else ++nDelta;
        }
        pleRing = gpu.floats(size_t(poolSlots) * 9u * 10240u);
        deltaHist.reserve(nDelta);
        deltaState.reserve(nDelta);
        for (unsigned i = 0; i < nDelta; ++i) {
            deltaHist.push_back(gpu.floats(size_t(poolSlots) * 3u * 10240u));
            deltaState.push_back(gpu.floats(size_t(poolSlots) * 48ul * 128ul * 128ul));
        }
        globalKeys.reserve(nGlobal);
        globalVals.reserve(nGlobal);
        idxRaw.reserve(nGlobal);
        idxBlocks.reserve(nGlobal);
        size_t kvBytes = size_t(poolSlots) * size_t(slotCtx) * 512ull * 2ull; // bfloat
        for (unsigned i = 0; i < nGlobal; ++i) {
            Buffer kb = [gpu.device newBufferWithLength:kvBytes options:MTLResourceStorageModeShared];
            Buffer vb = [gpu.device newBufferWithLength:kvBytes options:MTLResourceStorageModeShared];
            require(kb != nil && vb != nil, "BatchDecoder KV pool allocation failed");
            globalKeys.push_back(kb);
            globalVals.push_back(vb);
            idxRaw.push_back(gpu.floats(size_t(poolSlots) * 512u));
            idxBlocks.push_back(gpu.floats(size_t(poolSlots) * size_t(maxBlocks) * 128u));
        }
        idxScores = gpu.floats(size_t(MaxSlots) * size_t(maxBlocks));
        double totalGiB = (double(pleRing.length) +
                           double(nDelta) * (double(deltaHist[0].length) + double(deltaState[0].length)) +
                           double(nGlobal) * (double(kvBytes) * 2.0 + double(idxRaw[0].length) + double(idxBlocks[0].length)) +
                           double(idxScores.length)) / double(1ull << 30);
        std::cerr << "[agnes_metal batch] Allocated pool: slots=" << poolSlots
                  << " slot_ctx=" << slotCtx << " (" << totalGiB << " GiB, bfloat KV)\n";
    }

    // Copy single-stream DecoderLayer state (after d.prompt()) into BatchPool slot `slot`.
    void saveSlot(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                  unsigned slot, unsigned pos) {
        require(slot < poolSlots && pos <= slotCtx, "saveSlot out of bounds");
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto blit = [cb blitCommandEncoder];
            unsigned di = 0, gi = 0;
            size_t nb = size_t(pos >> 2);
            for (const auto &l : layers) {
                if (l->index == 1 && l->pleHistory) {
                    [blit copyFromBuffer:l->pleHistory sourceOffset:0
                                toBuffer:pleRing destinationOffset:size_t(slot) * 9u * 10240u * 4u
                                    size:l->pleHistory.length];
                }
                if (l->global) {
                    [blit copyFromBuffer:l->idxRaw sourceOffset:0
                                toBuffer:idxRaw[gi] destinationOffset:size_t(slot) * 512u * 4u
                                    size:l->idxRaw.length];
                    if (nb > 0) {
                        [blit copyFromBuffer:l->idxBlocks sourceOffset:0
                                    toBuffer:idxBlocks[gi] destinationOffset:size_t(slot) * size_t(maxBlocks) * 128u * 4u
                                        size:nb * 128u * 4u];
                    }
                    ++gi;
                } else {
                    [blit copyFromBuffer:l->history sourceOffset:0
                                toBuffer:deltaHist[di] destinationOffset:size_t(slot) * 3u * 10240u * 4u
                                    size:l->history.length];
                    [blit copyFromBuffer:l->state sourceOffset:0
                                toBuffer:deltaState[di] destinationOffset:size_t(slot) * 48ul * 128ul * 128ul * 4u
                                    size:l->state.length];
                    ++di;
                }
            }
            [blit endEncoding];
            if (pos > 0) {
                auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                uint32_t numVec4 = pos * 128u; // pos * 512 floats / 4
                unsigned groups = (numVec4 + 255u) / 256u;
                size_t dstOff = size_t(slot) * size_t(slotCtx) * 512ull * 2ull;
                [e setComputePipelineState:gpu.pipelines.at("batch_kv_f32_to_bf16")];
                gi = 0;
                for (const auto &l : layers) {
                    if (!l->global) continue;
                    [e setBuffer:l->keys offset:0 atIndex:0];
                    [e setBuffer:globalKeys[gi] offset:dstOff atIndex:1];
                    [e setBytes:&numVec4 length:4 atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e setBuffer:l->values offset:0 atIndex:0];
                    [e setBuffer:globalVals[gi] offset:dstOff atIndex:1];
                    [e setBytes:&numVec4 length:4 atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ++gi;
                }
                [e endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
    }

    // Run 1 lockstep decode step across `M` active slots (1 <= M <= MaxSlots) in a SINGLE GPU command buffer!
    // Uses PrefillEngine's batched NAX dense/MoE/LM-head pipelines + 2D per-slot stateful kernels.
    double decodeStep(const std::vector<std::unique_ptr<DecoderLayer>> &layers,
                      NGram *ple, Ref table,
                      const unsigned *tokens, const unsigned *slotIds, const unsigned *slotPos,
                      unsigned *plePrev, unsigned *plePrev2,
                      unsigned M, uint32_t *outArgmax) {
        require(M >= 1u && M <= poolSlots, "Invalid batch decode M");
        unsigned maxPos = 0u;
        for (unsigned m = 0; m < M; ++m) {
            require(slotPos[m] < slotCtx, "Batch slot exceeded slotCtx");
            if (slotPos[m] > maxPos) maxPos = slotPos[m];
        }
        if (ple) ple->lookupSlots(tokens, slotIds, plePrev, plePrev2, M, pf.pleEmb);
        memcpy(pf.tokBuf.contents, tokens, M * sizeof(unsigned));
        memcpy(slotIdBuf.contents, slotIds, M * sizeof(unsigned));
        memcpy(slotPosBuf.contents, slotPos, M * sizeof(unsigned));

        unsigned Mpad = (M > 16u) ? ((M + 63u) & ~63u) : 16u;
        int headMode = (layers.back()->q8Mode == 1 || layers.back()->q8Mode == 3) ? layers.back()->q8Mode : 0;
        unsigned maxNb = (maxPos + 1u) >> 2;
        bool anySparse = (maxNb > 512u);

        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            require(e != nil, "Cannot create Metal batch decode encoder");

            pf.dispatch1D(e, "pf_embed", (M * 10240u + 255u) / 256u, 256, {table, pf.h, pf.tokBuf}, &M, 4);
            pf.barrier(e);

            unsigned di = 0, gi = 0;
            bool prevDef = false;
            for (size_t li = 0; li < layers.size(); ++li) {
                const auto &l = *layers[li];
                int q8 = l.q8Mode;
                bool canDefer = (M > 8u && q8 == 3 &&
                                 (l.expBits[0] == 8u || l.expBits[0] == 16u) &&
                                 (l.expBits[1] == 8u || l.expBits[1] == 16u) &&
                                 li + 1 < layers.size() && layers[li + 1]->index != 1 &&
                                 layers[li + 1]->q8Mode == 3);

                // Layer 1: PLE lexical injection with per-slot ring buffer
                if (l.index == 1) {
                    if (prevDef) {
                        pf.dispatch1D(e, "pf_inject", (M * 10240u + 255u) / 256u, 256, {pf.h, pf.moe, pf.inj}, &M, 4);
                        pf.barrier(e);
                        prevDef = false;
                    }
                    int q8p = (q8 == 1 || q8 == 3) ? q8 : 0;
                    auto gain = [&](const char *n) { return weights.refs.at(l.prefix + "ple.norm_" + n + ".weight"); };
                    pf.prepAct(e, pf.pleEmb, M, 2560, Mpad, q8p, q8p == 0);
                    pf.gemm(e, l.prefix + "ple.key_proj.weight", M, 10240, 2560, Mpad, pf.pleEmb, pf.mix, q8p);
                    pf.gemm(e, l.prefix + "ple.value_proj.weight", M, 2560, 2560, Mpad, pf.pleEmb, pf.x, q8p);
                    pf.dispatch1D(e, "pf_hc_norm", 4u * M, 256, {pf.h, gain("query"), pf.qkv});
                    pf.barrier(e);
                    pf.dispatch1D(e, "pf_hc_norm", 4u * M, 256, {pf.mix, gain("key"), pf.norm});
                    pf.barrier(e);
                    pf.dispatch1D(e, "pf_ple_gate", 4u * M, 256, {pf.norm, pf.qkv, pf.x, pf.mix});
                    pf.barrier(e);
                    pf.dispatch1D(e, "pf_hc_norm", 4u * M, 256, {pf.mix, gain("conv"), pf.norm});
                    pf.barrier(e);
                    Ref taps = weights.refs.at(l.prefix + "ple.conv1d.weight");
                    [e setComputePipelineState:gpu.pipelines.at("batch_ple_add")];
                    [e setBuffer:pf.h offset:0 atIndex:0];
                    [e setBuffer:pf.mix offset:0 atIndex:1];
                    [e setBuffer:pf.norm offset:0 atIndex:2];
                    [e setBuffer:taps.buf offset:taps.off atIndex:3];
                    [e setBuffer:pleRing offset:0 atIndex:4];
                    [e setBuffer:slotIdBuf offset:0 atIndex:5];
                    [e setBuffer:slotPosBuf offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(40, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pf.barrier(e);
                }

                // Attention hyper-connection
                pf.hyper(e, l, "attn_hyper_connection.", M, Mpad, l.global, prevDef, pf.moe);
                if (q8 != 3 && !(q8 == 1 && (M >= 32u || M <= 8u)))
                    pf.prepAct(e, pf.x, M, 2560, Mpad, q8, l.global || q8 == 0);

                if (l.global) {
                    int q8kv = (q8 == 1 || q8 == 3) ? q8 : 0;
                    pf.gemm(e, l.prefix + "self_attn.q_proj.weight", M, 12288, 2560, Mpad, pf.x, pf.qg, q8);
                    pf.gemm(e, l.prefix + "self_attn.k_proj.weight", M, 512, 2560, Mpad, pf.x, pf.k, q8kv);
                    pf.gemm(e, l.prefix + "self_attn.v_proj.weight", M, 512, 2560, Mpad, pf.x, pf.v, q8kv);
                    pf.gemm(e, l.prefix + "self_attn.indexer.index_qk_proj.weight", M, 640, 2560, Mpad, pf.x, pf.idxQk, 0);
                    pf.barrier(e);

                    Ref qw  = weights.refs.at(l.prefix + "self_attn.q_norm.weight");
                    Ref kw  = weights.refs.at(l.prefix + "self_attn.k_norm.weight");
                    Ref iqw = weights.refs.at(l.prefix + "self_attn.indexer.q_layernorm.weight");
                    Ref ikw = weights.refs.at(l.prefix + "self_attn.indexer.k_layernorm.weight");

                    [e setComputePipelineState:gpu.pipelines.at("batch_global_qk")];
                    [e setBuffer:pf.qg offset:0 atIndex:0];
                    [e setBuffer:pf.k offset:0 atIndex:1];
                    [e setBuffer:pf.v offset:0 atIndex:2];
                    [e setBuffer:qw.buf offset:qw.off atIndex:3];
                    [e setBuffer:kw.buf offset:kw.off atIndex:4];
                    [e setBuffer:globalKeys[gi] offset:0 atIndex:5];
                    [e setBuffer:globalVals[gi] offset:0 atIndex:6];
                    [e setBuffer:slotIdBuf offset:0 atIndex:7];
                    [e setBuffer:slotPosBuf offset:0 atIndex:8];
                    [e setBytes:&slotCtx length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(26, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [e setComputePipelineState:gpu.pipelines.at("batch_indexer_qk")];
                    [e setBuffer:pf.idxQk offset:0 atIndex:0];
                    [e setBuffer:iqw.buf offset:iqw.off atIndex:1];
                    [e setBuffer:ikw.buf offset:ikw.off atIndex:2];
                    [e setBuffer:idxRaw[gi] offset:0 atIndex:3];
                    [e setBuffer:idxBlocks[gi] offset:0 atIndex:4];
                    [e setBuffer:slotIdBuf offset:0 atIndex:5];
                    [e setBuffer:slotPosBuf offset:0 atIndex:6];
                    [e setBytes:&maxBlocks length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(5, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    pf.barrier(e);

                    if (anySparse) {
                        [e setComputePipelineState:gpu.pipelines.at("batch_indexer_score")];
                        [e setBuffer:pf.idxQk offset:0 atIndex:0];
                        [e setBuffer:idxBlocks[gi] offset:0 atIndex:1];
                        [e setBuffer:idxScores offset:0 atIndex:2];
                        [e setBuffer:slotIdBuf offset:0 atIndex:3];
                        [e setBuffer:slotPosBuf offset:0 atIndex:4];
                        [e setBytes:&maxBlocks length:4 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake((maxNb + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        pf.barrier(e);

                        [e setComputePipelineState:gpu.pipelines.at("batch_indexer_topk")];
                        [e setBuffer:idxScores offset:0 atIndex:0];
                        [e setBuffer:idxSelected offset:0 atIndex:1];
                        [e setBuffer:slotPosBuf offset:0 atIndex:2];
                        [e setBytes:&maxBlocks length:4 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        pf.barrier(e);
                    }

                    [e setComputePipelineState:gpu.pipelines.at("batch_global_attn")];
                    [e setBuffer:pf.qg offset:0 atIndex:0];
                    [e setBuffer:globalKeys[gi] offset:0 atIndex:1];
                    [e setBuffer:globalVals[gi] offset:0 atIndex:2];
                    [e setBuffer:idxSelected offset:0 atIndex:3];
                    [e setBuffer:pf.recurrent offset:0 atIndex:4];
                    [e setBuffer:slotIdBuf offset:0 atIndex:5];
                    [e setBuffer:slotPosBuf offset:0 atIndex:6];
                    [e setBytes:&slotCtx length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(24, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pf.barrier(e);

                    pf.prepAct(e, pf.recurrent, M, 6144, Mpad, q8, q8 == 0);
                    pf.gemm(e, l.prefix + "self_attn.o_proj.weight", M, 2560, 6144, Mpad, pf.recurrent, pf.attn, q8, true);
                    pf.barrier(e);
                    ++gi;
                } else {
                    const std::string p = l.prefix + "linear_attn.";
                    pf.gemm(e, p + "in_proj_qkv.weight", M, 10240, 2560, Mpad, pf.x, pf.qkv, q8);
                    pf.gemm(e, p + "in_proj_z.weight", M, 6144, 2560, Mpad, pf.x, pf.z, q8);
                    pf.gemm(e, p + "in_proj_a.weight", M, 48, 2560, Mpad, pf.x, pf.a, 0);
                    pf.gemm(e, p + "in_proj_b.weight", M, 48, 2560, Mpad, pf.x, pf.b, 0);
                    pf.barrier(e);

                    Ref taps = weights.refs.at(p + "conv1d.weight");
                    Ref alog = weights.refs.at(p + "A_log");
                    Ref bias = weights.refs.at(p + "dt_bias");
                    Ref gain = weights.refs.at(p + "norm.weight");

                    [e setComputePipelineState:gpu.pipelines.at("batch_conv")];
                    [e setBuffer:pf.qkv offset:0 atIndex:0];
                    [e setBuffer:deltaHist[di] offset:0 atIndex:1];
                    [e setBuffer:taps.buf offset:taps.off atIndex:2];
                    [e setBuffer:slotIdBuf offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(40, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pf.barrier(e);

                    [e setComputePipelineState:gpu.pipelines.at("batch_delta")];
                    [e setBuffer:pf.qkv offset:0 atIndex:0];
                    [e setBuffer:pf.a offset:0 atIndex:1];
                    [e setBuffer:pf.b offset:0 atIndex:2];
                    [e setBuffer:alog.buf offset:alog.off atIndex:3];
                    [e setBuffer:bias.buf offset:bias.off atIndex:4];
                    [e setBuffer:deltaState[di] offset:0 atIndex:5];
                    [e setBuffer:pf.recurrent offset:0 atIndex:6];
                    [e setBuffer:slotIdBuf offset:0 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(6144 / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pf.barrier(e);

                    if (q8 == 1) {
                        uint32_t mp[2] = {M, Mpad};
                        pf.dispatch1D(e, "pf_gated_norm_i8", (Mpad * 48u + 7u) / 8u, 256,
                                      {pf.recurrent, pf.z, gain, pf.aI8, pf.aMeta}, mp, 8);
                        pf.barrier(e);
                    } else {
                        pf.dispatch1D(e, "pf_gated_norm", (M * 48u + 7u) / 8u, 256, {pf.recurrent, pf.z, gain}, &M, 4);
                        pf.barrier(e);
                        pf.prepAct(e, pf.recurrent, M, 6144, Mpad, q8, q8 == 0);
                    }
                    pf.gemm(e, p + "out_proj.weight", M, 2560, 6144, Mpad, pf.recurrent, pf.attn, q8, true);
                    pf.barrier(e);
                    ++di;
                }

                if (q8 != 3) {
                    pf.dispatch1D(e, "pf_inject", (M * 10240u + 255u) / 256u, 256, {pf.h, pf.attn, pf.inj}, &M, 4);
                    pf.barrier(e);
                }

                // MLP hyper-connection + MoE (reuses PrefillEngine's exact NAX / grouped MoE path!)
                pf.hyper(e, l, "mlp_hyper_connection.", M, Mpad, true, q8 == 3);
                if (q8 != 3 && !(q8 == 1 && (M >= 32u || M <= 8u)))
                    pf.prepAct(e, pf.x, M, 2560, Mpad, q8, true);
                pf.gemm(e, l.prefix + "mlp.gate.weight", M, 512, 2560, Mpad, pf.x, pf.logits, 0);
                pf.gemm(e, l.prefix + "mlp.shared_expert_gate.weight", M, 1, 2560, Mpad, pf.x, pf.sharedGate, 0);
                pf.gemm(e, l.prefix + "mlp.shared_expert.gate_proj.weight", M, 640, 2560, Mpad, pf.x, pf.gate, q8);
                pf.gemm(e, l.prefix + "mlp.shared_expert.up_proj.weight", M, 640, 2560, Mpad, pf.x, pf.up, q8);
                pf.barrier(e);
                uint32_t ngate = M * 640u;
                pf.dispatch1D(e, "pf_route", M, 32, {pf.logits, pf.ids, pf.probs}, &M, 4);
                pf.dispatch1D(e, "pf_swiglu", (ngate + 255u) / 256u, 256, {pf.gate, pf.up}, &ngate, 4);
                pf.barrier(e);
                pf.encodeMoE(e, l, M, Mpad, canDefer);
                prevDef = canDefer;
            }
            if (prevDef) {
                pf.dispatch1D(e, "pf_inject", (M * 10240u + 255u) / 256u, 256, {pf.h, pf.moe, pf.inj}, &M, 4);
                pf.barrier(e);
            }

            // Final hyper_connection_mixer + batched LM head + per-row argmax
            std::string fp = "model.language_model.hyper_connection_mixer.";
            Ref fgain = weights.refs.at(fp + "hc_norm.weight");
            pf.dispatch1D(e, "pf_hc_norm", 4u * M, 256, {pf.h, fgain, pf.norm});
            pf.barrier(e);
            pf.prepAct(e, pf.norm, M, 10240, Mpad, headMode, headMode == 0);
            pf.gemm(e, fp + "input_mix_weight_down.weight", M, 320, 10240, Mpad, pf.norm, pf.low, headMode, true);
            pf.barrier(e);
            uint32_t nlow = M * 320u;
            pf.dispatch1D(e, "pf_hc_act", (nlow + 255u) / 256u, 256, {pf.low}, &nlow, 4);
            pf.barrier(e);
            pf.prepAct(e, pf.low, M, 320, Mpad, headMode, headMode == 0);
            pf.gemm(e, fp + "input_mix_weight_up.weight", M, 10240, 320, Mpad, pf.low, pf.mix, headMode);
            pf.barrier(e);
            pf.dispatch1D(e, "pf_hc_mix", (M * 2560u + 255u) / 256u, 256, {pf.norm, pf.mix, pf.x}, &M, 4);
            pf.barrier(e);
            pf.prepAct(e, pf.x, M, 2560, Mpad, headMode, headMode == 0);
            pf.gemm(e, "lm_head.weight", M, 248320, 2560, Mpad, pf.x, pf.lmOut, headMode);
            pf.barrier(e);
            uint32_t vocab = 248320u;
            pf.dispatch1D(e, "batch_argmax_rows", M, 256, {pf.lmOut, pf.argmaxIds}, &vocab, 4);
            [e endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            memcpy(outArgmax, pf.argmaxIds.contents, M * sizeof(uint32_t));
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        }
    }
};

} // namespace agnes
