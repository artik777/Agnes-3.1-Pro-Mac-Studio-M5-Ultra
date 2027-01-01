#pragma once
#include "prefill.hpp"

namespace agnes {
// Native Metal 4 NAX DFlash-2 speculative drafter (Dyluhn/Agnes-3.1-Pro-DFlash2).
// 5 sliding-window attention layers, block_size=8 (drafts 7 tokens per parallel pass),
// 4-stream mean target taps at Agnes layers [5, 15, 33, 43, 53].
struct DFlash2 {
    static constexpr unsigned Layers = 5, Block = 8, Ring = 4096;
    Metal &gpu;
    Weights dfWeights;
    struct LayerW {
        Ref inLn, postLn, aconvBase, aconvProj, mconvBase, mconvProj;
        Ref qNorm, kNorm;
        std::pair<Ref, Ref> qProjQ, kProjQ, vProjQ, oProjQ;
        std::pair<Ref, Ref> gateProjQ, upProjQ, downProjQ;
    };
    Ref fc, hiddenNorm, finalNorm;
    std::array<LayerW, Layers> lw;
    std::array<Buffer, Layers> kCache, vCache;
    Buffer taps;     // [64, 5, 2560] bfloat (padded to 64 rows for NAX)
    Buffer ctxRaw;   // [64, 2560] float
    Buffer ctxNorm;  // [64, 2560] bfloat
    Buffer kTmp, vTmp; // [64, 1024] float
    Buffer dfX, dfH, dfC0, dfQ, dfAttn, dfMid, dfOut; // bfloat [16, ...]
    Buffer dfDyn, dfQRaw, dfKRaw, dfVRaw, dfUpd, dfGate, dfUp; // float [16, ...]
    Buffer draftLogits, draftIds, draftAI8, draftAMeta;
    VerifyState vs;

    DFlash2(Metal &m, const char *safetensorsPath, const std::vector<std::unique_ptr<DecoderLayer>> &targetLayers)
        : gpu(m), dfWeights(m) {
        gpu.loadLibrary(@"shaders/dflash2.metal");
        dfWeights.add([NSString stringWithUTF8String:safetensorsPath]);
        fc = dfWeights.getRef("fc.weight", @[@2560, @12800]);
        hiddenNorm = dfWeights.getRef("hidden_norm.weight", @[@2560]);
        finalNorm = dfWeights.getRef("norm.weight", @[@2560]);
        for (unsigned i = 0; i < Layers; ++i) {
            std::string p = "layers." + std::to_string(i) + ".";
            lw[i] = {
                dfWeights.getRef(p + "input_layernorm.weight", @[@2560]),
                dfWeights.getRef(p + "post_attention_layernorm.weight", @[@2560]),
                dfWeights.getRef(p + "attention_conv.base_kernel", @[@2, @2, @2560]),
                dfWeights.getRef(p + "attention_conv.kernel_projection.weight", @[@640, @2560]),
                dfWeights.getRef(p + "mlp_conv.base_kernel", @[@2, @2, @2560]),
                dfWeights.getRef(p + "mlp_conv.kernel_projection.weight", @[@640, @2560]),
                dfWeights.getRef(p + "self_attn.q_norm.weight", @[@128]),
                dfWeights.getRef(p + "self_attn.k_norm.weight", @[@128]),
                dfWeights.getPC(p + "self_attn.q_proj.weight", 4096, 2560),
                dfWeights.getPC(p + "self_attn.k_proj.weight", 1024, 2560),
                dfWeights.getPC(p + "self_attn.v_proj.weight", 1024, 2560),
                dfWeights.getPC(p + "self_attn.o_proj.weight", 2560, 4096),
                dfWeights.getPC(p + "mlp.gate_proj.weight", 7680, 2560),
                dfWeights.getPC(p + "mlp.up_proj.weight", 7680, 2560),
                dfWeights.getPC(p + "mlp.down_proj.weight", 2560, 7680),
            };
            kCache[i] = allocBf16(Ring * 1024u);
            vCache[i] = allocBf16(Ring * 1024u);
        }
        taps = allocBf16(2048u * 12800u);
        ctxRaw = gpu.floats(2048u * 2560u);
        ctxNorm = allocBf16(2048u * 2560u);
        kTmp = gpu.floats(2048u * 1024u);
        vTmp = gpu.floats(2048u * 1024u);
        dfX = allocBf16(16u * 2560u);
        dfH = allocBf16(16u * 2560u);
        dfC0 = allocBf16(16u * 2560u);
        dfQ = allocBf16(16u * 4096u);
        dfAttn = allocBf16(16u * 4096u);
        dfMid = allocBf16(16u * 7680u);
        dfOut = allocBf16(16u * 2560u);
        dfDyn = gpu.floats(16u * 640u);
        dfQRaw = gpu.floats(16u * 4096u);
        dfKRaw = gpu.floats(16u * 1024u);
        dfVRaw = gpu.floats(16u * 1024u);
        dfUpd = gpu.floats(16u * 2560u);
        dfGate = gpu.floats(16u * 7680u);
        dfUp = gpu.floats(16u * 7680u);
        draftLogits = gpu.floats(16u * 248320u);
        draftIds = gpu.floats(16u);
        draftAI8 = [m.device newBufferWithLength:2048u * 7680u options:MTLResourceStorageModeShared];
        draftAMeta = gpu.floats(2048u * 4u);

        // Allocate persistent-state snapshot buffers for lossless M<=16 rollback (~156 MB total).
        for (auto &l : targetLayers) {
            if (l->index == 1 && l->pleHistory) {
                vs.pleSnap = gpu.floats(l->pleHistory.length / 4u);
                vs.pleNorm = gpu.floats(16u * 10240u);
            }
            if (l->global) {
                vs.global.push_back({gpu.floats(l->idxRaw.length / 4u), gpu.floats(16u * 640u)});
            } else {
                vs.delta.push_back({
                    gpu.floats(l->state.length / 4u),
                    gpu.floats(l->history.length / 4u),
                    gpu.floats(16u * 10240u),
                    gpu.floats(16u * 48u),
                    gpu.floats(16u * 48u),
                });
            }
        }
    }

    Buffer allocBf16(size_t elems) {
        Buffer b = [gpu.device newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
        require(b != nil, "DFlash2 bf16 allocation failed");
        memset(b.contents, 0, b.length);
        return b;
    }

    void barrier(Encoder e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

    void prepPC(Encoder e, Buffer A, unsigned M, unsigned K, unsigned Mpad) {
        uint32_t mkp[3] = {M, K, Mpad};
        [e setComputePipelineState:gpu.pipelines.at("pf_rht64_act_bf16")];
        [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:draftAI8 offset:0 atIndex:1];
        [e setBuffer:draftAMeta offset:0 atIndex:2];
        [e setBytes:mkp length:12 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(Mpad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(e);
    }

    void naxPC(Encoder e, std::pair<Ref, Ref> W, Buffer C, unsigned M, unsigned N, unsigned K, unsigned Mpad) {
        uint32_t mnkp[4] = {M, N, K, Mpad};
        if (M >= 64u) {
            bool wideN = (N >= 2560u && N % 128u == 0u);
            unsigned bn = wideN ? 128u : 64u;
            [e setComputePipelineState:gpu.pipelines.at(wideN ? "pf_pc_nax64x128" : "pf_pc_nax64x64")];
            [e setBuffer:draftAI8 offset:0 atIndex:0]; [e setBuffer:W.first.buf offset:W.first.off atIndex:1];
            [e setBuffer:draftAMeta offset:0 atIndex:2]; [e setBuffer:W.second.buf offset:W.second.off atIndex:3];
            [e setBuffer:C offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((N + bn - 1u) / bn, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e setComputePipelineState:gpu.pipelines.at("pf_pc_nax16x64")];
            [e setBuffer:draftAI8 offset:0 atIndex:0]; [e setBuffer:W.first.buf offset:W.first.off atIndex:1];
            [e setBuffer:draftAMeta offset:0 atIndex:2]; [e setBuffer:W.second.buf offset:W.second.off atIndex:3];
            [e setBuffer:C offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    void naxBf16(Encoder e, Buffer A, Ref W, Buffer C, unsigned M, unsigned N, unsigned K, unsigned Mpad) {
        bool big = M > 16u;
        unsigned bm = big ? 64u : 16u;
        uint32_t mnkp[4] = {M, N, K, Mpad};
        [e setComputePipelineState:gpu.pipelines.at(big ? "pf_bf16_nax64" : "pf_bf16_nax16")];
        [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:W.buf offset:W.off atIndex:1];
        [e setBuffer:C offset:0 atIndex:2];
        [e setBytes:mnkp length:16 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void padBf16(Encoder e, Buffer buf, unsigned M, unsigned K, unsigned Mpad) {
        if (M >= Mpad) return;
        uint32_t mkp[3] = {M, K, Mpad};
        unsigned rem = (Mpad - M) * K;
        [e setComputePipelineState:gpu.pipelines.at("df_pad_bf16")];
        [e setBuffer:buf offset:0 atIndex:0];
        [e setBytes:mkp length:12 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake((rem + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Project `rows` (1..2048) captured target taps at `pos0` into all 5 drafter KV ring caches.
    void updateContext(unsigned pos0, unsigned rows) {
        require(rows >= 1u && rows <= 2048u, "DFlash2 context chunk > 2048");
        unsigned Mpad = (rows > 16u) ? ((rows + 63u) & ~63u) : 16u;
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            padBf16(e, taps, rows, 12800u, Mpad);
            barrier(e);
            naxBf16(e, taps, fc, ctxRaw, rows, 2560u, 12800u, Mpad);
            barrier(e);
            [e setComputePipelineState:gpu.pipelines.at("df_rmsnorm_f32")];
            [e setBuffer:ctxRaw offset:0 atIndex:0];
            [e setBuffer:hiddenNorm.buf offset:hiddenNorm.off atIndex:1];
            [e setBuffer:ctxNorm offset:0 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            padBf16(e, ctxNorm, rows, 2560u, Mpad);
            barrier(e);
            prepPC(e, ctxNorm, rows, 2560u, Mpad);
            for (unsigned li = 0; li < Layers; ++li) {
                naxPC(e, lw[li].kProjQ, kTmp, rows, 1024u, 2560u, Mpad);
                naxPC(e, lw[li].vProjQ, vTmp, rows, 1024u, 2560u, Mpad);
                barrier(e);
                uint32_t rpm[3] = {rows, pos0, 0u};
                [e setComputePipelineState:gpu.pipelines.at("df_qk_rope_kv")];
                [e setBuffer:dfQRaw offset:0 atIndex:0];
                [e setBuffer:kTmp offset:0 atIndex:1];
                [e setBuffer:vTmp offset:0 atIndex:2];
                [e setBuffer:lw[li].qNorm.buf offset:lw[li].qNorm.off atIndex:3];
                [e setBuffer:lw[li].kNorm.buf offset:lw[li].kNorm.off atIndex:4];
                [e setBuffer:dfQ offset:0 atIndex:5];
                [e setBuffer:kCache[li] offset:0 atIndex:6];
                [e setBuffer:vCache[li] offset:0 atIndex:7];
                [e setBytes:rpm length:12 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(8, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(e);
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
    }

    // Draft M-1 candidate tokens from explicit input block seq[0..M-1] (M = 8 or 16) at pos0.
    double draftSeq(Ref targetEmbed, Weights &targetWeights, int headMode,
                    const uint32_t *seq, unsigned M, unsigned pos0, uint32_t *outAll) {
        constexpr unsigned Mpad = 16u;
        require(M >= 2u && M <= 16u, "DFlash2 block M out of range");
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            // 1. Block embed from explicit token array seq[0..M-1]
            [e setComputePipelineState:gpu.pipelines.at("df_block_embed")];
            [e setBuffer:targetEmbed.buf offset:targetEmbed.off atIndex:0];
            [e setBuffer:dfX offset:0 atIndex:1];
            [e setBytes:seq length:M * 4u atIndex:2];
            [e setBytes:&M length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((M*2560u+255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            padBf16(e, dfX, M, 2560u, Mpad);
            barrier(e);

            // 2. Five DFlash-2 sliding-window attention + dynamic conv layers
            for (unsigned li = 0; li < Layers; ++li) {
                const auto &L = lw[li];
                // input_layernorm -> dfH
                [e setComputePipelineState:gpu.pipelines.at("df_rmsnorm_bf16")];
                [e setBuffer:dfX offset:0 atIndex:0];
                [e setBuffer:L.inLn.buf offset:L.inLn.off atIndex:1];
                [e setBuffer:dfH offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                padBf16(e, dfH, M, 2560u, Mpad);
                barrier(e);
                // attention_conv prep
                naxBf16(e, dfH, L.aconvProj, dfDyn, M, 640u, 2560u, Mpad);
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("df_conv_prep")];
                [e setBuffer:dfH offset:0 atIndex:0];
                [e setBuffer:dfDyn offset:0 atIndex:1];
                [e setBuffer:L.aconvBase.buf offset:L.aconvBase.off atIndex:2];
                [e setBuffer:dfC0 offset:0 atIndex:3];
                [e setBytes:&M length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((M*2560u+255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                padBf16(e, dfC0, M, 2560u, Mpad);
                barrier(e);
                // Q, K, V projections (224 TOPS RHT-64 PC INT8 NAX -> 2x faster draft!)
                prepPC(e, dfC0, M, 2560u, Mpad);
                naxPC(e, L.qProjQ, dfQRaw, M, 4096u, 2560u, Mpad);
                naxPC(e, L.kProjQ, dfKRaw, M, 1024u, 2560u, Mpad);
                naxPC(e, L.vProjQ, dfVRaw, M, 1024u, 2560u, Mpad);
                barrier(e);
                // QK norm + NeoX RoPE + ring KV write
                uint32_t rpm[3] = {M, pos0, 1u};
                [e setComputePipelineState:gpu.pipelines.at("df_qk_rope_kv")];
                [e setBuffer:dfQRaw offset:0 atIndex:0];
                [e setBuffer:dfKRaw offset:0 atIndex:1];
                [e setBuffer:dfVRaw offset:0 atIndex:2];
                [e setBuffer:L.qNorm.buf offset:L.qNorm.off atIndex:3];
                [e setBuffer:L.kNorm.buf offset:L.kNorm.off atIndex:4];
                [e setBuffer:dfQ offset:0 atIndex:5];
                [e setBuffer:kCache[li] offset:0 atIndex:6];
                [e setBuffer:vCache[li] offset:0 atIndex:7];
                [e setBytes:rpm length:12 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(40, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier(e);
                // Non-causal sliding-window attention
                uint32_t pm[2] = {pos0, M};
                [e setComputePipelineState:gpu.pipelines.at("df_attn")];
                [e setBuffer:dfQ offset:0 atIndex:0];
                [e setBuffer:kCache[li] offset:0 atIndex:1];
                [e setBuffer:vCache[li] offset:0 atIndex:2];
                [e setBuffer:dfAttn offset:0 atIndex:3];
                [e setBytes:pm length:8 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                padBf16(e, dfAttn, M, 4096u, Mpad);
                barrier(e);
                // O proj + attention_conv finish + residual add
                prepPC(e, dfAttn, M, 4096u, Mpad);
                naxPC(e, L.oProjQ, dfUpd, M, 2560u, 4096u, Mpad);
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("df_conv_finish_add")];
                [e setBuffer:dfX offset:0 atIndex:0];
                [e setBuffer:dfUpd offset:0 atIndex:1];
                [e setBuffer:dfDyn offset:0 atIndex:2];
                [e setBuffer:L.aconvBase.buf offset:L.aconvBase.off atIndex:3];
                [e setBytes:&M length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((M*2560u+255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(e);

                // post_attention_layernorm -> dfH
                [e setComputePipelineState:gpu.pipelines.at("df_rmsnorm_bf16")];
                [e setBuffer:dfX offset:0 atIndex:0];
                [e setBuffer:L.postLn.buf offset:L.postLn.off atIndex:1];
                [e setBuffer:dfH offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                padBf16(e, dfH, M, 2560u, Mpad);
                barrier(e);
                // mlp_conv prep
                naxBf16(e, dfH, L.mconvProj, dfDyn, M, 640u, 2560u, Mpad);
                barrier(e);
                [e setComputePipelineState:gpu.pipelines.at("df_conv_prep")];
                [e setBuffer:dfH offset:0 atIndex:0];
                [e setBuffer:dfDyn offset:0 atIndex:1];
                [e setBuffer:L.mconvBase.buf offset:L.mconvBase.off atIndex:2];
                [e setBuffer:dfC0 offset:0 atIndex:3];
                [e setBytes:&M length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((M*2560u+255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                padBf16(e, dfC0, M, 2560u, Mpad);
                barrier(e);
                // SwiGLU MLP (224 TOPS RHT-64 PC INT8 NAX!)
                prepPC(e, dfC0, M, 2560u, Mpad);
                naxPC(e, L.gateProjQ, dfGate, M, 7680u, 2560u, Mpad);
                naxPC(e, L.upProjQ, dfUp, M, 7680u, 2560u, Mpad);
                barrier(e);
                uint32_t nmid = M * 7680u;
                [e setComputePipelineState:gpu.pipelines.at("df_swiglu_bf16")];
                [e setBuffer:dfGate offset:0 atIndex:0];
                [e setBuffer:dfUp offset:0 atIndex:1];
                [e setBuffer:dfMid offset:0 atIndex:2];
                [e setBytes:&nmid length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((nmid+255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                padBf16(e, dfMid, M, 7680u, Mpad);
                barrier(e);
                prepPC(e, dfMid, M, 7680u, Mpad);
                naxPC(e, L.downProjQ, dfUpd, M, 2560u, 7680u, Mpad);
                barrier(e);
                // mlp_conv finish + residual add
                [e setComputePipelineState:gpu.pipelines.at("df_conv_finish_add")];
                [e setBuffer:dfX offset:0 atIndex:0];
                [e setBuffer:dfUpd offset:0 atIndex:1];
                [e setBuffer:dfDyn offset:0 atIndex:2];
                [e setBuffer:L.mconvBase.buf offset:L.mconvBase.off atIndex:3];
                [e setBytes:&M length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((M*2560u+255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(e);
            }

            // 3. Final norm on all M rows -> project through shared target lm_head -> argmax
            [e setComputePipelineState:gpu.pipelines.at("df_rmsnorm_bf16")];
            [e setBuffer:dfX offset:0 atIndex:0];
            [e setBuffer:finalNorm.buf offset:finalNorm.off atIndex:1];
            [e setBuffer:dfOut offset:0 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            padBf16(e, dfOut, M, 2560u, Mpad);
            barrier(e);

            if (headMode == 3) {
                uint32_t mkp[3] = {M, 2560u, Mpad};
                [e setComputePipelineState:gpu.pipelines.at("pf_rht64_act_bf16")];
                [e setBuffer:dfOut offset:0 atIndex:0];
                [e setBuffer:draftAI8 offset:0 atIndex:1];
                [e setBuffer:draftAMeta offset:0 atIndex:2];
                [e setBytes:mkp length:12 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Mpad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(e);
                uint32_t mnkp[4] = {M, 248320u, 2560u, Mpad};
                auto [hq, hsc] = targetWeights.q8Refs.at("lm_head.weight");
                [e setComputePipelineState:gpu.pipelines.at("pf_pc_nax16x64")];
                [e setBuffer:draftAI8 offset:0 atIndex:0];
                [e setBuffer:hq.buf offset:hq.off atIndex:1];
                [e setBuffer:draftAMeta offset:0 atIndex:2];
                [e setBuffer:hsc.buf offset:hsc.off atIndex:3];
                [e setBuffer:draftLogits offset:0 atIndex:4];
                [e setBytes:mnkp length:16 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((248320u+63u)/64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (headMode == 1) {
                uint32_t mkp[3] = {M, 2560u, Mpad};
                unsigned ng = Mpad * 40u;
                [e setComputePipelineState:gpu.pipelines.at("pf_act_i8_bf16")];
                [e setBuffer:dfOut offset:0 atIndex:0];
                [e setBuffer:draftAI8 offset:0 atIndex:1];
                [e setBuffer:draftAMeta offset:0 atIndex:2];
                [e setBytes:mkp length:12 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((ng+7u)/8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(e);
                uint32_t mnkp[4] = {M, 248320u, 2560u, Mpad};
                auto [hq, hsb] = targetWeights.q8Refs.at("lm_head.weight");
                [e setComputePipelineState:gpu.pipelines.at("pf_w8a8_nax16")];
                [e setBuffer:draftAI8 offset:0 atIndex:0];
                [e setBuffer:hq.buf offset:hq.off atIndex:1];
                [e setBuffer:draftAMeta offset:0 atIndex:2];
                [e setBuffer:hsb.buf offset:hsb.off atIndex:3];
                [e setBuffer:draftLogits offset:0 atIndex:4];
                [e setBytes:mnkp length:16 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((248320u+63u)/64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t mnkp[4] = {M, 248320u, 2560u, Mpad};
                Ref hw = targetWeights.refs.at("lm_head.weight");
                [e setComputePipelineState:gpu.pipelines.at("pf_bf16_nax16")];
                [e setBuffer:dfOut offset:0 atIndex:0];
                [e setBuffer:hw.buf offset:hw.off atIndex:1];
                [e setBuffer:draftLogits offset:0 atIndex:2];
                [e setBytes:mnkp length:16 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((248320u+63u)/64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier(e);
            uint32_t vocab = 248320u;
            [e setComputePipelineState:gpu.pipelines.at("df_argmax_rows")];
            [e setBuffer:draftLogits offset:0 atIndex:0];
            [e setBuffer:draftIds offset:0 atIndex:1];
            [e setBytes:&vocab length:4 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            memcpy(outAll, static_cast<const uint32_t *>(draftIds.contents), M * 4u);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        }
    }

    // Convenience: draft blk-1 tokens (blk = 8 or 16; chained=true does 2-pass 8+8 for blk=16).
    double draft(Ref targetEmbed, Weights &targetWeights, int headMode,
                 unsigned anchorTok, unsigned pos0, uint32_t *outDraft, unsigned blk=8u, bool chained=false) {
        constexpr uint32_t MASK = 248077u;
        uint32_t seq[16], pred[16];
        seq[0] = anchorTok;
        for (unsigned i = 1; i < 16u; ++i) seq[i] = MASK;
        if (blk == 16u && chained) {
            double t1 = draftSeq(targetEmbed, targetWeights, headMode, seq, 8u, pos0, pred);
            for (unsigned i = 0; i < 7u; ++i) { outDraft[i] = pred[i + 1u]; seq[i + 1u] = pred[i + 1u]; }
            double t2 = draftSeq(targetEmbed, targetWeights, headMode, seq, 16u, pos0, pred);
            for (unsigned i = 7u; i < 15u; ++i) outDraft[i] = pred[i + 1u];
            return t1 + t2;
        }
        double t = draftSeq(targetEmbed, targetWeights, headMode, seq, blk, pos0, pred);
        for (unsigned i = 0; i + 1u < blk; ++i) outDraft[i] = pred[i + 1u];
        return t;
    }
};
} // namespace agnes
