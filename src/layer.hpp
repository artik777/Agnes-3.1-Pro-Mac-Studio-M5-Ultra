#pragma once
#include "metal.hpp"

namespace agnes {
// Shared scratch workspace across all layers so activations stay hot in L2/SLC.
struct Workspace {
    Buffer norm, low, mix, injection, x;
    Buffer qkv, z, a, b, qg, k, v, recurrent;
    Buffer idxQk, idxScores, idxSelected;
    Buffer logits, gate, sharedGate, mid;
    Buffer tileVal, tileId, argmaxOut;
    Buffer actI8, actSc, midI8, midSc;

    Workspace(Metal &gpu, unsigned maxCtx)
        : norm(gpu.floats(10240)), low(gpu.floats(320)), mix(gpu.floats(10240)),
          injection(gpu.floats(4)), x(gpu.floats(2560)),
          qkv(gpu.floats(10240)), z(gpu.floats(6144)), a(gpu.floats(48)), b(gpu.floats(48)),
          qg(gpu.floats(12288)), k(gpu.floats(512)), v(gpu.floats(512)), recurrent(gpu.floats(6144)),
          idxQk(gpu.floats(640)), idxScores(gpu.floats(std::max(1u,maxCtx/4u))), idxSelected(gpu.floats(512)),
          logits(gpu.floats(512)), gate(gpu.floats(640)), sharedGate(gpu.floats(1)), mid(gpu.floats(10*640)),
          tileVal(gpu.floats(15520)), tileId(gpu.floats(15520)), argmaxOut(gpu.floats(2)),
          actI8([gpu.device newBufferWithLength:10240 options:MTLResourceStorageModeShared]),
          actSc(gpu.floats(1)),
          midI8([gpu.device newBufferWithLength:10*640 options:MTLResourceStorageModeShared]),
          midSc(gpu.floats(10)) {}
};

// Single-stream decode; all layers update the same four residual streams.
struct DecoderLayer {
    Metal &gpu;
    Weights &weights;
    Workspace &ws;
    std::string prefix;
    unsigned index;
    bool global;
    int q8Mode; // 0=BF16 dense, 1=all dense+LM head Q8, 2=selective Q8 (HC/PLE/KV/LM head BF16)
    unsigned expBits[2]{8,8};
    bool expFp16[2]{false,false};
    Buffer h;
    Buffer history = global ? nil : gpu.floats(3*10240), state = global ? nil : gpu.floats(48*128*128);
    Buffer pleHistory = index==1 ? gpu.floats(9*10240) : nil;
    Buffer keys, values, idxRaw, idxBlocks;
    // Per-layer outputs kept for trace/stack verification.
    Buffer attention = gpu.floats(2560), ids = gpu.floats(10), probs = gpu.floats(10), moe = gpu.floats(2560);

    DecoderLayer(Metal &m, Weights &w, Workspace &work, unsigned i, Buffer hidden, unsigned maxCtx, int q8=0)
        : gpu(m), weights(w), ws(work),
          prefix("model.language_model.layers."+std::to_string(i)+"."),
          index(i), global(i%4==3), q8Mode(q8), h(hidden),
          keys(global ? gpu.floats(size_t(maxCtx)*512u) : nil),
          values(global ? gpu.floats(size_t(maxCtx)*512u) : nil),
          idxRaw(global ? gpu.floats(4*128) : nil),
          idxBlocks(global ? gpu.floats(size_t(std::max(1u,maxCtx/4u))*128u) : nil) {
        if (!global) {
            memset(history.contents,0,history.length);
            memset(state.contents,0,state.length);
        }
        if (pleHistory) memset(pleHistory.contents,0,pleHistory.length);
        if (idxRaw) memset(idxRaw.contents,0,idxRaw.length);
    }
    void actRht1(Buffer in) {
        unsigned K = unsigned(in.length/4);
        gpu.dispatch("rht64_act1",1,256,{in,ws.actI8,ws.actSc},Param::Fixed,K);
        gpu.barrier();
    }
    void linear(const std::string &key, Buffer in, Buffer out, bool allowQ8=true) {
        unsigned width = unsigned(in.length/4), rows = unsigned(out.length/4);
        if (q8Mode == 3 && allowQ8 && rows >= 512u && width % 64u == 0u) {
            auto [q, sc] = weights.getPC(prefix+key+".weight",rows,width);
            gpu.dispatch("pc_linear2",(rows+15u)/16u,256,{q,sc,ws.actI8,ws.actSc,out},Param::RowsWidth,rows,width);
        } else if (q8Mode > 0 && allowQ8 && rows >= 512u && width % 64u == 0u) {
            auto [q, sb] = weights.getQ8(prefix+key+".weight",rows,width);
            gpu.dispatch("q8_linear2",(rows+15u)/16u,256,{q,sb,in,out},Param::RowsWidth,rows,width);
        } else {
            auto w = weights.getRef(prefix+key+".weight",@[@(rows),@(width)]);
            gpu.dispatch("linear2",(rows+15u)/16u,256,{w,in,out},Param::RowsWidth,rows,width);
        }
    }
    void linearInject(const std::string &key, Buffer in, Buffer out) {
        unsigned width = unsigned(in.length/4), rows = unsigned(out.length/4);
        if (q8Mode == 3) {
            actRht1(in);
            auto [q, sc] = weights.getPC(prefix+key+".weight",rows,width);
            gpu.dispatch("pc_linear2_inject",(rows+7u)/8u,128,{q,sc,ws.actI8,ws.actSc,out,h,ws.injection},Param::RowsWidth,rows,width);
        } else if (q8Mode > 0) {
            auto [q, sb] = weights.getQ8(prefix+key+".weight",rows,width);
            gpu.dispatch("q8_linear2_inject",(rows+7u)/8u,128,{q,sb,in,out,h,ws.injection},Param::RowsWidth,rows,width);
        } else {
            auto w = weights.getRef(prefix+key+".weight",@[@(rows),@(width)]);
            gpu.dispatch("linear2_inject",(rows+7u)/8u,128,{w,in,out,h,ws.injection},Param::RowsWidth,rows,width);
        }
    }
    void hyper(const std::string &p) {
        auto w = weights.getRef(prefix+p+"hc_norm.weight",@[@10240]);
        auto injW = weights.getRef(prefix+p+"block_inject_weight.weight",@[@4,@10240]);
        gpu.dispatch("hc_norm",4,256,{h,w,ws.norm});
        gpu.barrier();
        if (q8Mode == 3) {
            actRht1(ws.norm);
            auto [dq, dsc] = weights.getPC(prefix+p+"input_mix_weight_down.weight",320,10240);
            auto [uq, usc] = weights.getPC(prefix+p+"input_mix_weight_up.weight",10240,320);
            gpu.dispatch("pc_hc_down_inject",324,256,{dq,dsc,injW,ws.actI8,ws.actSc,ws.norm,ws.low,ws.injection});
            gpu.barrier();
            actRht1(ws.low);
            gpu.dispatch("pc_hc_up_mix",2560/8,256,{uq,usc,ws.actI8,ws.actSc,ws.norm,ws.x});
        } else if (q8Mode == 1) {
            auto [dq, dsb] = weights.getQ8(prefix+p+"input_mix_weight_down.weight",320,10240);
            auto [uq, usb] = weights.getQ8(prefix+p+"input_mix_weight_up.weight",10240,320);
            gpu.dispatch("q8_hc_down_inject",324,256,{dq,dsb,injW,ws.norm,ws.low,ws.injection});
            gpu.barrier();
            gpu.dispatch("q8_hc_up_mix",2560/8,256,{uq,usb,ws.low,ws.norm,ws.x});
        } else {
            auto downW = weights.getRef(prefix+p+"input_mix_weight_down.weight",@[@320,@10240]);
            auto upW = weights.getRef(prefix+p+"input_mix_weight_up.weight",@[@10240,@320]);
            gpu.dispatch("hc_down_inject",324,256,{downW,injW,ws.norm,ws.low,ws.injection});
            gpu.barrier();
            gpu.dispatch("hc_up_mix",2560/8,256,{upW,ws.low,ws.norm,ws.x});
        }
        gpu.barrier();
    }
    void lexical(Buffer embedding) {
        auto gain=[&](const char *name){return weights.getRef(prefix+"ple.norm_"+name+".weight",@[@10240]);};
        if (q8Mode == 3) actRht1(embedding);
        linear("ple.key_proj",embedding,ws.mix,q8Mode==1 || q8Mode==3);
        linear("ple.value_proj",embedding,ws.x,q8Mode==1 || q8Mode==3);
        gpu.dispatch("hc_norm",4,256,{h,gain("query"),ws.qkv});
        gpu.barrier();
        gpu.dispatch("hc_norm",4,256,{ws.mix,gain("key"),ws.norm});
        gpu.barrier();
        gpu.dispatch("ple_gate",4,256,{ws.norm,ws.qkv,ws.x,ws.mix});
        gpu.barrier();
        gpu.dispatch("hc_norm",4,256,{ws.mix,gain("conv"),ws.norm});
        gpu.barrier();
        auto taps=weights.getRef(prefix+"ple.conv1d.weight",@[@10240,@1,@4]);
        gpu.dispatch("ple_add",10240/256,256,{h,ws.mix,ws.norm,taps,pleHistory},Param::Position);
        gpu.barrier();
    }
    void fullAttention() {
        // Dense below 2052 tokens; QSA top-512 4-token blocks + tail above.
        if (q8Mode == 3) actRht1(ws.x);
        linear("self_attn.q_proj",ws.x,ws.qg);
        linear("self_attn.k_proj",ws.x,ws.k,q8Mode==1 || q8Mode==3);
        linear("self_attn.v_proj",ws.x,ws.v,q8Mode==1 || q8Mode==3);
        linear("self_attn.indexer.index_qk_proj",ws.x,ws.idxQk,false); // keep sparse indexer BF16
        gpu.barrier();
        auto qw=weights.getRef(prefix+"self_attn.q_norm.weight",@[@256]);
        auto kw=weights.getRef(prefix+"self_attn.k_norm.weight",@[@256]);
        auto iqw=weights.getRef(prefix+"self_attn.indexer.q_layernorm.weight",@[@128]);
        auto ikw=weights.getRef(prefix+"self_attn.indexer.k_layernorm.weight",@[@128]);
        gpu.dispatch("global_qk",26,32,{ws.qg,ws.k,ws.v,qw,kw,keys,values},Param::Position);
        gpu.dispatch("indexer_qk",5,32,{ws.idxQk,iqw,ikw,idxRaw,idxBlocks},Param::Position);
        gpu.barrier();
        gpu.dispatch("indexer_score",1,256,{ws.idxQk,idxBlocks,ws.idxScores},Param::BlockScore);
        gpu.barrier(true);
        gpu.dispatch("indexer_topk",1,256,{ws.idxScores,ws.idxSelected},Param::BlockTopK);
        gpu.barrier(true);
        gpu.dispatch("global_attn",24,256,{ws.qg,keys,values,ws.idxSelected,ws.recurrent},Param::Count);
        gpu.barrier();
        linearInject("self_attn.o_proj",ws.recurrent,attention);
        gpu.barrier();
    }
    void delta() {
        const std::string p = "linear_attn.";
        if (q8Mode == 3) actRht1(ws.x);
        linear(p+"in_proj_qkv",ws.x,ws.qkv);
        linear(p+"in_proj_z",ws.x,ws.z);
        linear(p+"in_proj_a",ws.x,ws.a,false);
        linear(p+"in_proj_b",ws.x,ws.b,false);
        gpu.barrier();
        auto taps = weights.getRef(prefix+p+"conv1d.weight",@[@10240,@1,@4]);
        auto alog = weights.getRef(prefix+p+"A_log",@[@48]);
        auto bias = weights.getRef(prefix+p+"dt_bias",@[@48]);
        auto gain = weights.getRef(prefix+p+"norm.weight",@[@128]);
        gpu.dispatch("conv",10240/256,256,{ws.qkv,history,taps});
        gpu.barrier();
        gpu.dispatch("delta",6144/8,256,{ws.qkv,ws.a,ws.b,alog,bias,state,ws.recurrent});
        gpu.barrier();
        gpu.dispatch("gated_norm",48/8,256,{ws.recurrent,ws.z,gain});
        gpu.barrier();
        linearInject(p+"out_proj",ws.recurrent,attention);
        gpu.barrier();
    }
    void routed(bool down) {
        std::string p = prefix+"mlp.experts."+(down ? "down_proj" : "gate_up_proj");
        unsigned rows = down ? 2560 : 1280, width = down ? 640 : 2560;
        auto desc = weights.index.at(p).desc;
        bool isBf16 = [desc[@"dtype"] isEqual:@"BF16"];
        unsigned bits = isBf16 ? 16 : ([desc[@"shape"] isEqual:@[@512,@(rows),@(width/4)]] ? 8 : 6);
        bool fp16 = false;
        if (!isBf16) {
            auto meta = weights.index.at(p+".scales").desc;
            fp16 = bits==8 && [meta[@"dtype"] isEqual:@"F16"];
        }
        expBits[down ? 1 : 0] = bits;
        expFp16[down ? 1 : 0] = fp16;
        if (q8Mode == 3 && (bits == 8u || bits == 16u)) {
            auto [w, sc] = (bits == 16u)
                ? weights.getExpertPCFromBF16(p, rows, width)
                : weights.getExpertPC(p, rows, width, fp16);
            if (down) {
                gpu.dispatch("rht64_act10",10,256,{ws.mid,ws.midI8,ws.midSc});
                gpu.barrier();
                gpu.dispatch("pc_expert_down_combine",2560/4,128,{w,sc,ids,probs,ws.midI8,ws.midSc,ws.sharedGate,moe,h,ws.injection});
            } else {
                gpu.dispatch("pc_expert_up",6400/8,256,{w,sc,ids,ws.actI8,ws.actSc,ws.mid});
            }
            return;
        }
        if (bits == 16u) {
            auto w = weights.getRef(p, @[@512, @(rows), @(width)]);
            if (down) {
                gpu.dispatch("expert_down16",2560/4,128,{w,ids,probs,ws.mid,ws.sharedGate,moe,h,ws.injection});
            } else {
                gpu.dispatch("expert_up16",6400/8,256,{w,ids,ws.x,ws.mid});
            }
            return;
        }
        auto w = weights.getExpertW(p,@[@512,@(rows),@(width*bits/32)],bits);
        NSArray *shape = @[@512,@(rows),@(width/64)];
        NSString *dtype = fp16 ? @"F16" : @"BF16";
        unsigned centerMode = (bits == 8u) ? (fp16 ? 2u : 1u) : 0u;
        auto sb = weights.getInterleavedSB(p,shape,dtype,centerMode);
        auto name = (down ? "expert_down"s : "expert_up"s)+std::to_string(bits)+(fp16 ? "half" : "bfloat");
        if (down) {
            gpu.dispatch(name.c_str(),2560/4,128,{w,sb,ids,probs,ws.mid,ws.sharedGate,moe,h,ws.injection});
        } else {
            gpu.dispatch(name.c_str(),6400/8,256,{w,sb,ids,ws.x,ws.mid});
        }
    }
    void feedForward() {
        // Keep router gate and shared_expert_gate in untouched BF16.
        if (q8Mode == 3) actRht1(ws.x);
        linear("mlp.gate",ws.x,ws.logits,false);
        linear("mlp.shared_expert_gate",ws.x,ws.sharedGate,false);
        if (q8Mode == 3) {
            auto [gq, gsc] = weights.getPC(prefix+"mlp.shared_expert.gate_proj.weight",640,2560);
            auto [uq, usc] = weights.getPC(prefix+"mlp.shared_expert.up_proj.weight",640,2560);
            gpu.dispatch("pc_linear_swiglu",640/8,256,{gq,gsc,uq,usc,ws.actI8,ws.actSc,ws.gate});
        } else if (q8Mode > 0) {
            auto [gq, gsb] = weights.getQ8(prefix+"mlp.shared_expert.gate_proj.weight",640,2560);
            auto [uq, usb] = weights.getQ8(prefix+"mlp.shared_expert.up_proj.weight",640,2560);
            gpu.dispatch("q8_linear_swiglu",640/8,256,{gq,gsb,uq,usb,ws.x,ws.gate});
        } else {
            auto sgW = weights.getRef(prefix+"mlp.shared_expert.gate_proj.weight",@[@640,@2560]);
            auto suW = weights.getRef(prefix+"mlp.shared_expert.up_proj.weight",@[@640,@2560]);
            gpu.dispatch("linear_swiglu",640/8,256,{sgW,suW,ws.x,ws.gate});
        }
        gpu.barrier();
        gpu.dispatch("route",1,32,{ws.logits,ids,probs});
        if (q8Mode == 3) {
            // Keep ws.actI8 holding x for pc_expert_up! Wait for routed(false) BEFORE actRht1(ws.gate)!
            gpu.barrier();
            routed(false);
            gpu.barrier();
            actRht1(ws.gate);
            linear("mlp.shared_expert.down_proj",ws.gate,moe);
        } else {
            linear("mlp.shared_expert.down_proj",ws.gate,moe);
            gpu.barrier();
            routed(false);
        }
        gpu.barrier();
        routed(true);
        gpu.barrier();
    }
    void finishMixer() {
        auto p="model.language_model.hyper_connection_mixer."s;
        auto gain=weights.getRef(p+"hc_norm.weight",@[@10240]);
        gpu.dispatch("hc_norm",4,256,{h,gain,ws.norm});
        gpu.barrier();
        if (q8Mode == 3) {
            actRht1(ws.norm);
            auto [dq, dsc] = weights.getPC(p+"input_mix_weight_down.weight",320,10240);
            auto [uq, usc] = weights.getPC(p+"input_mix_weight_up.weight",10240,320);
            gpu.dispatch("pc_hc_down_inject",320,256,{dq,dsc,gain,ws.actI8,ws.actSc,ws.norm,ws.low,ws.injection});
            gpu.barrier();
            actRht1(ws.low);
            gpu.dispatch("pc_hc_up_mix",2560/8,256,{uq,usc,ws.actI8,ws.actSc,ws.norm,ws.x});
        } else if (q8Mode == 1) {
            auto [dq, dsb] = weights.getQ8(p+"input_mix_weight_down.weight",320,10240);
            auto [uq, usb] = weights.getQ8(p+"input_mix_weight_up.weight",10240,320);
            gpu.dispatch("q8_hc_down_inject",320,256,{dq,dsb,gain,ws.norm,ws.low,ws.injection});
            gpu.barrier();
            gpu.dispatch("q8_hc_up_mix",2560/8,256,{uq,usb,ws.low,ws.norm,ws.x});
        } else {
            auto down=weights.getRef(p+"input_mix_weight_down.weight",@[@320,@10240]);
            auto upW=weights.getRef(p+"input_mix_weight_up.weight",@[@10240,@320]);
            gpu.dispatch("linear2_hc_down",320/16,256,{down,ws.norm,ws.low},Param::RowsWidth,320,10240);
            gpu.barrier();
            gpu.dispatch("hc_up_mix",2560/8,256,{upW,ws.low,ws.norm,ws.x});
        }
        gpu.barrier();
    }
    void finishLogits(Buffer output) {
        finishMixer();
        if (q8Mode == 3) {
            actRht1(ws.x);
            auto [hq, hsc] = weights.getPC("lm_head.weight",248320,2560);
            gpu.dispatch("pc_linear2",(248320+15u)/16u,256,{hq,hsc,ws.actI8,ws.actSc,output},Param::RowsWidth,248320,2560);
        } else if (q8Mode == 1) {
            auto [hq, hsb] = weights.getQ8("lm_head.weight",248320,2560);
            gpu.dispatch("q8_linear2",(248320+15u)/16u,256,{hq,hsb,ws.x,output},Param::RowsWidth,248320,2560);
        } else {
            auto head=weights.getRef("lm_head.weight",@[@248320,@2560]);
            gpu.dispatch("linear2",(248320+15u)/16u,256,{head,ws.x,output},Param::RowsWidth,248320,2560);
        }
    }
    void finishArgmax() {
        finishMixer();
        unsigned tiles = (248320u + 15u) / 16u;
        if (q8Mode == 3) {
            actRht1(ws.x);
            auto [hq, hsc] = weights.getPC("lm_head.weight",248320,2560);
            gpu.dispatch("pc_lm_argmax_p1",tiles,256,{hq,hsc,ws.actI8,ws.actSc,ws.tileVal,ws.tileId},Param::RowsWidth,248320,2560);
        } else if (q8Mode == 1) {
            auto [hq, hsb] = weights.getQ8("lm_head.weight",248320,2560);
            gpu.dispatch("q8_lm_argmax_p1",tiles,256,{hq,hsb,ws.x,ws.tileVal,ws.tileId},Param::RowsWidth,248320,2560);
        } else {
            auto head=weights.getRef("lm_head.weight",@[@248320,@2560]);
            gpu.dispatch("bf16_lm_argmax_p1",tiles,256,{head,ws.x,ws.tileVal,ws.tileId},Param::RowsWidth,248320,2560);
        }
        gpu.barrier();
        gpu.dispatch("argmax_p2",1,256,{ws.tileVal,ws.tileId,ws.argmaxOut},Param::Fixed,tiles);
    }
    void encode(Buffer embedding) {
        if (index==1) lexical(embedding);
        hyper("attn_hyper_connection.");
        if (global) fullAttention();
        else delta();
        hyper("mlp_hyper_connection.");
        feedForward();
    }
};
} // namespace agnes
