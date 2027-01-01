#pragma once
#include "metal.hpp"

namespace agnes {
// Shared scratch workspace across all layers so activations stay hot in L2/SLC.
struct Workspace {
    Buffer norm, low, mix, injection, x;
    Buffer qkv, z, a, b, qg, k, v, recurrent;
    Buffer idxQk, idxScores, idxSelected;
    Buffer logits, gate, sharedGate, mid;

    Workspace(Metal &gpu, unsigned maxCtx)
        : norm(gpu.floats(10240)), low(gpu.floats(320)), mix(gpu.floats(10240)),
          injection(gpu.floats(4)), x(gpu.floats(2560)),
          qkv(gpu.floats(10240)), z(gpu.floats(6144)), a(gpu.floats(48)), b(gpu.floats(48)),
          qg(gpu.floats(12288)), k(gpu.floats(512)), v(gpu.floats(512)), recurrent(gpu.floats(6144)),
          idxQk(gpu.floats(640)), idxScores(gpu.floats(std::max(1u,maxCtx/4u))), idxSelected(gpu.floats(512)),
          logits(gpu.floats(512)), gate(gpu.floats(640)), sharedGate(gpu.floats(1)), mid(gpu.floats(10*640)) {}
};

// Single-stream decode; all layers update the same four residual streams.
struct DecoderLayer {
    Metal &gpu;
    Weights &weights;
    Workspace &ws;
    std::string prefix;
    unsigned index;
    bool global;
    Buffer h;
    Buffer history = global ? nil : gpu.floats(3*10240), state = global ? nil : gpu.floats(48*128*128);
    Buffer pleHistory = index==1 ? gpu.floats(9*10240) : nil;
    Buffer keys, values, idxRaw, idxBlocks;
    // Per-layer outputs kept for trace/stack verification.
    Buffer attention = gpu.floats(2560), ids = gpu.floats(10), probs = gpu.floats(10), moe = gpu.floats(2560);

    DecoderLayer(Metal &m, Weights &w, Workspace &work, unsigned i, Buffer hidden, unsigned maxCtx)
        : gpu(m), weights(w), ws(work),
          prefix("model.language_model.layers."+std::to_string(i)+"."),
          index(i), global(i%4==3), h(hidden),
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
    void linear(const std::string &key, Buffer in, Buffer out, const char *kernel="linear2") {
        unsigned width = unsigned(in.length/4), rows = unsigned(out.length/4);
        auto w = weights.get(prefix+key+".weight",@[@(rows),@(width)]);
        gpu.dispatch(kernel,(rows+15u)/16u,256,{w,in,out},Param::RowsWidth,rows,width);
    }
    void linearInject(const std::string &key, Buffer in, Buffer out) {
        unsigned width = unsigned(in.length/4), rows = unsigned(out.length/4);
        auto w = weights.get(prefix+key+".weight",@[@(rows),@(width)]);
        gpu.dispatch("linear2_inject",(rows+7u)/8u,128,{w,in,out,h,ws.injection},Param::RowsWidth,rows,width);
    }
    void hyper(const std::string &p) {
        auto w = weights.get(prefix+p+"hc_norm.weight",@[@10240]);
        auto downW = weights.get(prefix+p+"input_mix_weight_down.weight",@[@320,@10240]);
        auto injW = weights.get(prefix+p+"block_inject_weight.weight",@[@4,@10240]);
        auto upW = weights.get(prefix+p+"input_mix_weight_up.weight",@[@10240,@320]);
        gpu.dispatch("hc_norm",4,256,{h,w,ws.norm});
        gpu.barrier();
        gpu.dispatch("hc_down_inject",324,256,{downW,injW,ws.norm,ws.low,ws.injection});
        gpu.barrier();
        gpu.dispatch("hc_up_mix",2560/8,256,{upW,ws.low,ws.norm,ws.x});
        gpu.barrier();
    }
    void lexical(Buffer embedding) {
        auto gain=[&](const char *name){return weights.get(prefix+"ple.norm_"+name+".weight",@[@10240]);};
        linear("ple.key_proj",embedding,ws.mix);
        linear("ple.value_proj",embedding,ws.x);
        gpu.dispatch("hc_norm",4,256,{h,gain("query"),ws.qkv});
        gpu.barrier();
        gpu.dispatch("hc_norm",4,256,{ws.mix,gain("key"),ws.norm});
        gpu.barrier();
        gpu.dispatch("ple_gate",4,256,{ws.norm,ws.qkv,ws.x,ws.mix});
        gpu.barrier();
        gpu.dispatch("hc_norm",4,256,{ws.mix,gain("conv"),ws.norm});
        gpu.barrier();
        auto taps=weights.get(prefix+"ple.conv1d.weight",@[@10240,@1,@4]);
        gpu.dispatch("ple_add",10240/256,256,{h,ws.mix,ws.norm,taps,pleHistory},Param::Position);
        gpu.barrier();
    }
    void fullAttention() {
        // Dense below 2052 tokens; QSA top-512 4-token blocks + tail above.
        linear("self_attn.q_proj",ws.x,ws.qg);
        linear("self_attn.k_proj",ws.x,ws.k);
        linear("self_attn.v_proj",ws.x,ws.v);
        linear("self_attn.indexer.index_qk_proj",ws.x,ws.idxQk);
        gpu.barrier();
        auto qw=weights.get(prefix+"self_attn.q_norm.weight",@[@256]);
        auto kw=weights.get(prefix+"self_attn.k_norm.weight",@[@256]);
        auto iqw=weights.get(prefix+"self_attn.indexer.q_layernorm.weight",@[@128]);
        auto ikw=weights.get(prefix+"self_attn.indexer.k_layernorm.weight",@[@128]);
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
        linear(p+"in_proj_qkv",ws.x,ws.qkv);
        linear(p+"in_proj_z",ws.x,ws.z);
        linear(p+"in_proj_a",ws.x,ws.a);
        linear(p+"in_proj_b",ws.x,ws.b);
        gpu.barrier();
        auto taps = weights.get(prefix+p+"conv1d.weight",@[@10240,@1,@4]);
        auto alog = weights.get(prefix+p+"A_log",@[@48]);
        auto bias = weights.get(prefix+p+"dt_bias",@[@48]);
        auto gain = weights.get(prefix+p+"norm.weight",@[@128]);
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
        unsigned bits = [desc[@"shape"] isEqual:@[@512,@(rows),@(width/4)]] ? 8 : 6;
        auto w = weights.get(p,@[@512,@(rows),@(width*bits/32)],@"U32");
        NSArray *shape = @[@512,@(rows),@(width/64)];
        auto meta = weights.index.at(p+".scales").desc;
        bool fp16 = bits==8 && [meta[@"dtype"] isEqual:@"F16"];
        NSString *dtype = fp16 ? @"F16" : @"BF16";
        auto s = weights.get(p+".scales",shape,dtype);
        auto bias = weights.get(p+".biases",shape,dtype);
        auto name = (down ? "expert_down"s : "expert_up"s)+std::to_string(bits)+(fp16 ? "half" : "bfloat");
        if (down) {
            gpu.dispatch(name.c_str(),2560/4,128,{w,s,bias,ids,probs,ws.mid,ws.sharedGate,moe,h,ws.injection});
        } else {
            gpu.dispatch(name.c_str(),6400/8,256,{w,s,bias,ids,ws.x,ws.mid});
        }
    }
    void feedForward() {
        auto sgW = weights.get(prefix+"mlp.shared_expert.gate_proj.weight",@[@640,@2560]);
        auto suW = weights.get(prefix+"mlp.shared_expert.up_proj.weight",@[@640,@2560]);
        linear("mlp.gate",ws.x,ws.logits);
        linear("mlp.shared_expert_gate",ws.x,ws.sharedGate);
        gpu.dispatch("linear_swiglu",640/8,256,{sgW,suW,ws.x,ws.gate});
        gpu.barrier();
        gpu.dispatch("route",1,32,{ws.logits,ids,probs});
        linear("mlp.shared_expert.down_proj",ws.gate,moe);
        gpu.barrier();
        routed(false);
        gpu.barrier();
        routed(true);
        gpu.barrier();
    }
    void finish(Buffer output) {
        auto p="model.language_model.hyper_connection_mixer."s;
        auto gain=weights.get(p+"hc_norm.weight",@[@10240]);
        auto down=weights.get(p+"input_mix_weight_down.weight",@[@320,@10240]);
        auto upW=weights.get(p+"input_mix_weight_up.weight",@[@10240,@320]);
        auto head=weights.get("lm_head.weight",@[@248320,@2560]);
        gpu.dispatch("hc_norm",4,256,{h,gain,ws.norm});
        gpu.barrier();
        gpu.dispatch("linear2_hc_down",320/16,256,{down,ws.norm,ws.low},Param::RowsWidth,320,10240);
        gpu.barrier();
        gpu.dispatch("hc_up_mix",2560/8,256,{upW,ws.low,ws.norm,ws.x});
        gpu.barrier();
        gpu.dispatch("linear2",(248320+15u)/16u,256,{head,ws.x,output},Param::RowsWidth,248320,2560);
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
