#pragma once
#include "metal.hpp"

namespace agnes {
// Single-stream decode; all layers update the same four residual streams.
struct DecoderLayer {
    Metal &gpu;
    Weights &weights;
    std::string prefix;
    unsigned index;
    bool global;
    Buffer h, norm = gpu.floats(10240), low = gpu.floats(320);
    Buffer mix = gpu.floats(10240), injection = gpu.floats(4), x = gpu.floats(2560);
    Buffer qkv = gpu.floats(10240), z = gpu.floats(6144), a = gpu.floats(48), b = gpu.floats(48);
    Buffer history = global ? nil : gpu.floats(3*10240), state = global ? nil : gpu.floats(48*128*128);
    Buffer pleHistory = index==1 ? gpu.floats(9*10240) : nil;
    Buffer qg = global ? gpu.floats(12288) : nil;
    Buffer k = global ? gpu.floats(512) : nil, v = global ? gpu.floats(512) : nil;
    Buffer keys = global ? gpu.floats(2048*512) : nil, values = global ? gpu.floats(2048*512) : nil;
    Buffer scores = global ? gpu.floats(24*2048) : nil;
    Buffer recurrent = gpu.floats(6144), attention = gpu.floats(2560);
    Buffer logits = gpu.floats(512), ids = gpu.floats(10), probs = gpu.floats(10);
    Buffer gate = gpu.floats(640), up = gpu.floats(640), sharedGate = gpu.floats(1);
    Buffer mid = gpu.floats(10*640), experts = gpu.floats(10*2560), moe = gpu.floats(2560);

    DecoderLayer(Metal &m, Weights &w, unsigned i, Buffer hidden) : gpu(m), weights(w),
        prefix("model.language_model.layers."+std::to_string(i)+"."), index(i), global(i%4==3), h(hidden) {
        if (!global) {
            memset(history.contents,0,history.length);
            memset(state.contents,0,state.length);
        }
        if (pleHistory) memset(pleHistory.contents,0,pleHistory.length);
    }
    void linear(Encoder e, const std::string &key, Buffer in, Buffer out) {
        unsigned width = unsigned(in.length/4), rows = unsigned(out.length/4);
        auto w = weights.get(prefix+key+".weight",@[@(rows),@(width)]);
        gpu.run(e,"linear",rows,{w,in,out},&width);
    }
    void hyper(Encoder e, const std::string &p) {
        auto w = weights.get(prefix+p+"hc_norm.weight",@[@10240]);
        gpu.run(e,"hc_norm",4,{h,w,norm});
        linear(e,p+"input_mix_weight_down",norm,low);
        gpu.run(e,"hc_act",320/32,{low});
        linear(e,p+"input_mix_weight_up",low,mix);
        linear(e,p+"block_inject_weight",norm,injection);
        gpu.run(e,"hc_mix",2560/32,{norm,mix,x});
    }
    void lexical(Encoder e, Buffer embedding) {
        auto gain=[&](const char *name){return weights.get(prefix+"ple.norm_"+name+".weight",@[@10240]);};
        linear(e,"ple.key_proj",embedding,mix);
        linear(e,"ple.value_proj",embedding,x);
        gpu.run(e,"hc_norm",4,{mix,gain("key"),norm});
        gpu.run(e,"hc_norm",4,{h,gain("query"),mix});
        gpu.run(e,"ple_gate",4,{norm,mix,x,qkv});
        gpu.run(e,"hc_norm",4,{qkv,gain("conv"),norm});
        auto taps=weights.get(prefix+"ple.conv1d.weight",@[@10240,@1,@4]);
        gpu.run(e,"ple_add",10240/32,{h,qkv,norm,taps,pleHistory},nullptr,Param::Position);
    }
    void fullAttention(Encoder e) {
        // At <=2048 tokens all complete 4-token blocks fit the indexer budget.
        linear(e,"self_attn.q_proj",x,qg);
        linear(e,"self_attn.k_proj",x,k);
        linear(e,"self_attn.v_proj",x,v);
        auto qw=weights.get(prefix+"self_attn.q_norm.weight",@[@256]);
        auto kw=weights.get(prefix+"self_attn.k_norm.weight",@[@256]);
        gpu.run(e,"global_qk",26,{qg,k,v,qw,kw,keys,values},nullptr,Param::Position);
        gpu.run(e,"global_scores",24,{qg,keys,scores},nullptr,Param::ScoreCount);
        gpu.run(e,"global_softmax",24,{scores},nullptr,Param::Count);
        gpu.run(e,"global_value",6144/32,{scores,values,qg,recurrent},nullptr,Param::Count);
        linear(e,"self_attn.o_proj",recurrent,attention);
    }
    void delta(Encoder e) {
        const std::string p = "linear_attn.";
        linear(e,p+"in_proj_qkv",x,qkv);
        linear(e,p+"in_proj_z",x,z);
        linear(e,p+"in_proj_a",x,a);
        linear(e,p+"in_proj_b",x,b);
        auto taps = weights.get(prefix+p+"conv1d.weight",@[@10240,@1,@4]);
        auto alog = weights.get(prefix+p+"A_log",@[@48]);
        auto bias = weights.get(prefix+p+"dt_bias",@[@48]);
        auto gain = weights.get(prefix+p+"norm.weight",@[@128]);
        gpu.run(e,"conv",10240/32,{qkv,history,taps});
        gpu.run(e,"delta",6144,{qkv,a,b,alog,bias,state,recurrent});
        gpu.run(e,"gated_norm",48,{recurrent,z,gain});
        linear(e,p+"out_proj",recurrent,attention);
    }
    void routed(Encoder e, bool down) {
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
        if (down) gpu.run(e,name.c_str(),25600,{w,s,bias,ids,mid,experts});
        else gpu.run(e,name.c_str(),6400,{w,s,bias,ids,x,mid});
    }
    void feedForward(Encoder e) {
        linear(e,"mlp.gate",x,logits);
        gpu.run(e,"route",1,{logits,ids,probs});
        routed(e,false);
        routed(e,true);
        linear(e,"mlp.shared_expert_gate",x,sharedGate);
        linear(e,"mlp.shared_expert.gate_proj",x,gate);
        linear(e,"mlp.shared_expert.up_proj",x,up);
        gpu.run(e,"swiglu",640/32,{gate,up});
        linear(e,"mlp.shared_expert.down_proj",gate,moe);
        gpu.run(e,"combine",2560/32,{experts,probs,sharedGate,moe});
    }
    void finish(Encoder e, Buffer output) {
        auto p="model.language_model.hyper_connection_mixer."s;
        auto gain=weights.get(p+"hc_norm.weight",@[@10240]);
        auto down=weights.get(p+"input_mix_weight_down.weight",@[@320,@10240]);
        auto upW=weights.get(p+"input_mix_weight_up.weight",@[@10240,@320]);
        auto head=weights.get("lm_head.weight",@[@248320,@2560]);
        unsigned hc=10240, rank=320, width=2560;
        gpu.run(e,"hc_norm",4,{h,gain,norm});
        gpu.run(e,"linear",320,{down,norm,low},&hc);
        gpu.run(e,"hc_act",320/32,{low});
        gpu.run(e,"linear",10240,{upW,low,mix},&rank);
        gpu.run(e,"hc_mix",2560/32,{norm,mix,x});
        gpu.run(e,"linear",248320,{head,x,output},&width);
    }
    void encode(Encoder e, Buffer embedding) {
        if (index==1) lexical(e,embedding);
        hyper(e,"attn_hyper_connection.");
        if (global) fullAttention(e);
        else delta(e);
        gpu.run(e,"inject",10240/32,{h,attention,injection});
        hyper(e,"mlp_hyper_connection.");
        feedForward(e);
        gpu.run(e,"inject",10240/32,{h,moe,injection});
    }
};
} // namespace agnes
