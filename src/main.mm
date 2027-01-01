#include "layer.hpp"
#include "ngram.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <vector>
using namespace agnes;

namespace {
unsigned parse(const char *arg,unsigned max) {
    unsigned n;
    auto [end,ec]=std::from_chars(arg,arg+strlen(arg),n);
    require(ec==std::errc{} && !*end && n<=max,"Invalid number: "s+arg);
    return n;
}

// The physical order is not decoder order (notably layers 24-31). Only open
// shards belonging to the requested prefix, never assume contiguous numbers.
void load(Weights &w,const char *dir,unsigned depth) {
    NSData *data=[NSData dataWithContentsOfFile:@"model.safetensors.index.json"];
    require(data!=nil,"Run from repository root");
    NSDictionary *index=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSDictionary *map=index[@"weight_map"];
    require([map isKindOfClass:NSDictionary.class],"Missing weight map");
    std::set<std::string> files;
    for (NSString *key in map) {
        bool needed=[key isEqual:@"model.language_model.embed_tokens.weight"];
        if ([key hasPrefix:@"model.language_model.layers."]) {
            NSArray *parts=[key componentsSeparatedByString:@"."];
            needed=parse([parts[3] UTF8String],55)<depth;
        } else if (depth==56 && ([key isEqual:@"lm_head.weight"] ||
                   [key hasPrefix:@"model.language_model.hyper_connection_mixer."])) needed=true;
        if (needed) files.emplace([map[key] UTF8String]);
    }
    for (auto &file:files) {
        @autoreleasepool { w.add([NSString stringWithFormat:@"%s/%s",dir,file.c_str()]); }
    }
}

struct Decoder {
    unsigned maxCtx;
    Metal gpu;
    Weights weights{gpu};
    Workspace ws;
    Buffer h=gpu.floats(10240), scores=gpu.floats(248320);
    Ref table;
    std::unique_ptr<NGram> ple;
    std::vector<std::unique_ptr<DecoderLayer>> layers;
    unsigned pos=0;
    size_t bodySize=0;

    Decoder(const char *dir,unsigned depth,unsigned ctx=4096,int q8Mode=0) : maxCtx(ctx), ws(gpu,ctx) {
        require(ctx>=64 && ctx<=65536,"Context limit must be 64..65536");
        load(weights,dir,depth);
        table=weights.getRef("model.language_model.embed_tokens.weight",@[@248320,@2560]);
        if (depth>=2) ple=std::make_unique<NGram>(weights);
        for (unsigned i=0;i<depth;++i) {
            @autoreleasepool {
                layers.emplace_back(std::make_unique<DecoderLayer>(gpu,weights,ws,i,h,ctx,q8Mode));
                layers.back()->encode(ple ? ple->embedding : nil);
            }
        }
        bodySize=gpu.program.size();
        if (depth==56) layers.back()->finish(scores);
        weights.releaseStaging();
        // Slabs now hold the dense/expert weights. Retain only N-gram index entries.
        std::erase_if(weights.index,[](const auto &entry){return entry.first.find(".ngram_embedding.")==std::string::npos;});
    }
    void reset() {
        pos=0;
        if (ple) ple->prev=ple->prev2=NGram::eos;
        for (auto &l:layers) {
            // Old global K/V entries are never visible after the position reset.
            if (!l->global) {
                memset(l->history.contents,0,l->history.length);
                memset(l->state.contents,0,l->state.length);
            }
            if (l->pleHistory) memset(l->pleHistory.contents,0,l->pleHistory.length);
            if (l->idxRaw) memset(l->idxRaw.contents,0,l->idxRaw.length);
        }
    }
    void prompt(const std::vector<unsigned> &ids,bool head) {
        require(!ids.empty() && ids.size()<=maxCtx,"Prompt exceeds configured context");
        for (size_t j=0;j<ids.size();++j) step(ids[j],head && j+1==ids.size());
    }
    void writeVector(Buffer buf) {
        auto x=static_cast<const float*>(buf.contents);
        require(std::all_of(x,x+buf.length/4,[](float a){return std::isfinite(a);}),"Non-finite output");
        std::cout.write(reinterpret_cast<const char*>(x),buf.length);
        require(std::cout.good(),"Vector output failed");
    }
    double lastNgramUs=0, lastEncodeUs=0, lastWaitUs=0;
    double step(unsigned token,bool head=false) {
        @autoreleasepool {
            require(pos<maxCtx,"Context limit reached");
            auto t0=std::chrono::steady_clock::now();
            if (ple) ple->lookup(token);
            auto t1=std::chrono::steady_clock::now();
            auto cb=[gpu.queue commandBuffer];
            auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            require(e!=nil,"Cannot create Metal command encoder");
            gpu.run(e,"embed",10240/32,{table,h},&token);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            require(!head || layers.size()==56,"Logits require all layers");
            gpu.replay(e,pos,head ? gpu.program.size() : bodySize);
            [e endEncoding];
            [cb commit];
            auto t2=std::chrono::steady_clock::now();
            [cb waitUntilCompleted];
            auto t3=std::chrono::steady_clock::now();
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            ++pos;
            lastNgramUs=std::chrono::duration<double,std::micro>(t1-t0).count();
            lastEncodeUs=std::chrono::duration<double,std::micro>(t2-t1).count();
            lastWaitUs=std::chrono::duration<double,std::micro>(t3-t2).count();
            return (cb.GPUEndTime-cb.GPUStartTime)*1e6;
        }
    }
    void dump(std::ostream &out,bool stack) {
        if (stack && ple) out.write(reinterpret_cast<const char*>(ple->indices.data()),16*4);
        for (auto &l:layers) {
            for (Buffer b:{l->attention,l->ids,l->probs,l->moe})
                out.write(static_cast<const char*>(b.contents),b.length);
        }
        out.write(static_cast<const char*>(h.contents),h.length);
    }
};
}

int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            require(argc>=3,"usage: agnes_metal WEIGHTS MODE [ARGS]");
            unsigned ctx=4096;
            if (const char *env=getenv("AGNES_CTX")) ctx=parse(env,65536);
            int q8Dense = getenv("AGNES_Q8_DENSE") ? int(parse(getenv("AGNES_Q8_DENSE"),2)) : 0;
            std::string mode=argv[2];
            if (mode=="eval" || mode=="hidden") {
                bool full=mode=="eval";
                require(argc==(full?3:4),"eval takes no args; hidden takes a depth. Feed one prompt per line on stdin");
                unsigned depth=full?56:parse(argv[3],56);
                require(depth>0,"Expected positive depth");
                Decoder d(argv[1],depth,ctx,q8Dense);
                std::string line;
                while (std::getline(std::cin,line)) {
                    std::istringstream input(line);
                    std::vector<unsigned> ids;
                    for (std::string value;input>>value;) ids.push_back(parse(value.c_str(),248319));
                    if (d.pos) d.reset();
                    d.prompt(ids,full);
                    d.writeVector(full ? d.scores : d.h);
                }
                require(d.pos>0,"Missing prompts");
                return 0;
            }
            if (mode=="profile") {
                unsigned depth=argc>=4 ? parse(argv[3],56) : 4;
                Decoder d(argv[1],depth,ctx,q8Dense);
                for (unsigned t:{248044u,42u,100u,101u}) d.step(t);
                // Measure each barrier-delimited stage over 40 runs in one CB.
                size_t i=0;
                double sumUs=0;
                std::map<std::string,double> byName;
                while (i<d.bodySize) {
                    size_t j=i;
                    std::string tag;
                    while (j<d.bodySize && !d.gpu.program[j].barrier) {
                        if (!tag.empty()) tag+="+";
                        tag+=d.gpu.program[j].label;
                        ++j;
                    }
                    if (j>i) {
                        auto runStage=[&](int reps){
                            @autoreleasepool {
                                auto cb=[d.gpu.queue commandBuffer];
                                auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                                for (int r=0;r<reps;++r) {
                                    Pipeline last=nil;
                                    for (size_t k=i;k<j;++k) d.gpu.program[k].encode(e,d.pos-1,&last);
                                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                }
                                [e endEncoding];
                                [cb commit];
                                [cb waitUntilCompleted];
                                return (cb.GPUEndTime-cb.GPUStartTime)*1e6/reps;
                            }
                        };
                        runStage(5);
                        double us=runStage(40);
                        sumUs+=us;
                        byName[tag]+=us;
                    }
                    i=j+1;
                }
                std::vector<std::pair<double,std::string>> rows;
                for (auto &[k,v]:byName) rows.push_back({v,k});
                std::sort(rows.rbegin(),rows.rend());
                std::cout<<"Stage profile ("<<depth<<" layers), sum="<<sumUs<<" us:\n";
                for (auto &[v,k]:rows) std::cout<<"  "<<v<<" us  ("<<(100.*v/sumUs)<<"%)  "<<k<<"\n";
                return 0;
            }
            require(argc>=4,"Expected token IDs");
            bool partial=mode=="stack" || mode=="speed";
            bool full=mode=="generate" || mode=="logits";
            require(partial || full || mode=="trace" || mode=="bench","Invalid mode");
            unsigned depth=full ? 56 : (partial ? parse(argv[3],56) : 1);
            unsigned limit=mode=="generate" ? parse(argv[3],ctx) : 1;
            int start=partial || mode=="generate" ? 4 : 3;
            require(argc>start && depth>0 && limit>0,"Expected positive depth/limit and input IDs");
            std::vector<unsigned> tokens;
            for (int i=start;i<argc;++i) tokens.push_back(parse(argv[i],248319));
            require(tokens.size()+limit-1<=ctx,"Context exceeds configured limit");
            Decoder d(argv[1],depth,ctx,q8Dense);
            if (full) {
                d.prompt(tokens,true);
                auto logits=static_cast<const float*>(d.scores.contents);
                double genGpuUs=0, genNgUs=0, genEncUs=0, genWaitUs=0, genWallUs=0;
                unsigned genSteps=0;
                auto genT0=std::chrono::steady_clock::now();
                for (unsigned i=0;i<limit;++i) {
                    require(std::all_of(logits,logits+248320,[](float x){return std::isfinite(x);}),"Non-finite logits");
                    if (mode=="logits") {
                        d.writeVector(d.scores);
                        break;
                    }
                    unsigned id=std::max_element(logits,logits+248320)-logits;
                    std::cout<<id<<std::endl;
                    if (id==248044 || id==248046 || i+1==limit) break;
                    genGpuUs+=d.step(id,true);
                    genNgUs+=d.lastNgramUs; genEncUs+=d.lastEncodeUs; genWaitUs+=d.lastWaitUs;
                    ++genSteps;
                }
                genWallUs=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-genT0).count();
                if (genSteps) std::cerr<<"[agnes_metal] steps="<<genSteps
                    <<" wall="<<(genWallUs/genSteps)/1e3<<"ms ("<<(1e6*genSteps/genWallUs)<<" tok/s)"
                    <<" | GPU="<<(genGpuUs/genSteps)/1e3<<"ms"
                    <<" ngram="<<(genNgUs/genSteps)/1e3<<"ms"
                    <<" encode="<<(genEncUs/genSteps)/1e3<<"ms"
                    <<" wait="<<(genWaitUs/genSteps)/1e3<<"ms\n";
            } else if (mode=="trace" || mode=="stack") {
                std::ofstream out(partial ? "build/stack.bin" : "build/layer0.bin",std::ios::binary);
                for (auto t:tokens) { d.step(t); d.dump(out,partial); }
                out.close();
                require(out.good(),"Writing trace failed");
            } else {
                require(tokens.size()*26<=ctx,"Benchmark exceeds configured context");
                for (auto t:tokens) d.step(t);
                auto begin=std::chrono::steady_clock::now();
                double us=0;
                for (int r=0;r<25;++r) for (auto t:tokens) us+=d.step(t);
                double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
                unsigned n=25*tokens.size();
                std::cout<<d.gpu.device.name.UTF8String<<" layers="<<depth<<" (no LM head) warm steps="<<n
                         <<" GPU="<<us/n<<" us wall="<<wall/n<<" us/step\n";
            }
        } catch (const std::exception &ex) {
            std::cerr<<ex.what()<<'\n';
            return 1;
        }
    }
}
