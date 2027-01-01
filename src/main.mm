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
    Metal gpu;
    Weights weights{gpu};
    Buffer h=gpu.floats(10240), scores=gpu.floats(248320), table;
    std::unique_ptr<NGram> ple;
    std::vector<std::unique_ptr<DecoderLayer>> layers;
    unsigned pos=0;
    size_t bodySize=0;

    Decoder(const char *dir,unsigned depth) {
        load(weights,dir,depth);
        table=weights.get("model.language_model.embed_tokens.weight",@[@248320,@2560]);
        if (depth>=2) ple=std::make_unique<NGram>(weights);
        for (unsigned i=0;i<depth;++i) {
            @autoreleasepool {
                layers.emplace_back(std::make_unique<DecoderLayer>(gpu,weights,i,h));
                layers.back()->encode(nil,ple ? ple->embedding : nil);
            }
        }
        bodySize=gpu.program.size();
        if (depth==56) layers.back()->finish(nil,scores);
        // Buffer copies now hold the dense weights. Retain the file mappings
        // backing NGram's row views, not all original source mappings.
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
        }
    }
    void prompt(const std::vector<unsigned> &ids,bool head) {
        require(!ids.empty() && ids.size()<=2048,"Expected 1..2048 IDs per prompt");
        for (size_t j=0;j<ids.size();++j) step(ids[j],head && j+1==ids.size());
    }
    void writeVector(Buffer buf) {
        auto x=static_cast<const float*>(buf.contents);
        require(std::all_of(x,x+buf.length/4,[](float a){return std::isfinite(a);}),"Non-finite output");
        std::cout.write(reinterpret_cast<const char*>(x),buf.length);
        require(std::cout.good(),"Vector output failed");
    }
    double step(unsigned token,bool head=false) {
        @autoreleasepool {
            require(pos<2048,"2048-token context limit");
            if (ple) ple->lookup(token);
            auto cb=[gpu.queue commandBuffer];
            auto e=[cb computeCommandEncoder];
            require(e!=nil,"Cannot create Metal command encoder");
            gpu.run(e,"embed",10240/32,{table,h},&token);
            require(!head || layers.size()==56,"Logits require all layers");
            gpu.replay(e,pos,head ? gpu.program.size() : bodySize);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            ++pos;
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
            std::string mode=argv[2];
            if (mode=="eval" || mode=="hidden") {
                bool full=mode=="eval";
                require(argc==(full?3:4),"eval takes no args; hidden takes a depth. Feed one prompt per line on stdin");
                unsigned depth=full?56:parse(argv[3],56);
                require(depth>0,"Expected positive depth");
                Decoder d(argv[1],depth);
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
            require(argc>=4,"Expected token IDs");
            bool partial=mode=="stack" || mode=="speed";
            bool full=mode=="generate" || mode=="logits";
            require(partial || full || mode=="trace" || mode=="bench","Invalid mode");
            unsigned depth=full ? 56 : (partial ? parse(argv[3],56) : 1);
            unsigned limit=mode=="generate" ? parse(argv[3],2048) : 1;
            int start=partial || mode=="generate" ? 4 : 3;
            require(argc>start && depth>0 && limit>0,"Expected positive depth/limit and input IDs");
            std::vector<unsigned> tokens;
            for (int i=start;i<argc;++i) tokens.push_back(parse(argv[i],248319));
            require(tokens.size()+limit-1<=2048,"Context exceeds 2048 tokens");
            Decoder d(argv[1],depth);
            if (full) {
                d.prompt(tokens,true);
                auto logits=static_cast<const float*>(d.scores.contents);
                for (unsigned i=0;i<limit;++i) {
                    require(std::all_of(logits,logits+248320,[](float x){return std::isfinite(x);}),"Non-finite logits");
                    if (mode=="logits") {
                        d.writeVector(d.scores);
                        break;
                    }
                    unsigned id=std::max_element(logits,logits+248320)-logits;
                    std::cout<<id<<std::endl;
                    if (id==248044 || id==248046 || i+1==limit) break;
                    d.step(id,true);
                }
            } else if (mode=="trace" || mode=="stack") {
                std::ofstream out(partial ? "build/stack.bin" : "build/layer0.bin",std::ios::binary);
                for (auto t:tokens) { d.step(t); d.dump(out,partial); }
                out.close();
                require(out.good(),"Writing trace failed");
            } else {
                require(tokens.size()*26<=2048,"Benchmark exceeds 2048 tokens");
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
