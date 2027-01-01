#include "../src/metal.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace agnes;

namespace {
constexpr unsigned K=2560, N=1280, G=K/64, MaxM=4096;
float bf16(Buffer b, unsigned i) {
    return std::bit_cast<float>(unsigned(static_cast<uint16_t*>(b.contents)[i])<<16);
}

struct Test {
    Metal gpu{@"shaders/prefill.metal"};
    Weights archive{gpu};
    Buffer raw, scales, biases;
    Buffer x=gpu.floats(MaxM*K), a=gpu.floats(MaxM*K/4), am=gpu.floats(MaxM*G*2);
    Buffer w=gpu.floats(N*K/4), wm=gpu.floats(N*G*2), y=gpu.floats(MaxM*N);
    Buffer rw=gpu.floats(N*K/4), rs=gpu.floats(N), xs=gpu.floats(MaxM);

    explicit Test(const char *dir) {
        archive.add([NSString stringWithFormat:@"%s/model-00035-of-00139.safetensors",dir]);
        std::string p="model.language_model.layers.0.mlp.experts.gate_up_proj";
        raw=archive.get(p,@[@512,@(N),@(K/4)],@"U32");
        scales=archive.get(p+".scales",@[@512,@(N),@(G)]);
        biases=archive.get(p+".biases",@[@512,@(N),@(G)]);
        std::mt19937 gen(77);
        std::normal_distribution<float> normal;
        float *data=static_cast<float*>(x.contents);
        for (unsigned i=0;i<MaxM*K;++i) data[i]=i<K ? 0.f : normal(gen);
        time([&](Encoder e){
            gpu.run(e,"prepare_weight",N*K/32,{raw,scales,biases,w,wm});
            gpu.run(e,"row_weight",N,{w,wm,rw,rs});
        });
    }

    template<class F> double time(F encode) {
        @autoreleasepool {
            auto cb=[gpu.queue commandBuffer];
            auto e=[cb computeCommandEncoder];
            encode(e);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            return cb.GPUEndTime-cb.GPUStartTime;
        }
    }

    // Independent scalar reference from the original U8 bytes, not the GPU's centered copy.
    void check(unsigned m,bool affine,bool rows) {
        auto input=static_cast<float*>(x.contents);
        auto quant=static_cast<int8_t*>(a.contents);
        auto bytes=static_cast<uint8_t*>(raw.contents);
        for (unsigned j=0;j<96;++j) {
            unsigned row=j==1 ? m-1 : (j*263)%m, col=j==1 ? N-1 : (j*181)%N;
            double ref=0, absSum=0;
            float sx=0,sw=0;
            if (rows) {
                for (unsigned k=0;k<K;++k) {
                    unsigned wi=col*K+k;
                    sx=std::max(sx,std::abs(input[row*K+k]));
                    sw=std::max(sw,std::abs(bytes[wi]*bf16(scales,wi/64)+bf16(biases,wi/64)));
                }
                sx=std::max(sx/127.f,1e-20f);
                sw=std::max(sw/127.f,1e-20f);
            }
            int dot=0;
            for (unsigned g=0;g<G;++g) {
                unsigned ai=row*K+g*64, wi=col*K+g*64;
                float peak=0;
                for (int k=0;k<64;++k) peak=std::max(peak,std::abs(input[ai+k]));
                float step=rows ? sx : (peak ? peak/127.f : 1.f);
                for (int k=0;k<64;++k) {
                    int q=quant[ai+k];
                    require(std::abs(input[ai+k]/step-q)<0.501f,"A8 rounding");
                    dot+=q*(int(bytes[wi+k])-128);
                    float weight=bytes[wi+k]*bf16(scales,wi/64)+bf16(biases,wi/64);
                    if (rows) {
                        int code=static_cast<int8_t*>(rw.contents)[wi+k];
                        require(std::abs(weight/sw-code)<0.501f,"row W8 rounding");
                        weight=code*sw;
                    }
                    double v=q*double(step)*weight;
                    ref+=v; absSum+=std::abs(v);
                }
            }
            unsigned i=row*N+col;
            if (affine || rows) require(std::abs(static_cast<float*>(y.contents)[i]-ref)<1e-6*(1+absSum),"affine mismatch");
            else require(static_cast<int32_t*>(y.contents)[i]==dot,"INT32 mismatch");
        }
    }

    void run(unsigned m,unsigned bm,unsigned bn,const std::string &kind) {
        bool affine=kind=="aff", rows=kind=="row";
        require(m%bm==0 && N%bn==0,"incomplete benchmark tile");
        std::string name=kind+std::to_string(bm)+"x"+std::to_string(bn);
        auto p=gpu.pipelines.at(name);
        auto activate=[&](Encoder e){
            if (rows) gpu.run(e,"row_activate",m,{x,a,xs});
            else gpu.run(e,"activate8",m*G,{x,a,am},&m);
        };
        auto encode=[&](Encoder e){
            if (affine || rows) activate(e);
            [e setComputePipelineState:p];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:(rows ? rw : w) offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&m length:4 atIndex:3];
            if (affine || rows) {
                [e setBuffer:(rows ? xs : am) offset:0 atIndex:4];
                [e setBuffer:(rows ? rs : wm) offset:0 atIndex:5];
            }
            [e dispatchThreadgroups:MTLSizeMake(N/bn,m/bm,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        };
        time(activate);
        time(encode);
        check(m,affine,rows);
        unsigned repeat=m<256 ? 32 : 5;
        std::vector<double> samples;
        for (int s=0;s<7;++s) {
            samples.push_back(time([&](Encoder e){for(unsigned i=0;i<repeat;++i) encode(e);})/repeat);
        }
        std::sort(samples.begin(),samples.end());
        double ops=2.*m*K*N/1e12;
        printf("%-12s M=%4u  median %8.2f us   %6.2f TOPS   best %6.2f TOPS   check OK\n",
               name.c_str(),m,samples[3]*1e6,ops/samples[3],ops/samples.front());
    }
};
}

int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            require(argc==2,"usage: build/nax E8_WEIGHTS");
            Test t(argv[1]);
            printf("%s | expert 0, L0 gate/up | K=2560 N=1280 | 2 ops/MAC\n", t.gpu.device.name.UTF8String);
            for (unsigned m : {4096u,64u}) {
                t.run(m,64,64,"peak");
                if (m>=128) t.run(m,128,64,"peak");
                t.run(m,64,128,"peak");
                t.run(m,16,64,"aff");
                t.run(m,32,32,"aff");
                t.run(m,64,64,"aff");
                t.run(m,64,128,"row");
                t.run(m,64,64,"row");
                t.run(m,16,64,"row");
            }
        } catch (const std::exception &ex) {
            fprintf(stderr,"%s\n",ex.what());
            return 1;
        }
    }
}
