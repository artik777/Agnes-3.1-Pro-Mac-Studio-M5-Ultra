#include "layer.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <vector>

using namespace agnes;

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            require(argc >= 4, "usage: build/agnes_metal WEIGHTS trace|bench TOKEN_ID ...");
            bool trace = std::string(argv[2]) == "trace";
            require(trace || std::string(argv[2]) == "bench", "Expected trace or bench");
            std::vector<unsigned> tokens;
            for (int i=3; i<argc; ++i) {
                unsigned token;
                auto [end,ec] = std::from_chars(argv[i],argv[i]+strlen(argv[i]),token);
                require(ec == std::errc{} && !*end && token < 248320,"Invalid token id");
                tokens.push_back(token);
            }
            Metal gpu;
            Weights weights(gpu);
            for (int i : {34,35,36}) {
                weights.add([NSString stringWithFormat:@"%s/model-%05d-of-00139.safetensors",argv[1],i]);
            }
            Buffer table = weights.get("model.language_model.embed_tokens.weight",@[@248320,@2560]);
            DeltaLayer layer{gpu,weights,"model.language_model.layers.0."};
            auto step = [&](unsigned token) {
                @autoreleasepool {
                    auto cb = [gpu.queue commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    gpu.run(e,"embed",10240/32,{table,layer.h},&token);
                    layer.encode(e);
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
                    return (cb.GPUEndTime-cb.GPUStartTime)*1e6;
                }
            };
            layer.reset();
            if (trace) {
                std::ofstream out("build/layer0.bin",std::ios::binary);
                for (auto t : tokens) {
                    step(t);
                    for (Buffer b : {layer.attention,layer.ids,layer.probs,layer.moe,layer.h})
                        out.write(static_cast<const char*>(b.contents),b.length);
                }
                out.close();
                require(out.good(),"Writing trace failed");
            } else {
                for (auto t : tokens) step(t);
                double us = 0;
                for (int r=0; r<25; ++r) for (auto t : tokens) us += step(t);
                std::cout << gpu.device.name.UTF8String << " layer 0 only, warm GPU mean over "
                          << tokens.size()*25 << " steps: " << us/(25*tokens.size()) << " us/step\n";
            }
        } catch (const std::exception &ex) {
            std::cerr << ex.what() << '\n';
            return 1;
        }
    }
}
