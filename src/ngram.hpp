#pragma once
#include "metal.hpp"
#include <bit>

namespace agnes {
// Three small spans per shard. The large PLE table stays file-backed; only
// 16 rows (2880 bytes of packed payload) are fetched for one decode token.
struct NGram {
    static constexpr unsigned rows = 2500012, eos = 248044;
    struct Part { const uint8_t *q, *s, *b; };
    std::array<Part,128> parts;
    std::array<uint64_t,3> mul;
    std::array<uint64_t,16> offsets, sizes;
    std::array<uint32_t,16> indices;
    unsigned prev=eos, prev2=eos;
    Buffer embedding;

    explicit NGram(Weights &w) : embedding(w.gpu.floats(2560)) {
        std::string p="model.language_model.layers.1.ple.ple_embedding.";
        auto read = [&](const char *name,auto &a){
            auto v=w.view(p+name,@[@(a.size())],@"I64");
            memcpy(a.data(),v.ptr,v.length);
        };
        read("layer_multipliers",mul);
        read("ngram_heads_offsets",offsets);
        read("ngram_heads_vocab_sizes",sizes);
        for (unsigned i=0;i<16;++i)
            require(sizes[i]>0 && sizes[i]<=128ull*rows && offsets[i]<=128ull*rows-sizes[i],"PLE index geometry");
        for (unsigned i=0;i<parts.size();++i) {
            auto k=p+"ngram_embedding.shard_"+std::to_string(i)+".weight";
            parts[i]={w.view(k,@[@(rows),@40],@"U32").ptr,
                      w.view(k+".scales",@[@(rows),@5],@"BF16").ptr,
                      w.view(k+".biases",@[@(rows),@5],@"BF16").ptr};
        }
    }
    static float bf(const uint8_t *p) {
        uint16_t bits;
        memcpy(&bits,p,2); // safetensors payloads can be unaligned
        return std::bit_cast<float>(uint32_t(bits)<<16);
    }
    void lookup(unsigned token) {
        uint64_t mix=mul[0]*token ^ mul[1]*prev;
        float *dst=static_cast<float*>(embedding.contents);
        for (unsigned h=0;h<16;++h) {
            if (h==8) mix ^= mul[2]*prev2;
            // Match signed int64 torch.remainder even if the high bit is set.
            int64_t rem=std::bit_cast<int64_t>(mix)%int64_t(sizes[h]);
            if (rem<0) rem+=int64_t(sizes[h]);
            unsigned id=indices[h]=offsets[h]+rem;
            auto &part=parts[id/rows];
            unsigned row=id%rows;
            for (unsigned g=0;g<5;++g) {
                unsigned group=row*5+g;
                float scale=bf(part.s+2*group), bias=bf(part.b+2*group);
                auto q=part.q+32*group;
                for (unsigned k=0;k<32;++k) dst[32*g+k]=scale*q[k]+bias;
            }
            dst+=160;
        }
        prev2=token==eos ? eos : prev;
        prev=token;
    }
};
} // namespace agnes
