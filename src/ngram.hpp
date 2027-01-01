#pragma once
#include "metal.hpp"
#include <bit>
#include <dispatch/dispatch.h>

namespace agnes {
// File-backed PLE N-gram table: 48 tiny reads per decode token (16 heads x {q, s, b})
// issued concurrently via GCD pread() instead of 48 serial mmap page faults.
struct NGram {
    static constexpr unsigned rows = 2500012, eos = 248044;
    struct Part { int fd; size_t qOff, sOff, bOff; };
    std::map<std::string, int> fds;
    std::array<Part,128> parts{};
    std::array<uint64_t,3> mul;
    std::array<uint64_t,16> offsets, sizes;
    std::array<uint32_t,16> indices;
    unsigned prev=eos, prev2=eos;
    Buffer embedding;

    explicit NGram(Weights &w) : embedding(w.gpu.floats(2560)) {
        std::string p="model.language_model.layers.1.ple.ple_embedding.";
        auto read = [&](const char *name,auto &a){
            auto s=w.locate(p+name,@[@(a.size())],@"I64");
            Weights::readSpan(s,reinterpret_cast<uint8_t*>(a.data()));
        };
        read("layer_multipliers",mul);
        read("ngram_heads_offsets",offsets);
        read("ngram_heads_vocab_sizes",sizes);
        for (unsigned i=0;i<16;++i)
            require(sizes[i]>0 && sizes[i]<=128ull*rows && offsets[i]<=128ull*rows-sizes[i],"PLE index geometry");
        for (unsigned i=0;i<parts.size();++i) {
            auto k=p+"ngram_embedding.shard_"+std::to_string(i)+".weight";
            auto sq=w.locate(k,@[@(rows),@40],@"U32");
            auto ss=w.locate(k+".scales",@[@(rows),@5],@"BF16");
            auto sb=w.locate(k+".biases",@[@(rows),@5],@"BF16");
            require(sq.path==ss.path && sq.path==sb.path,"Expected co-located PLE shard");
            auto it=fds.find(sq.path);
            if (it==fds.end()) {
                int fd=open(sq.path.c_str(),O_RDONLY);
                require(fd>=0,"Cannot open PLE shard: "+sq.path);
                it=fds.emplace(sq.path,fd).first;
            }
            parts[i]={it->second,sq.offset,ss.offset,sb.offset};
        }
    }
    ~NGram() {
        for (auto &[_, fd] : fds) close(fd);
    }
    NGram(const NGram &) = delete;
    NGram &operator=(const NGram &) = delete;

    static float bf(const uint8_t *p) {
        uint16_t bits;
        memcpy(&bits,p,2);
        return std::bit_cast<float>(uint32_t(bits)<<16);
    }
    void lookup(unsigned token) {
        uint64_t mix=mul[0]*token ^ mul[1]*prev;
        for (unsigned h=0;h<16;++h) {
            if (h==8) mix ^= mul[2]*prev2;
            // Match signed int64 torch.remainder even if the high bit is set.
            int64_t rem=std::bit_cast<int64_t>(mix)%int64_t(sizes[h]);
            if (rem<0) rem+=int64_t(sizes[h]);
            indices[h]=offsets[h]+rem;
        }
        uint8_t qbuf[16 * 160], sbuf[16 * 10], bbuf[16 * 10];
        uint8_t *qp = qbuf, *sp = sbuf, *bp = bbuf;
        std::atomic<bool> ok{true};
        std::atomic<bool> *okp = &ok;
        const auto *partsPtr = parts.data();
        const auto *idxPtr = indices.data();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply(48, q, ^(size_t task) {
            size_t h = task / 3, kind = task % 3;
            unsigned id = idxPtr[h];
            const auto &part = partsPtr[id / rows];
            size_t r = id % rows;
            ssize_t got = 0;
            if (kind == 0)      got = pread(part.fd, qp + h * 160, 160, off_t(part.qOff + r * 160u));
            else if (kind == 1) got = pread(part.fd, sp + h * 10,  10,  off_t(part.sOff + r * 10u));
            else                got = pread(part.fd, bp + h * 10,  10,  off_t(part.bOff + r * 10u));
            if (got != (kind == 0 ? 160 : 10)) okp->store(false);
        });
        require(ok.load(), "PLE pread failed");
        float *dst=static_cast<float*>(embedding.contents);
        for (unsigned h=0;h<16;++h) {
            for (unsigned g=0;g<5;++g) {
                float scale=bf(sbuf+h*10+2*g), bias=bf(bbuf+h*10+2*g);
                const uint8_t *rowq=qbuf+h*160+32*g;
                for (unsigned k=0;k<32;++k) dst[32*g+k]=scale*rowq[k]+bias;
            }
            dst+=160;
        }
        prev2=token==eos ? eos : prev;
        prev=token;
    }
    void lookupBatch(const unsigned *tokens, unsigned M, Buffer dstBuf) {
        std::vector<uint32_t> allIdx(size_t(M) * 16u);
        for (unsigned m=0;m<M;++m) {
            unsigned tok = tokens[m];
            uint64_t mix=mul[0]*tok ^ mul[1]*prev;
            for (unsigned h=0;h<16;++h) {
                if (h==8) mix ^= mul[2]*prev2;
                int64_t rem=std::bit_cast<int64_t>(mix)%int64_t(sizes[h]);
                if (rem<0) rem+=int64_t(sizes[h]);
                allIdx[size_t(m)*16u+h]=indices[h]=offsets[h]+rem;
            }
            prev2=tok==eos ? eos : prev;
            prev=tok;
        }
        std::vector<uint8_t> qbuf(size_t(M)*16u*160u), sbuf(size_t(M)*16u*10u), bbuf(size_t(M)*16u*10u);
        uint8_t *qp=qbuf.data(), *sp=sbuf.data(), *bp=bbuf.data();
        const uint32_t *idxPtr=allIdx.data();
        const auto *partsPtr=parts.data();
        std::atomic<bool> ok{true};
        std::atomic<bool> *okp=&ok;
        dispatch_queue_t q=dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0);
        dispatch_apply(size_t(M)*48u, q, ^(size_t task) {
            size_t slot=task/3, kind=task%3;
            unsigned id=idxPtr[slot];
            const auto &part=partsPtr[id/rows];
            size_t r=id%rows;
            ssize_t got=0;
            if (kind==0)      got=pread(part.fd,qp+slot*160u,160,off_t(part.qOff+r*160u));
            else if (kind==1) got=pread(part.fd,sp+slot*10u, 10, off_t(part.sOff+r*10u));
            else              got=pread(part.fd,bp+slot*10u, 10, off_t(part.bOff+r*10u));
            if (got!=(kind==0 ? 160 : 10)) okp->store(false);
        });
        require(ok.load(),"PLE batch pread failed");
        float *dst=static_cast<float*>(dstBuf.contents);
        for (size_t slot=0;slot<size_t(M)*16u;++slot) {
            for (unsigned g=0;g<5;++g) {
                float scale=bf(sp+slot*10u+2*g), bias=bf(bp+slot*10u+2*g);
                const uint8_t *rowq=qp+slot*160u+32*g;
                for (unsigned k=0;k<32;++k) dst[32*g+k]=scale*rowq[k]+bias;
            }
            dst+=160;
        }
    }
};
} // namespace agnes
