#pragma once
#include "metal.hpp"
#include <bit>
#include <dispatch/dispatch.h>
#include <sys/mman.h>

namespace agnes {
// File-backed PLE N-gram table: 48-way parallel pread for single-token decode
// + zero-syscall mapped parallel gather for batched prefill (M >= 32).
struct NGram {
    static constexpr unsigned rows = 2500012, eos = 248044;
    struct Part { int fd; size_t qOff, sOff, bOff; const uint8_t *qPtr, *sPtr, *bPtr; bool fp16; };
    struct Map { void *ptr; size_t len; };
    std::map<std::string, int> fds;
    std::map<std::string, Map> maps;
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
            NSString *sdtype = w.dtypeOf(k+".scales");
            bool isFp16 = [sdtype isEqualToString:@"F16"];
            require(isFp16 || [sdtype isEqualToString:@"BF16"],"Expected F16 or BF16 PLE scales");
            auto ss=w.locate(k+".scales",@[@(rows),@5],sdtype);
            auto sb=w.locate(k+".biases",@[@(rows),@5],sdtype);
            require(sq.path==ss.path && sq.path==sb.path,"Expected co-located PLE shard");
            auto it=fds.find(sq.path);
            if (it==fds.end()) {
                int fd=open(sq.path.c_str(),O_RDONLY);
                require(fd>=0,"Cannot open PLE shard: "+sq.path);
                off_t fsz=lseek(fd,0,SEEK_END);
                void *mp=mmap(nullptr,size_t(fsz),PROT_READ,MAP_PRIVATE,fd,0);
                require(mp!=MAP_FAILED,"Cannot mmap PLE shard: "+sq.path);
                it=fds.emplace(sq.path,fd).first;
                maps.emplace(sq.path,Map{mp,size_t(fsz)});
            }
            auto *base=static_cast<const uint8_t*>(maps.at(sq.path).ptr);
            parts[i]={it->second,sq.offset,ss.offset,sb.offset,
                      base+sq.offset,base+ss.offset,base+sb.offset,isFp16};
        }
    }
    ~NGram() {
        for (auto &[_, m] : maps) munmap(m.ptr, m.len);
        for (auto &[_, fd] : fds) close(fd);
    }
    NGram(const NGram &) = delete;
    NGram &operator=(const NGram &) = delete;

    static float meta(const uint8_t *p, bool fp16) {
        if (fp16) {
            _Float16 h;
            memcpy(&h, p, 2);
            return float(h);
        }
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
            bool fp16 = parts[indices[h]/rows].fp16;
            for (unsigned g=0;g<5;++g) {
                float scale=meta(sbuf+h*10+2*g, fp16), bias=meta(bbuf+h*10+2*g, fp16);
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
        float *out=static_cast<float*>(dstBuf.contents);
        const uint32_t *idxPtr=allIdx.data();
        const auto *partsPtr=parts.data();
        dispatch_queue_t q=dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0);
        if (M >= 32u) {
            unsigned nWorkers = 32u;
            size_t totalSlots = size_t(M) * 16u;
            dispatch_apply(nWorkers, q, ^(size_t w) {
                size_t lo = (w * totalSlots) / nWorkers, hi = ((w + 1) * totalSlots) / nWorkers;
                for (size_t slot = lo; slot < hi; ++slot) {
                    unsigned id = idxPtr[slot];
                    const auto &part = partsPtr[id / rows];
                    size_t r = id % rows;
                    const uint8_t *rq = part.qPtr + r * 160u;
                    const uint8_t *rs = part.sPtr + r * 10u;
                    const uint8_t *rb = part.bPtr + r * 10u;
                    float *d = out + slot * 160u;
                    for (unsigned g = 0; g < 5; ++g) {
                        float scale = meta(rs + 2*g, part.fp16), bias = meta(rb + 2*g, part.fp16);
                        const uint8_t *gq = rq + 32*g;
                        for (unsigned k = 0; k < 32; ++k) d[32*g + k] = scale * gq[k] + bias;
                    }
                }
            });
            return;
        }
        std::vector<uint8_t> qbuf(size_t(M)*16u*160u), sbuf(size_t(M)*16u*10u), bbuf(size_t(M)*16u*10u);
        uint8_t *qp=qbuf.data(), *sp=sbuf.data(), *bp=bbuf.data();
        std::atomic<bool> ok{true};
        std::atomic<bool> *okp=&ok;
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
        float *dst=out;
        for (size_t slot=0;slot<size_t(M)*16u;++slot) {
            bool fp16 = parts[allIdx[slot]/rows].fp16;
            for (unsigned g=0;g<5;++g) {
                float scale=meta(sp+slot*10u+2*g, fp16), bias=meta(bp+slot*10u+2*g, fp16);
                const uint8_t *rowq=qp+slot*160u+32*g;
                for (unsigned k=0;k<32;++k) dst[32*g+k]=scale*rowq[k]+bias;
            }
            dst+=160;
        }
    }
    // Independent multi-slot N-gram lookup for batched decode (C=1..32 concurrent sequences).
    void lookupSlots(const unsigned *tokens, const unsigned *slotIds,
                     unsigned *prevArr, unsigned *prev2Arr, unsigned M, Buffer dstBuf) {
        std::vector<uint32_t> allIdx(size_t(M) * 16u);
        for (unsigned m = 0; m < M; ++m) {
            unsigned s = slotIds[m], tok = tokens[m];
            unsigned p1 = prevArr[s], p2 = prev2Arr[s];
            uint64_t mix = mul[0] * tok ^ mul[1] * p1;
            for (unsigned h = 0; h < 16; ++h) {
                if (h == 8) mix ^= mul[2] * p2;
                int64_t rem = std::bit_cast<int64_t>(mix) % int64_t(sizes[h]);
                if (rem < 0) rem += int64_t(sizes[h]);
                allIdx[size_t(m) * 16u + h] = offsets[h] + rem;
            }
            prev2Arr[s] = (tok == eos) ? eos : p1;
            prevArr[s] = tok;
        }
        float *out = static_cast<float *>(dstBuf.contents);
        const uint32_t *idxPtr = allIdx.data();
        const auto *partsPtr = parts.data();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        if (M >= 8u) {
            unsigned nWorkers = std::min(32u, M * 2u);
            size_t totalSlots = size_t(M) * 16u;
            dispatch_apply(nWorkers, q, ^(size_t w) {
                size_t lo = (w * totalSlots) / nWorkers, hi = ((w + 1) * totalSlots) / nWorkers;
                for (size_t slot = lo; slot < hi; ++slot) {
                    unsigned id = idxPtr[slot];
                    const auto &part = partsPtr[id / rows];
                    size_t r = id % rows;
                    const uint8_t *rq = part.qPtr + r * 160u;
                    const uint8_t *rs = part.sPtr + r * 10u;
                    const uint8_t *rb = part.bPtr + r * 10u;
                    float *d = out + slot * 160u;
                    for (unsigned g = 0; g < 5; ++g) {
                        float scale = meta(rs + 2 * g, part.fp16), bias = meta(rb + 2 * g, part.fp16);
                        const uint8_t *gq = rq + 32 * g;
                        for (unsigned k = 0; k < 32; ++k) d[32 * g + k] = scale * gq[k] + bias;
                    }
                }
            });
            return;
        }
        std::vector<uint8_t> qbuf(size_t(M) * 16u * 160u), sbuf(size_t(M) * 16u * 10u), bbuf(size_t(M) * 16u * 10u);
        uint8_t *qp = qbuf.data(), *sp = sbuf.data(), *bp = bbuf.data();
        std::atomic<bool> ok{true};
        std::atomic<bool> *okp = &ok;
        dispatch_apply(size_t(M) * 48u, q, ^(size_t task) {
            size_t slot = task / 3, kind = task % 3;
            unsigned id = idxPtr[slot];
            const auto &part = partsPtr[id / rows];
            size_t r = id % rows;
            ssize_t got = 0;
            if (kind == 0)      got = pread(part.fd, qp + slot * 160u, 160, off_t(part.qOff + r * 160u));
            else if (kind == 1) got = pread(part.fd, sp + slot * 10u,  10,  off_t(part.sOff + r * 10u));
            else                got = pread(part.fd, bp + slot * 10u,  10,  off_t(part.bOff + r * 10u));
            if (got != (kind == 0 ? 160 : 10)) okp->store(false);
        });
        require(ok.load(), "PLE slot pread failed");
        float *dst = out;
        for (size_t slot = 0; slot < size_t(M) * 16u; ++slot) {
            bool fp16 = parts[allIdx[slot] / rows].fp16;
            for (unsigned g = 0; g < 5; ++g) {
                float scale = meta(sp + slot * 10u + 2 * g, fp16), bias = meta(bp + slot * 10u + 2 * g, fp16);
                const uint8_t *rowq = qp + slot * 160u + 32 * g;
                for (unsigned k = 0; k < 32; ++k) dst[32 * g + k] = scale * rowq[k] + bias;
            }
            dst += 160;
        }
    }
};
} // namespace agnes
