#include "layer.hpp"
#include "ngram.hpp"
#include "prefill.hpp"
#include "batch.hpp"
#include "dflash2.hpp"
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
    std::unique_ptr<PrefillEngine> prefiller;
    std::unique_ptr<BatchDecoder> batcher;
    std::unique_ptr<DFlash2> drafter;
    std::vector<std::unique_ptr<DecoderLayer>> layers;
    bool useBatchPrefill = true;
    int q8ModeVal = 0;
    unsigned pos=0;
    size_t bodySize=0, logitsEnd=0, argmaxEnd=0;

    Decoder(const char *dir,unsigned depth,unsigned ctx=4096,int q8Mode=0,const char *drafterPath=nullptr)
        : maxCtx(ctx), ws(gpu,ctx), q8ModeVal(q8Mode) {
        require(ctx>=64 && ctx<=65536,"Context limit must be 64..65536");
        if (const char *pf=getenv("AGNES_PREFILL")) useBatchPrefill = (std::string(pf) != "0");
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
        if (depth==56) {
            layers.back()->finishLogits(scores);
            logitsEnd=gpu.program.size();
            layers.back()->finishArgmax();
            argmaxEnd=gpu.program.size();
        }
        weights.releaseStaging();
        if (useBatchPrefill || (drafterPath && *drafterPath))
            prefiller = std::make_unique<PrefillEngine>(gpu, weights);
        if (depth==56 && prefiller)
            batcher = std::make_unique<BatchDecoder>(gpu, weights, *prefiller);
        if (depth==56 && drafterPath && *drafterPath)
            drafter = std::make_unique<DFlash2>(gpu, drafterPath, layers);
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
    enum class HeadMode { None, Logits, Argmax };
    double lastPfGpuUs = 0, lastPfNgramUs = 0;
    void prompt(const std::vector<unsigned> &ids,HeadMode head) {
        require(!ids.empty() && pos+ids.size()<=maxCtx,"Prompt exceeds configured context");
        lastPfGpuUs = 0; lastPfNgramUs = 0;
        size_t j=0;
        while (j<ids.size()) {
            size_t rem=ids.size()-j;
            if (prefiller && (drafter || rem>=4) && pos<2051 && !getenv("AGNES_NO_PREFILL")) {
                unsigned chunk=unsigned(std::min<size_t>({rem, PrefillEngine::MaxM, 2051u-pos}));
                bool last=(j+chunk==ids.size());
                size_t hs=0, he=0;
                if (last && head==HeadMode::Logits) { hs=bodySize; he=logitsEnd; }
                else if (last && head==HeadMode::Argmax) { hs=logitsEnd; he=argmaxEnd; }
                double ngUs = 0;
                lastPfGpuUs += prefiller->runChunk(layers,ple.get(),table,h,ids.data()+j,chunk,pos,hs,he,
                                                   drafter ? drafter->taps : nil, &ngUs);
                lastPfNgramUs += ngUs;
                if (drafter) drafter->updateContext(pos, chunk);
                pos+=chunk;
                j+=chunk;
            } else {
                lastPfGpuUs += step(ids[j],j+1==ids.size() ? head : HeadMode::None);
                lastPfNgramUs += lastNgramUs;
                ++j;
            }
        }
    }
    // Speculative decode loop using DFlash-2 (block_size=8) with exact lossless rollback.
    template<class Emit>
    void generateSpeculative(unsigned limit, Emit emit, bool logStats) {
        unsigned anchor = argmaxToken();
        unsigned emitted = 1;
        emit(anchor);
        if (anchor==248044 || anchor==248046 || emitted>=limit) return;
        double draftUs=0, verifyUs=0, rollbackUs=0, emaAccept=4.0;
        unsigned steps=0, totalAccepted=0, fallbackToks=0;
        bool bypassed=false;
        auto t0=std::chrono::steady_clock::now();
        int headMode = (q8ModeVal == 1 || q8ModeVal == 3) ? q8ModeVal : 0;
        const char *blkEnv = getenv("AGNES_DF_BLK");
        unsigned maxBlk = 8u;
        bool chained16 = false;
        if (blkEnv) {
            std::string bs(blkEnv);
            if (bs == "16") maxBlk = 16u;
            else if (bs == "16c") { maxBlk = 16u; chained16 = true; }
        }
        while (emitted < limit) {
            if (!bypassed && steps >= 6 && emaAccept < 2.4) bypassed = true;
            unsigned blk = (emaAccept < 2.6 && steps >= 3) ? 4u : maxBlk;
            if (bypassed || pos + blk > std::min(maxCtx, 2051u) || limit - emitted <= 1u) {
                step(anchor, HeadMode::Argmax);
                anchor = argmaxToken();
                emit(anchor);
                ++emitted; ++fallbackToks;
                if (anchor==248044 || anchor==248046) break;
                continue;
            }
            unsigned block[16], targetNext[16];
            block[0] = anchor;
            std::fill(block + 1, block + 16, 248077u);
            unsigned savedPrev = ple->prev, savedPrev2 = ple->prev2;
            @autoreleasepool {
                unsigned first = 1;
                if (chained16 && blk == 16u) {
                    auto seed = drafter->submitSeq(table, weights, headMode, block, 8, pos);
                    draftUs += drafter->finishSeq(seed, block, 1, 8);
                    first = 8;
                }
                auto draft = drafter->submitSeq(table, weights, headMode, block, std::max(8u, blk), pos);
                // The GPU drafts while the CPU encodes the target. Token-dependent
                // shared buffers are filled after draft completion, before commit.
                auto verify = prefiller->encodeVerify(layers, table, drafter->vs, drafter->taps, blk, pos,
                    [&](Encoder e){ drafter->encodeUpdateContext(e, pos, blk); });
                draftUs += drafter->finishSeq(draft, block, first, blk);
                verifyUs += prefiller->finishVerify(verify, *ple, block, blk, targetNext);
            }
            unsigned k = 0;
            while (k < blk - 1u && targetNext[k] == block[k+1]) ++k;
            unsigned accepted = k + 1u;
            double equiv = (blk == 4u && accepted == 4u) ? 5.0 : double(accepted);
            emaAccept = 0.7 * emaAccept + 0.3 * equiv;
            if (accepted < blk) {
                auto rb0 = std::chrono::steady_clock::now();
                prefiller->rollback(layers, drafter->vs, pos, accepted);
                rollbackUs += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-rb0).count();
                ple->prev = savedPrev; ple->prev2 = savedPrev2;
                for (unsigned m = 0; m < accepted; ++m) {
                    ple->prev2 = (block[m] == NGram::eos) ? NGram::eos : ple->prev;
                    ple->prev = block[m];
                }
            }
            pos += accepted;
            ++steps;
            totalAccepted += accepted;
            bool stopped = false;
            for (unsigned m = 0; m < k && emitted < limit; ++m) {
                unsigned tok = block[m+1];
                emit(tok); ++emitted;
                if (tok==248044 || tok==248046) { stopped=true; break; }
            }
            if (!stopped && emitted < limit) {
                anchor = targetNext[k];
                emit(anchor); ++emitted;
                if (anchor==248044 || anchor==248046) stopped=true;
            }
            if (stopped) break;
        }
        double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        if (logStats && (steps || fallbackToks)) {
            std::cerr<<"[agnes_metal DFlash-2] gen="<<(emitted-1)<<" tok in "<<(wallSec*1e3)<<"ms ("
                     <<((emitted-1)/wallSec)<<" tok/s) | steps="<<steps
                     <<" accept="<<(steps ? double(totalAccepted)/steps : 0.0)<<" tok/step"
                     <<" | draft="<<(steps ? (draftUs/steps)/1e3 : 0.0)<<"ms verify="<<(steps ? (verifyUs/steps)/1e3 : 0.0)
                     <<"ms rollback="<<(steps ? (rollbackUs/steps)/1e3 : 0.0)
                     <<"ms | c1_fallback="<<fallbackToks<<"\n";
        }
    }
    struct BatchMetrics {
        double prefillMs = 0.0;
        double decodeMs = 0.0;
        double aggTps = 0.0;
        double slotTps = 0.0;
        unsigned totalDecTokens = 0;
        unsigned steps = 0;
    };

    // Multi-slot C=1..32 batched decode with dynamic compaction as slots hit EOS or limit.
    std::vector<std::vector<unsigned>> generateBatch(const std::vector<std::vector<unsigned>> &prompts,
                                                     const std::vector<unsigned> &limits,
                                                     BatchMetrics *outMetrics = nullptr,
                                                     bool ignoreEos = false) {
        require(batcher != nullptr, "BatchDecoder unavailable");
        unsigned C = unsigned(prompts.size());
        require(C >= 1u && C <= BatchDecoder::MaxSlots && limits.size() == C, "Invalid batch size");
        unsigned needCtx = 0u;
        for (unsigned s = 0; s < C; ++s) {
            require(!prompts[s].empty() && limits[s] > 0u, "Empty prompt or limit");
            unsigned endPos = unsigned(prompts[s].size()) + limits[s];
            require(endPos <= maxCtx + 1u, "Batch prompt+limit exceeds configured context");
            needCtx = std::max(needCtx, std::min(maxCtx, endPos));
        }
        batcher->ensurePool(layers, C, needCtx);

        std::vector<std::vector<unsigned>> outputs(C);
        std::vector<unsigned> slotPos(C, 0u), plePrev(C, NGram::eos), plePrev2(C, NGram::eos), curTok(C, 0u);
        std::vector<unsigned> activeSlots;
        activeSlots.reserve(C);
        auto isStop = [&](unsigned id) { return !ignoreEos && (id == 248044u || id == 248046u); };

        // Phase 1: Prefill all C prompts using existing fast PrefillEngine and snapshot state into BatchPool.
        auto pf0 = std::chrono::steady_clock::now();
        for (unsigned s = 0; s < C; ++s) {
            if (pos) reset();
            prompt(prompts[s], HeadMode::Argmax);
            unsigned firstTok = argmaxToken();
            batcher->saveSlot(layers, s, pos);
            slotPos[s] = pos;
            if (ple) { plePrev[s] = ple->prev; plePrev2[s] = ple->prev2; }
            outputs[s].push_back(firstTok);
            if (!isStop(firstTok) && limits[s] > 1u && slotPos[s] < maxCtx) {
                curTok[s] = firstTok;
                activeSlots.push_back(s);
            }
        }
        double pfMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf0).count();

        // Phase 2: Lockstep batched decode across active slots with dynamic compaction.
        auto dec0 = std::chrono::steady_clock::now();
        unsigned totalDecTok = 0u, steps = 0u;
        std::vector<unsigned> stepTok, stepPos;
        std::vector<uint32_t> nextIds;
        while (!activeSlots.empty()) {
            unsigned M = unsigned(activeSlots.size());
            stepTok.resize(M);
            stepPos.resize(M);
            nextIds.resize(M);
            for (unsigned m = 0; m < M; ++m) {
                unsigned s = activeSlots[m];
                stepTok[m] = curTok[s];
                stepPos[m] = slotPos[s];
            }
            batcher->decodeStep(layers, ple.get(), table,
                                stepTok.data(), activeSlots.data(), stepPos.data(),
                                plePrev.data(), plePrev2.data(), M, nextIds.data());
            totalDecTok += M;
            ++steps;
            std::vector<unsigned> nextActive;
            nextActive.reserve(M);
            for (unsigned m = 0; m < M; ++m) {
                unsigned s = activeSlots[m];
                unsigned tok = nextIds[m];
                slotPos[s] += 1u;
                outputs[s].push_back(tok);
                curTok[s] = tok;
                if (!isStop(tok) && outputs[s].size() < limits[s] && slotPos[s] < maxCtx) {
                    nextActive.push_back(s);
                }
            }
            activeSlots.swap(nextActive);
        }
        double decMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dec0).count();
        double aggTps = (decMs > 0.0 && totalDecTok > 0u) ? (1e3 * double(totalDecTok) / decMs) : 0.0;
        double slotTps = (decMs > 0.0 && steps > 0u) ? (1e3 * double(steps) / decMs) : 0.0;
        if (outMetrics) {
            outMetrics->prefillMs = pfMs;
            outMetrics->decodeMs = decMs;
            outMetrics->aggTps = aggTps;
            outMetrics->slotTps = slotTps;
            outMetrics->totalDecTokens = totalDecTok;
            outMetrics->steps = steps;
        }
        return outputs;
    }

    unsigned argmaxToken() const {
        auto out=static_cast<const uint32_t*>(ws.argmaxOut.contents);
        require(out[1]==1u,"Non-finite logits");
        return out[0];
    }
    void writeVector(Buffer buf) {
        auto x=static_cast<const float*>(buf.contents);
        require(std::all_of(x,x+buf.length/4,[](float a){return std::isfinite(a);}),"Non-finite output");
        std::cout.write(reinterpret_cast<const char*>(x),buf.length);
        require(std::cout.good(),"Vector output failed");
    }
    double lastNgramUs=0, lastEncodeUs=0, lastWaitUs=0;
    double step(unsigned token,HeadMode head=HeadMode::None) {
        @autoreleasepool {
            require(pos<maxCtx,"Context limit reached");
            auto t0=std::chrono::steady_clock::now();
            // Overlap 48-way parallel N-gram pread() with Metal command buffer encoding (-0.4 ms/tok free!).
            dispatch_group_t ngGrp = nullptr;
            std::exception_ptr ngErr = nullptr;
            if (ple) {
                ngGrp = dispatch_group_create();
                NGram *plePtr = ple.get();
                std::exception_ptr *errPtr = &ngErr;
                dispatch_group_async(ngGrp, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                    try { plePtr->lookup(token); } catch (...) { *errPtr = std::current_exception(); }
                });
            }
            auto t1=std::chrono::steady_clock::now();
            auto cb=[gpu.queue commandBuffer];
            auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            require(e!=nil,"Cannot create Metal command encoder");
            gpu.run(e,"embed",10240/32,{table,h},&token);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            require(head==HeadMode::None || layers.size()==56,"LM head requires all 56 layers");
            gpu.replayRange(e,pos,0,bodySize);
            if (head==HeadMode::Logits) gpu.replayRange(e,pos,bodySize,logitsEnd);
            else if (head==HeadMode::Argmax) gpu.replayRange(e,pos,logitsEnd,argmaxEnd);
            [e endEncoding];
            if (ngGrp) {
                dispatch_group_wait(ngGrp, DISPATCH_TIME_FOREVER);
                if (ngErr) std::rethrow_exception(ngErr);
            }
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
            int q8Dense = getenv("AGNES_Q8_DENSE") ? int(parse(getenv("AGNES_Q8_DENSE"),3)) : 0;
            const char *drafterPath = getenv("AGNES_DRAFTER");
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
                    d.prompt(ids,full ? Decoder::HeadMode::Logits : Decoder::HeadMode::None);
                    d.writeVector(full ? d.scores : d.h);
                }
                require(d.pos>0,"Missing prompts");
                return 0;
            }
            if (mode=="batchcheck") {
                unsigned C = argc>=4 ? parse(argv[3], 32) : 4;
                unsigned genN = argc>=5 ? parse(argv[4], 256) : 64;
                Decoder d(argv[1], 56, ctx, q8Dense);
                // Build C prompts: either from user-supplied token IDs (argv[5..]) or deterministic prompts
                std::vector<unsigned> basePrompt;
                for (int i = 5; i < argc; ++i) basePrompt.push_back(parse(argv[i], 248319));
                std::vector<std::vector<unsigned>> prompts(C);
                std::vector<unsigned> limits(C, genN);
                for (unsigned s = 0; s < C; ++s) {
                    if (!basePrompt.empty()) {
                        prompts[s] = basePrompt;
                    } else {
                        unsigned plen = 24u + (s % 5u) * 7u;
                        prompts[s].resize(plen);
                        prompts[s][0] = 248045u;
                        for (unsigned j = 1; j < plen; ++j)
                            prompts[s][j] = ((s * 997u + j * 131u + 42u) % 50000u) + 100u;
                    }
                }
                // 1. Reference C=1 decode on slot 0 and last slot
                auto runRef = [&](const std::vector<unsigned> &p) {
                    if (d.pos) d.reset();
                    d.prompt(p, Decoder::HeadMode::Argmax);
                    std::vector<unsigned> ref;
                    for (unsigned i = 0; i < genN; ++i) {
                        unsigned id = d.argmaxToken();
                        ref.push_back(id);
                        if (i + 1 < genN) d.step(id, Decoder::HeadMode::Argmax);
                    }
                    return ref;
                };
                auto ref0 = runRef(prompts[0]);
                auto refLast = (C > 1u) ? runRef(prompts[C - 1u]) : ref0;
                // 2. Run C-slot batched decode (ignoreEos=true for full genN comparison & speed)
                Decoder::BatchMetrics bm{};
                auto outs = d.generateBatch(prompts, limits, &bm, true);
                auto countMatch = [&](const std::vector<unsigned> &a, const std::vector<unsigned> &b) {
                    unsigned m = 0, firstDiff = unsigned(a.size());
                    for (unsigned i = 0; i < a.size() && i < b.size(); ++i) {
                        if (a[i] == b[i]) ++m;
                        else if (firstDiff == a.size()) firstDiff = i;
                    }
                    return std::pair<unsigned, unsigned>{m, firstDiff};
                };
                auto [m0, d0] = countMatch(ref0, outs[0]);
                auto [mL, dL] = countMatch(refLast, outs[C - 1u]);
                std::cout << "[batchcheck] C=" << C << " gen=" << genN << " q8=" << q8Dense
                          << " | slot0_parity=" << m0 << "/" << genN << " (first_diff=" << d0 << ")"
                          << " | slot" << (C - 1u) << "_parity=" << mL << "/" << genN << " (first_diff=" << dL << ")\n"
                          << "[batchcheck] prefill=" << bm.prefillMs << "ms | decode=" << bm.decodeMs
                          << "ms (" << (bm.steps ? bm.decodeMs / bm.steps : 0.0) << " ms/step)"
                          << " | agg=" << bm.aggTps << " tok/s | per_slot=" << bm.slotTps << " tok/s\n";
                return (m0 == genN && mL == genN) ? 0 : 2;
            }
            if (mode=="worker") {
                Decoder d(argv[1],56,ctx,q8Dense,drafterPath);
                std::cout<<"READY"<<std::endl;
                std::string line;
                while (std::getline(std::cin,line)) {
                    if (line.empty()) continue;
                    std::istringstream in(line);
                    std::string cmd; in>>cmd;
                    if (cmd=="QUIT") break;
                    if (cmd=="BATCH") {
                        std::string limStr, payload;
                        in >> limStr >> payload;
                        unsigned defaultLim = parse(limStr.c_str(), ctx);
                        std::vector<std::vector<unsigned>> prompts;
                        std::vector<unsigned> limits;
                        bool ok = !payload.empty();
                        std::istringstream ps(payload);
                        for (std::string item; std::getline(ps, item, ';'); ) {
                            if (item.empty()) continue;
                            unsigned lim = defaultLim;
                            size_t colon = item.find(':');
                            if (colon != std::string::npos) {
                                lim = parse(item.substr(0, colon).c_str(), ctx);
                                item = item.substr(colon + 1);
                            }
                            std::vector<unsigned> ids;
                            std::istringstream is(item);
                            for (std::string v; std::getline(is, v, ','); ) {
                                if (!v.empty()) ids.push_back(parse(v.c_str(), 248319));
                            }
                            if (ids.empty() || ids.size() + lim - 1u > ctx) { ok = false; break; }
                            prompts.push_back(std::move(ids));
                            limits.push_back(lim);
                        }
                        if (!ok || prompts.empty() || prompts.size() > BatchDecoder::MaxSlots) {
                            std::cout << "ERR batch_invalid_or_context" << std::endl;
                            continue;
                        }
                        Decoder::BatchMetrics bm{};
                        auto outs = d.generateBatch(prompts, limits, &bm, false);
                        std::cout << "BATCH_RESULT " << outs.size() << " " << bm.prefillMs
                                  << " " << bm.aggTps << " " << bm.slotTps << " ";
                        for (size_t s = 0; s < outs.size(); ++s) {
                            if (s) std::cout << ";";
                            for (size_t j = 0; j < outs[s].size(); ++j) {
                                if (j) std::cout << ",";
                                std::cout << outs[s][j];
                            }
                        }
                        std::cout << std::endl;
                        continue;
                    }
                    require(cmd=="STREAM","Expected STREAM or BATCH");
                    std::string limStr; in>>limStr;
                    unsigned limit=parse(limStr.c_str(),ctx);
                    std::vector<unsigned> ids;
                    for (std::string v; in>>v;) ids.push_back(parse(v.c_str(),248319));
                    if (ids.empty() || ids.size()+limit-1>ctx) {
                        std::cout<<"ERR context_or_empty"<<std::endl;
                        continue;
                    }
                    if (d.pos) d.reset();
                    auto pt0=std::chrono::steady_clock::now();
                    d.prompt(ids,Decoder::HeadMode::Argmax);
                    double ttftMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-pt0).count();
                    unsigned gen=0;
                    auto dt0=std::chrono::steady_clock::now();
                    if (d.drafter) {
                        d.generateSpeculative(limit, [&](unsigned id){ std::cout<<"TOK "<<id<<std::endl; ++gen; }, false);
                    } else {
                        for (unsigned i=0;i<limit;++i) {
                            unsigned id=d.argmaxToken();
                            std::cout<<"TOK "<<id<<std::endl;
                            ++gen;
                            if (id==248044 || id==248046 || i+1==limit) break;
                            d.step(id,Decoder::HeadMode::Argmax);
                        }
                    }
                    double decSec=std::chrono::duration<double>(std::chrono::steady_clock::now()-dt0).count();
                    double tps=(gen>1 && decSec>0) ? (gen-1)/decSec : 0.0;
                    std::cout<<"DONE "<<ttftMs<<" "<<tps<<" "<<gen<<std::endl;
                }
                return 0;
            }
            if (mode=="kprof") {
                unsigned M = 8, Mpad = 16;
                Decoder d(argv[1], 4, 4096, q8Dense);
                auto &pf = *d.prefiller;
                for (Buffer b : {pf.h,pf.norm,pf.low,pf.mix,pf.inj,pf.x,pf.aI8,pf.aMeta,pf.qg,pf.attn,pf.recurrent,pf.logits,pf.gate,pf.up,pf.mid,pf.moe,pf.skPart,pf.low}) if (b) memset(b.contents, 0, b.length);
                auto &l = *d.layers[0];
                std::string hp = l.prefix + "attn_hyper_connection.";
                auto runK = [&](const char *name, auto fn) {
                    @autoreleasepool {
                        auto cb = [d.gpu.queue commandBuffer];
                        auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        const int reps = 50;
                        for (int r = 0; r < reps; ++r) { fn(e); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
                        std::cout << "  " << name << " = " << us << " us  (x56L = " << us*56/1e3 << " ms)\n";
                    }
                };
                Ref nw = d.weights.refs.at(hp + "hc_norm.weight");
                Ref wi = d.weights.refs.at(hp + "block_inject_weight.weight");
                auto [dq, dsb] = d.weights.q8Refs.at(hp + "input_mix_weight_down.weight");
                auto [uq, usb] = d.weights.q8Refs.at(hp + "input_mix_weight_up.weight");
                uint32_t mp[2] = {M, Mpad};
                runK("hc_norm", [&](Encoder e){ pf.dispatch1D(e,"pf_hc_norm",4u*M,256,{pf.h,nw,pf.norm}); });
                runK("block_inject", [&](Encoder e){ uint32_t mnk[3]={M,4,10240}; pf.dispatch1D(e,"pf_bf16_small_sk",M*4u,256,{wi,pf.norm,pf.inj},mnk,12); });
                runK("hc_down_exact8_sk", [&](Encoder e){ uint32_t mnk[3]={M,320,10240}; pf.dispatch1D(e,"pf_q8_gemm_exact8_sk",320,256,{dq,dsb,pf.norm,pf.low},mnk,12); });
                runK("hc_act_i8", [&](Encoder e){ pf.dispatch1D(e,"pf_hc_act_i8",Mpad,160,{pf.low,pf.aI8,pf.aMeta},mp,8); });
                runK("hc_up_nax16", [&](Encoder e){ uint32_t mnkp[4]={M,10240,320,Mpad}; [e setComputePipelineState:d.gpu.pipelines.at("pf_w8a8_nax16")]; [e setBuffer:pf.aI8 offset:0 atIndex:0]; [e setBuffer:uq.buf offset:uq.off atIndex:1]; [e setBuffer:pf.aMeta offset:0 atIndex:2]; [e setBuffer:usb.buf offset:usb.off atIndex:3]; [e setBuffer:pf.mix offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5]; [e dispatchThreadgroups:MTLSizeMake(160,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
                runK("hc_mix_i8_g", [&](Encoder e){ pf.dispatch1D(e,"pf_hc_mix_i8_g",(Mpad*40u+7u)/8u,256,{pf.norm,pf.mix,pf.x,pf.aI8,pf.aMeta},mp,8); });
                runK("hc_mix", [&](Encoder e){ pf.dispatch1D(e,"pf_hc_mix",(M*2560u+255u)/256u,256,{pf.norm,pf.mix,pf.x},&M,4); });
                runK("inject", [&](Encoder e){ pf.dispatch1D(e,"pf_inject",(M*10240u+255u)/256u,256,{pf.h,pf.attn,pf.inj},&M,4); });
                runK("route", [&](Encoder e){ pf.dispatch1D(e,"pf_route",M,32,{pf.logits,pf.ids,pf.probs},&M,4); });
                runK("swiglu", [&](Encoder e){ uint32_t ng=M*640u; pf.dispatch1D(e,"pf_swiglu",(ng+255u)/256u,256,{pf.gate,pf.up},&ng,4); });
                runK("moe_group", [&](Encoder e){ pf.dispatch1D(e,"pf_moe_group",1,256,{pf.ids,pf.probs,pf.uniqIds,pf.uniqMask,pf.uniqSlots,pf.uniqProbs,pf.numUniq},&M,4); });
                runK("gated_norm_i8", [&](Encoder e){ Ref gain = d.weights.refs.at(l.prefix + "linear_attn.norm.weight"); pf.dispatch1D(e,"pf_gated_norm_i8",(Mpad*48u+7u)/8u,256,{pf.recurrent,pf.z,gain,pf.aI8,pf.aMeta},mp,8); });
                runK("hc_down_nax16", [&](Encoder e){ uint32_t mnkp[4]={M,320,10240,Mpad}; [e setComputePipelineState:d.gpu.pipelines.at("pf_w8a8_nax16")]; [e setBuffer:pf.aI8 offset:0 atIndex:0]; [e setBuffer:dq.buf offset:dq.off atIndex:1]; [e setBuffer:pf.aMeta offset:0 atIndex:2]; [e setBuffer:dsb.buf offset:dsb.off atIndex:3]; [e setBuffer:pf.low offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5]; [e dispatchThreadgroups:MTLSizeMake(5,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
                runK("hc_down_nax16_sk16", [&](Encoder e){ uint32_t mnkp[4]={M,320,10240,Mpad}; uint32_t sk=16; [e setComputePipelineState:d.gpu.pipelines.at("pf_w8a8_nax16_sk")]; [e setBuffer:pf.aI8 offset:0 atIndex:0]; [e setBuffer:dq.buf offset:dq.off atIndex:1]; [e setBuffer:pf.aMeta offset:0 atIndex:2]; [e setBuffer:dsb.buf offset:dsb.off atIndex:3]; [e setBuffer:pf.skPart offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5]; [e setBytes:&sk length:4 atIndex:6]; [e dispatchThreadgroups:MTLSizeMake(5,1,16) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
                auto [qq, qsb] = d.weights.q8Refs.at(d.layers[3]->prefix + "self_attn.q_proj.weight");
                runK("q_proj_nax16", [&](Encoder e){ uint32_t mnkp[4]={M,12288,2560,Mpad}; [e setComputePipelineState:d.gpu.pipelines.at("pf_w8a8_nax16")]; [e setBuffer:pf.aI8 offset:0 atIndex:0]; [e setBuffer:qq.buf offset:qq.off atIndex:1]; [e setBuffer:pf.aMeta offset:0 atIndex:2]; [e setBuffer:qsb.buf offset:qsb.off atIndex:3]; [e setBuffer:pf.qg offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5]; [e dispatchThreadgroups:MTLSizeMake(192,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
                auto [oq, osb] = d.weights.q8Refs.at(d.layers[3]->prefix + "self_attn.o_proj.weight");
                runK("o_proj_nax16_sk4", [&](Encoder e){ uint32_t mnkp[4]={M,2560,6144,Mpad}; uint32_t sk=4; [e setComputePipelineState:d.gpu.pipelines.at("pf_w8a8_nax16_sk")]; [e setBuffer:pf.aI8 offset:0 atIndex:0]; [e setBuffer:oq.buf offset:oq.off atIndex:1]; [e setBuffer:pf.aMeta offset:0 atIndex:2]; [e setBuffer:osb.buf offset:osb.off atIndex:3]; [e setBuffer:pf.skPart offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5]; [e setBytes:&sk length:4 atIndex:6]; [e dispatchThreadgroups:MTLSizeMake(40,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
                runK("full_hyper", [&](Encoder e){ pf.hyper(e, l, "attn_hyper_connection.", M, Mpad); });
                runK("hc_up_q8exact8", [&](Encoder e){ uint32_t mnk[3]={M,10240,320}; pf.dispatch1D(e,"pf_q8_gemm_exact8",2560,128,{uq,usb,pf.low,pf.mix},mnk,12); });
                runK("prep_norm_i8", [&](Encoder e){ uint32_t mkp[3]={M,10240,Mpad}; pf.dispatch1D(e,"pf_act_i8_f32",(Mpad*160u+7u)/8u,256,{pf.norm,pf.aI8,pf.aMeta},mkp,12); });
                if (d.weights.q8Refs.contains("lm_head.weight")) {
                    auto [lmq, lmsb] = d.weights.q8Refs.at("lm_head.weight");
                    runK("lm_head_nax16", [&](Encoder e){ uint32_t mnkp[4]={M,248320,2560,Mpad}; [e setComputePipelineState:d.gpu.pipelines.at("pf_w8a8_nax16")]; [e setBuffer:pf.aI8 offset:0 atIndex:0]; [e setBuffer:lmq.buf offset:lmq.off atIndex:1]; [e setBuffer:pf.aMeta offset:0 atIndex:2]; [e setBuffer:lmsb.buf offset:lmsb.off atIndex:3]; [e setBuffer:pf.lmOut offset:0 atIndex:4]; [e setBytes:mnkp length:16 atIndex:5]; [e dispatchThreadgroups:MTLSizeMake(3880,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
                    runK("df_argmax", [&](Encoder e){ uint32_t vocab=248320u; [e setComputePipelineState:d.gpu.pipelines.at("df_argmax_rows")]; [e setBuffer:pf.lmOut offset:0 atIndex:0]; [e setBuffer:pf.argmaxIds offset:0 atIndex:1]; [e setBytes:&vocab length:4 atIndex:2]; [e dispatchThreadgroups:MTLSizeMake(M,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; });
                }
                return 0;
            }
            if (mode=="pfprof") {
                unsigned M = argc>=4 ? parse(argv[3],2048) : 2048;
                unsigned depth = 4;
                Decoder d(argv[1],depth,std::max(4096u,M+16u),q8Dense);
                std::vector<unsigned> seq(M);
                for (unsigned i=0;i<M;++i) seq[i]=((i*131+17)%200000)+10;
                // Warmup once
                d.prompt(seq,Decoder::HeadMode::None);
                unsigned Mpad = (M+63u)&~63u;
                auto run=[&](auto fn){
                    @autoreleasepool {
                        auto cb=[d.gpu.queue commandBuffer];
                        auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        fn(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        return (cb.GPUEndTime-cb.GPUStartTime)*1e6;
                    }
                };
                auto &pf = *d.prefiller;
                double t_hy = run([&](Encoder e){ for(auto &l:d.layers){ pf.hyper(e,*l,"attn_hyper_connection.",M,Mpad); pf.hyper(e,*l,"mlp_hyper_connection.",M,Mpad); }});
                double t_ap = run([&](Encoder e){ for(auto &l:d.layers){
                    int q8=l->q8Mode; pf.prepAct(e,pf.x,M,2560,Mpad,q8,true);
                    if(l->global){ pf.gemm(e,l->prefix+"self_attn.q_proj.weight",M,12288,2560,Mpad,pf.x,pf.qg,q8); pf.barrier(e); pf.prepAct(e,pf.recurrent,M,6144,Mpad,q8,q8==0); pf.gemm(e,l->prefix+"self_attn.o_proj.weight",M,2560,6144,Mpad,pf.recurrent,pf.attn,q8); }
                    else{ auto p=l->prefix+"linear_attn."; pf.gemm(e,p+"in_proj_qkv.weight",M,10240,2560,Mpad,pf.x,pf.qkv,q8); pf.gemm(e,p+"in_proj_z.weight",M,6144,2560,Mpad,pf.x,pf.z,q8); pf.barrier(e); pf.prepAct(e,pf.recurrent,M,6144,Mpad,q8,q8==0); pf.gemm(e,p+"out_proj.weight",M,2560,6144,Mpad,pf.recurrent,pf.attn,q8); }
                    pf.barrier(e);
                }});
                double t_wyn = run([&](Encoder e){ for(auto &l:d.layers) if(!l->global){ auto p=l->prefix+"linear_attn."; unsigned nChunks=(M+63u)>>6, Mpad64=nChunks<<6; uint32_t mp[2]={M,Mpad64}; pf.dispatch1D(e,"pf_conv_wy_norm",(Mpad64*80u+7u)/8u,256,{pf.qkv,l->history,d.weights.refs.at(p+"conv1d.weight"),pf.a,pf.b,d.weights.refs.at(p+"A_log"),d.weights.refs.at(p+"dt_bias"),pf.wyQ,pf.wyK,pf.wyV,pf.wyG},mp,8); pf.barrier(e); }});
                double t_wyp = run([&](Encoder e){ for(auto &l:d.layers) if(!l->global){ unsigned nChunks=(M+63u)>>6, Mpad64=nChunks<<6; uint32_t mp[2]={M,Mpad64};
                    pf.dispatch1D(e,"pf_conv_save_hist",(10240u+255u)/256u,256,{pf.qkv,l->history},&M,4);
                    [e setComputePipelineState:d.gpu.pipelines.at("pf_delta_wy_qk")];
                    [e setBuffer:pf.wyQ offset:0 atIndex:0]; [e setBuffer:pf.wyK offset:0 atIndex:1];
                    [e setBuffer:pf.wyKK offset:0 atIndex:2]; [e setBuffer:pf.wyQK offset:0 atIndex:3]; [e setBytes:mp length:8 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(nChunks,16u,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e);
                    [e setComputePipelineState:d.gpu.pipelines.at("pf_delta_wy_prep")];
                    [e setBuffer:pf.wyKK offset:0 atIndex:0]; [e setBuffer:pf.wyQK offset:0 atIndex:1];
                    [e setBuffer:pf.wyK offset:0 atIndex:2]; [e setBuffer:pf.wyV offset:0 atIndex:3]; [e setBuffer:pf.wyG offset:0 atIndex:4];
                    [e setBuffer:pf.b offset:0 atIndex:5]; [e setBuffer:pf.wyW offset:0 atIndex:6]; [e setBuffer:pf.wyU offset:0 atIndex:7];
                    [e setBuffer:pf.wyM offset:0 atIndex:8]; [e setBuffer:pf.wyGamma offset:0 atIndex:9]; [e setBuffer:pf.wyChunkDec offset:0 atIndex:10];
                    [e setBytes:mp length:8 atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(nChunks,48u,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e); }});
                double t_wyr = run([&](Encoder e){ for(auto &l:d.layers) if(!l->global){ unsigned nChunks=(M+63u)>>6, Mpad64=nChunks<<6; uint32_t mp[2]={M,Mpad64};
                    [e setComputePipelineState:d.gpu.pipelines.at("pf_delta_wy_recur")];
                    [e setBuffer:pf.wyQ offset:0 atIndex:0]; [e setBuffer:pf.wyK offset:0 atIndex:1]; [e setBuffer:pf.wyW offset:0 atIndex:2]; [e setBuffer:pf.wyU offset:0 atIndex:3];
                    [e setBuffer:pf.wyM offset:0 atIndex:4]; [e setBuffer:pf.wyGamma offset:0 atIndex:5]; [e setBuffer:pf.wyChunkDec offset:0 atIndex:6]; [e setBuffer:l->state offset:0 atIndex:7];
                    [e setBuffer:pf.recurrent offset:0 atIndex:8]; [e setBytes:mp length:8 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(8u,48u,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e); }});
                double t_dl = t_wyn + t_wyp + t_wyr;
                std::cout<<"  [delta breakdown 56L] conv+norm="<<t_wyn*56.0/depth/1e3
                         <<"ms  wy_prep="<<t_wyp*56.0/depth/1e3<<"ms  wy_recur="<<t_wyr*56.0/depth/1e3<<"ms\n";
                double t_ga = run([&](Encoder e){ uint32_t pm[2]={0,M}; for(auto &l:d.layers) if(l->global){
                    [e setComputePipelineState:d.gpu.pipelines.at("pf_global_attn_nax")];
                    [e setBuffer:pf.qg offset:0 atIndex:0]; [e setBuffer:pf.qBf16 offset:0 atIndex:1];
                    [e setBuffer:pf.kBf16 offset:0 atIndex:2]; [e setBuffer:pf.vBf16 offset:0 atIndex:3];
                    [e setBuffer:pf.recurrent offset:0 atIndex:4]; [e setBytes:pm length:8 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(24u,(M+31u)/32u,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    pf.barrier(e);
                }});
                double t_me = run([&](Encoder e){ for(auto &l:d.layers){
                    std::string ep=l->prefix+"mlp.experts.";
                    if (l->q8Mode == 3) {
                        auto [wUp, scUp] = d.weights.q8Refs.at(ep+"gate_up_proj.__pc");
                        auto [wDn, scDn] = d.weights.q8Refs.at(ep+"down_proj.__pc");
                        unsigned maxT = std::min(PrefillEngine::MaxTiles, 512u+(M*10u+31u)/32u);
                        uint32_t mt[2]={M,maxT}; unsigned maxRows=maxT*32u;
                        pf.dispatch1D(e,"pf_moe_tile_plan",1,256,{pf.ids,pf.probs,pf.tileExp,pf.tileBase,pf.bktTok,pf.bktProb,pf.slotToRow,pf.tileMeta},mt,8); pf.barrier(e);
                        pf.dispatch1D(e,"pf_moe_gather_pc",maxRows,160,{pf.aI8,pf.aMeta,pf.bktTok,pf.tileMeta,pf.moeAI8,pf.moeAMeta}); pf.barrier(e);
                        [e setComputePipelineState:d.gpu.pipelines.at("pf_expert_up_pc_nax32")];
                        [e setBuffer:pf.moeAI8 offset:0 atIndex:0]; [e setBuffer:pf.moeAMeta offset:0 atIndex:1];
                        [e setBuffer:wUp.buf offset:wUp.off atIndex:2]; [e setBuffer:scUp.buf offset:scUp.off atIndex:3];
                        [e setBuffer:pf.tileExp offset:0 atIndex:4]; [e setBuffer:pf.tileBase offset:0 atIndex:5]; [e setBuffer:pf.moeGateUp offset:0 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(10,maxT,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e);
                        pf.dispatch1D(e,"pf_moe_swiglu_rht64_pc",maxRows,256,{pf.moeGateUp,pf.bktTok,pf.tileMeta,pf.moeMidI8,pf.moeMidMeta}); pf.barrier(e);
                        [e setComputePipelineState:d.gpu.pipelines.at("pf_expert_down_pc_nax32")];
                        [e setBuffer:pf.moeMidI8 offset:0 atIndex:0]; [e setBuffer:pf.moeMidMeta offset:0 atIndex:1];
                        [e setBuffer:wDn.buf offset:wDn.off atIndex:2]; [e setBuffer:scDn.buf offset:scDn.off atIndex:3];
                        [e setBuffer:pf.tileExp offset:0 atIndex:4]; [e setBuffer:pf.tileBase offset:0 atIndex:5]; [e setBuffer:pf.bktProb offset:0 atIndex:6]; [e setBuffer:pf.slotOut offset:0 atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(20,maxT,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e);
                        pf.dispatch1D(e,"pf_moe_scatter_inject",(M*2560u+255u)/256u,256,{pf.slotOut,pf.slotToRow,pf.sharedGate,pf.moe,pf.h,pf.inj},&M,4); pf.barrier(e);
                        continue;
                    }
                    unsigned maxT = std::min(PrefillEngine::MaxTiles, 512u+(M*10u+31u)/32u);
                    uint32_t mt[2]={M,maxT}; unsigned maxRows=maxT*32u;
                    Ref wUp=d.weights.refs.at(ep+"gate_up_proj"), sbUp=d.weights.refs.at(ep+"gate_up_proj.__sb");
                    Ref wDn=d.weights.refs.at(ep+"down_proj"), sbDn=d.weights.refs.at(ep+"down_proj.__sb");
                    pf.dispatch1D(e,"pf_moe_tile_plan",1,256,{pf.ids,pf.probs,pf.tileExp,pf.tileBase,pf.bktTok,pf.bktProb,pf.slotToRow,pf.tileMeta},mt,8); pf.barrier(e);
                    pf.dispatch1D(e,"pf_moe_gather_i8",(maxRows*40u+7u)/8u,256,{pf.x,pf.bktTok,pf.tileMeta,pf.moeAI8,pf.moeAMeta}); pf.barrier(e);
                    [e setComputePipelineState:d.gpu.pipelines.at(l->expFp16[0] ? "pf_expert_up_nax8half" : "pf_expert_up_nax8bfloat")];
                    [e setBuffer:pf.moeAI8 offset:0 atIndex:0]; [e setBuffer:pf.moeAMeta offset:0 atIndex:1];
                    [e setBuffer:wUp.buf offset:wUp.off atIndex:2]; [e setBuffer:sbUp.buf offset:sbUp.off atIndex:3];
                    [e setBuffer:pf.tileExp offset:0 atIndex:4]; [e setBuffer:pf.tileBase offset:0 atIndex:5]; [e setBuffer:pf.moeGateUp offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(20,maxT,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e);
                    pf.dispatch1D(e,"pf_moe_swiglu_i8",(maxRows*10u+7u)/8u,256,{pf.moeGateUp,pf.bktTok,pf.tileMeta,pf.moeMidI8,pf.moeMidMeta}); pf.barrier(e);
                    [e setComputePipelineState:d.gpu.pipelines.at(l->expFp16[1] ? "pf_expert_down_nax8half" : "pf_expert_down_nax8bfloat")];
                    [e setBuffer:pf.moeMidI8 offset:0 atIndex:0]; [e setBuffer:pf.moeMidMeta offset:0 atIndex:1];
                    [e setBuffer:wDn.buf offset:wDn.off atIndex:2]; [e setBuffer:sbDn.buf offset:sbDn.off atIndex:3];
                    [e setBuffer:pf.tileExp offset:0 atIndex:4]; [e setBuffer:pf.tileBase offset:0 atIndex:5]; [e setBuffer:pf.bktProb offset:0 atIndex:6]; [e setBuffer:pf.slotOut offset:0 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(40,maxT,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; pf.barrier(e);
                    pf.dispatch1D(e,"pf_moe_scatter_inject",(M*2560u+255u)/256u,256,{pf.slotOut,pf.slotToRow,pf.sharedGate,pf.moe,pf.h,pf.inj},&M,4); pf.barrier(e);
                }});
                double s = 56.0/depth/1e3;
                std::cout<<"pfprof M="<<M<<" [56L extrap ms]:\n"
                         <<"  hyper       = "<<t_hy*s<<" ms\n"
                         <<"  attn_proj   = "<<t_ap*s<<" ms\n"
                         <<"  delta+conv  = "<<t_dl*s<<" ms\n"
                         <<"  global_attn = "<<t_ga*s<<" ms\n"
                         <<"  moe_nax     = "<<t_me*s<<" ms\n"
                         <<"  SUM         = "<<(t_hy+t_ap+t_dl+t_ga+t_me)*s<<" ms  ("<<(1e3*M/((t_hy+t_ap+t_dl+t_ga+t_me)*s))<<" tok/s)\n";
                return 0;
            }
            if (mode=="pfbench") {
                unsigned M = argc>=4 ? parse(argv[3],2048) : 2048;
                Decoder d(argv[1],56,std::max(4096u,M+16u),q8Dense);
                std::vector<unsigned> seq(M);
                for (unsigned i=0;i<M;++i) seq[i]=((i*131+17)%200000)+10;
                for (int r=0;r<3;++r) {
                    if (d.pos) d.reset();
                    auto t0=std::chrono::steady_clock::now();
                    d.prompt(seq,Decoder::HeadMode::Argmax);
                    double wallMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
                    std::cout<<(r==0 ? "Cold" : "Warm")<<" "<<M<<"-tok 56L prefill: "
                             <<"wall="<<wallMs<<"ms ("<<(1e3*M/wallMs)<<" tok/s) | "
                             <<"GPU="<<(d.lastPfGpuUs/1e3)<<"ms ("<<(1e6*M/d.lastPfGpuUs)<<" tok/s) | "
                             <<"ngram="<<(d.lastPfNgramUs/1e3)<<"ms | top1="<<d.argmaxToken()<<"\n";
                }
                return 0;
            }
            if (mode=="vprof") {
                unsigned depth=argc>=4 ? parse(argv[3],56) : 24;
                Decoder d(argv[1],depth,ctx,q8Dense);
                std::vector<unsigned> seq(8);
                for (unsigned i=0;i<8;++i) seq[i]=((i*131+17)%200000)+10;
                // Warmup + measure M=8 runChunk total GPU time
                d.prefiller->runChunk(d.layers,d.ple.get(),d.table,d.h,seq.data(),8,0);
                double totUs=0;
                for (int r=0;r<10;++r) {
                    d.reset();
                    totUs+=d.prefiller->runChunk(d.layers,d.ple.get(),d.table,d.h,seq.data(),8,0);
                }
                // Now measure ONLY MoE expert_up_grp + expert_down_grp across all `depth` layers!
                auto timeExperts=[&](bool up, bool dn){
                    double sum=0;
                    for (int r=0;r<10;++r) {
                        @autoreleasepool {
                            auto cb=[d.gpu.queue commandBuffer];
                            auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            unsigned M=8;
                            for (auto &l : d.layers) {
                                std::string ep=l->prefix+"mlp.experts.";
                                if (l->q8Mode == 3) {
                                    auto [wUp, scUp] = d.weights.q8Refs.at(ep+"gate_up_proj.__pc");
                                    auto [wDn, scDn] = d.weights.q8Refs.at(ep+"down_proj.__pc");
                                    if (up) {
                                        d.prefiller->dispatch1D(e,"pf_pc_expert_up_grp",(80u*640u)/4u,128,
                                            {wUp,scUp,d.prefiller->uniqIds,d.prefiller->uniqMask,d.prefiller->uniqSlots,d.prefiller->aI8,d.prefiller->aMeta,d.prefiller->mid});
                                        d.prefiller->barrier(e);
                                    }
                                    if (dn) {
                                        uint32_t mkpMid[3]={M*10u,640u,M*10u};
                                        d.prefiller->dispatch1D(e,"pf_rht64_act_f32",M*10u,256,{d.prefiller->mid,d.prefiller->moeMidI8,d.prefiller->moeMidMeta},mkpMid,12);
                                        d.prefiller->barrier(e);
                                        d.prefiller->dispatch1D(e,"pf_pc_expert_down_par",(80u*2560u)/4u,128,
                                            {wDn,scDn,d.prefiller->uniqIds,d.prefiller->uniqMask,d.prefiller->uniqSlots,d.prefiller->uniqProbs,d.prefiller->moeMidI8,d.prefiller->moeMidMeta,d.prefiller->downPart});
                                        d.prefiller->barrier(e);
                                        d.prefiller->dispatch1D(e,"pf_expert_down_reduce",(M*2560u+255u)/256u,256,
                                            {d.prefiller->downPart,d.prefiller->uniqMask,d.prefiller->numUniq,d.prefiller->sharedGate,d.prefiller->moe,d.prefiller->h,d.prefiller->inj},&M,4);
                                        d.prefiller->barrier(e);
                                    }
                                    continue;
                                }
                                Ref wUp=d.weights.refs.at(ep+"gate_up_proj");
                                Ref sbUp=d.weights.refs.at(ep+"gate_up_proj.__sb");
                                Ref wDn=d.weights.refs.at(ep+"down_proj");
                                Ref sbDn=d.weights.refs.at(ep+"down_proj.__sb");
                                std::string nUp = l->expFp16[0] ? "pf_expert_up_grp8half" : "pf_expert_up_grp8bfloat";
                                std::string nDn = l->expFp16[1] ? "pf_expert_down_par8half" : "pf_expert_down_par8bfloat";
                                if (up) {
                                    d.prefiller->dispatch1D(e,nUp.c_str(),(80u*640u)/4u,128,
                                        {wUp,sbUp,d.prefiller->uniqIds,d.prefiller->uniqMask,d.prefiller->uniqSlots,d.prefiller->x,d.prefiller->mid});
                                    d.prefiller->barrier(e);
                                }
                                if (dn) {
                                    d.prefiller->dispatch1D(e,nDn.c_str(),(80u*2560u)/4u,128,
                                        {wDn,sbDn,d.prefiller->uniqIds,d.prefiller->uniqMask,d.prefiller->uniqSlots,d.prefiller->uniqProbs,d.prefiller->mid,d.prefiller->downPart});
                                    d.prefiller->barrier(e);
                                    d.prefiller->dispatch1D(e,"pf_expert_down_reduce",(M*2560u+255u)/256u,256,
                                        {d.prefiller->downPart,d.prefiller->uniqMask,d.prefiller->numUniq,d.prefiller->sharedGate,d.prefiller->moe,d.prefiller->h,d.prefiller->inj},&M,4);
                                    d.prefiller->barrier(e);
                                }
                            }
                            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            sum+=(cb.GPUEndTime-cb.GPUStartTime)*1e6;
                        }
                    }
                    return sum/10.0;
                };
                double upUs=timeExperts(true,false), dnUs=timeExperts(false,true);
                unsigned nu = static_cast<uint32_t*>(d.prefiller->numUniq.contents)[0];
                std::cout<<"vprof M=8 layers="<<depth<<" (last layer numUniq="<<nu<<"):\n"
                         <<"  TOTAL M=8 GPU    = "<<totUs/10.0<<" us  (56L extrap: "<<(totUs/10.0)*56/depth/1e3<<" ms)\n"
                         <<"  expert_up_grp    = "<<upUs<<" us  (56L extrap: "<<upUs*56/depth/1e3<<" ms)\n"
                         <<"  expert_down_grp  = "<<dnUs<<" us  (56L extrap: "<<dnUs*56/depth/1e3<<" ms)\n"
                         <<"  dense+attn+other = "<<(totUs/10.0 - upUs - dnUs)<<" us  (56L extrap: "<<(totUs/10.0 - upUs - dnUs)*56/depth/1e3<<" ms)\n";
                auto timeParts=[&](){
                    double hy=0, ap=0, dc=0, md=0;
                    for (int r=0;r<5;++r) {
                        unsigned M=8, Mpad=16;
                        auto run=[&](auto fn){
                            @autoreleasepool {
                                auto cb=[d.gpu.queue commandBuffer];
                                auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                                fn(e);
                                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                return (cb.GPUEndTime-cb.GPUStartTime)*1e6;
                            }
                        };
                        hy+=run([&](Encoder e){ for(auto &l:d.layers){ d.prefiller->hyper(e,*l,"attn_hyper_connection.",M,Mpad); d.prefiller->hyper(e,*l,"mlp_hyper_connection.",M,Mpad); }});
                        ap+=run([&](Encoder e){ for(auto &l:d.layers){
                            int q8=l->q8Mode;
                            d.prefiller->prepAct(e,d.prefiller->x,M,2560,Mpad,q8,true);
                            if (l->global) {
                                int q8kv = (q8==1||q8==3) ? q8 : 0;
                                d.prefiller->gemm(e,l->prefix+"self_attn.q_proj.weight",M,12288,2560,Mpad,d.prefiller->x,d.prefiller->qg,q8);
                                d.prefiller->gemm(e,l->prefix+"self_attn.k_proj.weight",M,512,2560,Mpad,d.prefiller->x,d.prefiller->k,q8kv);
                                d.prefiller->gemm(e,l->prefix+"self_attn.v_proj.weight",M,512,2560,Mpad,d.prefiller->x,d.prefiller->v,q8kv);
                                d.prefiller->barrier(e);
                                d.prefiller->prepAct(e,d.prefiller->recurrent,M,6144,Mpad,q8,q8==0);
                                d.prefiller->gemm(e,l->prefix+"self_attn.o_proj.weight",M,2560,6144,Mpad,d.prefiller->recurrent,d.prefiller->attn,q8,true);
                            } else {
                                auto p=l->prefix+"linear_attn.";
                                d.prefiller->gemm(e,p+"in_proj_qkv.weight",M,10240,2560,Mpad,d.prefiller->x,d.prefiller->qkv,q8);
                                d.prefiller->gemm(e,p+"in_proj_z.weight",M,6144,2560,Mpad,d.prefiller->x,d.prefiller->z,q8);
                                d.prefiller->gemm(e,p+"in_proj_a.weight",M,48,2560,Mpad,d.prefiller->x,d.prefiller->a,0);
                                d.prefiller->gemm(e,p+"in_proj_b.weight",M,48,2560,Mpad,d.prefiller->x,d.prefiller->b,0);
                                d.prefiller->barrier(e);
                                d.prefiller->prepAct(e,d.prefiller->recurrent,M,6144,Mpad,q8,q8==0);
                                d.prefiller->gemm(e,p+"out_proj.weight",M,2560,6144,Mpad,d.prefiller->recurrent,d.prefiller->attn,q8,true);
                            }
                            d.prefiller->barrier(e);
                        }});
                        dc+=run([&](Encoder e){ for(auto &l:d.layers){
                            if (!l->global) {
                                auto p=l->prefix+"linear_attn.";
                                d.prefiller->dispatch1D(e,"pf_conv",(10240u+255u)/256u,256,{d.prefiller->qkv,d.prefiller->qkv,l->history,d.weights.refs.at(p+"conv1d.weight")},&M,4);
                                d.prefiller->barrier(e);
                                d.prefiller->dispatch1D(e,"pf_delta_prep",(M*32u+7u)/8u,256,{d.prefiller->qkv,d.prefiller->a,d.prefiller->b,d.weights.refs.at(p+"A_log"),d.weights.refs.at(p+"dt_bias")},&M,4);
                                d.prefiller->barrier(e);
                                d.prefiller->dispatch1D(e,"pf_delta",1536u/8u,256,{d.prefiller->qkv,d.prefiller->a,d.prefiller->b,l->state,d.prefiller->recurrent},&M,4);
                                d.prefiller->barrier(e);
                            }
                        }});
                        md+=run([&](Encoder e){ for(auto &l:d.layers){
                            int q8=l->q8Mode;
                            d.prefiller->prepAct(e,d.prefiller->x,M,2560,Mpad,q8,true);
                            d.prefiller->gemm(e,l->prefix+"mlp.gate.weight",M,512,2560,Mpad,d.prefiller->x,d.prefiller->logits,0);
                            d.prefiller->gemm(e,l->prefix+"mlp.shared_expert_gate.weight",M,1,2560,Mpad,d.prefiller->x,d.prefiller->sharedGate,0);
                            d.prefiller->gemm(e,l->prefix+"mlp.shared_expert.gate_proj.weight",M,640,2560,Mpad,d.prefiller->x,d.prefiller->gate,q8);
                            d.prefiller->gemm(e,l->prefix+"mlp.shared_expert.up_proj.weight",M,640,2560,Mpad,d.prefiller->x,d.prefiller->up,q8);
                            d.prefiller->barrier(e);
                            d.prefiller->prepAct(e,d.prefiller->gate,M,640,Mpad,q8,q8==0);
                            d.prefiller->gemm(e,l->prefix+"mlp.shared_expert.down_proj.weight",M,2560,640,Mpad,d.prefiller->gate,d.prefiller->moe,q8,true);
                            d.prefiller->barrier(e);
                        }});
                        double gatt=0, misc=0;
                        gatt=run([&](Encoder e){ uint32_t pm[2]={0,M}; for(auto &l:d.layers) if(l->global){
                            d.prefiller->dispatch1D(e,"pf_global_qk",(M*26u+7u)/8u,256,{d.prefiller->qg,d.prefiller->k,d.prefiller->v,d.weights.refs.at(l->prefix+"self_attn.q_norm.weight"),d.weights.refs.at(l->prefix+"self_attn.k_norm.weight"),l->keys,l->values,d.prefiller->qBf16,d.prefiller->kBf16,d.prefiller->vBf16},pm,8);
                            d.prefiller->dispatch1D(e,"pf_indexer_k",1,32,{d.prefiller->idxQk,d.weights.refs.at(l->prefix+"self_attn.indexer.k_layernorm.weight"),l->idxRaw,l->idxBlocks},pm,8);
                            d.prefiller->barrier(e);
                            d.prefiller->dispatch1D(e,"pf_global_attn",24u*M,256,{d.prefiller->qg,l->keys,l->values,d.prefiller->recurrent},pm,8);
                            d.prefiller->barrier(e);
                        }});
                        misc=run([&](Encoder e){ for(auto &l:d.layers){
                            d.prefiller->dispatch1D(e,"pf_inject",(M*10240u+255u)/256u,256,{d.prefiller->h,d.prefiller->attn,d.prefiller->inj},&M,4); d.prefiller->barrier(e);
                            d.prefiller->dispatch1D(e,"pf_route",M,32,{d.prefiller->logits,d.prefiller->ids,d.prefiller->probs},&M,4);
                            uint32_t ng=M*640u; d.prefiller->dispatch1D(e,"pf_swiglu",(ng+255u)/256u,256,{d.prefiller->gate,d.prefiller->up},&ng,4); d.prefiller->barrier(e);
                            d.prefiller->dispatch1D(e,"pf_moe_group",1,256,{d.prefiller->ids,d.prefiller->probs,d.prefiller->uniqIds,d.prefiller->uniqMask,d.prefiller->uniqSlots,d.prefiller->uniqProbs,d.prefiller->numUniq},&M,4); d.prefiller->barrier(e);
                            if(!l->global){ d.prefiller->dispatch1D(e,"pf_gated_norm",(M*48u+7u)/8u,256,{d.prefiller->recurrent,d.prefiller->z,d.weights.refs.at(l->prefix+"linear_attn.norm.weight")},&M,4); d.prefiller->barrier(e); }
                        }});
                        if (r==4) std::cout<<"  [56L extra] global_attn="<<gatt*56.0/depth/1e3<<"ms  misc(inj+rt+sw+grp+gn)="<<misc*56.0/depth/1e3<<"ms\n";
                    }
                    double s=56.0/depth/5.0/1e3;
                    std::cout<<"  [56L extrap] hyper="<<hy*s<<"ms  attn_proj="<<ap*s<<"ms  delta+conv="<<dc*s<<"ms  moe_dense="<<md*s<<"ms\n";
                };
                timeParts();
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
            Decoder d(argv[1],depth,ctx,q8Dense,mode=="generate" ? drafterPath : nullptr);
            if (full) {
                bool isLogits = (mode=="logits");
                auto pfT0=std::chrono::steady_clock::now();
                d.prompt(tokens,isLogits ? Decoder::HeadMode::Logits : Decoder::HeadMode::Argmax);
                double pfMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-pfT0).count();
                if (!isLogits) std::cerr<<"[agnes_metal] prefill="<<tokens.size()<<" tok wall="<<pfMs<<"ms ("<<(1e3*tokens.size()/pfMs)<<" tok/s)"
                    <<" | GPU="<<(d.lastPfGpuUs/1e3)<<"ms ("<<(1e6*tokens.size()/d.lastPfGpuUs)<<" tok/s)"
                    <<" ngram_io="<<(d.lastPfNgramUs/1e3)<<"ms\n";
                if (isLogits) {
                    d.writeVector(d.scores);
                } else if (d.drafter) {
                    d.generateSpeculative(limit, [&](unsigned id){ std::cout<<id<<std::endl; }, true);
                } else {
                    double genGpuUs=0, genNgUs=0, genEncUs=0, genWaitUs=0, genWallUs=0;
                    unsigned genSteps=0;
                    auto genT0=std::chrono::steady_clock::now();
                    for (unsigned i=0;i<limit;++i) {
                        unsigned id=d.argmaxToken();
                        std::cout<<id<<std::endl;
                        if (id==248044 || id==248046 || i+1==limit) break;
                        genGpuUs+=d.step(id,Decoder::HeadMode::Argmax);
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
                }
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
