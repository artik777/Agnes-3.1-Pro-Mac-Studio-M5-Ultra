#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace agnes {
using namespace std::string_literals;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;

inline void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Ref {
    Buffer buf = nil;
    NSUInteger off = 0;
    Ref() = default;
    Ref(Buffer b, NSUInteger o = 0) : buf(b), off(o) {}
    explicit operator bool() const { return buf != nil; }
};

// Compile static bindings once. The only varying scalar arguments are
// token id, position and visible KV length; no weight lookup in the hot path.
enum class Param { None, Fixed, Position, Count, ScoreCount, RowsWidth, BlockScore, BlockTopK, BlockBarrier };
struct Dispatch {
    std::string label;
    Pipeline pipeline;
    std::array<Buffer,12> buffers{};
    std::array<NSUInteger,12> offsets{};
    unsigned n, groups, threads;
    std::array<unsigned,2> value{};
    Param param;
    bool barrier;

    void encode(Encoder e,unsigned pos,Pipeline *last=nullptr) const {
        unsigned nb = (pos + 1u) >> 2;
        if (param==Param::BlockBarrier) {
            if (nb > 512u) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return;
        }
        if (barrier) {
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return;
        }
        if ((param==Param::BlockScore || param==Param::BlockTopK) && nb <= 512u) return;
        if (!last || *last!=pipeline) {
            [e setComputePipelineState:pipeline];
            if (last) *last=pipeline;
        }
        [e setBuffers:buffers.data() offsets:offsets.data() withRange:NSMakeRange(0,n)];
        unsigned total=groups;
        if (param==Param::RowsWidth) {
            [e setBytes:value.data() length:8 atIndex:n];
        } else if (param==Param::BlockScore) {
            total=(nb+7u)/8u;
            [e setBytes:&nb length:4 atIndex:n];
        } else if (param==Param::BlockTopK) {
            total=1u;
            [e setBytes:&nb length:4 atIndex:n];
        } else if (param!=Param::None) {
            unsigned scalar=param==Param::Fixed ? value[0] : (param==Param::Position ? pos : pos+1);
            if (param==Param::ScoreCount) total*=scalar;
            [e setBytes:&scalar length:4 atIndex:n];
        }
        [e dispatchThreadgroups:MTLSizeMake(total,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    }
};
using Program = std::vector<Dispatch>;

struct Metal {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    std::map<std::string, Pipeline> pipelines;

    Program program;
    explicit Metal(NSString *shader = @"shaders/decode.metal") {
        require(queue != nil, "Metal device unavailable");
        loadLibrary(shader);
    }
    void loadLibrary(NSString *shader) {
        NSError *err = nil;
        NSString *source = [NSString stringWithContentsOfFile:shader encoding:NSUTF8StringEncoding error:&err];
        require(source != nil, "Missing shader: "s+shader.UTF8String);
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:opts error:&err];
        if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
        if (!library) library = lib;
        for (NSString *name in lib.functionNames) {
            auto fn = [lib newFunctionWithName:name];
            Pipeline p = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!p) throw std::runtime_error(err.localizedDescription.UTF8String);
            require(p.threadExecutionWidth == 32, "Expected 32-lane SIMD groups");
            pipelines[name.UTF8String] = p;
        }
    }

    Buffer floats(size_t n) {
        Buffer b = [device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
        require(b != nil, "allocation failed");
        return b;
    }

    void run(Encoder enc, const char *name, unsigned groups,
             std::initializer_list<Ref> args, const unsigned *scalar = nullptr, Param param=Param::None) {
        Dispatch d{};
        d.pipeline=pipelines.at(name);
        d.groups=groups;
        d.threads=32;
        d.param=scalar ? Param::Fixed : param;
        d.value[0]=scalar ? *scalar : 0;
        require(args.size()<=d.buffers.size(),"Too many Metal arguments");
        for (Ref r:args) { d.buffers[d.n]=r.buf; d.offsets[d.n++]=r.off; }
        if (enc) d.encode(enc,0);
        else program.push_back(d);
    }
    void dispatch(const char *name, unsigned groups, unsigned threads,
                  std::initializer_list<Ref> args, Param param=Param::None,
                  unsigned v0=0, unsigned v1=0) {
        Dispatch d{};
        d.label=name;
        d.pipeline=pipelines.at(name);
        d.groups=groups;
        d.threads=threads;
        d.param=param;
        d.value={v0,v1};
        require(args.size()<=d.buffers.size(),"Too many Metal arguments");
        for (Ref r:args) { d.buffers[d.n]=r.buf; d.offsets[d.n++]=r.off; }
        program.push_back(d);
    }
    void barrier(bool sparseOnly=false) {
        Dispatch d{};
        d.label=sparseOnly ? "sparse_barrier" : "barrier";
        d.param=sparseOnly ? Param::BlockBarrier : Param::None;
        d.barrier=true;
        program.push_back(d);
    }
    void replayRange(Encoder enc,unsigned pos,size_t start,size_t end) const {
        Pipeline last=nil;
        for (size_t j=start;j<end;++j) program[j].encode(enc,pos,&last);
    }
    void replay(Encoder enc,unsigned pos,size_t count) const {
        replayRange(enc,pos,0,count);
    }
};

// Read safetensors headers without mapping all 204 GiB into page cache.
// GPU tensors stream straight into MTLBuffer via pread + F_NOCACHE; only
// file-backed views (N-gram table) are mmap'd lazily on demand.
struct Weights {
    struct Entry { std::string path; NSDictionary *desc; size_t base; size_t fileSize; };
    struct Span { std::string path; size_t offset; size_t length; };
    Metal &gpu;
    std::map<std::string, Entry> index;
    std::map<std::string, Ref> refs;
    std::map<std::string, std::pair<Ref, Ref>> q8Refs;
    std::map<std::string, NSData *> mapped;
    std::vector<Buffer> slabs;
    struct Pool { Buffer slab = nil; size_t used = 0, cap = 0, chunk; };
    Pool densePool{nil, 0, 0, 2ull << 30}, expertPool{nil, 0, 0, 8ull << 30};
    size_t totalBytes = 0;
    Buffer stageBuf = nil;

    Ref allocSlab(size_t bytes) {
        size_t aligned = (bytes + 255ull) & ~255ull;
        if (aligned >= (512ull << 20)) {
            // Large expert tensors (>= 512 MiB): exact allocation avoids multi-GiB slab fragmentation!
            require(totalBytes + aligned <= (196ull << 30), "Safety cap: GPU allocation would exceed 196 GiB (swap protection)");
            Buffer b = [gpu.device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
            require(b != nil, "Cannot allocate expert buffer");
            if (gpu.pipelines.contains("touch_slab")) {
                @autoreleasepool {
                    uint32_t pages = uint32_t((aligned + 16383ull) >> 14);
                    auto cb = [gpu.queue commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    [e setComputePipelineState:gpu.pipelines.at("touch_slab")];
                    [e setBuffer:b offset:0 atIndex:0];
                    [e setBytes:&pages length:4 atIndex:1];
                    [e dispatchThreadgroups:MTLSizeMake((pages + 255u) / 256u, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
            }
            slabs.push_back(b);
            totalBytes += aligned;
            return {b, 0};
        }
        Pool &pool = aligned >= (256ull << 20) ? expertPool : densePool;
        if (!pool.slab || pool.used + aligned > pool.cap) {
            size_t cap = std::max(aligned, pool.chunk);
            if (totalBytes + cap > (196ull << 30)) cap = aligned;
            require(totalBytes + cap <= (196ull << 30), "Safety cap: GPU allocation would exceed 196 GiB (swap protection)");
            pool.slab = [gpu.device newBufferWithLength:cap options:MTLResourceStorageModeShared];
            require(pool.slab != nil, "Cannot allocate weight slab");
            // Stripe 16 KiB pages across both M5 Ultra dies via 80-core GPU before CPU pread().
            if (gpu.pipelines.contains("touch_slab")) {
                @autoreleasepool {
                    uint32_t pages = uint32_t((cap + 16383ull) >> 14);
                    auto cb = [gpu.queue commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    [e setComputePipelineState:gpu.pipelines.at("touch_slab")];
                    [e setBuffer:pool.slab offset:0 atIndex:0];
                    [e setBytes:&pages length:4 atIndex:1];
                    [e dispatchThreadgroups:MTLSizeMake((pages + 255u) / 256u, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
            slabs.push_back(pool.slab);
            totalBytes += cap;
            pool.used = 0;
            pool.cap = cap;
        }
        Ref r{pool.slab, NSUInteger(pool.used)};
        pool.used += aligned;
        return r;
    }
    static void readSpan(const Span &s, uint8_t *dst) {
        int fd = open(s.path.c_str(), O_RDONLY);
        require(fd >= 0, "Cannot open shard: " + s.path);
        fcntl(fd, F_NOCACHE, 1);
        size_t got = 0;
        while (got < s.length) {
            size_t chunk = std::min(s.length - got, size_t(64u << 20));
            ssize_t r = pread(fd, dst + got, chunk, off_t(s.offset + got));
            require(r > 0, "Short tensor read: " + s.path);
            got += size_t(r);
        }
        close(fd);
    }

    explicit Weights(Metal &m) : gpu(m) {}
    void add(NSString *path) {
        std::string p = path.UTF8String;
        int fd = open(p.c_str(), O_RDONLY);
        require(fd >= 0, "Missing shard: "s + p);
        off_t fsz = lseek(fd, 0, SEEK_END);
        require(fsz >= 8, "Empty shard: "s + p);
        uint64_t n = 0;
        require(pread(fd, &n, 8, 0) == 8 && n <= uint64_t(fsz - 8) && n <= (64u << 20), "Bad safetensors header: "s + p);
        std::vector<char> raw(n);
        size_t got = 0;
        while (got < n) {
            ssize_t r = pread(fd, raw.data() + got, n - got, off_t(8 + got));
            require(r > 0, "Short header read: "s + p);
            got += size_t(r);
        }
        close(fd);
        NSData *header = [NSData dataWithBytesNoCopy:raw.data() length:n freeWhenDone:NO];
        NSDictionary *items = [NSJSONSerialization JSONObjectWithData:header options:0 error:nil];
        require([items isKindOfClass:NSDictionary.class], "Bad safetensors JSON: "s + p);
        for (NSString *key in items) {
            if ([key isEqualToString:@"__metadata__"]) continue;
            require(index.emplace(key.UTF8String, Entry{p, items[key], 8 + size_t(n), size_t(fsz)}).second, "Duplicate tensor");
        }
    }
    NSString *dtypeOf(const std::string &name) const {
        require(index.contains(name), "Missing tensor: " + name);
        return index.at(name).desc[@"dtype"];
    }
    Span locate(const std::string &name, NSArray *shape, NSString *type) {
        require(index.contains(name), "Missing tensor: " + name);
        const auto &[path, d, base, fsz] = index.at(name);
        require([d[@"dtype"] isEqual:type] && [d[@"shape"] isEqual:shape], "Wrong tensor layout: " + name);
        size_t bytes = [type isEqual:@"I64"] ? 8 : ([type isEqual:@"U32"] ? 4 : 2);
        for (NSNumber *v in shape) bytes *= v.unsignedLongLongValue;
        NSArray *off = d[@"data_offsets"];
        require(off.count == 2, "Missing offsets: " + name);
        size_t lo = [off[0] unsignedLongLongValue], hi = [off[1] unsignedLongLongValue];
        require(lo <= hi && hi - lo == bytes && hi <= fsz - base, "Invalid extent: " + name);
        return {path, base + lo, bytes};
    }
    struct View { const uint8_t *ptr; size_t length; };
    View view(const std::string &name, NSArray *shape, NSString *type) {
        auto s = locate(name, shape, type);
        auto it = mapped.find(s.path);
        if (it == mapped.end()) {
            NSData *file = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:s.path.c_str()]
                                                  options:NSDataReadingMappedAlways error:nil];
            require(file != nil, "Cannot map shard: " + s.path);
            it = mapped.emplace(s.path, file).first;
        }
        return {static_cast<const uint8_t *>(it->second.bytes) + s.offset, s.length};
    }
    Ref getRef(const std::string &name, NSArray *shape, NSString *type = @"BF16") {
        auto s = locate(name, shape, type);
        if (auto it = refs.find(name); it != refs.end()) return it->second;
        Ref r = allocSlab(s.length);
        readSpan(s, static_cast<uint8_t *>(r.buf.contents) + r.off);
        refs.emplace(name, r);
        return r;
    }
    // Keep Buffer-returning get() for standalone benches/tests.
    Buffer get(const std::string &name, NSArray *shape, NSString *type = @"BF16") {
        auto s = locate(name, shape, type);
        if (auto it = refs.find(name); it != refs.end() && it->second.off == 0) return it->second.buf;
        require(totalBytes + s.length <= (180ull << 30), "Safety cap: GPU allocation would exceed 180 GiB");
        Buffer b = [gpu.device newBufferWithLength:s.length options:MTLResourceStorageModeShared];
        require(b != nil, "Cannot allocate: " + name);
        readSpan(s, static_cast<uint8_t *>(b.contents));
        totalBytes += s.length;
        slabs.push_back(b);
        refs.emplace(name, Ref{b, 0});
        return b;
    }
    // On-load GPU BF16 -> Q8 G64 quantization with interleaved half2 {scale, bias}.
    std::pair<Ref, Ref> getQ8(const std::string &name, unsigned rows, unsigned width) {
        if (auto it = q8Refs.find(name); it != q8Refs.end()) return it->second;
        auto s = locate(name, @[@(rows), @(width)], @"BF16");
        require(width % 64u == 0, "Q8 width must be multiple of 64: " + name);
        if (!stageBuf || stageBuf.length < s.length) {
            stageBuf = [gpu.device newBufferWithLength:s.length options:MTLResourceStorageModeShared];
            require(stageBuf != nil, "Cannot allocate Q8 staging buffer");
        }
        readSpan(s, static_cast<uint8_t *>(stageBuf.contents));
        size_t elems = size_t(rows) * width;
        size_t groups = elems / 64u;
        Ref q = allocSlab(elems);
        Ref sb = allocSlab(groups * 4u);
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:gpu.pipelines.at("quantize_bf16_q8")];
            [e setBuffer:stageBuf offset:0 atIndex:0];
            [e setBuffer:q.buf offset:q.off atIndex:1];
            [e setBuffer:sb.buf offset:sb.off atIndex:2];
            uint32_t rg[2] = {rows, width / 64u};
            [e setBytes:rg length:8 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((uint32_t(groups) + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require(!cb.error, "GPU Q8 quantization failed: " + name);
        }
        auto pair = std::make_pair(q, sb);
        q8Refs.emplace(name, pair);
        return pair;
    }
    // On-load GPU BF16 -> RHT-64 Per-Channel signed int8_t + float scale[N] (224 TOPS NAX & 1,170 GB/s decode!).
    std::pair<Ref, Ref> getPC(const std::string &name, unsigned rows, unsigned width) {
        if (auto it = q8Refs.find(name); it != q8Refs.end()) return it->second;
        auto s = locate(name, @[@(rows), @(width)], @"BF16");
        require(width % 64u == 0, "RHT-64 width must be multiple of 64: " + name);
        if (!stageBuf || stageBuf.length < s.length) {
            stageBuf = [gpu.device newBufferWithLength:s.length options:MTLResourceStorageModeShared];
            require(stageBuf != nil, "Cannot allocate PC staging buffer");
        }
        readSpan(s, static_cast<uint8_t *>(stageBuf.contents));
        size_t elems = size_t(rows) * width;
        Ref q = allocSlab(elems);
        Ref sc = allocSlab(size_t(rows) * 4u);
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:gpu.pipelines.at("quantize_bf16_rht64_pc")];
            [e setBuffer:stageBuf offset:0 atIndex:0];
            [e setBuffer:q.buf offset:q.off atIndex:1];
            [e setBuffer:sc.buf offset:sc.off atIndex:2];
            uint32_t rw[2] = {rows, width};
            [e setBytes:rw length:8 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require(!cb.error, "GPU RHT-64 PC quantization failed: " + name);
        }
        auto pair = std::make_pair(q, sc);
        q8Refs.emplace(name, pair);
        return pair;
    }
    // Load Q8 expert tensor into slab and flip uint8 -> signed int8 in-place for Metal 4 NAX!
    Ref getExpertW(const std::string &name, NSArray *shape, unsigned bits) {
        if (auto it = refs.find(name); it != refs.end()) return it->second;
        auto s = locate(name, shape, @"U32");
        Ref r = allocSlab(s.length);
        readSpan(s, static_cast<uint8_t *>(r.buf.contents) + r.off);
        if (bits == 8u) {
            @autoreleasepool {
                auto cb = [gpu.queue commandBuffer];
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:gpu.pipelines.at("flip_u8_to_s8")];
                [e setBuffer:r.buf offset:r.off atIndex:0];
                uint32_t nu = uint32_t(s.length / 4u);
                [e setBytes:&nu length:4 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake((nu + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                require(!cb.error, "GPU flip_u8_to_s8 failed: " + name);
            }
        }
        refs.emplace(name, r);
        return r;
    }
    // On-load BF16 expert tensor -> RHT-64 Per-Channel signed int8 + float scale (for --q8-dense 3 on E8-N8-PRO!).
    std::pair<Ref, Ref> getExpertPCFromBF16(const std::string &prefix, unsigned rows, unsigned width) {
        std::string key = prefix + ".__pc";
        if (auto it = q8Refs.find(key); it != q8Refs.end()) return it->second;
        auto s = locate(prefix, @[@512, @(rows), @(width)], @"BF16");
        uint32_t totalRows = 512u * rows;
        Ref outQ = allocSlab(size_t(totalRows) * width);
        Ref outSc = allocSlab(size_t(totalRows) * 4u);
        // Chunk by 64 experts (~400 MB staging) to avoid huge staging spike!
        constexpr unsigned chunkE = 64u;
        size_t chunkBytes = size_t(chunkE) * rows * width * 2u;
        if (!stageBuf || stageBuf.length < chunkBytes) {
            stageBuf = [gpu.device newBufferWithLength:chunkBytes options:MTLResourceStorageModeShared];
            require(stageBuf != nil, "Cannot allocate BF16 expert PC staging buffer");
        }
        auto *stg = static_cast<uint8_t *>(stageBuf.contents);
        for (unsigned e0 = 0; e0 < 512u; e0 += chunkE) {
            Span cs{s.path, s.offset + size_t(e0) * rows * width * 2u, chunkBytes};
            readSpan(cs, stg);
            @autoreleasepool {
                auto cb = [gpu.queue commandBuffer];
                auto e = [cb computeCommandEncoder];
                uint32_t rg[2] = {chunkE * rows, width / 64u};
                [e setComputePipelineState:gpu.pipelines.at("quantize_bf16_rht64_pc")];
                [e setBuffer:stageBuf offset:0 atIndex:0];
                [e setBuffer:outQ.buf offset:outQ.off + size_t(e0) * rows * width atIndex:1];
                [e setBuffer:outSc.buf offset:outSc.off + size_t(e0) * rows * 4u atIndex:2];
                [e setBytes:rg length:8 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(chunkE * rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                require(!cb.error, "GPU quantize_bf16_rht64_pc failed on expert: " + prefix);
            }
        }
        auto pair = std::make_pair(outQ, outSc);
        q8Refs.emplace(key, pair);
        return pair;
    }
    // Repack Q8 expert G64 (w + sb) IN-PLACE into RHT-64 Per-Channel signed int8 + float scale[512*rows] (saves 8.8 GiB!).
    std::pair<Ref, Ref> getExpertPC(const std::string &prefix, unsigned rows, unsigned width, bool fp16) {
        std::string key = prefix + ".__pc";
        if (auto it = q8Refs.find(key); it != q8Refs.end()) return it->second;
        Ref w = getExpertW(prefix, @[@512, @(rows), @(width / 4u)], 8u);
        NSArray *shape = @[@512, @(rows), @(width / 64u)];
        NSString *dtype = fp16 ? @"F16" : @"BF16";
        auto ss = locate(prefix + ".scales", shape, dtype);
        auto sb = locate(prefix + ".biases", shape, dtype);
        size_t need = ss.length * 4u; // staging: ss + sb + temp interleaved sb (freed after load!)
        if (!stageBuf || stageBuf.length < need) {
            stageBuf = [gpu.device newBufferWithLength:need options:MTLResourceStorageModeShared];
            require(stageBuf != nil, "Cannot allocate expert PC staging buffer");
        }
        auto *stg = static_cast<uint8_t *>(stageBuf.contents);
        readSpan(ss, stg);
        readSpan(sb, stg + ss.length);
        Ref outSc = allocSlab(size_t(512u) * rows * 4u);
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            uint32_t nm[2] = {uint32_t(ss.length / 2u), fp16 ? 2u : 1u};
            [e setComputePipelineState:gpu.pipelines.at("interleave_sb")];
            [e setBuffer:stageBuf offset:0 atIndex:0];
            [e setBuffer:stageBuf offset:ss.length atIndex:1];
            [e setBuffer:stageBuf offset:ss.length * 2u atIndex:2];
            [e setBytes:nm length:8 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((nm[0] + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t rg[2] = {512u * rows, width / 64u};
            [e setComputePipelineState:gpu.pipelines.at(fp16 ? "repack_expert_rht64_pchalf" : "repack_expert_rht64_pcbfloat")];
            [e setBuffer:w.buf offset:w.off atIndex:0];
            [e setBuffer:stageBuf offset:ss.length * 2u atIndex:1];
            [e setBuffer:outSc.buf offset:outSc.off atIndex:2];
            [e setBytes:rg length:8 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(512u * rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require(!cb.error, "GPU repack_expert_rht64_pc failed: " + prefix);
        }
        auto pair = std::make_pair(w, outSc);
        q8Refs.emplace(key, pair);
        return pair;
    }
    // Interleave expert .scales and .biases into one coalesced 32-bit-per-group buffer on load.
    // For Q8 (centerMode 1=BF16, 2=F16), centers bias += 128*scale to match signed int8 weights!
    Ref getInterleavedSB(const std::string &prefix, NSArray *shape, NSString *dtype, unsigned centerMode=0) {
        std::string key = prefix + ".__sb";
        if (auto it = refs.find(key); it != refs.end()) return it->second;
        auto ss = locate(prefix + ".scales", shape, dtype);
        auto sb = locate(prefix + ".biases", shape, dtype);
        require(ss.length == sb.length, "Scale/bias length mismatch: " + prefix);
        size_t need = ss.length * 2u;
        if (!stageBuf || stageBuf.length < need) {
            stageBuf = [gpu.device newBufferWithLength:need options:MTLResourceStorageModeShared];
            require(stageBuf != nil, "Cannot allocate SB staging buffer");
        }
        auto *stg = static_cast<uint8_t *>(stageBuf.contents);
        readSpan(ss, stg);
        readSpan(sb, stg + ss.length);
        Ref out = allocSlab(need);
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:gpu.pipelines.at("interleave_sb")];
            [e setBuffer:stageBuf offset:0 atIndex:0];
            [e setBuffer:stageBuf offset:ss.length atIndex:1];
            [e setBuffer:out.buf offset:out.off atIndex:2];
            uint32_t nm[2] = {uint32_t(ss.length / 2u), centerMode};
            [e setBytes:nm length:8 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((nm[0] + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require(!cb.error, "GPU interleave_sb failed: " + prefix);
        }
        refs.emplace(key, out);
        return out;
    }
    void releaseStaging() { stageBuf = nil; }
};
} // namespace agnes
