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

// Compile static bindings once. The only varying scalar arguments are
// token id, position and visible KV length; no weight lookup in the hot path.
enum class Param { None, Fixed, Position, Count, ScoreCount, RowsWidth, BlockScore, BlockTopK, BlockBarrier };
struct Dispatch {
    std::string label;
    Pipeline pipeline;
    std::array<Buffer,12> buffers{};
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
        static constexpr NSUInteger zeros[12]={};
        [e setBuffers:buffers.data() offsets:zeros withRange:NSMakeRange(0,n)];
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
        NSError *err = nil;
        NSString *source = [NSString stringWithContentsOfFile:shader encoding:NSUTF8StringEncoding error:&err];
        require(source != nil, "Missing shader: "s+shader.UTF8String);
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        library = [device newLibraryWithSource:source options:opts error:&err];
        if (!library) throw std::runtime_error(err.localizedDescription.UTF8String);
        for (NSString *name in library.functionNames) {
            auto fn = [library newFunctionWithName:name];
            Pipeline p = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!p) throw std::runtime_error(err.localizedDescription.UTF8String);
            require(p.threadExecutionWidth == 32, "Expected 32-lane SIMD groups");
            pipelines.emplace(name.UTF8String,p);
        }
    }

    Buffer floats(size_t n) {
        Buffer b = [device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
        require(b != nil, "allocation failed");
        return b;
    }

    void run(Encoder enc, const char *name, unsigned groups,
             std::initializer_list<Buffer> args, const unsigned *scalar = nullptr, Param param=Param::None) {
        Dispatch d{};
        d.pipeline=pipelines.at(name);
        d.groups=groups;
        d.threads=32;
        d.param=scalar ? Param::Fixed : param;
        d.value[0]=scalar ? *scalar : 0;
        require(args.size()<=d.buffers.size(),"Too many Metal arguments");
        for (Buffer b:args) d.buffers[d.n++]=b;
        if (enc) d.encode(enc,0);
        else program.push_back(d);
    }
    void dispatch(const char *name, unsigned groups, unsigned threads,
                  std::initializer_list<Buffer> args, Param param=Param::None,
                  unsigned v0=0, unsigned v1=0) {
        Dispatch d{};
        d.label=name;
        d.pipeline=pipelines.at(name);
        d.groups=groups;
        d.threads=threads;
        d.param=param;
        d.value={v0,v1};
        require(args.size()<=d.buffers.size(),"Too many Metal arguments");
        for (Buffer b:args) d.buffers[d.n++]=b;
        program.push_back(d);
    }
    void barrier(bool sparseOnly=false) {
        Dispatch d{};
        d.label=sparseOnly ? "sparse_barrier" : "barrier";
        d.param=sparseOnly ? Param::BlockBarrier : Param::None;
        d.barrier=true;
        program.push_back(d);
    }
    void replay(Encoder enc,unsigned pos,size_t count) const {
        Pipeline last=nil;
        for (size_t j=0;j<count;++j) program[j].encode(enc,pos,&last);
    }
};

// Read safetensors headers without mapping all 204 GiB into page cache.
// GPU tensors stream straight into MTLBuffer via pread + F_NOCACHE; only
// file-backed views (N-gram table) are mmap'd lazily on demand.
struct Weights {
    struct Entry { std::string path; NSDictionary *desc; size_t base; size_t fileSize; };
    Metal &gpu;
    std::map<std::string, Entry> index;
    std::map<std::string, Buffer> buffers;
    std::map<std::string, NSData *> mapped;
    size_t totalBytes = 0;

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
    struct Span { std::string path; size_t offset; size_t length; };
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
    Buffer get(const std::string &name, NSArray *shape, NSString *type = @"BF16") {
        auto s = locate(name, shape, type);
        if (auto it = buffers.find(name); it != buffers.end()) return it->second;
        // Hard safety guard well below M5 Ultra's 240 GiB wired GPU limit (never risk swap/OOM).
        require(totalBytes + s.length <= (180ull << 30), "Safety cap: GPU allocation would exceed 180 GiB");
        Buffer b = [gpu.device newBufferWithLength:s.length options:MTLResourceStorageModeShared];
        require(b != nil, "Cannot allocate: " + name);
        int fd = open(s.path.c_str(), O_RDONLY);
        require(fd >= 0, "Cannot open shard: " + s.path);
        fcntl(fd, F_NOCACHE, 1);
        auto *dst = static_cast<uint8_t *>(b.contents);
        size_t got = 0;
        while (got < s.length) {
            size_t chunk = std::min(s.length - got, size_t(64u << 20));
            ssize_t r = pread(fd, dst + got, chunk, off_t(s.offset + got));
            require(r > 0, "Short tensor read: " + name);
            got += size_t(r);
        }
        close(fd);
        totalBytes += s.length;
        buffers.emplace(name, b);
        return b;
    }
};
} // namespace agnes
