#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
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
enum class Param { None, Fixed, Position, Count, ScoreCount };
struct Dispatch {
    Pipeline pipeline;
    std::array<Buffer,8> buffers{};
    unsigned n, groups, value;
    Param param;

    void encode(Encoder e,unsigned pos,bool batch=true) const {
        [e setComputePipelineState:pipeline];
        for (unsigned i=0;i<n;++i) [e setBuffer:buffers[i] offset:0 atIndex:i];
        unsigned total=groups;
        if (param!=Param::None) {
            unsigned scalar=param==Param::Fixed ? value : (param==Param::Position ? pos : pos+1);
            if (param==Param::ScoreCount) total*=scalar;
            [e setBytes:&scalar length:4 atIndex:n];
        }
        unsigned simds=batch && total%4==0 ? 4 : 1;
        [e dispatchThreadgroups:MTLSizeMake(total/simds,1,1) threadsPerThreadgroup:MTLSizeMake(32*simds,1,1)];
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
        d.param=scalar ? Param::Fixed : param;
        d.value=scalar ? *scalar : 0;
        require(args.size()<=d.buffers.size(),"Too many Metal arguments");
        for (Buffer b:args) d.buffers[d.n++]=b;
        if (enc) d.encode(enc,0,false); // immediate kernels: one SIMD group per threadgroup
        else program.push_back(d);
    }
    void replay(Encoder enc,unsigned pos,size_t count) const {
        for (size_t j=0;j<count;++j) program[j].encode(enc,pos);
    }
};

// MLX safetensors payloads need not start on Metal's buffer alignment. Copy
// requested tensors once, not the whole shard and never dequantize on load.
struct Weights {
    struct Entry { NSData *file; NSDictionary *desc; size_t base; };
    Metal &gpu;
    std::map<std::string, Entry> index;
    std::map<std::string, Buffer> buffers;

    explicit Weights(Metal &m) : gpu(m) {}
    void add(NSString *path) {
        NSData *file = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedAlways error:nil];
        require(file.length >= 8, "Missing or empty shard: "s+path.UTF8String);
        uint64_t n;
        memcpy(&n, file.bytes, 8);
        require(n <= file.length-8 && n <= (64u<<20), "Bad safetensors header");
        NSData *header = [file subdataWithRange:NSMakeRange(8,n)];
        NSDictionary *items = [NSJSONSerialization JSONObjectWithData:header options:0 error:nil];
        require([items isKindOfClass:NSDictionary.class], "Bad safetensors JSON");
        for (NSString *key in items) {
            if ([key isEqualToString:@"__metadata__"]) continue;
            require(index.emplace(key.UTF8String,Entry{file,items[key],8+n}).second,"Duplicate tensor");
        }
    }
    struct View { const uint8_t *ptr; size_t length; };
    View view(const std::string &name, NSArray *shape, NSString *type) {
        require(index.contains(name), "Missing tensor: " + name);
        const auto &[file,d,base] = index.at(name);
        require([d[@"dtype"] isEqual:type] && [d[@"shape"] isEqual:shape], "Wrong tensor layout: " + name);
        size_t bytes = [type isEqual:@"I64"] ? 8 : ([type isEqual:@"U32"] ? 4 : 2);
        for (NSNumber *v in shape) bytes *= v.unsignedLongLongValue;
        NSArray *off = d[@"data_offsets"];
        require(off.count == 2, "Missing offsets: " + name);
        size_t lo = [off[0] unsignedLongLongValue], hi = [off[1] unsignedLongLongValue];
        require(lo <= hi && hi-lo == bytes && hi <= file.length-base, "Invalid extent: " + name);
        return {static_cast<const uint8_t*>(file.bytes)+base+lo,bytes};
    }
    Buffer get(const std::string &name, NSArray *shape, NSString *type = @"BF16") {
        auto data = view(name,shape,type);
        if (auto it=buffers.find(name); it!=buffers.end()) return it->second;
        Buffer b = [gpu.device newBufferWithBytes:data.ptr length:data.length options:MTLResourceStorageModeShared];
        require(b != nil, "Cannot allocate: " + name);
        buffers.emplace(name,b);
        return b;
    }
};
} // namespace agnes
