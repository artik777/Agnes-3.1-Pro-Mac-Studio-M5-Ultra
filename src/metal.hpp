#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace agnes {
using namespace std::string_literals;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;

inline void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Metal {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    std::map<std::string, Pipeline> pipelines;

    Metal() {
        require(queue != nil, "Metal device unavailable");
        NSError *err = nil;
        NSString *source = [NSString stringWithContentsOfFile:@"shaders/decode.metal"
                                encoding:NSUTF8StringEncoding error:&err];
        require(source != nil, "Run from repository root (shaders/decode.metal)");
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
             std::initializer_list<Buffer> args, const unsigned *scalar = nullptr) {
        [enc setComputePipelineState:pipelines.at(name)];
        unsigned i = 0;
        for (Buffer arg : args) [enc setBuffer:arg offset:0 atIndex:i++];
        if (scalar) [enc setBytes:scalar length:4 atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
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
    Buffer get(const std::string &name, NSArray *shape, NSString *type = @"BF16") {
        require(index.contains(name), "Missing tensor: " + name);
        const auto &[file,d,base] = index.at(name);
        require([d[@"dtype"] isEqual:type] && [d[@"shape"] isEqual:shape], "Wrong tensor layout: " + name);
        if (buffers.contains(name)) return buffers.at(name);
        size_t bytes = [type isEqual:@"U32"] ? 4 : 2;
        for (NSNumber *v in shape) bytes *= v.unsignedLongLongValue;
        NSArray *off = d[@"data_offsets"];
        require(off.count == 2, "Missing offsets: " + name);
        size_t lo = [off[0] unsignedLongLongValue], hi = [off[1] unsignedLongLongValue];
        require(lo <= hi && hi-lo == bytes && hi <= file.length-base, "Invalid extent: " + name);
        Buffer b = [gpu.device newBufferWithBytes:static_cast<const char*>(file.bytes)+base+lo
                                  length:bytes options:MTLResourceStorageModeShared];
        require(b != nil, "Cannot allocate: " + name);
        buffers.emplace(name,b);
        return b;
    }
};
} // namespace agnes
