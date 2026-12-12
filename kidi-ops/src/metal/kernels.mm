#include "metal/kernels.h"
#include "metal/storage.h"
#include "command_batch_metal_source.h"
#include "common_metal_source.h"
#include "geometry_metal_source.h"
#include "eager_kernels_metal_source.h"
#include "mpp_kernels_metal_source.h"
#include "packed_weights_metal_source.h"
#include "quantized_linear_metal_source.h"
#include "vq_kernels_metal_source.h"
#include "ynnpack/composites/vq_linear.h"

#import <Foundation/Foundation.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>

namespace kidi::metal {
namespace {

struct KernelCache {
    std::mutex mutex;
    std::array<std::array<float, 4>, 128> vq3d;
    std::array<std::array<float, 4>, 128> vq4d;
    std::map<KernelLibrary, Result<id<MTLLibrary>>> libraries;
    struct PipelineKey {
        KernelLibrary library;
        std::string name;
        FunctionConstants constants;
    };
    struct PipelineKeyLess {
        using is_transparent = void;
        template <typename A, typename B>
        auto operator()(const A& a, const B& b) const -> bool {
            return std::tuple(a.library, std::string_view(a.name), a.constants) <
                   std::tuple(b.library, std::string_view(b.name), b.constants);
        }
    };
    struct PipelineKeyView {
        KernelLibrary library;
        std::string_view name;
        FunctionConstants constants;
    };
    std::map<PipelineKey, Result<id<MTLComputePipelineState>>, PipelineKeyLess> pipelines;

    KernelCache() {
        std::memcpy(vq3d.data(), ynn::vq3d_codebook(), sizeof(vq3d));
        std::memcpy(vq4d.data(), ynn::vq4d_codebook(), sizeof(vq4d));
    }
};

auto kernel_cache() -> KernelCache& {
    static KernelCache cache;
    return cache;
}

void append_vq_codebooks(std::ostringstream& source, const float (*vq3d)[4], const float (*vq4d)[4]) {
    source << std::fixed << std::setprecision(8);
    const auto emit = [&](const char* name, const char* signed_name, const char* half_name, const float (*table)[4]) {
        source << "constant metal::float4 " << name << "[128] = {\n";
        for (int i = 0; i < 128; ++i)
            source << "metal::float4(" << table[i][0] << "f," << table[i][1] << "f," << table[i][2] << "f,"
                   << table[i][3] << "f),";
        source << "};\n";
        source << "constant metal::float4 " << signed_name << "[256] = {\n";
        for (int i = 0; i < 256; ++i) {
            const float s = (i & 128) ? -1.0f : 1.0f;
            const auto& v = table[i & 127];
            source << "metal::float4(" << (s * v[0]) << "f," << (s * v[1]) << "f," << (s * v[2]) << "f," << (s * v[3])
                   << "f),";
        }
        source << "};\n";
        source << "constant metal::half4 " << half_name << "[256] = {\n";
        for (int i = 0; i < 256; ++i) {
            const float s = (i & 128) ? -1.0f : 1.0f;
            const auto& v = table[i & 127];
            source << "metal::half4(" << (s * v[0]) << "h," << (s * v[1]) << "h," << (s * v[2]) << "h," << (s * v[3])
                   << "h),";
        }
        source << "};\n";
    };
    emit("vq3d_lut", "vq3d_lut_s", "vq3d_lut_h", vq3d);
    emit("vq4d_lut", "vq4d_lut_s", "vq4d_lut_h", vq4d);
}

auto library_source(KernelLibrary library, const float (*vq3d)[4], const float (*vq4d)[4]) -> std::string {
    if (library == KernelLibrary::COMMAND_BATCH) return KIDI_COMMAND_BATCH_METAL_SOURCE;
    std::ostringstream source;
    source << KIDI_COMMON_METAL_SOURCE << KIDI_GEOMETRY_METAL_SOURCE;
    if (library == KernelLibrary::VQ || library == KernelLibrary::MPP) append_vq_codebooks(source, vq3d, vq4d);
    if (library == KernelLibrary::QUANTIZED || library == KernelLibrary::MPP)
        source << KIDI_PACKED_WEIGHTS_METAL_SOURCE;
    switch (library) {
        case KernelLibrary::EAGER:
            source << KIDI_EAGER_KERNELS_METAL_SOURCE;
            break;
        case KernelLibrary::QUANTIZED:
            source << KIDI_QUANTIZED_LINEAR_METAL_SOURCE;
            break;
        case KernelLibrary::VQ:
            source << KIDI_VQ_KERNELS_METAL_SOURCE;
            break;
        case KernelLibrary::MPP:
            source << KIDI_MPP_KERNELS_METAL_SOURCE;
            break;
        case KernelLibrary::COMMAND_BATCH:
            break;
    }
    return source.str();
}

auto compile_library(KernelLibrary library, const float (*vq3d)[4], const float (*vq4d)[4]) -> Result<id<MTLLibrary>> {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return std::unexpected(Error{ErrorCode::UNSUPPORTED, "no Metal device"});
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        if (library == KernelLibrary::MPP) {
            // MTLGPUFamilyMetal4 == 5002 (Apple M5+ Neural Accelerator tensor ops).
            if (![device supportsFamily:static_cast<MTLGPUFamily>(5002)])
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Metal 4 unavailable"});
            options.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) | 0);
        }
        NSError* error = nil;
        id<MTLLibrary> result =
            [device newLibraryWithSource:[NSString stringWithUTF8String:library_source(library, vq3d, vq4d).c_str()]
                                 options:options
                                   error:&error];
        if (!result) {
            constexpr std::array NAMES{"command batch", "eager", "quantized", "VQ", "Metal 4 MPP"};
            const std::string message =
                "compile " + std::string(NAMES[static_cast<std::size_t>(library)]) +
                " Metal kernels: " + (error ? error.localizedDescription.UTF8String : "unknown error");
            std::fprintf(stderr, "[kidi] %s\n", message.c_str());
            return std::unexpected(Error{ErrorCode::RUNTIME, message});
        }
        return result;
    }
}

auto library_locked(KernelCache& cache, KernelLibrary library) -> Result<id<MTLLibrary>> {
    if (const auto found = cache.libraries.find(library); found != cache.libraries.end()) return found->second;
    const auto* vq3d = reinterpret_cast<const float (*)[4]>(cache.vq3d.data());
    const auto* vq4d = reinterpret_cast<const float (*)[4]>(cache.vq4d.data());
    return cache.libraries.emplace(library, compile_library(library, vq3d, vq4d)).first->second;
}

auto compile_pipeline_locked(KernelCache& cache, KernelLibrary library, std::string_view name,
                             const FunctionConstants& constants) -> Result<id<MTLComputePipelineState>> {
    auto lib = library_locked(cache, library);
    if (!lib) return std::unexpected(std::move(lib.error()));
    @autoreleasepool {
        NSString* function_name = [[NSString alloc] initWithBytes:name.data()
                                                           length:name.size()
                                                         encoding:NSUTF8StringEncoding];
        NSError* error = nil;
        id<MTLFunction> function = nil;
        if (constants.count == 0) {
            function = [*lib newFunctionWithName:function_name];
        } else {
            MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
            for (NSUInteger i = 0; i < constants.count; ++i) {
                if (constants.bool_mask & (1u << i)) {
                    const bool flag = constants.values[i] != 0;
                    [values setConstantValue:&flag type:MTLDataTypeBool atIndex:i];
                } else {
                    [values setConstantValue:&constants.values[i] type:MTLDataTypeUInt atIndex:i];
                }
            }
            function = [*lib newFunctionWithName:function_name constantValues:values error:&error];
        }
        id<MTLComputePipelineState> pipeline =
            function ? [[*lib device] newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) {
            const std::string message = "create Metal pipeline " + std::string(name) + ": " +
                                        (error ? error.localizedDescription.UTF8String : "function not found");
            std::fprintf(stderr, "[kidi] %s\n", message.c_str());
            return std::unexpected(Error{ErrorCode::RUNTIME, message});
        }
        return pipeline;
    }
}

} // namespace

auto set_vq_codebook(std::int32_t dim, const float (*table)[4]) -> void {
    if (!table || (dim != 3 && dim != 4)) return;
    auto& cache = kernel_cache();
    std::scoped_lock lock(cache.mutex);
    auto& target = dim == 3 ? cache.vq3d : cache.vq4d;
    if (std::memcmp(target.data(), table, sizeof(target)) == 0) return;
    std::memcpy(target.data(), table, sizeof(target));
    cache.libraries.erase(KernelLibrary::VQ);
    cache.libraries.erase(KernelLibrary::MPP);
    std::erase_if(cache.pipelines, [](const auto& entry) {
        return entry.first.library == KernelLibrary::VQ || entry.first.library == KernelLibrary::MPP;
    });
}

auto kernel_library(KernelLibrary library) -> Result<id<MTLLibrary>> {
    auto& cache = kernel_cache();
    std::scoped_lock lock(cache.mutex);
    return library_locked(cache, library);
}

auto kernel_pipeline(KernelLibrary library, std::string_view name, FunctionConstants constants)
    -> Result<id<MTLComputePipelineState>> {
    auto& cache = kernel_cache();
    std::scoped_lock lock(cache.mutex);
    if (const auto found = cache.pipelines.find(KernelCache::PipelineKeyView{library, name, constants});
        found != cache.pipelines.end())
        return found->second;
    auto pipeline = compile_pipeline_locked(cache, library, name, constants);
    return cache.pipelines.emplace(KernelCache::PipelineKey{library, std::string(name), constants}, std::move(pipeline))
        .first->second;
}

auto bind_buffers(id<MTLComputeCommandEncoder> encoder, KernelBuffers buffers, NSUInteger first) -> Result<void> {
    for (const tensor::Tensor& tensor : buffers) {
        auto view = metal::buffer_view(tensor);
        if (!view) return std::unexpected(std::move(view.error()));
        [encoder setBuffer:(__bridge id<MTLBuffer>)view->handle offset:view->offset_bytes atIndex:first++];
    }
    return {};
}

} // namespace kidi::metal
