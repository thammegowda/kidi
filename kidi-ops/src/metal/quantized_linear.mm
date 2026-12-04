#include "metal/quantized_linear.h"
#include "metal/storage.h"
#include "quantized_linear_metal_source.h"
#include "vq_kernels_metal_source.h"
#include "mpp_kernels_metal_source.h"
#include "ynnpack/composites/vq_linear.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <mutex>
#include <map>
#include <sstream>
#include <tuple>
#include <string>
#include <utility>

namespace kidi::metal {
using runtime::TensorInputs;
namespace {
using tensor::Device;
using tensor::DType;
using tensor::Tensor;

constexpr std::size_t VQ_PAIRED_EXPERT_TILE = 4;
constexpr std::size_t VQ_MPP_EXPERT_TILE = 32;

struct Pipelines {
    id<MTLDevice> device;
    id<MTLComputePipelineState> quantize;
    id<MTLComputePipelineState> linear_packed;
    id<MTLComputePipelineState> linear_tiled;
    id<MTLComputePipelineState> packed_i8w8;
    id<MTLComputePipelineState> packed_gate_up;
    id<MTLLibrary> library;
};

auto pipelines() -> Result<std::shared_ptr<Pipelines>> {
    static std::mutex mutex;
    static std::shared_ptr<Pipelines> cached;
    std::scoped_lock lock(mutex);
    if (cached) return cached;
    @autoreleasepool {
        auto result = std::make_shared<Pipelines>();
        result->device = MTLCreateSystemDefaultDevice();
        if (!result->device) return std::unexpected(Error{ErrorCode::UNSUPPORTED, "no Metal device"});
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError* error = nil;
        id<MTLLibrary> library =
            [result->device newLibraryWithSource:[NSString stringWithUTF8String:KIDI_QUANTIZED_LINEAR_METAL_SOURCE]
                                         options:options
                                           error:&error];
        if (!library)
            return std::unexpected(Error{ErrorCode::RUNTIME, "compile INT8 Metal kernels: " +
                                                                 std::string(error.localizedDescription.UTF8String)});
        result->quantize =
            [result->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"quantize_rows"]
                                                          error:&error];
        result->linear_tiled =
            [result->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"linear_a8w8_tiled"]
                                                          error:&error];
        result->linear_packed =
            [result->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"linear_a8w8_packed"]
                                                          error:&error];
        result->packed_i8w8 =
            [result->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"packed_gemm_i8w8"]
                                                          error:&error];
        result->packed_gate_up =
            [result->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"packed_gate_up_i8w8"]
                                                          error:&error];
        result->library = library;
        if (!result->quantize || !result->linear_tiled || !result->linear_packed || !result->packed_i8w8 ||
            !result->packed_gate_up)
            return std::unexpected(Error{ErrorCode::RUNTIME, "create INT8 Metal pipelines"});
        cached = result;
        return result;
    }
}
struct PackedPipelines {
    id<MTLComputePipelineState> gemv, gemv_bf16, gemv_bf16_f32;
    id<MTLComputePipelineState> gemv_i8_2col, gemv_i8_2col_bf16, gemv_i8_2col_bf16_f32;
    id<MTLComputePipelineState> gemm, gemm_bf16, gemm_bf16_f32;
};
auto packed_pipelines(std::uint32_t bits, std::uint32_t group_size, bool output_scale, bool scale_f16)
    -> Result<std::shared_ptr<PackedPipelines>> {
    static std::mutex mutex;
    static std::map<std::tuple<std::uint32_t, std::uint32_t, bool, bool>, std::shared_ptr<PackedPipelines>> cache;
    std::scoped_lock lock(mutex);
    const auto key = std::tuple{bits, group_size, output_scale, scale_f16};
    if (const auto found = cache.find(key); found != cache.end()) return found->second;
    auto shared = pipelines();
    if (!shared) return std::unexpected(std::move(shared.error()));
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&bits type:MTLDataTypeUInt atIndex:0];
    [constants setConstantValue:&group_size type:MTLDataTypeUInt atIndex:1];
    [constants setConstantValue:&output_scale type:MTLDataTypeBool atIndex:2];
    [constants setConstantValue:&scale_f16 type:MTLDataTypeBool atIndex:3];
    NSError* error = nil;
    const auto compile = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [(*shared)->library newFunctionWithName:name constantValues:constants error:&error];
        return fn ? [(*shared)->device newComputePipelineStateWithFunction:fn error:&error] : nil;
    };
    auto result = std::make_shared<PackedPipelines>();
    result->gemv = compile(@"packed_gemv");
    result->gemv_bf16 = compile(@"packed_gemv_bf16");
    result->gemv_bf16_f32 = compile(@"packed_gemv_bf16_f32");
    result->gemm = compile(@"packed_gemm");
    result->gemm_bf16 = compile(@"packed_gemm_bf16");
    result->gemm_bf16_f32 = compile(@"packed_gemm_bf16_f32");
    if (bits == 8) {
        result->gemv_i8_2col = compile(@"packed_gemv_i8_2col");
        result->gemv_i8_2col_bf16 = compile(@"packed_gemv_i8_2col_bf16");
        result->gemv_i8_2col_bf16_f32 = compile(@"packed_gemv_i8_2col_bf16_f32");
    }
    if (!result->gemv || !result->gemv_bf16 || !result->gemv_bf16_f32 || !result->gemm || !result->gemm_bf16 ||
        !result->gemm_bf16_f32 ||
        (bits == 8 && (!result->gemv_i8_2col || !result->gemv_i8_2col_bf16 || !result->gemv_i8_2col_bf16_f32)))
        return std::unexpected(Error{ErrorCode::RUNTIME, "compile packed Metal pipelines"});
    cache.emplace(key, result);
    return result;
}
auto bind(id<MTLComputeCommandEncoder> encoder, const Tensor& tensor, NSUInteger index) -> Result<void> {
    auto buffer = metal::buffer_view(tensor);
    if (!buffer) return std::unexpected(std::move(buffer.error()));
    [encoder setBuffer:(__bridge id<MTLBuffer>)buffer->handle offset:buffer->offset_bytes atIndex:index];
    return {};
}
void append_vq_codebooks(std::ostringstream& source) {
    source << "#include <metal_stdlib>\n";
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
    emit("vq3d_lut", "vq3d_lut_s", "vq3d_lut_h", ynn::vq3d_codebook());
    emit("vq4d_lut", "vq4d_lut_s", "vq4d_lut_h", ynn::vq4d_codebook());
}

auto vq_library() -> Result<id<MTLLibrary>> {
    static std::mutex mutex;
    static id<MTLLibrary> cached = nil;
    std::scoped_lock lock(mutex);
    if (cached) return cached;
    auto shared = pipelines();
    if (!shared) return std::unexpected(std::move(shared.error()));
    std::ostringstream source;
    append_vq_codebooks(source);
    source << KIDI_VQ_KERNELS_METAL_SOURCE;
    @autoreleasepool {
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError* error = nil;
        cached = [(*shared)->device newLibraryWithSource:[NSString stringWithUTF8String:source.str().c_str()]
                                                 options:options
                                                   error:&error];
        if (!cached)
            return std::unexpected(Error{
                ErrorCode::RUNTIME, "compile VQ Metal kernels: " + std::string(error.localizedDescription.UTF8String)});
        return cached;
    }
}

auto vq_pipeline(const char* kernel, std::uint32_t dim) -> Result<id<MTLComputePipelineState>> {
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::uint32_t>, id<MTLComputePipelineState>> cache;
    std::scoped_lock lock(mutex);
    const auto key = std::pair{std::string(kernel), dim};
    if (const auto found = cache.find(key); found != cache.end()) return found->second;
    auto library = vq_library();
    if (!library) return std::unexpected(std::move(library.error()));
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&dim type:MTLDataTypeUInt atIndex:0];
    NSError* error = nil;
    id<MTLFunction> function = [*library newFunctionWithName:[NSString stringWithUTF8String:kernel]
                                              constantValues:constants
                                                       error:&error];
    id<MTLComputePipelineState> pipeline =
        function ? [[*library device] newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!pipeline) return std::unexpected(Error{ErrorCode::RUNTIME, "create VQ Metal pipeline " + std::string(kernel)});
    cache.emplace(key, pipeline);
    return pipeline;
}

// Metal 4 (Apple M5+ Neural Accelerator) FP16-tile library; returns nil on pre-Metal-4 devices.
auto mpp_library() -> id<MTLLibrary> {
    static std::mutex mutex;
    static bool initialized = false;
    static id<MTLLibrary> cached = nil;
    std::scoped_lock lock(mutex);
    if (initialized) return cached;
    initialized = true;
    auto shared = pipelines();
    if (!shared) return nil;
    // MTLGPUFamilyMetal4 == 5002.
    if (![(*shared)->device supportsFamily:static_cast<MTLGPUFamily>(5002)]) return nil;
    std::ostringstream source;
    append_vq_codebooks(source);
    source << KIDI_MPP_KERNELS_METAL_SOURCE;
    @autoreleasepool {
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) | 0);
        options.mathMode = MTLMathModeSafe;
        NSError* error = nil;
        cached = [(*shared)->device newLibraryWithSource:[NSString stringWithUTF8String:source.str().c_str()]
                                                 options:options
                                                   error:&error];
        if (!cached && error)
            std::fprintf(stderr, "[kidi] Metal 4 prefill library unavailable: %s\n",
                         error.localizedDescription.UTF8String);
        return cached;
    }
}
auto mpp_pipeline(id<MTLLibrary> library, const char* kernel) -> Result<id<MTLComputePipelineState>> {
    static std::mutex mutex;
    static std::map<std::pair<void*, std::string>, id<MTLComputePipelineState>> cache;
    std::scoped_lock lock(mutex);
    const auto key = std::pair{(__bridge void*)library, std::string(kernel)};
    if (const auto found = cache.find(key); found != cache.end()) return found->second;
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:kernel]];
    id<MTLComputePipelineState> pipeline =
        function ? [[library device] newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!pipeline)
        return std::unexpected(
            Error{ErrorCode::RUNTIME, "create Metal 4 pipeline " + std::string(kernel) + ": " +
                                          (error ? std::string(error.localizedDescription.UTF8String) : "not found")});
    cache.emplace(key, pipeline);
    return pipeline;
}
auto mpp_vq_pipeline(id<MTLLibrary> library, const char* kernel, std::uint32_t dim)
    -> Result<id<MTLComputePipelineState>> {
    static std::mutex mutex;
    static std::map<std::tuple<void*, std::string, std::uint32_t>, id<MTLComputePipelineState>> cache;
    std::scoped_lock lock(mutex);
    const auto key = std::tuple{(__bridge void*)library, std::string(kernel), dim};
    if (const auto found = cache.find(key); found != cache.end()) return found->second;
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&dim type:MTLDataTypeUInt atIndex:10];
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:kernel]
                                             constantValues:constants
                                                      error:&error];
    id<MTLComputePipelineState> pipeline =
        function ? [[library device] newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!pipeline)
        return std::unexpected(
            Error{ErrorCode::RUNTIME, "create Metal 4 VQ pipeline " + std::string(kernel) + ": " +
                                          (error ? std::string(error.localizedDescription.UTF8String) : "not found")});
    cache.emplace(key, pipeline);
    return pipeline;
}
auto mpp_packed_pipeline(std::uint32_t bits, std::uint32_t group_size, bool output_scale, NSString* name)
    -> id<MTLComputePipelineState> {
    id<MTLLibrary> library = mpp_library();
    if (!library) return nil;
    static std::mutex mutex;
    static std::map<std::tuple<std::uint32_t, std::uint32_t, bool, std::string>, id<MTLComputePipelineState>> cache;
    std::scoped_lock lock(mutex);
    const auto key = std::tuple{bits, group_size, output_scale, std::string(name.UTF8String)};
    if (const auto found = cache.find(key); found != cache.end()) return found->second;
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&bits type:MTLDataTypeUInt atIndex:0];
    [constants setConstantValue:&group_size type:MTLDataTypeUInt atIndex:1];
    [constants setConstantValue:&output_scale type:MTLDataTypeBool atIndex:2];
    NSError* error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name constantValues:constants error:&error];
    id<MTLComputePipelineState> pipeline =
        function ? [[library device] newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!pipeline && error)
        std::fprintf(stderr, "[kidi] Metal 4 packed pipeline %s unavailable: %s\n", name.UTF8String,
                     error.localizedDescription.UTF8String);
    cache.emplace(key, pipeline);
    return pipeline;
}

struct HadamardGeometry {
    std::uint32_t rows, src_cols, dst_cols, block;
};

struct VqGeometry {
    std::uint32_t tokens, rows, k_pad, n_groups, row_codes, top, experts;
    float gate_cap, up_cap;
};

auto expert_tiles(std::size_t pairs, std::size_t experts, std::size_t tile) -> std::size_t {
    // Each expert takes one tile for its first pair, then another for every full tile of extra pairs.
    const auto active = std::min(pairs, experts);
    return active + (pairs - active) / tile;
}

auto encode_expert_buckets(CommandBatch& batch, id<MTLComputeCommandEncoder> encoder, const Tensor& routes,
                           Tensor& work, std::uint32_t experts, std::uint32_t tile, bool compact = false)
    -> Result<void> {
    auto group = vq_pipeline(compact ? "bucket_expert_routes_compact" : "bucket_expert_routes", 3);
    if (!group) return std::unexpected(std::move(group.error()));
    auto error = batch.index_error_buffer();
    if (!error) return std::unexpected(std::move(error.error()));
    const struct {
        std::uint32_t pairs, experts, tile_size;
    } geom{static_cast<std::uint32_t>(routes.size(0) * routes.size(1)), experts, tile};
    [encoder setComputePipelineState:*group];
    auto status = bind(encoder, routes, 0);
    if (status) status = bind(encoder, work, 1);
    if (!status) return status;
    [encoder setBytes:&geom length:sizeof(geom) atIndex:2];
    [encoder setBuffer:(__bridge id<MTLBuffer>)*error offset:0 atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return {};
}

auto encode_hadamard_rows_sorted(id<MTLComputeCommandEncoder> encoder, const Tensor& src, const Tensor& sorted_pairs,
                                 Tensor& dst, std::uint32_t rows, std::uint32_t src_cols, std::uint32_t dst_cols,
                                 std::uint32_t block) -> Result<void> {
    const char* name = src.dtype() == DType::BF16 ? "hadamard_rows_bf16_f16_sorted" : "hadamard_rows_f32_f16_sorted";
    auto pipe = vq_pipeline(name, 3);
    if (!pipe) return std::unexpected(std::move(pipe.error()));
    const HadamardGeometry geom{rows, src_cols, dst_cols, block};
    [encoder setComputePipelineState:*pipe];
    auto status = bind(encoder, src, 0);
    if (status) status = bind(encoder, sorted_pairs, 1);
    if (status) status = bind(encoder, dst, 2);
    [encoder setBytes:&geom length:sizeof(geom) atIndex:3];
    const std::uint32_t tile = block ? block : 64u;
    const std::uint32_t groups_x = (dst_cols + tile - 1) / tile;
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake(groups_x, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(block == 32 ? 32 : 64, 1, 1)];
    return status;
}

auto encode_gather_rows_u16(id<MTLComputeCommandEncoder> encoder, const Tensor& src, const Tensor& sorted_pairs,
                            Tensor& dst, std::uint32_t pairs, std::uint32_t k_pad, std::uint32_t top) -> Result<void> {
    auto pipe = vq_pipeline("gather_rows_u16", 3);
    if (!pipe) return std::unexpected(std::move(pipe.error()));
    const struct {
        std::uint32_t pairs, k_pad, top;
    } geom{pairs, k_pad, top};
    [encoder setComputePipelineState:*pipe];
    auto status = bind(encoder, src, 0);
    if (status) status = bind(encoder, sorted_pairs, 1);
    if (status) status = bind(encoder, dst, 2);
    [encoder setBytes:&geom length:sizeof(geom) atIndex:3];
    const std::uint32_t vecs = k_pad >> 3;
    if (status)
        [encoder dispatchThreads:MTLSizeMake(vecs, pairs, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min(vecs, 64u), 4, 1)];
    return status;
}

auto encode_hadamard_rows(id<MTLComputeCommandEncoder> encoder, const Tensor& src, Tensor& dst, std::uint32_t rows,
                          std::uint32_t src_cols, std::uint32_t dst_cols, std::uint32_t block) -> Result<void> {
    const bool in_bf16 = src.dtype() == DType::BF16;
    const bool out_f16 = dst.dtype() == DType::F16;
    const char* name = in_bf16 ? (out_f16 ? "hadamard_rows_bf16_f16" : "hadamard_rows_bf16_f32")
                               : (out_f16 ? "hadamard_rows_f32_f16" : "hadamard_rows_f32");
    auto pipe = vq_pipeline(name, 3);
    if (!pipe) return std::unexpected(std::move(pipe.error()));
    const HadamardGeometry geom{rows, src_cols, dst_cols, block};
    [encoder setComputePipelineState:*pipe];
    auto status = bind(encoder, src, 0);
    if (status) status = bind(encoder, dst, 1);
    [encoder setBytes:&geom length:sizeof(geom) atIndex:2];
    const std::uint32_t tile = block ? block : 64u;
    const std::uint32_t groups_x = (dst_cols + tile - 1) / tile;
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake(groups_x, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(block == 32 ? 32 : 64, 1, 1)];
    return status;
}
} // namespace

auto vq_expert_route_words(std::size_t tokens, std::size_t top, std::size_t experts) -> std::int64_t {
    if (tokens < 16 || tokens > 512 || !top || top > 16 || !experts || experts > 256) return 0;
    const auto pairs = tokens * top;
    if (pairs > 4096) return 0;
    return static_cast<std::int64_t>(experts * pairs + 1 + 2 * expert_tiles(pairs, experts, VQ_PAIRED_EXPERT_TILE));
}

auto encode_vq_experts(CommandBatch& batch, const Tensor& input, const Tensor& values, const Tensor& scales,
                       const Tensor& global, const Tensor& routes, Tensor& x_rot_scratch, Tensor& interleaved,
                       Tensor& pair_scratch, Tensor& route_scratch, Tensor& output, std::int32_t dim, bool gated,
                       float gate_cap, float up_cap) -> Result<void> {
    const bool tiled = values.dimensions() == 4 && scales.dimensions() == 4;
    const bool in_ok = input.dtype() == DType::F32 || input.dtype() == DType::BF16;
    const bool out_ok = output.dtype() == DType::F32 || output.dtype() == DType::BF16;
    if ((dim != 3 && dim != 4) || !in_ok || !out_ok || (!tiled && output.dtype() != DType::F32) ||
        routes.dtype() != DType::F32 || values.dtype() != DType::U8 || scales.dtype() != DType::U8 ||
        global.dtype() != DType::F32 || (!tiled && (values.dimensions() != 3 || scales.dimensions() != 3)) ||
        routes.dimensions() != 3 || routes.size(2) != 2)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ expert operands"});
    const auto tokens = static_cast<std::uint32_t>(routes.size(0));
    const auto top = static_cast<std::uint32_t>(routes.size(1));
    const auto experts = static_cast<std::uint32_t>(values.size(0));
    const auto rows = static_cast<std::uint32_t>(tiled ? values.size(1) * 64 : values.size(1));
    const auto cols = static_cast<std::uint32_t>(input.size(-1));
    const auto k_pad = static_cast<std::uint32_t>(ynn::vq_padded_cols(dim, cols));
    const auto had_col = static_cast<std::uint32_t>(ynn::vq_col_hadamard_block(cols));
    const auto had_row = static_cast<std::uint32_t>(ynn::vq_row_hadamard_block(rows));
    const auto n_groups = static_cast<std::uint32_t>(scales.size(2));
    const auto row_codes = static_cast<std::uint32_t>(tiled ? n_groups * 16u : values.size(2));
    if (tiled &&
        (!values.size(1) || values.size(2) != n_groups || values.size(3) != 1024 || scales.size(0) != experts ||
         scales.size(1) != values.size(1) || scales.size(3) != 64 || (gated && values.size(1) % 2 != 0)))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ tiled expert geometry"});

    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;

    id<MTLLibrary> mpp =
        (tiled && tokens >= 16 && route_scratch.defined() && (gated ? interleaved.defined() : pair_scratch.defined()))
            ? mpp_library()
            : nil;
    const bool mpp_f16_x = mpp != nil && x_rot_scratch.dtype() == DType::F16;
    const bool out_bf16 = output.dtype() == DType::BF16;
    const std::uint32_t in_rows = gated ? tokens : (tokens * top);
    const VqGeometry geom{tokens, rows, k_pad, n_groups, row_codes, top, experts, gate_cap, up_cap};

    if (tiled && mpp && mpp_f16_x) {
        auto status = encode_expert_buckets(batch, encoder, routes, route_scratch, experts,
                                            static_cast<std::uint32_t>(VQ_MPP_EXPERT_TILE), true);
        if (!status) return status;
        const auto m_tiles = expert_tiles(static_cast<std::size_t>(tokens) * top, experts, VQ_MPP_EXPERT_TILE);
        if (gated) {
            status = encode_hadamard_rows(encoder, input, x_rot_scratch, in_rows, cols, k_pad, had_col);
            if (!status) return status;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            status =
                encode_gather_rows_u16(encoder, x_rot_scratch, route_scratch, interleaved, tokens * top, k_pad, top);
            if (!status) return status;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const char* kname = dim == 3 ? (out_bf16 ? "vq_mpp_prefill_gated_d3_bf16" : "vq_mpp_prefill_gated_d3")
                                         : (out_bf16 ? "vq_mpp_prefill_gated_d4_bf16" : "vq_mpp_prefill_gated_d4");
            auto pipe = mpp_pipeline(mpp, kname);
            if (!pipe) return std::unexpected(std::move(pipe.error()));
            [encoder setComputePipelineState:*pipe];
            status = bind(encoder, interleaved, 0);
            if (status) status = bind(encoder, values, 1);
            if (status) status = bind(encoder, scales, 2);
            if (status) status = bind(encoder, global, 3);
            if (status) status = bind(encoder, route_scratch, 4);
            if (status) status = bind(encoder, routes, 5);
            if (status) status = bind(encoder, output, 6);
            if (!status) return status;
            [encoder setBytes:&geom length:sizeof(geom) atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, m_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return {};
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status =
            encode_hadamard_rows_sorted(encoder, input, route_scratch, x_rot_scratch, in_rows, cols, k_pad, had_col);
        if (!status) return status;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        auto pipe = mpp_pipeline(mpp, dim == 3 ? "vq_mpp_prefill_down_d3" : "vq_mpp_prefill_down_d4");
        if (!pipe) return std::unexpected(std::move(pipe.error()));
        [encoder setComputePipelineState:*pipe];
        status = bind(encoder, x_rot_scratch, 0);
        if (status) status = bind(encoder, values, 1);
        if (status) status = bind(encoder, scales, 2);
        if (status) status = bind(encoder, global, 3);
        if (status) status = bind(encoder, route_scratch, 4);
        if (status) status = bind(encoder, pair_scratch, 5);
        if (!status) return status;
        [encoder setBytes:&geom length:sizeof(geom) atIndex:6];
        const auto blocks = rows / 64u;
        [encoder dispatchThreadgroups:MTLSizeMake((blocks + 1u) / 2u, m_tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        auto reduce = vq_pipeline(out_bf16 ? "vq_reduce_expert_rows_had64_f16_bf16" : "vq_reduce_expert_rows_had64_f16",
                                  static_cast<std::uint32_t>(dim));
        if (!reduce) return std::unexpected(std::move(reduce.error()));
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [encoder setComputePipelineState:*reduce];
        status = bind(encoder, pair_scratch, 0);
        if (status) status = bind(encoder, output, 1);
        if (!status) return status;
        [encoder setBytes:&geom length:sizeof(geom) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return {};
    }

    const Tensor* x_buf = &input;
    if (input.dtype() != DType::F32 || had_col != 0 || k_pad != cols) {
        auto st = encode_hadamard_rows(encoder, input, x_rot_scratch, in_rows, cols, k_pad, had_col);
        if (!st) return st;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        x_buf = &x_rot_scratch;
    }

    if (tiled) {
        if (tokens >= 2u && route_scratch.defined() && (gated || pair_scratch.defined())) {
            auto status = encode_expert_buckets(batch, encoder, routes, route_scratch, experts, 4u, true);
            if (!status) return status;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const auto m_tiles = static_cast<NSUInteger>(tokens) * top;
            if (gated) {
                const char* kname = out_bf16 ? "vq_tiled_verify_gated_bf16" : "vq_tiled_verify_gated";
                auto pipe = vq_pipeline(kname, static_cast<std::uint32_t>(dim));
                if (!pipe) return std::unexpected(std::move(pipe.error()));
                [encoder setComputePipelineState:*pipe];
                status = bind(encoder, *x_buf, 0);
                if (status) status = bind(encoder, values, 1);
                if (status) status = bind(encoder, scales, 2);
                if (status) status = bind(encoder, global, 3);
                if (status) status = bind(encoder, route_scratch, 4);
                if (status) status = bind(encoder, routes, 5);
                if (status) status = bind(encoder, output, 6);
                if (!status) return status;
                [encoder setBytes:&geom length:sizeof(geom) atIndex:7];
                const NSUInteger max_tg = (*pipe).maxTotalThreadsPerThreadgroup;
                if (max_tg < 128u)
                    return std::unexpected(
                        Error{ErrorCode::RUNTIME, "Metal vq_tiled_verify_gated requires >= 128 threads/threadgroup"});
                const NSUInteger tg = max_tg >= 512u ? 512u : max_tg >= 256u ? 256u : 128u;
                [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, m_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                return {};
            }
            auto pipe = vq_pipeline("vq_tiled_verify_down", static_cast<std::uint32_t>(dim));
            if (!pipe) return std::unexpected(std::move(pipe.error()));
            [encoder setComputePipelineState:*pipe];
            status = bind(encoder, *x_buf, 0);
            if (status) status = bind(encoder, values, 1);
            if (status) status = bind(encoder, scales, 2);
            if (status) status = bind(encoder, global, 3);
            if (status) status = bind(encoder, route_scratch, 4);
            if (status) status = bind(encoder, pair_scratch, 5);
            if (!status) return status;
            [encoder setBytes:&geom length:sizeof(geom) atIndex:6];
            const NSUInteger max_tg = (*pipe).maxTotalThreadsPerThreadgroup;
            if (max_tg < 64u)
                return std::unexpected(
                    Error{ErrorCode::RUNTIME, "Metal vq_tiled_verify_down requires >= 64 threads/threadgroup"});
            const NSUInteger tg = max_tg >= 256u ? 256u : max_tg >= 128u ? 128u : 64u;
            [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, m_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            auto reduce =
                vq_pipeline(out_bf16 ? "vq_reduce_expert_rows_had64_f32_bf16" : "vq_reduce_expert_rows_had64_f32",
                            static_cast<std::uint32_t>(dim));
            if (!reduce) return std::unexpected(std::move(reduce.error()));
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:*reduce];
            status = bind(encoder, pair_scratch, 0);
            if (status) status = bind(encoder, output, 1);
            if (!status) return status;
            [encoder setBytes:&geom length:sizeof(geom) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return {};
        }
        auto error = batch.index_error_buffer();
        if (!error) return std::unexpected(std::move(error.error()));
        const char* kname = gated ? (out_bf16 ? "vq_tiled_decode_gated_bf16" : "vq_tiled_decode_gated")
                                  : (out_bf16 ? "vq_tiled_decode_down_bf16" : "vq_tiled_decode_down");
        auto pipe = vq_pipeline(kname, static_cast<std::uint32_t>(dim));
        if (!pipe) return std::unexpected(std::move(pipe.error()));
        [encoder setComputePipelineState:*pipe];
        auto status = bind(encoder, *x_buf, 0);
        if (status) status = bind(encoder, values, 1);
        if (status) status = bind(encoder, scales, 2);
        if (status) status = bind(encoder, global, 3);
        if (status) status = bind(encoder, routes, 4);
        if (status) status = bind(encoder, output, 5);
        if (!status) return status;
        [encoder setBytes:&geom length:sizeof(geom) atIndex:6];
        [encoder setBuffer:(__bridge id<MTLBuffer>)*error offset:0 atIndex:7];
        if (gated) {
            [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, static_cast<NSUInteger>(tokens) * top, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else {
            [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        return {};
    }

    Result<void> status;
    bool hadamard_done = false;
    if (interleaved.defined()) {
        auto pack = vq_pipeline("vq_interleave_groups", static_cast<std::uint32_t>(dim));
        if (!pack) return std::unexpected(std::move(pack.error()));
        [encoder setComputePipelineState:*pack];
        status = bind(encoder, *x_buf, 0);
        if (status) status = bind(encoder, interleaved, 1);
        if (!status) return status;
        [encoder setBytes:&geom length:sizeof(geom) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(16u * n_groups, in_rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        status = encode_expert_buckets(batch, encoder, routes, route_scratch, experts, VQ_PAIRED_EXPERT_TILE);
        if (!status) return status;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        auto projection = vq_pipeline("vq_interleaved_expert", static_cast<std::uint32_t>(dim));
        if (!projection) return std::unexpected(std::move(projection.error()));
        [encoder setComputePipelineState:*projection];
        status = bind(encoder, interleaved, 0);
        if (status) status = bind(encoder, values, 1);
        if (status) status = bind(encoder, scales, 2);
        if (status) status = bind(encoder, global, 3);
        if (status) status = bind(encoder, route_scratch, 4);
        if (status) status = bind(encoder, pair_scratch, 5);
        if (!status) return status;
        const std::uint32_t gate = gated;
        [encoder setBytes:&geom length:sizeof(geom) atIndex:6];
        [encoder setBytes:&gate length:sizeof(gate) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake((rows + 7) / 8,
                                                  expert_tiles(tokens * top, experts, VQ_PAIRED_EXPERT_TILE), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (!gated) {
            const bool fused_had64 = had_row == 64 && rows % 64 == 0;
            auto reduce = vq_pipeline(fused_had64 ? "vq_reduce_expert_rows_had64" : "vq_reduce_expert_rows",
                                      static_cast<std::uint32_t>(dim));
            if (!reduce) return std::unexpected(std::move(reduce.error()));
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:*reduce];
            status = bind(encoder, pair_scratch, 0);
            if (status) status = bind(encoder, global, 1);
            if (status) status = bind(encoder, routes, 2);
            if (status) status = bind(encoder, output, 3);
            if (!status) return status;
            [encoder setBytes:&geom length:sizeof(geom) atIndex:4];
            if (fused_had64) {
                [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                hadamard_done = true;
            } else {
                [encoder dispatchThreads:MTLSizeMake(output.numel(), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else {
        auto pipe = vq_pipeline(gated ? "vq_expert_gate_rot" : "vq_expert_down_rot", static_cast<std::uint32_t>(dim));
        if (!pipe) return std::unexpected(std::move(pipe.error()));
        [encoder setComputePipelineState:*pipe];
        status = bind(encoder, *x_buf, 0);
        if (status) status = bind(encoder, values, 1);
        if (status) status = bind(encoder, scales, 2);
        if (status) status = bind(encoder, global, 3);
        if (status) status = bind(encoder, routes, 4);
        if (status) status = bind(encoder, gated ? pair_scratch : output, 5);
        if (!status) return status;
        [encoder setBytes:&geom length:sizeof(geom) atIndex:6];
        const auto token_pairs = (top + 1) / 2;
        [encoder dispatchThreadgroups:MTLSizeMake((rows + 3) / 4,
                                                  gated ? static_cast<NSUInteger>(tokens) * token_pairs : tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (gated) {
        if (had_row == 64 && (rows / 2) % 64 == 0) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            auto ep = vq_pipeline("vq_expert_silu_had64", static_cast<std::uint32_t>(dim));
            if (!ep) return std::unexpected(std::move(ep.error()));
            [encoder setComputePipelineState:*ep];
            status = bind(encoder, pair_scratch, 0);
            if (status) status = bind(encoder, routes, 1);
            if (status) status = bind(encoder, output, 2);
            [encoder setBytes:&geom length:sizeof(geom) atIndex:3];
            if (status)
                [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, static_cast<NSUInteger>(tokens) * top, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            if (had_row != 0) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                status = encode_hadamard_rows(encoder, pair_scratch, pair_scratch, tokens * top, rows, rows, had_row);
                if (!status) return status;
            }
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            auto ep = vq_pipeline("vq_expert_silu_epilogue", static_cast<std::uint32_t>(dim));
            if (!ep) return std::unexpected(std::move(ep.error()));
            [encoder setComputePipelineState:*ep];
            status = bind(encoder, pair_scratch, 0);
            if (status) status = bind(encoder, routes, 1);
            if (status) status = bind(encoder, output, 2);
            [encoder setBytes:&geom length:sizeof(geom) atIndex:3];
            if (status)
                [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(tokens) * top * (rows / 2), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (had_row != 0 && !hadamard_done) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status = encode_hadamard_rows(encoder, output, output, tokens, rows, rows, had_row);
    }
    return status;
}

auto supports_mpp() -> bool { return mpp_library() != nil; }

auto encode_attention_i8_mpp(CommandBatch& batch, const AttentionI8Geometry& geometry, TensorInputs inputs,
                             Tensor& output) -> Result<bool> {
    id<MTLLibrary> mpp = mpp_library();
    if (!mpp || geometry.tokens < 16 || geometry.width != 256 || geometry.scale_group != 32) return false;
    auto pipeline = mpp_pipeline(mpp, "attention_i8_mpp");
    if (!pipeline) return false;
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    [encoder setComputePipelineState:*pipeline];
    Result<void> status;
    for (std::size_t index = 0; index < 6 && status; ++index) status = bind(encoder, inputs[index], index);
    if (status) status = bind(encoder, output, 6);
    [encoder setBytes:&geometry length:sizeof(geometry) atIndex:7];
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((geometry.tokens + 31) / 32, geometry.heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (!status) return std::unexpected(std::move(status.error()));
    return true;
}

auto encode_quantize_cache_vq(CommandBatch& batch, const Tensor& input, const Tensor& positions, Tensor& cache,
                              Tensor& scales) -> Result<void> {
    if ((input.dtype() != DType::F32 && input.dtype() != DType::BF16) || positions.dtype() != DType::I32 ||
        cache.dtype() != DType::U8 || (scales.dtype() != DType::F16 && scales.dtype() != DType::F32) ||
        cache.dimensions() != 3 || cache.size(0) != 1 || scales.dimensions() != 2 ||
        scales.size(0) != cache.size(1) || input.size(-1) % 128 != 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ KV cache update"});
    const auto key_heads = static_cast<std::uint32_t>(input.size(-1) / 128);
    const auto code_cols = static_cast<std::uint32_t>(cache.size(2));
    if ((code_cols != key_heads * 32u && code_cols != key_heads * 44u) ||
        scales.size(1) != static_cast<std::size_t>(key_heads) * 2)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ KV cache geometry"});
    const std::uint32_t dim = code_cols == key_heads * 44u ? 3u : 4u;
    auto pipeline = vq_pipeline(input.dtype() == DType::BF16 ? "quantize_cache_vq_bf16" : "quantize_cache_vq", dim);
    if (!pipeline) return std::unexpected(std::move(pipeline.error()));
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const struct {
        std::uint32_t tokens, key_heads, capacity, f16_scales;
    } geom{static_cast<std::uint32_t>(positions.size(0)), key_heads, static_cast<std::uint32_t>(cache.size(1)),
           scales.dtype() == DType::F16 ? 1u : 0u};
    [encoder setComputePipelineState:*pipeline];
    Result<void> status = bind(encoder, input, 0);
    if (status) status = bind(encoder, positions, 1);
    if (status) status = bind(encoder, cache, 2);
    if (status) status = bind(encoder, scales, 3);
    [encoder setBytes:&geom length:sizeof(geom) atIndex:4];
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((key_heads + 3u) / 4u, geom.tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return status;
}

auto encode_relative_attention_vq(CommandBatch& batch, std::span<const std::int64_t> attributes, TensorInputs inputs,
                                  Tensor& output, Tensor* scratch) -> Result<void> {
    if (inputs.size() != 9 || inputs[1].dtype() != DType::U8 || inputs[2].dtype() != DType::U8 ||
        (inputs[7].dtype() != DType::F16 && inputs[7].dtype() != DType::F32) || inputs[7].dtype() != inputs[8].dtype())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ relative attention operands"});
    const auto tokens = static_cast<std::uint32_t>(inputs[0].size(0));
    const auto heads = static_cast<std::uint32_t>(attributes[0]);
    const auto key_heads = static_cast<std::uint32_t>(attributes[1]);
    const auto width = static_cast<std::uint32_t>(inputs[0].size(1) / heads);
    if (width != 128u || key_heads == 0u || heads % key_heads != 0u)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Metal VQ relative attention requires width=128"});
    const auto code_cols = inputs[1].size(1);
    if ((code_cols != static_cast<std::size_t>(key_heads) * 44 &&
         code_cols != static_cast<std::size_t>(key_heads) * 32) ||
        inputs[2].size(1) != code_cols || inputs[7].size(1) != static_cast<std::size_t>(key_heads) * 2 ||
        inputs[8].size(1) != static_cast<std::size_t>(key_heads) * 2)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ relative attention cache layout"});
    const std::uint32_t dim = code_cols == static_cast<std::size_t>(key_heads) * 44 ? 3u : 4u;
    const bool bf16 = inputs[0].dtype() == DType::BF16;
    const auto as_float = [&](std::size_t index) {
        return std::bit_cast<float>(static_cast<std::int32_t>(attributes[index]));
    };
    const struct {
        std::uint32_t heads, key_heads, start, window, extent, capacity, has_positions, ring_mode, f16_scales;
        float log_alpha, log_floor;
    } geom{heads,
           key_heads,
           static_cast<std::uint32_t>(attributes[2]),
           static_cast<std::uint32_t>(attributes[3]),
           static_cast<std::uint32_t>(attributes[4]),
           static_cast<std::uint32_t>(inputs[1].size(0)),
           1u,
           attributes.size() >= 8 && attributes[7] != 0 ? 1u : 0u,
           inputs[7].dtype() == DType::F16 ? 1u : 0u,
           as_float(5),
           as_float(6)};
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const bool split_decode = scratch && scratch->defined() && tokens >= 1u && tokens <= 15u && heads / key_heads <= 4u;
    if (split_decode) {
        auto split_pipe =
            vq_pipeline(bf16 ? "relative_attention_vq_d128_split_bf16" : "relative_attention_vq_d128_split", dim);
        if (!split_pipe) return std::unexpected(std::move(split_pipe.error()));
        auto merge_pipe =
            vq_pipeline(bf16 ? "relative_attention_vq_d128_merge_bf16" : "relative_attention_vq_d128_merge", dim);
        if (!merge_pipe) return std::unexpected(std::move(merge_pipe.error()));
        [encoder setComputePipelineState:*split_pipe];
        Result<void> status = bind(encoder, inputs[0], 0);
        if (status) status = bind(encoder, inputs[1], 1);
        if (status) status = bind(encoder, inputs[2], 2);
        if (status) status = bind(encoder, inputs[3], 3);
        if (status) status = bind(encoder, inputs[6], 4);
        if (status) status = bind(encoder, *scratch, 5);
        [encoder setBytes:&geom length:sizeof(geom) atIndex:6];
        if (status) status = bind(encoder, inputs[7], 7);
        if (status) status = bind(encoder, inputs[8], 8);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake(16, key_heads, tokens)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [encoder setComputePipelineState:*merge_pipe];
        status = bind(encoder, *scratch, 0);
        if (status) status = bind(encoder, inputs[4], 1);
        if (status) status = bind(encoder, inputs[5], 2);
        if (status) status = bind(encoder, output, 3);
        if (status)
            [encoder dispatchThreadgroups:MTLSizeMake(tokens * heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return status;
    }
    auto pipe = vq_pipeline(bf16 ? "relative_attention_vq_d128_bf16" : "relative_attention_vq_d128", dim);
    if (!pipe) return std::unexpected(std::move(pipe.error()));
    [encoder setComputePipelineState:*pipe];
    Result<void> status;
    for (std::size_t index = 0; index < 7 && status; ++index) status = bind(encoder, inputs[index], index);
    if (status) status = bind(encoder, output, 7);
    [encoder setBytes:&geom length:sizeof(geom) atIndex:8];
    if (status) status = bind(encoder, inputs[7], 9);
    if (status) status = bind(encoder, inputs[8], 10);
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake(tokens, heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return status;
}

auto encode_relative_attention_mpp(CommandBatch& batch, std::span<const std::int64_t> attributes, TensorInputs inputs,
                                   Tensor& output) -> Result<bool> {
    if (inputs[1].dtype() == DType::U8) return false;
    id<MTLLibrary> mpp = mpp_library();
    if (!mpp) return false;
    const auto tokens = static_cast<std::uint32_t>(inputs[0].size(0));
    const auto heads = static_cast<std::uint32_t>(attributes[0]);
    const auto width = static_cast<std::uint32_t>(inputs[0].size(1) / heads);
    if (tokens < 16 || width != 128) return false;
    auto pipeline =
        mpp_pipeline(mpp, inputs[0].dtype() == DType::BF16 ? "relative_attention_mpp_bf16" : "relative_attention_mpp");
    if (!pipeline) return false;
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const auto as_float = [&](std::size_t index) {
        return std::bit_cast<float>(static_cast<std::int32_t>(attributes[index]));
    };
    const bool has_positions = inputs.size() == 7 || inputs.size() == 9;
    const bool has_scales = inputs.size() == 9;
    const std::uint32_t kv_dtype = inputs[1].dtype() == DType::BF16 ? 0u : 1u;
    const std::uint32_t scale_stride = has_scales ? static_cast<std::uint32_t>(inputs[7].size(1)) : 1u;
    const std::uint32_t scale_group =
        has_scales ? static_cast<std::uint32_t>(inputs[1].size(1) / inputs[7].size(1)) : 32u;
    if (has_scales && scale_group != 32u) return false;
    const std::uint32_t ring_mode = attributes.size() >= 8 && attributes[7] != 0 ? 1u : 0u;
    const struct {
        std::uint32_t tokens, heads, key_heads, start, window, extent, width, key_stride, capacity, has_positions;
        float log_alpha, log_floor;
        std::uint32_t kv_dtype, scale_stride, scale_group, ring_mode;
    } geometry{tokens,
               heads,
               static_cast<std::uint32_t>(attributes[1]),
               static_cast<std::uint32_t>(attributes[2]),
               static_cast<std::uint32_t>(attributes[3]),
               static_cast<std::uint32_t>(attributes[4]),
               width,
               static_cast<std::uint32_t>(inputs[1].size(1)),
               static_cast<std::uint32_t>(inputs[1].size(0)),
               static_cast<std::uint32_t>(has_positions),
               as_float(5),
               as_float(6),
               kv_dtype,
               scale_stride,
               scale_group,
               ring_mode};
    [encoder setComputePipelineState:*pipeline];
    Result<void> status;
    for (std::size_t index = 0; index < 6 && status; ++index) status = bind(encoder, inputs[index], index);
    if (status) status = bind(encoder, inputs[has_positions ? 6 : 0], 6);
    if (status) status = bind(encoder, output, 7);
    [encoder setBytes:&geometry length:sizeof(geometry) atIndex:8];
    if (status) status = bind(encoder, inputs[has_scales ? 7 : 0], 9);
    if (status) status = bind(encoder, inputs[has_scales ? 8 : 0], 10);
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((tokens + 31) / 32, heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (!status) return std::unexpected(std::move(status.error()));
    return true;
}

auto encode_expand_packed_weight(CommandBatch& batch, const Tensor& weight, const Tensor& scales, Tensor& output,
                                 std::int32_t bits, std::int32_t group_size) -> Result<void> {
    if (output.dtype() != DType::F16 || output.dimensions() != 2 || output.numel() > UINT32_MAX ||
        (bits != 2 && bits != 4 && bits != 8) || group_size <= 0 || output.size(1) % group_size ||
        (weight.dtype() != DType::U8 && !(bits == 8 && weight.dtype() == DType::I8)) || weight.dimensions() != 2 ||
        (scales.dtype() != DType::F32 && scales.dtype() != DType::F16) || scales.dimensions() != 2 ||
        weight.size(0) != output.size(0) || weight.size(1) * (8 / bits) != output.size(1) ||
        scales.size(0) != output.size(0) || scales.size(1) != output.size(1) / group_size)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid streamed packed weight geometry"});
    const bool scale_f16 = scales.dtype() == DType::F16;
    static std::mutex mutex;
    static std::map<std::tuple<std::uint32_t, std::uint32_t, bool>, id<MTLComputePipelineState>> cached;
    id<MTLComputePipelineState> pipeline;
    {
        std::scoped_lock lock(mutex);
        const auto key = std::tuple{static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(group_size),
                                    scale_f16};
        if (const auto found = cached.find(key); found != cached.end())
            pipeline = found->second;
        else {
            auto shared = pipelines();
            if (!shared) return std::unexpected(std::move(shared.error()));
            const auto b = static_cast<std::uint32_t>(bits);
            const auto g = static_cast<std::uint32_t>(group_size);
            MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&b type:MTLDataTypeUInt atIndex:0];
            [constants setConstantValue:&g type:MTLDataTypeUInt atIndex:1];
            [constants setConstantValue:&scale_f16 type:MTLDataTypeBool atIndex:3];
            NSError* error = nil;
            auto function = [(*shared)->library newFunctionWithName:@"expand_packed_weight"
                                                     constantValues:constants
                                                              error:&error];
            pipeline = function ? [(*shared)->device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!pipeline)
                return std::unexpected(Error{ErrorCode::RUNTIME, "compile streamed packed weight expansion"});
            cached.emplace(key, pipeline);
        }
    }
    const struct {
        std::uint32_t rows, width, columns;
        float input_scale, output_scale;
    } geometry{1, static_cast<std::uint32_t>(output.size(1)), static_cast<std::uint32_t>(output.size(0)), 0, 0};
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    [encoder setComputePipelineState:pipeline];
    auto result = bind(encoder, weight, 0);
    if (result) result = bind(encoder, scales, 1);
    if (result) result = bind(encoder, output, 2);
    [encoder setBytes:&geometry length:sizeof(geometry) atIndex:3];
    if (result)
        [encoder dispatchThreads:MTLSizeMake(output.numel(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return result;
}

auto encode_packed_linear(CommandBatch& batch, const Tensor& input, const Tensor& weight, const Tensor& scales,
                          Tensor& output, std::int32_t bits, std::int32_t group_size, float input_scale,
                          float output_scale, bool vector_projection) -> Result<void> {
    const bool quantized_input = input.dtype() == DType::I8;
    const bool half_input = input.dtype() == DType::F16;
    const bool bf16_input = input.dtype() == DType::BF16;
    const bool bf16_output = output.dtype() == DType::BF16;
    if (!input.defined() || input.dimensions() < 2 || !input.size(-1) ||
        (input.dtype() != DType::F32 && !quantized_input && !half_input && !bf16_input) ||
        (!quantized_input && input_scale != 0) || (bf16_output && !bf16_input) ||
        (half_input &&
         (bits != 8 || group_size != input.size(-1) || vector_projection || input.numel() / input.size(-1) < 4)) ||
        (quantized_input && (bits != 8 || group_size != input.size(-1) || input_scale <= 0 || vector_projection ||
                             input.numel() / input.size(-1) < 4)))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal linear input"});
    if (input.numel() > UINT32_MAX || output.numel() > UINT32_MAX || weight.numel() > UINT32_MAX)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "packed Metal linear exceeds indexing bounds"});
    id<MTLComputePipelineState> gemv = nil, gemv_i8_2col = nil, gemm = nil;
    if (quantized_input) {
        auto shared = pipelines();
        if (!shared) return std::unexpected(std::move(shared.error()));
        gemm = (*shared)->packed_i8w8;
    } else if (!half_input) {
        auto shared = packed_pipelines(bits, group_size, output_scale > 0, scales.dtype() == DType::F16);
        if (!shared) return std::unexpected(std::move(shared.error()));
        gemv = bf16_input ? (bf16_output ? (*shared)->gemv_bf16 : (*shared)->gemv_bf16_f32) : (*shared)->gemv;
        gemv_i8_2col = bf16_input ? (bf16_output ? (*shared)->gemv_i8_2col_bf16 : (*shared)->gemv_i8_2col_bf16_f32)
                                  : (*shared)->gemv_i8_2col;
        gemm = bf16_input ? (bf16_output ? (*shared)->gemm_bf16 : (*shared)->gemm_bf16_f32) : (*shared)->gemm;
    }
    const struct {
        std::uint32_t rows, width, columns;
        float input_scale, output_scale;
    } geometry{static_cast<std::uint32_t>(input.numel() / input.size(-1)), static_cast<std::uint32_t>(input.size(-1)),
               static_cast<std::uint32_t>(weight.size(0)), input_scale, output_scale};
    const bool tiled = (geometry.rows >= 4 || (geometry.rows >= 2 && geometry.columns >= 32768u)) && !vector_projection;
    const bool wide_tiled = tiled && quantized_input;
    const bool direct_i8 = tiled && !quantized_input && bits == 8 && group_size == geometry.width;
    const bool use_i8_2col = !tiled && gemv_i8_2col && scales.dtype() == DType::F32 &&
                             group_size == static_cast<std::int32_t>(geometry.width) &&
                             (geometry.width & 15u) == 0u &&
                             (geometry.width == 64u || (geometry.width >= 128u && geometry.columns >= 256u));
    NSString* mpp_name = nil;
    if (tiled && !quantized_input && scales.dtype() == DType::F32) {
        if (bf16_input && direct_i8)
            mpp_name = bf16_output ? @"packed_gemm_mpp_bf16i8" : @"packed_gemm_mpp_bf16i8_f32";
        else if (!bf16_input)
            mpp_name = half_input ? @"packed_gemm_mpp_f16i8" : direct_i8 ? @"packed_gemm_mpp_i8" : @"packed_gemm_mpp";
    }
    id<MTLComputePipelineState> mpp_gemm =
        mpp_name ? mpp_packed_pipeline(bits, group_size, output_scale > 0, mpp_name) : nil;
    if (half_input && !mpp_gemm)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "F16 packed projection requires Metal 4"});
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    const auto columns_per_group = (wide_tiled || mpp_gemm) ? 64u : tiled ? 32u : use_i8_2col ? 8u : 4u;
    const auto rows_per_group = (wide_tiled || mpp_gemm) ? 64u : tiled ? 32u : 1u;
    [encoder setComputePipelineState:mpp_gemm ? mpp_gemm : tiled ? gemm : use_i8_2col ? gemv_i8_2col : gemv];
    auto status = bind(encoder, input, 0);
    if (status) status = bind(encoder, weight, 1);
    if (status) status = bind(encoder, scales, 2);
    if (status) status = bind(encoder, output, 3);
    [encoder setBytes:&geometry length:sizeof(geometry) atIndex:4];
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((geometry.columns + columns_per_group - 1) / columns_per_group,
                                                  (geometry.rows + rows_per_group - 1) / rows_per_group, 1)
                threadsPerThreadgroup:MTLSizeMake(32, wide_tiled ? 16 : 4, 1)];
    return status;
}

auto encode_packed_gate_up(CommandBatch& batch, const Tensor& input, const Tensor& weight, const Tensor& scales,
                           Tensor& output, float input_scale, float output_scale, float hidden_scale) -> Result<void> {
    if (!input.defined() || input.device() != Device::apple_gpu() || input.dtype() != DType::I8 ||
        input.dimensions() < 2 || !input.size(-1) || !input.numel() || input.numel() > UINT32_MAX ||
        !std::isfinite(input_scale) || input_scale <= 0 || !output.defined() ||
        output.device() != Device::apple_gpu() || output.dtype() != DType::I8 || output.numel() > UINT32_MAX ||
        !std::isfinite(hidden_scale) || hidden_scale <= 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up activation"});
    if (!weight.defined() || weight.dtype() != DType::U8 || weight.dimensions() != 2 || !weight.size(0) ||
        weight.size(0) % 2 || scales.dtype() != DType::F32 || scales.dimensions() != 2 ||
        scales.size(0) != weight.size(0) || scales.size(1) != 1 || !std::isfinite(output_scale) || output_scale <= 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up parameters"});
    const auto rows = input.numel() / input.size(-1);
    const auto width = input.size(-1);
    const auto columns = weight.size(0) / 2;
    auto expected_shape = std::vector<std::int64_t>(input.shape().begin(), input.shape().end());
    expected_shape.back() = columns;
    if (!std::ranges::equal(output.shape(), expected_shape))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up output"});
    if (weight.size(1) != width)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up parameters"});
    auto shared = pipelines();
    if (!shared) return std::unexpected(std::move(shared.error()));
    const struct {
        std::uint32_t rows, width, columns;
        float input_scale, output_scale, hidden_scale;
    } geometry{static_cast<std::uint32_t>(rows),
               static_cast<std::uint32_t>(width),
               static_cast<std::uint32_t>(columns),
               input_scale,
               output_scale,
               hidden_scale};
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    [encoder setComputePipelineState:(*shared)->packed_gate_up];
    auto status = bind(encoder, input, 0);
    if (status) status = bind(encoder, weight, 1);
    if (status) status = bind(encoder, scales, 2);
    if (status) status = bind(encoder, output, 3);
    [encoder setBytes:&geometry length:sizeof(geometry) atIndex:4];
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((columns + 63) / 64, (rows + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
    return status;
}

struct QuantizedLinear::Impl {
    std::shared_ptr<Pipelines> pipelines;
    Tensor weights, packed_weights, scales, bias, quantized, activation_scales, zeros;
    std::size_t width, columns, rows = 0;
};
QuantizedLinear::QuantizedLinear(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QuantizedLinear::QuantizedLinear(QuantizedLinear&&) noexcept = default;
auto QuantizedLinear::operator=(QuantizedLinear&&) noexcept -> QuantizedLinear& = default;
QuantizedLinear::~QuantizedLinear() = default;
auto QuantizedLinear::create(const Tensor& weights, const Tensor& scales, const Tensor& bias)
    -> Result<QuantizedLinear> {
    if (!weights.defined() || weights.dtype() != DType::I8 || weights.dimensions() != 2 || weights.size(0) == 0 ||
        weights.size(0) > 65536 || weights.size(1) == 0 || weights.numel() > UINT32_MAX || !weights.is_contiguous() ||
        !scales.defined() || scales.dtype() != DType::F32 || scales.dimensions() != 2 ||
        scales.size(0) != weights.size(1) || scales.size(1) != 1 || !scales.is_contiguous() || !bias.defined() ||
        bias.dtype() != DType::F32 || bias.dimensions() != 1 || bias.size(0) != weights.size(1) ||
        !bias.is_contiguous())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal quantized linear parameters"});
    auto shared = pipelines();
    if (!shared) return std::unexpected(std::move(shared.error()));
    auto impl = std::make_unique<Impl>();
    impl->pipelines = *shared;
    impl->width = weights.size(0);
    impl->columns = weights.size(1);
    auto device_weights = weights.to(Device::apple_gpu());
    auto device_scales = scales.to(Device::apple_gpu());
    auto device_bias = bias.to(Device::apple_gpu());
    if (!device_weights) return std::unexpected(std::move(device_weights.error()));
    if (!device_scales) return std::unexpected(std::move(device_scales.error()));
    if (!device_bias) return std::unexpected(std::move(device_bias.error()));
    impl->weights = std::move(*device_weights);
    impl->scales = std::move(*device_scales);
    impl->bias = std::move(*device_bias);
    return QuantizedLinear(std::move(impl));
}
auto QuantizedLinear::prepare(const Tensor& input) -> Result<void> {
    if (!input.defined() || input.device() != Device::apple_gpu() || input.dtype() != DType::F32 ||
        input.dimensions() < 2 || input.size(-1) != impl_->width || !input.is_contiguous() || input.numel() == 0 ||
        input.numel() > UINT32_MAX)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal quantized linear input"});
    auto rows = input.numel() / impl_->width;
    if (rows > UINT32_MAX / impl_->columns)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Metal quantized linear output too large"});
    if (impl_->rows == rows) return {};
    if (rows < 4 && !impl_->packed_weights.defined()) {
        const auto stride = (impl_->width + 3) & ~std::size_t{3};
        if (impl_->columns > UINT32_MAX / stride)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "packed Metal weights exceed indexing bounds"});
        auto packed = Tensor::zeros({static_cast<std::int64_t>(impl_->columns), static_cast<std::int64_t>(stride)},
                                    DType::I8, Device::apple_gpu());
        if (!packed) return std::unexpected(std::move(packed.error()));
        auto destination = packed->data<std::int8_t>();
        auto source = std::as_const(impl_->weights).data<std::int8_t>();
        if (!source) return std::unexpected(std::move(source.error()));
        if (!destination) return std::unexpected(std::move(destination.error()));
        for (std::size_t column_base = 0; column_base < impl_->columns; column_base += 32)
            for (std::size_t channel_base = 0; channel_base < impl_->width; channel_base += 32)
                for (std::size_t column = column_base; column < std::min(column_base + 32, impl_->columns); ++column)
                    for (std::size_t channel = channel_base; channel < std::min(channel_base + 32, impl_->width);
                         ++channel)
                        (*destination)[column * stride + channel] = (*source)[channel * impl_->columns + column];
        impl_->packed_weights = std::move(*packed);
    }
    auto quantized = Tensor::empty({static_cast<std::int64_t>(rows), static_cast<std::int64_t>(impl_->width)},
                                   DType::I8, Device::apple_gpu());
    auto scales = Tensor::empty({static_cast<std::int64_t>(rows)}, DType::F32, Device::apple_gpu());
    auto zeros = Tensor::empty({static_cast<std::int64_t>(rows)}, DType::I32, Device::apple_gpu());
    if (!quantized) return std::unexpected(std::move(quantized.error()));
    if (!scales) return std::unexpected(std::move(scales.error()));
    if (!zeros) return std::unexpected(std::move(zeros.error()));
    impl_->quantized = std::move(*quantized);
    impl_->activation_scales = std::move(*scales);
    impl_->zeros = std::move(*zeros);
    impl_->rows = rows;
    return {};
}
auto QuantizedLinear::encode(CommandBatch& batch, const Tensor& input, Tensor& output) -> Result<void> {
    auto status = prepare(input);
    if (!status) return status;
    auto expected_shape = std::vector<std::int64_t>(input.shape().begin(), input.shape().end());
    expected_shape.back() = static_cast<std::int64_t>(impl_->columns);
    if (!output.defined() || output.device() != Device::apple_gpu() || output.dtype() != DType::F32 ||
        !output.is_contiguous() || !std::ranges::equal(output.shape(), expected_shape))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal quantized linear output"});
    const struct {
        std::uint32_t rows, width, columns;
    } geometry = {static_cast<std::uint32_t>(impl_->rows), static_cast<std::uint32_t>(impl_->width),
                  static_cast<std::uint32_t>(impl_->columns)};
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> quantize = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    [quantize setComputePipelineState:impl_->pipelines->quantize];
    status = bind(quantize, input, 0);
    if (status) status = bind(quantize, impl_->quantized, 1);
    if (status) status = bind(quantize, impl_->activation_scales, 2);
    if (status) status = bind(quantize, impl_->zeros, 3);
    [quantize setBytes:&geometry length:sizeof(geometry) atIndex:4];
    if (status)
        [quantize dispatchThreadgroups:MTLSizeMake(impl_->rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (!status) return status;
    [quantize memoryBarrierWithScope:MTLBarrierScopeBuffers];
    id<MTLComputeCommandEncoder> linear = quantize;
    const bool tiled = impl_->rows >= 4;
    [linear setComputePipelineState:tiled ? impl_->pipelines->linear_tiled : impl_->pipelines->linear_packed];
    status = bind(linear, impl_->quantized, 0);
    if (status) status = bind(linear, tiled ? impl_->weights : impl_->packed_weights, 1);
    if (status) status = bind(linear, impl_->activation_scales, 2);
    if (status) status = bind(linear, impl_->zeros, 3);
    if (status) status = bind(linear, impl_->scales, 4);
    if (status) status = bind(linear, impl_->bias, 5);
    if (status) status = bind(linear, output, 6);
    [linear setBytes:&geometry length:sizeof(geometry) atIndex:7];
    if (status)
        [linear dispatchThreadgroups:MTLSizeMake(tiled ? (impl_->columns + 31) / 32 : (impl_->columns + 3) / 4,
                                                 tiled ? (impl_->rows + 31) / 32 : impl_->rows, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    return status;
}
auto QuantizedLinear::run(const Tensor& input, Tensor& output) -> Result<void> {
    auto batch = CommandBatch::create();
    if (!batch) return std::unexpected(std::move(batch.error()));
    auto status = encode(*batch, input, output);
    if (!status) return status;
    return batch->finish();
}
} // namespace kidi::metal