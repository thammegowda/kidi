#pragma once

#include "kidi/core/error.h"
#include "kidi/tensor/tensor.h"

#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string_view>

namespace kidi::metal {

enum class KernelLibrary : std::uint8_t { COMMAND_BATCH, EAGER, QUANTIZED, VQ, MPP };

// Values for [[function_constant(i)]], i < count, in index order; bit i of bool_mask marks a bool constant.
struct FunctionConstants {
    std::array<std::uint32_t, 4> values{};
    std::uint8_t count = 0;
    std::uint8_t bool_mask = 0;

    static auto vq(std::uint32_t dim) -> FunctionConstants { return {{dim}, 1, 0}; }
    static auto packed(std::uint32_t bits, std::uint32_t group_size, bool calibrate_output, tensor::DType scale)
        -> FunctionConstants {
        const std::uint32_t scale_type = scale == tensor::DType::U8 ? 2 : scale == tensor::DType::F16;
        return {{bits, group_size, calibrate_output, scale_type}, 4, 0b0100};
    }
    auto operator<=>(const FunctionConstants&) const = default;
};

// Registers a checkpoint VQ3D/VQ4D codebook and returns its ID; ID 0 is the packer's built-in codebooks. VQ and MPP
// libraries and pipelines are compiled per ID, so models with different codebooks can run concurrently.
auto vq_codebook(std::int32_t dim, const float (*table)[4]) -> Result<std::uint32_t>;

// Compiled library, created once per process and codebook ID. MPP is UNSUPPORTED on devices without Metal 4.
auto kernel_library(KernelLibrary library, std::uint32_t codebook = 0) -> Result<id<MTLLibrary>>;

// Cached compute pipeline; failures are cached too so a missing kernel is not recompiled on every call.
auto kernel_pipeline(KernelLibrary library, std::string_view name, FunctionConstants constants = {},
                     std::uint32_t codebook = 0) -> Result<id<MTLComputePipelineState>>;

using KernelBuffers = std::initializer_list<std::reference_wrapper<const tensor::Tensor>>;

// Binds each tensor's Metal buffer to consecutive indices starting at `first`.
auto bind_buffers(id<MTLComputeCommandEncoder> encoder, KernelBuffers buffers, NSUInteger first = 0) -> Result<void>;

// Selects `pipeline`, binds `buffers` to indices 0..n-1, then each of `bytes` to the indices after them.
template <typename... Bytes>
auto bind_kernel(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, KernelBuffers buffers,
                 const Bytes&... bytes) -> Result<void> {
    [encoder setComputePipelineState:pipeline];
    auto status = bind_buffers(encoder, buffers);
    if (!status) return status;
    NSUInteger index = buffers.size();
    ([encoder setBytes:&bytes length:sizeof(Bytes) atIndex:index++], ...);
    return {};
}
template <typename... Bytes>
auto bind_kernel(id<MTLComputeCommandEncoder> encoder, const Result<id<MTLComputePipelineState>>& pipeline,
                 KernelBuffers buffers, const Bytes&... bytes) -> Result<void> {
    if (!pipeline) return std::unexpected(pipeline.error());
    return bind_kernel(encoder, *pipeline, buffers, bytes...);
}

} // namespace kidi::metal
