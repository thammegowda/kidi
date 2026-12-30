#include "metal/eager_kernels.h"
#include "metal/quantized_linear.h"
#include "metal/storage.h"
#include "metal/kernels.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <bit>
#include <string_view>

namespace kidi::metal {
using runtime::Operation;
using runtime::TensorInputs;
namespace {
auto eager(std::string_view name) -> Result<id<MTLComputePipelineState>> {
    return kernel_pipeline(KernelLibrary::EAGER, name);
}

auto encode_audio(CommandBatch& batch, std::string_view kernel_name, const tensor::Tensor& first,
                  const tensor::Tensor& second, tensor::Tensor& output, const AudioGeometry& geometry) -> Result<void> {
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    auto status = bind_kernel(encoder, eager(kernel_name), {first, second, output}, geometry);
    if (!status) return status;
    [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<std::uint32_t>(256, geometry.count), 1, 1)];
    return {};
}
} // namespace
auto encode_greedy_token(CommandBatch& batch, const tensor::Tensor& input, tensor::Tensor& scratch,
                         tensor::Tensor& output) -> Result<void> {
    GreedyGeometry geometry{static_cast<std::uint32_t>(input.size(-1)),
                            static_cast<std::uint32_t>((input.size(-1) + 1023) / 1024), 0};
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    for (auto stage : {0u, 1u}) {
        geometry.final = stage;
        if (auto status = bind_kernel(encoder, eager("greedy_token"), {input, scratch, output}, geometry); !status)
            return status;
        [encoder dispatchThreadgroups:MTLSizeMake(stage ? 1 : geometry.parts, output.numel(), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return {};
}
auto encode_sample_token(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& uniform,
                         tensor::Tensor& scratch, tensor::Tensor& output, float temperature, std::uint32_t top_k,
                         float top_p) -> Result<void> {
    if ((input.dtype() != tensor::DType::F32 && input.dtype() != tensor::DType::BF16) ||
        uniform.dtype() != tensor::DType::F32 || top_k == 0u || top_k > 64u || !std::isfinite(temperature) ||
        temperature <= 0.F || !std::isfinite(top_p) || top_p <= 0.F || top_p > 1.F)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal token sampling operands"});
    const auto width = static_cast<std::uint32_t>(input.size(-1));
    const auto parts = (width + 2047u) / 2048u;
    const SampleGeometry geom{width, parts, top_k, temperature, top_p};
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const bool bf16 = input.dtype() == tensor::DType::BF16;
    auto status =
        bind_kernel(encoder, eager(bf16 ? "sample_top_k_part_bf16" : "sample_top_k_part"), {input, scratch}, geom);
    if (!status) return status;
    [encoder dispatchThreadgroups:MTLSizeMake(parts, output.numel(), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    status = bind_kernel(encoder, eager("sample_top_k_final"), {scratch, uniform, output}, geom);
    if (!status) return status;
    [encoder dispatchThreadgroups:MTLSizeMake(output.numel(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return {};
}
auto encode_quantize_int8(CommandBatch& batch, float scale, const tensor::Tensor& input, tensor::Tensor& output)
    -> Result<void> {
    const QuantizeGeometry geometry{static_cast<std::uint32_t>(input.numel()), scale};
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    if (auto status = bind_kernel(encoder, eager("quantize_int8"), {input, output}, geometry); !status) return status;
    [encoder dispatchThreads:MTLSizeMake(input.numel(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return {};
}
auto encode_eager(CommandBatch& batch, Operation operation, float epsilon, TensorInputs inputs, tensor::Tensor& output,
                  std::span<const std::int64_t> attributes) -> Result<void> {
    if (output.numel() > UINT32_MAX)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "eager Metal output exceeds indexing bounds"});
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    if (operation == Operation::SLICE) {
        const auto axis = static_cast<std::size_t>(attributes[0]);
        const auto start = static_cast<std::uint32_t>(attributes[1]);
        const auto length = static_cast<std::uint32_t>(attributes[2]);
        std::uint32_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < axis; ++d) outer *= static_cast<std::uint32_t>(inputs[0].size(d));
        for (std::size_t d = axis + 1; d < inputs[0].dimensions(); ++d)
            inner *= static_cast<std::uint32_t>(inputs[0].size(d));
        const SliceGeometry geometry{static_cast<std::uint32_t>(output.numel()),
                                     outer,
                                     static_cast<std::uint32_t>(inputs[0].size(axis)),
                                     length,
                                     start,
                                     inner};
        const bool is_u16 = tensor::element_size(inputs[0].dtype()) == 2;
        auto status = bind_kernel(encoder, eager(is_u16 ? "slice_u16" : "slice_f32"), {inputs[0], output}, geometry);
        if (status)
            [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return status;
    }
    if (operation == Operation::CONCAT) {
        const auto axis = static_cast<std::size_t>(attributes[0]);
        std::uint32_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < axis; ++d) outer *= static_cast<std::uint32_t>(inputs[0].size(d));
        for (std::size_t d = axis + 1; d < inputs[0].dimensions(); ++d)
            inner *= static_cast<std::uint32_t>(inputs[0].size(d));
        ConcatGeometry geometry{static_cast<std::uint32_t>(output.numel()),
                                static_cast<std::uint32_t>(inputs.size()),
                                inner,
                                static_cast<std::uint32_t>(output.size(axis)),
                                {},
                                {}};
        std::uint32_t offset = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            geometry.extents[i] = static_cast<std::uint32_t>(inputs[i].size(axis));
            geometry.offsets[i] = offset;
            offset += geometry.extents[i];
        }
        const bool is_u16 = tensor::element_size(inputs[0].dtype()) == 2;
        const auto part = [&](std::size_t i) -> const tensor::Tensor& { return inputs[i < inputs.size() ? i : 0]; };
        auto status = bind_kernel(encoder, eager(is_u16 ? "concat_u16" : "concat_f32"),
                                  {part(0), part(1), part(2), part(3), output}, geometry);
        if (status)
            [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return status;
    }
    if (operation == Operation::CAST) {
        using tensor::DType;
        const std::uint32_t mode = inputs[0].dtype() == DType::BF16 && output.dtype() == DType::F32   ? 0u
                                   : inputs[0].dtype() == DType::F32 && output.dtype() == DType::BF16 ? 1u
                                   : inputs[0].dtype() == DType::F16 && output.dtype() == DType::F32  ? 2u
                                                                                                      : 3u;
        const CastGeometry geometry{static_cast<std::uint32_t>(output.numel()), mode};
        auto status = bind_kernel(encoder, eager("cast_values"), {inputs[0], output}, geometry);
        if (status)
            [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return status;
    }
    const bool rms = operation == Operation::RMS_NORM || operation == Operation::RMS_NORM_RESIDUAL ||
                     operation == Operation::RMS_ROTARY;
    const bool rotary = operation == Operation::ROTARY || operation == Operation::RMS_ROTARY;
    const bool axial = operation == Operation::RMS_ROTARY && inputs[2].size(0) == 2;
    const bool capped = operation == Operation::SILU_GATE && attributes.size() == 2;
    const auto attribute_float = [&](std::size_t index) {
        return capped ? std::bit_cast<float>(static_cast<std::int32_t>(attributes[index])) : 0.F;
    };
    const PointwiseGeometry geometry{static_cast<std::uint32_t>(output.numel()),
                                     static_cast<std::uint32_t>(inputs[0].dimensions() ? inputs[0].size(-1) : 1),
                                     static_cast<std::uint32_t>(rotary              ? inputs[0].size(1)
                                                                : inputs.size() > 1 ? inputs[1].numel()
                                                                                    : 1),
                                     static_cast<std::uint32_t>(rotary   ? inputs[0].size(2)
                                                                : capped ? inputs.size() > 1
                                                                         : 1),
                                     capped                                      ? 13u
                                     : axial                                     ? 10u
                                     : operation == Operation::SIGMOID_MULTIPLY  ? 14u
                                     : operation == Operation::SILU_GATE         ? 12u
                                     : operation == Operation::SILU_MULTIPLY     ? 11u
                                     : operation == Operation::GELU_MULTIPLY     ? 9u
                                     : operation == Operation::RMS_ROTARY        ? 8u
                                     : operation == Operation::STATIC_ROUND      ? 7u
                                     : operation == Operation::RMS_NORM_RESIDUAL ? (inputs.size() == 4 ? 6u : 5u)
                                     : operation == Operation::ADD               ? 0u
                                     : operation == Operation::MULTIPLY          ? 1u
                                     : operation == Operation::GELU              ? 2u
                                     : operation == Operation::TANH              ? 3u
                                                                                 : 4u,
                                     epsilon,
                                     attribute_float(0),
                                     attribute_float(1)};
    const char* rms_pipe = "rms";
    if (rms && inputs[0].dtype() == tensor::DType::BF16 && output.dtype() == tensor::DType::BF16)
        rms_pipe = "rms_bf16";
    else if (rms && inputs[0].dtype() == tensor::DType::F32 && output.dtype() == tensor::DType::BF16)
        rms_pipe = "rms_f32_bf16";
    const char* kernel = rms ? rms_pipe : output.dtype() == tensor::DType::F16 ? "round_to_half" : "pointwise";
    const auto operand = [&](std::size_t i) -> const tensor::Tensor& { return inputs[i < inputs.size() ? i : 0]; };
    auto status = bind_kernel(encoder, eager(kernel), {operand(0), operand(1), operand(2), output}, geometry);
    if (status && rms) status = bind_buffers(encoder, {inputs[inputs.size() == 4 ? 3 : 0]}, 5);
    if (status) {
        if (rms)
            [encoder dispatchThreadgroups:MTLSizeMake(geometry.count / geometry.width, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        else
            [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return status;
}

auto encode_fused(CommandBatch& batch, Operation operation, std::span<const std::int64_t> attributes, float epsilon,
                  TensorInputs inputs, tensor::Tensor& output, tensor::Tensor* scratch) -> Result<void> {
    using tensor::DType;
    const auto invalid = [](const char* message) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, message});
    };
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const bool kv_cache = (operation == Operation::RELATIVE_ATTENTION || operation == Operation::ATTENTION) &&
                              (index == 1 || index == 2);
        const bool kv_scale = operation == Operation::RELATIVE_ATTENTION && (index == 7 || index == 8);
        const auto dt = inputs[index].dtype();
        const bool ok = kv_cache ? (dt == DType::BF16 || dt == DType::I8 || dt == DType::U8)
                        : kv_scale ? (dt == DType::F32 || dt == DType::F16)
                                   : (dt == DType::F32 || dt == DType::BF16 || dt == DType::I32);
        if (!ok) return invalid("fused Metal operands must be F32/BF16 (or I8/U8 for KV caches)");
    }
    if ((output.dtype() != DType::F32 && output.dtype() != DType::BF16) || output.numel() > UINT32_MAX)
        return invalid("fused Metal output must be F32 or BF16");
    const auto as_float = [&](std::size_t index) {
        return std::bit_cast<float>(static_cast<std::int32_t>(attributes[index]));
    };
    const auto u32 = [](auto value) { return static_cast<std::uint32_t>(value); };
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    Result<void> status;
    const auto kernel = [&](std::string_view name, KernelBuffers buffers, const auto&... bytes) {
        if (status) status = bind_kernel(encoder, eager(name), buffers, bytes...);
    };
    const auto bind_more = [&](KernelBuffers buffers, NSUInteger first) {
        if (status) status = bind_buffers(encoder, buffers, first);
    };
    const auto groups = [&](std::size_t x, std::size_t y, std::size_t threads) {
        if (status)
            [encoder dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    };
    switch (operation) {
        case Operation::ROUTE_EXPERTS: {
            const auto experts = inputs[0].size(-1), top = static_cast<std::size_t>(attributes[0]);
            if (experts > 256 || top > 16 || top > experts || inputs[1].numel() != experts)
                return invalid("Metal expert routing supports up to 256 experts and 16 slots");
            const RouteGeometry geometry{u32(experts), u32(top), as_float(1)};
            kernel(inputs[0].dtype() == DType::BF16 ? "route_experts_bf16" : "route_experts",
                   {inputs[0], inputs[1], output}, geometry);
            groups(inputs[0].numel() / experts, 1, 32);
            break;
        }
        case Operation::RESIDUAL_MIX: {
            const auto sources = inputs.size() - 1;
            const auto& queries = inputs[sources];
            if (sources > 7 || queries.size(0) > 4)
                return invalid("Metal residual mix supports up to 7 sources and 4 queries");
            std::uint32_t bf16_mask = 0u;
            for (std::size_t index = 0; index < sources; ++index)
                if (inputs[index].dtype() == DType::BF16) bf16_mask |= (1u << index);
            const MixGeometry geometry{
                u32(inputs[0].size(0)), u32(queries.size(1)), u32(sources), u32(queries.size(0)), epsilon, bf16_mask};
            const auto source = [&](std::size_t i) -> const tensor::Tensor& { return inputs[i < sources ? i : 0]; };
            kernel("residual_mix",
                   {source(0), source(1), source(2), source(3), source(4), source(5), source(6), queries, output},
                   geometry);
            groups(geometry.tokens, 1, 256);
            break;
        }
        case Operation::SHORT_CONVOLUTION: {
            // Padded form: {width}; ring form: {width, ring[, flags]} with input, state, weight, slot[, taps][,
            // residual].
            const bool padded = attributes.size() == 1;
            const auto width = attributes[0];
            const auto channels = output.size(1);
            std::uint32_t flags = padded ? 8U : 0U;
            const tensor::Tensor* taps = nullptr;
            const tensor::Tensor* residual = nullptr;
            if (padded) {
                if (inputs.size() == 3) taps = &inputs[2];
            } else if (attributes.size() == 3) {
                flags |= static_cast<std::uint32_t>(attributes[2]) & 7U;
                if (flags & 1U) taps = &inputs[4];
                if (flags & 2U) residual = &inputs[inputs.size() - 1];
            } else if (inputs.size() == 5) {
                taps = &inputs[4];
            }
            if (taps) flags |= 1U;
            if (residual && residual->dtype() == DType::BF16) flags |= 16U;
            const ConvolutionGeometry geometry{u32(output.numel()),
                                               u32(channels),
                                               u32(width),
                                               u32(padded ? 1 : attributes[1]),
                                               u32(taps ? taps->size(1) / width : 1),
                                               flags,
                                               epsilon};
            const bool in_bf16 = inputs[0].dtype() == DType::BF16;
            const bool out_bf16 = output.dtype() == DType::BF16;
            if (!in_bf16 && out_bf16)
                return invalid("Metal short convolution requires matching F32 output for F32 input");
            kernel(in_bf16 ? (out_bf16 ? "short_convolution_bf16" : "short_convolution_bf16_f32") : "short_convolution",
                   {inputs[0], padded ? inputs[0] : inputs[1], padded ? inputs[1] : inputs[2],
                    padded ? inputs[0] : inputs[3], taps ? *taps : inputs[0], residual ? *residual : inputs[0], output},
                   geometry);
            if (status)
                [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
        }
        case Operation::L2_CLIP: {
            const auto width = inputs[0].size(-1);
            const ClipGeometry geometry{u32(inputs[0].numel() / width), u32(width),
                                        u32(inputs.size() > 1 ? inputs[1].numel() : 0), epsilon};
            kernel(inputs[0].dtype() == DType::BF16 ? "l2_clip_bf16" : "l2_clip",
                   {inputs[0], inputs[inputs.size() > 1 ? 1 : 0], output}, geometry);
            groups((geometry.rows + 3) / 4, 1, 128);
            break;
        }
        case Operation::RELATIVE_ATTENTION: {
            const auto heads = attributes[0];
            const auto width = inputs[0].size(1) / heads;
            if (width % 32 || width > 256)
                return invalid("Metal relative attention head width must be a multiple of 32 up to 256");
            // One route for every KV kind: Metal 4 MPP tiles from 16 query tokens, then split-KV decode (1..15
            // tokens, VQ or dense) or the generic per-token kernel.
            auto accelerated = encode_relative_attention_mpp(batch, attributes, inputs, output);
            if (!accelerated) return std::unexpected(std::move(accelerated.error()));
            if (*accelerated) return {};
            if (inputs[1].dtype() == DType::U8)
                return encode_relative_attention_vq(batch, attributes, inputs, output, scratch);
            const bool bf16 = inputs[0].dtype() == DType::BF16;
            const bool has_positions = inputs.size() == 7 || inputs.size() == 9;
            const bool has_scales = inputs.size() == 9;
            const auto geometry = relative_attention_geometry(attributes, inputs);
            const auto scale_group = geometry.scale_group;
            const auto tokens = inputs[0].size(0);
            const bool split_decode = scratch && scratch->defined() && tokens >= 1 && tokens <= 15 && width == 128 &&
                                      attributes[1] > 0 && heads % attributes[1] == 0 && heads / attributes[1] <= 4 &&
                                      (!has_scales || scale_group == 32u) && inputs[1].storage_offset() % 8 == 0 &&
                                      inputs[2].storage_offset() % 8 == 0;
            if (split_decode) {
                kernel(bf16 ? "relative_attention_d128_split_bf16" : "relative_attention_d128_split",
                       {inputs[0], inputs[1], inputs[2], inputs[3], inputs[has_positions ? 6 : 0], *scratch}, geometry);
                bind_more({inputs[has_scales ? 7 : 0], inputs[has_scales ? 8 : 0]}, 7);
                if (!status) return status;
                [encoder dispatchThreadgroups:MTLSizeMake(REL_SPLIT_PARTS, u32(attributes[1]), u32(tokens))
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                kernel(bf16 ? "relative_attention_d128_merge_bf16" : "relative_attention_d128_merge",
                       {*scratch, inputs[4], inputs[5], output});
                groups(u32(tokens * heads), 1, 128);
                break;
            }
            kernel(bf16 ? "relative_attention_bf16" : "relative_attention",
                   {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[has_positions ? 6 : 0],
                    output},
                   geometry);
            bind_more({inputs[has_scales ? 7 : 0], inputs[has_scales ? 8 : 0]}, 9);
            groups(inputs[0].size(0), u32(heads), 256);
            break;
        }
        case Operation::BLEND_PROLOGUE:
        case Operation::BLEND_EPILOGUE: {
            const bool prologue = operation == Operation::BLEND_PROLOGUE;
            const bool out_bf16 = output.dtype() == DType::BF16;
            const BlendGeometry geometry{u32(inputs[0].size(1)), epsilon};
            const char* pipe = nullptr;
            if (prologue)
                pipe = out_bf16 ? "blend_prologue_bf16" : "blend_prologue";
            else if (out_bf16)
                pipe = inputs[2].dtype() == DType::BF16 ? "blend_epilogue_bf16" : "blend_epilogue_f32_bf16";
            else
                pipe = "blend_epilogue";
            const auto operand = [&](std::size_t i) -> const tensor::Tensor& {
                return inputs[i < inputs.size() ? i : 0];
            };
            kernel(pipe, {operand(0), operand(1), operand(2), operand(3), output}, geometry);
            groups(inputs[0].size(0), 1, 256);
            break;
        }
        case Operation::CAUSAL_CONVOLUTION: {
            const auto channels = inputs[2].size(1);
            const CausalConvolutionGeometry geometry{u32(output.numel()), u32(channels), u32(inputs[1].size(1))};
            kernel("causal_convolution", {inputs[0], inputs[1], inputs[2], output}, geometry);
            if (status)
                [encoder dispatchThreads:MTLSizeMake(geometry.count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            // Serial dispatch orders the state update after every read of the previous history.
            kernel("causal_convolution_state", {});
            if (status)
                [encoder dispatchThreads:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
        }
        case Operation::GATED_DELTA_RULE: {
            const auto& state = inputs[5];
            const auto key_width = state.size(1), value_width = state.size(2);
            if (key_width > 256) return invalid("Metal gated delta rule supports key widths up to 256");
            const GatedDeltaGeometry geometry{u32(inputs[0].numel() / inputs[0].size(-1)), u32(attributes[0]),
                                              u32(state.size(0)), u32(key_width), u32(value_width)};
            kernel("gated_delta_rule", {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], output},
                   geometry);
            groups(state.size(0), (value_width + 31) / 32, (key_width + 31) / 32 * 32);
            break;
        }
        case Operation::ATTENTION: {
            const auto tokens = inputs[0].size(1);
            const auto heads = attributes[0];
            const auto width = inputs[0].size(2) / heads;
            if (width > 256) return invalid("Metal INT8 attention supports head widths up to 256");
            const AttentionI8Geometry geometry{u32(tokens),
                                               u32(heads),
                                               u32(attributes[1]),
                                               u32(attributes[2]),
                                               u32(attributes[3]),
                                               u32(width),
                                               u32(inputs[1].size(2)),
                                               u32(inputs[4].size(1)),
                                               u32(inputs[1].size(2) / inputs[4].size(1)),
                                               epsilon,
                                               attributes.size() > 6 ? u32(attributes[6]) : 0u};
            auto accelerated = encode_attention_i8_mpp(batch, geometry, inputs, output);
            if (!accelerated) return std::unexpected(std::move(accelerated.error()));
            if (*accelerated) return {};
            kernel("attention_i8", {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], output},
                   geometry);
            groups(tokens, u32(heads), 256);
            break;
        }
        default:
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported fused Metal operation"});
    }
    return status;
}

auto encode_audio_unfold(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor* alpha,
                         tensor::Tensor& output, std::int32_t kernel, std::int32_t stride, std::int32_t padding,
                         std::int32_t dilation) -> Result<void> {
    if (input.dtype() != tensor::DType::F32 || input.dimensions() != 3 || input.size(0) != 1 ||
        output.dtype() != tensor::DType::F32 || output.dimensions() != 3 || output.size(0) != 1 || kernel <= 0 ||
        stride <= 0 || padding < 0 || dilation <= 0 ||
        output.size(2) != input.size(2) * static_cast<std::size_t>(kernel) ||
        (alpha && (alpha->dtype() != tensor::DType::F32 || alpha->numel() != input.size(2))))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal audio unfold"});
    const AudioGeometry geometry{
        static_cast<std::uint32_t>(output.numel()),
        static_cast<std::uint32_t>(input.size(1)),
        static_cast<std::uint32_t>(input.size(2)),
        static_cast<std::uint32_t>(output.size(1)),
        0,
        kernel,
        stride,
        padding,
        dilation,
        alpha ? 1U : 0U,
    };
    return encode_audio(batch, "audio_unfold", input, alpha ? *alpha : input, output, geometry);
}

auto encode_snake(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& alpha, tensor::Tensor& output)
    -> Result<void> {
    if (input.dtype() != tensor::DType::F32 || input.dimensions() != 3 || alpha.dtype() != tensor::DType::F32 ||
        alpha.numel() != input.size(2) || output.dtype() != tensor::DType::F32 ||
        !std::ranges::equal(input.shape(), output.shape()))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal Snake activation"});
    const AudioGeometry geometry{
        static_cast<std::uint32_t>(output.numel()),
        static_cast<std::uint32_t>(input.size(1)),
        static_cast<std::uint32_t>(input.size(2)),
        static_cast<std::uint32_t>(output.size(1)),
        static_cast<std::uint32_t>(output.size(2)),
        0,
        0,
        0,
        0,
        1,
    };
    return encode_audio(batch, "snake_audio", input, alpha, output, geometry);
}

auto encode_conv_transpose_fold(CommandBatch& batch, const tensor::Tensor& projected, const tensor::Tensor& bias,
                                tensor::Tensor& output, std::int32_t kernel, std::int32_t stride, std::int32_t padding,
                                std::int32_t dilation) -> Result<void> {
    if (projected.dtype() != tensor::DType::F32 || projected.dimensions() != 3 || projected.size(0) != 1 ||
        bias.dtype() != tensor::DType::F32 || bias.numel() != output.size(2) || output.dtype() != tensor::DType::F32 ||
        output.dimensions() != 3 || output.size(0) != 1 || projected.size(2) != output.size(2) * kernel ||
        kernel <= 0 || stride <= 0 || padding < 0 || dilation <= 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal transposed convolution fold"});
    const AudioGeometry geometry{
        static_cast<std::uint32_t>(output.numel()),
        static_cast<std::uint32_t>(projected.size(1)),
        static_cast<std::uint32_t>(projected.size(2)),
        static_cast<std::uint32_t>(output.size(1)),
        static_cast<std::uint32_t>(output.size(2)),
        kernel,
        stride,
        padding,
        dilation,
        0,
    };
    return encode_audio(batch, "conv_transpose_fold", projected, bias, output, geometry);
}

auto encode_quantize_cache_i8(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& positions,
                              tensor::Tensor& cache, tensor::Tensor& scales, std::span<const std::int64_t> attributes)
    -> Result<void> {
    if ((input.dtype() != tensor::DType::F32 && input.dtype() != tensor::DType::BF16) ||
        positions.dtype() != tensor::DType::I32 || cache.dtype() != tensor::DType::I8 ||
        scales.dtype() != tensor::DType::F32 || cache.dimensions() != 3 || cache.size(0) != 1 ||
        scales.dimensions() != 2 || scales.size(0) != cache.size(1) || !scales.size(1) ||
        cache.size(2) % scales.size(1) || cache.size(2) / scales.size(1) > 32)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal INT8 KV cache update"});
    const std::uint32_t mode = attributes.size() == 3 ? static_cast<std::uint32_t>(attributes[0]) : 0u;
    const std::uint32_t head_width = attributes.size() == 3 ? static_cast<std::uint32_t>(attributes[1]) : 0u;
    const float param = attributes.size() == 3 ? std::bit_cast<float>(static_cast<std::int32_t>(attributes[2])) : 0.F;
    const auto group_size = static_cast<std::uint32_t>(cache.size(2) / scales.size(1));
    if (mode != 0u && (head_width == 0u || head_width > 256u || group_size != 32u || head_width % 32u != 0u ||
                       static_cast<std::uint32_t>(cache.size(2)) % head_width != 0u))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal fused INT8 KV cache geometry"});
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const QuantizeCacheGeometry geom{static_cast<std::uint32_t>(positions.size(0)),
                                     static_cast<std::uint32_t>(cache.size(2)),
                                     static_cast<std::uint32_t>(scales.size(1)),
                                     static_cast<std::uint32_t>(cache.size(1)),
                                     mode,
                                     head_width,
                                     param};
    const char* kernel = input.dtype() == tensor::DType::BF16 ? "quantize_cache_i8_bf16" : "quantize_cache_i8";
    auto status = bind_kernel(encoder, eager(kernel), {input, positions, cache, scales}, geom);
    if (status) {
        if (mode == 0u)
            [encoder dispatchThreadgroups:MTLSizeMake(geom.groups, geom.tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else
            [encoder dispatchThreadgroups:MTLSizeMake(geom.width / head_width, geom.tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(head_width, 1, 1)];
    }
    return status;
}

auto encode_markov_draft(CommandBatch& batch, TensorInputs inputs, tensor::Tensor& state_latent,
                         tensor::Tensor& partials, tensor::Tensor& output, std::int64_t vocabulary) -> Result<void> {
    using tensor::DType;
    if (inputs.size() != 8)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Metal Markov draft expects 8 inputs"});
    const auto& ctx = inputs[0];
    const auto& base = inputs[1];
    const auto& bias = inputs[2];
    const auto& fold_vals = inputs[3];
    const auto& fold_scales = inputs[4];
    const auto& recurrent = inputs[5];
    const auto& table = inputs[6];
    const auto& anchor = inputs[7];
    const auto count = static_cast<std::uint32_t>(ctx.size(0));
    const auto rank = static_cast<std::uint32_t>(fold_vals.size(1));
    const auto padded_vocab = static_cast<std::uint32_t>(base.size(1));
    const auto vocab = static_cast<std::uint32_t>(vocabulary);
    const auto table_rows = static_cast<std::uint32_t>(table.size(0));
    if (ctx.dtype() != DType::F32 || (base.dtype() != DType::BF16 && base.dtype() != DType::F32) ||
        bias.dtype() != DType::F32 || fold_vals.dtype() != DType::U8 || fold_scales.dtype() != DType::F32 ||
        recurrent.dtype() != DType::F32 || table.dtype() != DType::BF16 || anchor.dtype() != DType::I32 ||
        output.dtype() != DType::I32 || !count || !rank || rank > 512u || (rank & 3u) != 0u ||
        ctx.size(1) != 3 * rank || base.size(0) != count || vocab == 0u || vocab > padded_vocab ||
        bias.numel() != padded_vocab || fold_vals.size(0) != padded_vocab || fold_scales.size(0) != padded_vocab ||
        fold_scales.size(1) != 1 || recurrent.size(0) != 3 * rank || recurrent.size(1) != 2 * rank ||
        table.size(1) != rank || output.numel() != count)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal Markov draft geometry"});
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;

    const std::uint32_t parts = (vocab + 127u) / 128u;
    const char* part_pipe =
        base.dtype() == DType::BF16 ? "markov_fold_argmax_part_bf16" : "markov_fold_argmax_part_f32";
    for (std::uint32_t step = 0u; step < count; ++step) {
        const MarkovDraftGeometry geom{step, rank, vocab, padded_vocab, table_rows, parts};
        if (step > 0u) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        auto status =
            bind_kernel(encoder, eager("markov_rnn_step"), {ctx, recurrent, table, anchor, state_latent, output}, geom);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(rank, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        status =
            bind_kernel(encoder, eager(part_pipe), {state_latent, fold_vals, fold_scales, base, bias, partials}, geom);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake(parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        status = bind_kernel(encoder, eager("markov_fold_argmax_final"), {partials, output}, geom);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return {};
}
} // namespace kidi::metal