#include "kidi/layers/decoder.h"
#include "kidi/tensor/external.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace kidi::layers {
using ops::require;

namespace {
auto gate_up_width(std::int32_t intermediate) -> std::int32_t {
    if (intermediate <= 0 || intermediate > std::numeric_limits<std::int32_t>::max() / 2)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid gated feed-forward width"});
    return 2 * intermediate;
}
auto table_device() -> tensor::Device { return module_device.parameter_device(tensor::ParameterRole::EMBEDDING); }
} // namespace

RmsNormImpl::RmsNormImpl(std::int32_t width, float epsilon, bool learned, bool quantized)
    : target_device_(module_device), epsilon_(epsilon) {
    const auto storage = module_device.parameter_device(
        tensor::ParameterRole::NORMALIZATION,
        quantized ? tensor::ParameterKind::PREPARED_VECTOR : tensor::ParameterKind::FLOAT);
    if (quantized && (!learned || module_dtype != tensor::DType::I8))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "quantized RMS normalization requires learned INT8 state"});
    if (learned && quantized) {
        qstate_.emplace();
        register_parameter("weight", weight_, {width}, tensor::DType::I8, allocate_parameters, storage);
        register_parameter("scale", qstate_->scale, {1}, tensor::DType::F32, allocate_parameters, storage);
    } else if (learned)
        register_parameter("weight", weight_, {width}, tensor::DType::F32, allocate_parameters, storage);
    else
        weight_ = require(Tensor::empty({width}, tensor::DType::F32, device()));
    if (weight_.defined() && !quantized) {
        const std::vector<float> ones(width, 1.F);
        require(weight_.copy_from_host(std::as_bytes(std::span(ones))));
    }
}
auto RmsNormImpl::weight() const -> const Tensor& {
    return qstate_ ? qstate_->decode_vector(weight_, "RMS normalization", target_device_) : weight_;
}
auto RmsNormImpl::forward(ops::Context& context, const Tensor& input) const -> Tensor {
    return context.rms_norm(input, weight(), epsilon_);
}
auto RmsNormImpl::forward_sigmoid_gate(ops::Context& context, const Tensor& input, const Tensor& gate) const -> Tensor {
    return context.rms_norm_sigmoid_gate(input, weight(), gate, epsilon_);
}
auto RmsNormImpl::prologue() const -> ops::ProjectionPrologue {
    return {.kind = ops::ProjectionPrologue::Kind::RMS_NORM, .scale = &weight(), .epsilon = epsilon_};
}
auto RmsNormImpl::forward_rotary(ops::Context& context, const Tensor& input, const Tensor& cosine,
                                 const Tensor& sine) const -> Tensor {
    return context.rms_rotary(input, weight(), cosine, sine, epsilon_);
}
auto RmsNormImpl::forward_rotary_slice(ops::Context& context, const Tensor& input, const Tensor& cosine,
                                       const Tensor& sine, std::int64_t heads, std::int64_t width,
                                       std::int64_t channel_offset, std::int64_t sequence_offset,
                                       std::int64_t sequence_length) const -> Tensor {
    return context.rms_rotary_slice(input, weight(), cosine, sine, epsilon_, heads, width, channel_offset,
                                    sequence_offset, sequence_length);
}
auto RmsNormImpl::forward_axial_rotary(ops::Context& context, const Tensor& input, const Tensor& cosine,
                                       const Tensor& sine) const -> Tensor {
    return context.rms_axial_rotary(input, weight(), cosine, sine, epsilon_);
}
auto RmsNormImpl::forward_residual(ops::Context& context, const Tensor& input, const Tensor& residual,
                                   const Tensor& output_scale) const -> Tensor {
    return context.rms_norm_residual(input, weight(), residual, epsilon_, output_scale);
}
TokenEmbeddingImpl::TokenEmbeddingImpl(std::int32_t vocabulary, std::int32_t width, float scale,
                                       std::int32_t packed_bits, std::int32_t scale_groups)
    : width_(width), packed_bits_(packed_bits), scale_(scale) {
    const auto storage = table_device();
    if (packed_bits) {
        if ((packed_bits != 2 && packed_bits != 4 && packed_bits != 8) || width % (8 / packed_bits) ||
            scale_groups <= 0 || width % scale_groups)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed embedding dimensions"});
        register_parameter("embedding_quantized", weight_, {vocabulary, width / (8 / packed_bits)}, tensor::DType::U8,
                           allocate_parameters, storage);
        register_parameter("embedding_scale", quantization_scale_, {vocabulary, scale_groups}, tensor::DType::F32,
                           allocate_parameters, storage);
        return;
    }
    if (module_dtype != tensor::DType::F32 && module_dtype != tensor::DType::BF16 && module_dtype != tensor::DType::I8)
        throw ops::Failure({ErrorCode::UNSUPPORTED, "token embeddings require FP32, BF16, or INT8 weights"});
    register_parameter("weight", weight_, {vocabulary, width}, module_dtype, allocate_parameters, storage);
    if (module_dtype == tensor::DType::I8)
        register_parameter("scale", quantization_scale_, {vocabulary, 1}, tensor::DType::F32, allocate_parameters,
                           storage);
}
auto TokenEmbeddingImpl::external() const -> bool { return tensor::is_external(weight_); }
auto TokenEmbeddingImpl::forward(ops::Context& context, std::span<const std::int32_t> tokens) const -> Tensor {
    if (!weight_.defined() || tokens.empty())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "uninitialized embedding or empty tokens"});
    const bool outside = external();
    if (!outside && context.device().profile().embedding)
        return forward(
            context, require(Tensor::from_host({static_cast<std::int64_t>(tokens.size())}, tokens, context.device())));
    for (auto token : tokens)
        if (token < 0 || static_cast<std::size_t>(token) >= weight_.size(0))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "embedding token outside vocabulary"});
    const auto width = static_cast<std::size_t>(width_);
    auto output = require(Tensor::empty({1, static_cast<std::int64_t>(tokens.size()), static_cast<std::int64_t>(width)},
                                        tensor::DType::F32));
    // External tables are gathered into a compact buffer, so row `index` holds token `tokens[index]`.
    std::vector<std::byte> gathered;
    std::span<const std::byte> bytes;
    if (outside) {
        gathered.resize(tokens.size() * (weight_.nbytes() / weight_.size(0)));
        require(tensor::gather_rows(weight_, tokens, gathered));
        bytes = gathered;
    } else {
        bytes = require(weight_.host_bytes());
    }
    const auto row = [&](std::size_t index) { return outside ? index : static_cast<std::size_t>(tokens[index]); };
    auto values = require(output.data<float>());
    if (packed_bits_ || weight_.dtype() == tensor::DType::I8) {
        const auto bits = packed_bits_ ? packed_bits_ : 8;
        const std::uint8_t sign_mask = unsigned_packed_ ? (bits == 2 ? 0xaaU : bits == 4 ? 0x88U : 0U) : 0U;
        const auto scales = require(quantization_scale_.data<float>());
        const auto groups = quantization_scale_.size(1), group_width = width / groups;
        const auto data = reinterpret_cast<const std::uint8_t*>(bytes.data());
        for (std::size_t index = 0; index < tokens.size(); ++index)
            for (std::size_t channel = 0; channel < width; ++channel) {
                const auto offset = row(index) * width + channel;
                const auto byte = static_cast<std::uint8_t>(data[offset / (8 / bits)] ^ sign_mask);
                const auto raw = (byte >> ((offset % (8 / bits)) * bits)) & ((1 << bits) - 1);
                const auto integer = (raw ^ (1 << (bits - 1))) - (1 << (bits - 1));
                values[index * width + channel] =
                    integer * scales[tokens[index] * groups + channel / group_width] * scale_;
            }
        return require(output.to(context.device()));
    }
    for (std::size_t index = 0; index < tokens.size(); ++index)
        for (std::size_t channel = 0; channel < width; ++channel) {
            const auto offset = row(index) * width + channel;
            const auto value =
                weight_.dtype() == tensor::DType::BF16
                    ? std::bit_cast<float>(
                          static_cast<std::uint32_t>(reinterpret_cast<const std::uint16_t*>(bytes.data())[offset])
                          << 16)
                    : reinterpret_cast<const float*>(bytes.data())[offset];
            values[index * width + channel] = value * scale_;
        }
    return require(output.to(context.device()));
}
auto TokenEmbeddingImpl::forward(ops::Context& context, const Tensor& tokens) const -> Tensor {
    if (!weight_.defined() || tokens.dtype() != tensor::DType::I32 || tokens.dimensions() != 1 || !tokens.numel())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "token embeddings require a nonempty I32 token vector"});
    if (external()) {
        context.synchronize();
        const auto bytes = require(tokens.copy_to_host());
        return forward(context, std::span(reinterpret_cast<const std::int32_t*>(bytes.data()), tokens.numel()));
    }
    if (!context.device().profile().embedding) {
        context.synchronize();
        return forward(context, require(tokens.data<std::int32_t>()));
    }
    const auto bits = packed_bits_ ? packed_bits_ : weight_.dtype() == tensor::DType::I8 ? 8 : 0;
    return context.embedding(tokens, weight_, quantization_scale_, width_, bits, scale_, unsigned_packed_);
}
auto TokenEmbeddingImpl::forward_sum(ops::Context& context, const Tensor& tokens) const -> Tensor {
    const auto bits = packed_bits_ ? packed_bits_ : weight_.dtype() == tensor::DType::I8 ? 8 : 0;
    return context.embedding_sum(tokens, weight_, quantization_scale_, width_, bits, scale_);
}
GatedFeedForwardImpl::GatedFeedForwardImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t packed_bits,
                                           GatedActivation activation, std::int32_t group_size)
    : gate_up_(hidden, gate_up_width(intermediate), true, false, packed_bits, false, group_size),
      down_(intermediate, hidden, true, false, packed_bits, false, group_size),
      activation_(activation) {
    register_module("gate_up_proj", gate_up_);
    register_module("down_proj", down_);
}
auto GatedFeedForwardImpl::forward(ops::Context& context, const Tensor& input) const -> Tensor {
    return forward(context, input, {});
}
auto GatedFeedForwardImpl::forward(ops::Context& context, const Tensor& input,
                                   const ops::ProjectionPrologue& prologue) const -> Tensor {
    const auto& profile = context.device().profile();
    const auto kernel = activation_ == GatedActivation::GELU ? profile.gelu_kernel : profile.silu_kernel;
    const bool fused_silu = activation_ == GatedActivation::SILU;
    if (kernel == tensor::FeedForwardKernel::PACKED_GATE &&
        (fused_silu || input.dtype() == tensor::DType::BF16 || context.device().kind == tensor::DeviceKind::CUDA)) {
        // Two quantization islands: [prologue -> gate_up] and [GELU gate -> down].
        const auto projected = gate_up_->forward(context, input, prologue);
        if (fused_silu) return down_->forward(context, context.silu_gate(projected));
        return down_->forward(context, projected, {.kind = ops::ProjectionPrologue::Kind::GELU_GATE});
    }
    if (prologue.kind != ops::ProjectionPrologue::Kind::NONE)
        return forward(context, context.apply(input, prologue), {});
    const auto rows = input.numel() / input.size(-1);
    const bool per_channel = gate_up_->group_size_ == gate_up_->input_size_ && down_->group_size_ == down_->input_size_;
    const bool aligned_packed = per_channel && gate_up_->input_size_ % 128 == 0 && down_->input_size_ % 32 == 0;
    const bool small_fusion = kernel == tensor::FeedForwardKernel::PACKED_SMALL && rows < 4 && aligned_packed;
    const bool low_bit_prefill = activation_ == GatedActivation::GELU && profile.gelu_low_bit_prefill_max_width > 0 &&
                                 rows >= 32 && aligned_packed &&
                                 gate_up_->input_size_ <= profile.gelu_low_bit_prefill_max_width &&
                                 (gate_up_->packed_bits_ == 2 || gate_up_->packed_bits_ == 4);
    const bool large_fusion = (kernel == tensor::FeedForwardKernel::PACKED_LARGE && per_channel &&
                               rows >= (activation_ == GatedActivation::GELU ? 32 : 4)) ||
                              low_bit_prefill;
    const bool packed_fusion =
        kernel == tensor::FeedForwardKernel::PACKED_INT8 && rows >= 4 && per_channel && gate_up_->packed_bits_ == 8;
    if ((large_fusion || small_fusion || packed_fusion) && gate_up_->packed_bits_ &&
        gate_up_->packed_bits_ == down_->packed_bits_) {
        const Tensor& gate_input = gate_up_->input_scale_;
        const Tensor& gate_output = gate_up_->output_scale_;
        const Tensor& down_input = down_->input_scale_;
        const Tensor& down_output = down_->output_scale_;
        const auto gate_input_scale = require(gate_input.data<float>())[0];
        const auto gate_output_scale = require(gate_output.data<float>())[0];
        const auto down_input_scale = require(down_input.data<float>())[0];
        const auto down_output_scale = require(down_output.data<float>())[0];
        if (gate_input_scale > 0 && gate_output_scale > 0 && down_input_scale > 0 && down_output_scale > 0) {
            const auto output = context.gated_feed_forward(
                input, gate_up_->weight_, gate_up_->packed_scale_, down_->weight_, down_->packed_scale_,
                gate_up_->packed_bits_, gate_up_->input_size_, down_->input_size_, gate_input_scale, gate_output_scale,
                down_input_scale, down_output_scale, fused_silu);
            return output;
        }
        const bool uncalibrated =
            gate_input_scale == 0 && gate_output_scale == 0 && down_input_scale == 0 && down_output_scale == 0;
        if (!small_fusion && !uncalibrated)
            throw ops::Failure({ErrorCode::UNSUPPORTED, "fused feed-forward requires positive trained scales"});
    }
    if (kernel == tensor::FeedForwardKernel::PACKED_LARGE && !large_fusion) {
        const auto projected = gate_up_->forward(context, input);
        return down_->forward(context, fused_silu ? context.silu_gate(projected) : context.gelu_gate(projected));
    }
    return forward_stages(context, input).output;
}
auto GatedFeedForwardImpl::forward_stages(ops::Context& context, const Tensor& input) const -> GatedFeedForwardStages {
    const auto projected = gate_up_->forward(context, input);
    const auto intermediate = static_cast<std::int64_t>(projected.size(-1) / 2);
    const auto gate = context.slice(projected, -1, 0, intermediate);
    const auto up = context.slice(projected, -1, intermediate, intermediate);
    Tensor hidden;
    if (activation_ == GatedActivation::GELU) {
        hidden = context.gelu_multiply(gate, up);
    } else {
        hidden = context.silu_multiply(gate, up);
    }
    return {gate, up, hidden, down_->forward(context, hidden)};
}

} // namespace kidi::layers
