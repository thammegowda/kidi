#include "kidi/layers/transformer.h"
#include "kidi/layers/position_encoding.h"
#include <bit>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>

namespace kidi::layers {
using ops::require;
namespace {
auto check_precision(tensor::DType precision) -> void {
    if (precision != tensor::DType::F32 && precision != tensor::DType::BF16 && precision != tensor::DType::I8)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "unsupported parameter precision"});
}
auto split_qkv(ops::Context& context, const Tensor& projected) -> std::array<Tensor, 3> {
    auto width = static_cast<std::int64_t>(projected.size(-1) / 3);
    return {context.slice(projected, 2, 0, width), context.slice(projected, 2, width, width),
            context.slice(projected, 2, 2 * width, width)};
}
} // namespace

LayerNormImpl::LayerNormImpl(std::int32_t hidden_size, float epsilon) : epsilon_(epsilon) {
    if (!std::isfinite(epsilon) || epsilon <= 0)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid normalization epsilon"});
    register_parameter("weight", scale_, {hidden_size}, tensor::DType::F32);
    register_parameter("bias", bias_, {hidden_size}, tensor::DType::F32);
    if (allocate_parameters) {
        const std::vector<float> ones(hidden_size, 1.F);
        require(scale_.copy_from_host(std::as_bytes(std::span(ones))));
    }
}
auto LayerNormImpl::forward(ops::Context& context, const Tensor& input) const -> Tensor {
    return context.layer_norm(input, scale_, bias_, epsilon_);
}
auto LayerNormImpl::forward_residual(ops::Context& context, const Tensor& input, const Tensor& residual) const
    -> std::array<Tensor, 2> {
    return context.residual_layer_norm(input, residual, scale_, bias_, epsilon_);
}
EmbeddingImpl::EmbeddingImpl(std::int32_t vocabulary_size, std::int32_t hidden_size, std::int32_t maximum_position)
    : hidden_size_(hidden_size), maximum_position_(maximum_position) {
    check_precision(module_dtype);
    if (hidden_size <= 0 || hidden_size % 2 || maximum_position <= 0)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid embedding parameters"});
    register_parameter("weight", weight_, {vocabulary_size, hidden_size});
    if (module_dtype == tensor::DType::I8) {
        register_parameter("scale", scale_, {vocabulary_size, 1}, tensor::DType::F32);
        if (allocate_parameters) {
            const std::vector<float> ones(vocabulary_size, 1.F);
            require(scale_.copy_from_host(std::as_bytes(std::span(ones))));
        }
    }
    if (allocate_parameters)
        positions_ = require(sinusoidal_position_encoding(maximum_position_, hidden_size_, device()));
}
auto EmbeddingImpl::forward(ops::Context& context, std::span<const std::int32_t> tokens, std::size_t batch,
                            std::size_t position) const -> Tensor {
    if (!weight_.defined() || !batch || tokens.empty() || tokens.size() % batch ||
        position > static_cast<std::size_t>(maximum_position_) ||
        tokens.size() / batch > static_cast<std::size_t>(maximum_position_) - position)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid embedding token/position dimensions"});
    const auto length = tokens.size() / batch, width = weight_.size(1);
    auto output = require(Tensor::empty(
        {static_cast<std::int64_t>(batch), static_cast<std::int64_t>(length), static_cast<std::int64_t>(width)},
        tensor::DType::F32, context.device()));
    forward_(context, output, tokens, batch, position);
    return output;
}
auto EmbeddingImpl::forward_(ops::Context& context, Tensor& output, std::span<const std::int32_t> tokens,
                             std::size_t batch, std::size_t position) const -> Tensor& {
    if (weight_.defined() && weight_.dtype() == tensor::DType::I8 && !scale_.defined())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "embedding scales have not been initialized"});
    if (!weight_.defined() || !batch || tokens.empty() || tokens.size() % batch ||
        position > static_cast<std::size_t>(maximum_position_) ||
        tokens.size() / batch > static_cast<std::size_t>(maximum_position_) - position)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid embedding token/position dimensions"});
    const auto length = tokens.size() / batch, width = weight_.size(1);
    if (!output.defined() || output.dtype() != tensor::DType::F32 || output.device() != context.device() ||
        output.dimensions() != 3 || output.size(0) != batch || output.size(1) != length || output.size(2) != width)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "embedding output shape or dtype mismatch"});
    auto values = require(output.data<float>());
    if (!positions_.defined())
        positions_ = require(sinusoidal_position_encoding(maximum_position_, hidden_size_, device()));
    auto positions = require(positions_.data<float>());
    auto bytes = require(weight_.host_bytes());
    const auto dtype = weight_.dtype();
    const auto scales = scale_.defined() ? require(scale_.data<float>()) : std::span<const float>{};
    const float scale = std::sqrt(static_cast<float>(width));
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (tokens[index] < 0 || static_cast<std::size_t>(tokens[index]) >= weight_.size(0))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "embedding token outside vocabulary"});
        const auto offset = tokens[index] * width;
        for (std::size_t channel = 0; channel < width; ++channel) {
            float value;
            if (dtype == tensor::DType::I8)
                value = reinterpret_cast<const std::int8_t*>(bytes.data())[offset + channel] * scales[tokens[index]];
            else if (dtype == tensor::DType::BF16)
                value = std::bit_cast<float>(
                    static_cast<std::uint32_t>(reinterpret_cast<const std::uint16_t*>(bytes.data())[offset + channel])
                    << 16);
            else
                value = reinterpret_cast<const float*>(bytes.data())[offset + channel];
            values[index * width + channel] = value * scale + positions[(position + index % length) * width + channel];
        }
    }
    return output;
}
AttentionImpl::AttentionImpl(Shape shape) : output_(shape.hidden, shape.hidden), heads_(shape.heads) {
    if (heads_ <= 0 || shape.hidden % heads_)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid attention dimensions"});
    register_module("output", output_);
}
auto AttentionImpl::forward(ops::Context& context, const Tensor& query, const KeyValue& memory,
                            const Tensor& mask) const -> Tensor {
    return output_->forward(context,
                            context.scaled_dot_product_attention(query, memory.key, memory.value, heads_, mask));
}
FeedForwardImpl::FeedForwardImpl(std::int32_t hidden_size, std::int32_t feed_forward_size)
    : first_(hidden_size, feed_forward_size), second_(feed_forward_size, hidden_size) {
    register_module("first", first_);
    register_module("second", second_);
}
auto FeedForwardImpl::forward(ops::Context& context, const Tensor& input) const -> Tensor {
    return second_->forward(context, context.gelu(first_->forward(context, input)));
}
EncoderBlockImpl::EncoderBlockImpl(Shape shape)
    : qkv_(shape.hidden, 3 * shape.hidden),
      attention_(shape),
      attention_norm_(shape.hidden, shape.epsilon),
      feed_forward_norm_(shape.hidden, shape.epsilon),
      feed_forward_(shape.hidden, shape.feed_forward) {
    register_module("qkv", qkv_);
    register_module("attention", attention_);
    register_module("attention_norm", attention_norm_);
    register_module("feed_forward_norm", feed_forward_norm_);
    register_module("feed_forward", feed_forward_);
}
auto EncoderBlockImpl::forward(ops::Context& context, const Tensor& input, const Tensor& mask) const -> Tensor {
    const auto projected = split_qkv(context, qkv_->forward(context, attention_norm_->forward(context, input)));
    auto [hidden, normalized] = feed_forward_norm_->forward_residual(
        context, input, attention_->forward(context, projected[0], {projected[1], projected[2]}, mask));
    return context.add(hidden, feed_forward_->forward(context, normalized));
}
DecoderBlockImpl::DecoderBlockImpl(Shape shape)
    : qkv_(shape.hidden, 3 * shape.hidden),
      query_(shape.hidden, shape.hidden),
      source_(shape.hidden, 2 * shape.hidden),
      self_attention_(shape),
      cross_attention_(shape),
      self_norm_(shape.hidden, shape.epsilon),
      cross_norm_(shape.hidden, shape.epsilon),
      feed_forward_norm_(shape.hidden, shape.epsilon),
      feed_forward_(shape.hidden, shape.feed_forward) {
    register_module("qkv", qkv_);
    register_module("query", query_);
    register_module("source", source_);
    register_module("self_attention", self_attention_);
    register_module("cross_attention", cross_attention_);
    register_module("self_norm", self_norm_);
    register_module("cross_norm", cross_norm_);
    register_module("feed_forward_norm", feed_forward_norm_);
    register_module("feed_forward", feed_forward_);
}
auto DecoderBlockImpl::project_source(ops::Context& context, const Tensor& input) const -> KeyValue {
    auto projected = source_->forward(context, input);
    auto width = static_cast<std::int64_t>(input.size(2));
    return {context.slice(projected, 2, 0, width), context.slice(projected, 2, width, width)};
}
auto DecoderBlockImpl::forward(ops::Context& context, const Tensor& input, const KeyValue& source,
                               const Tensor& source_mask, const Tensor& self_mask, KeyValue* cache,
                               const Tensor& cache_index) const -> Tensor {
    auto projected = split_qkv(context, qkv_->forward(context, self_norm_->forward(context, input)));
    KeyValue memory{projected[1], projected[2]};
    if (cache) {
        context.scatter_(cache->key, memory.key, cache_index);
        context.scatter_(cache->value, memory.value, cache_index);
        memory = *cache;
    }
    auto [self_residual, normalized_self] = cross_norm_->forward_residual(
        context, input, self_attention_->forward(context, projected[0], memory, self_mask));
    auto [hidden, normalized] = feed_forward_norm_->forward_residual(
        context, self_residual,
        cross_attention_->forward(context, query_->forward(context, normalized_self), source, source_mask));
    return context.add(hidden, feed_forward_->forward(context, normalized));
}
VisionAttentionImpl::VisionAttentionImpl(std::int32_t hidden, std::int32_t heads)
    : hidden_(hidden), heads_(heads), qkv_(hidden, 3 * hidden, true, true), proj_(hidden, hidden, true, true) {
    if (hidden <= 0 || heads <= 0 || hidden % heads || (hidden / heads) % 2)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid vision attention dimensions"});
    register_module("qkv", qkv_);
    register_module("proj", proj_);
}

auto VisionAttentionImpl::forward(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                                  std::int64_t segments) const -> Tensor {
    // Bounds CPU attention scores to rows x segment length per head.
    constexpr std::int64_t ROWS = 256;
    if (input.dimensions() != 3 || input.size(1) <= 0 || segments <= 0 || input.size(1) % segments)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid vision attention segment count"});
    const auto length = static_cast<std::int64_t>(input.size(1));
    std::vector<std::int64_t> boundaries;
    boundaries.reserve(static_cast<std::size_t>(segments) + 1);
    for (std::int64_t index = 0; index <= segments; ++index) boundaries.push_back(index * (length / segments));
    return run(context, input, cosine, sine, boundaries, ROWS);
}

auto VisionAttentionImpl::forward_segments(ops::Context& context, const Tensor& input, const Tensor& cosine,
                                           const Tensor& sine,
                                           std::span<const std::int64_t> boundaries) const -> Tensor {
    // Spatial windows run whole; the equal-segment API retains its CPU row bound.
    return run(context, input, cosine, sine, boundaries, std::numeric_limits<std::int64_t>::max());
}

auto VisionAttentionImpl::run(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                              std::span<const std::int64_t> boundaries, std::int64_t rows) const -> Tensor {
    if (input.dimensions() != 3 || input.size(0) != 1 || input.size(2) != hidden_ || boundaries.size() < 2 ||
        boundaries.front() != 0 || boundaries.back() != static_cast<std::int64_t>(input.size(1)))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid vision attention boundaries"});
    for (std::size_t index = 1; index < boundaries.size(); ++index)
        if (boundaries[index] <= boundaries[index - 1])
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "vision attention boundaries must increase"});
    const auto length = static_cast<std::int64_t>(input.size(1));
    const auto width = hidden_ / heads_;
    const auto packed = qkv_->forward(context, input);
    const auto rotate = [&](std::int64_t index) {
        const auto shaped =
            context.reshape(context.slice(packed, 2, index * hidden_, hidden_), {1, length, heads_, width});
        return context.reshape(context.rotary(shaped, cosine, sine), {1, length, hidden_});
    };
    const auto query = rotate(0), key = rotate(1);
    const auto value = context.slice(packed, 2, 2 * hidden_, hidden_);
    const auto scale = 1.F / std::sqrt(static_cast<float>(width));
    Tensor mask;
    auto attended = require(Tensor::empty({1, length, hidden_}, query.dtype(), context.device()));
    for (std::size_t index = 1; index < boundaries.size(); ++index) {
        const auto start = boundaries[index - 1], segment = boundaries[index] - start;
        if (!mask.defined() || mask.size(3) != segment)
            mask = require(Tensor::zeros({1, 1, 1, segment}, tensor::DType::F32, context.device()));
        const auto segment_key = context.slice(key, 1, start, segment);
        const auto segment_value = context.slice(value, 1, start, segment);
        for (std::int64_t row = 0; row < segment; row += rows) {
            const auto count = std::min(rows, segment - row);
            context.copy_slice_(
                attended,
                context.grouped_query_attention(context.slice(query, 1, start + row, count), segment_key, segment_value,
                                                heads_, heads_, mask, scale),
                1, start + row);
        }
    }
    return proj_->forward(context, attended);
}

} // namespace kidi::layers
