#include "kidi/layers/gemma4.h"

#include <algorithm>
#include <array>
#include <limits>

namespace kidi::layers {
using ops::require;

Gemma4AttentionImpl::Gemma4AttentionImpl(std::int32_t hidden, std::int32_t heads, std::int32_t key_heads,
                                         std::int32_t head_width, float epsilon, bool shared, std::int32_t packed_bits,
                                         std::int32_t group_size)
    : query_(hidden, heads * head_width, true, false, packed_bits, false, group_size),
      output_(heads * head_width, hidden, true, false, packed_bits, false, group_size),
      query_norm_(head_width, epsilon),
      heads_(heads),
      key_heads_(key_heads),
      head_width_(head_width) {
    register_module("q_proj", query_);
    register_module("o_proj", output_);
    register_module("q_norm", query_norm_);
    if (!shared) {
        key_value_ = Linear(hidden, 2 * key_heads * head_width, true, false, packed_bits, false, group_size);
        key_norm_ = RmsNorm(head_width, epsilon);
        value_norm_ = RmsNorm(head_width, epsilon, false);
        register_module("kv_proj", key_value_);
        register_module("k_norm", key_norm_);
        if (packed_bits) {
            register_parameter("k_cache_scale", key_scale_, {}, tensor::DType::F32, allocate_parameters,
                               tensor::Device::cpu());
            register_parameter("v_cache_scale", value_scale_, {}, tensor::DType::F32, allocate_parameters,
                               tensor::Device::cpu());
        }
    }
}
auto Gemma4AttentionImpl::forward(ops::Context& context, const Tensor& input, KeyValue& cache, std::size_t position,
                                  const Tensor& mask, const Tensor& cosine, const Tensor& sine,
                                  std::int64_t key_start) const -> Tensor {
    const std::array segments{Gemma4AttentionSegment{&cache, position, input.size(1), &mask, key_start}};
    return forward_segments(context, input, segments, cosine, sine);
}
auto Gemma4AttentionImpl::has_cache_scales() const -> bool {
    if (!key_value_ || !key_scale_.defined() || !value_scale_.defined()) return false;
    const auto key_scale = key_scale_.data<float>(), value_scale = value_scale_.data<float>();
    return key_scale && value_scale && (*key_scale)[0] > 0 && (*value_scale)[0] > 0;
}
auto Gemma4AttentionImpl::cache_quantization() const -> std::array<ops::BlockwiseQuantization, 2> {
    if (!has_cache_scales())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Gemma attention has no positive cache calibration scales"});
    const auto width = static_cast<std::size_t>(head_width_);
    return {ops::BlockwiseQuantization{{require(key_scale_.data<float>())[0]}, {0}, width},
            ops::BlockwiseQuantization{{require(value_scale_.data<float>())[0]}, {0}, width}};
}
auto Gemma4AttentionImpl::forward_segments(ops::Context& context, const Tensor& raw_input,
                                           std::span<const Gemma4AttentionSegment> segments, const Tensor& cosine,
                                           const Tensor& sine, bool cache_only,
                                           const ops::ProjectionPrologue& fused_prologue) const -> Tensor {
    // Query and key/value share the prologue; run it once unless both projections fuse it.
    const bool fused = context.fuses(raw_input, fused_prologue);
    const auto input = fused ? raw_input : context.apply(raw_input, fused_prologue);
    const auto prologue = fused ? fused_prologue : ops::ProjectionPrologue{};
    const auto length = static_cast<std::int64_t>(input.size(1));
    std::size_t total = 0;
    for (const auto& segment : segments) {
        if (!segment.cache || (!segment.mask && (!segment.query_positions || !segment.key_extent)) || !segment.length ||
            segment.length > input.size(1) - total ||
            (segment.unique_indices && !segment.index) ||
            segment.position > segment.cache->key.size(1) ||
            segment.length > segment.cache->key.size(1) - segment.position)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed attention segment"});
        total += segment.length;
    }
    if (segments.empty() || total != input.size(1))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "attention segments do not cover input"});
    const auto reshape = [&](const Tensor& value, std::int32_t heads) {
        return context.reshape(value, {1, length, heads, head_width_});
    };
    Tensor query, key, value;
    if (!cache_only)
        query = query_norm_->forward_rotary(context, reshape(query_->forward(context, input, prologue), heads_), cosine, sine);
    ops::BlockwiseQuantization key_quantization, value_quantization;
    // A byte cache rounds and clamps inside its own cast, so the separate rounding pass would be redundant.
    const auto byte_cache = segments.front().cache->key.dtype() == tensor::DType::I8;
    if (key_value_) {
        const auto kv_width = static_cast<std::int64_t>(key_heads_ * head_width_);
        const auto kv = key_value_->forward(context, input, prologue);
        if (context.device().profile().host) {
            key = key_norm_->forward_rotary_slice(context, kv, cosine, sine, key_heads_, head_width_, 0, 0, length);
        } else {
            key = key_norm_->forward_rotary(context, reshape(context.slice(kv, -1, 0, kv_width), key_heads_), cosine,
                                            sine);
        }
        value = value_norm_->forward(context, reshape(context.slice(kv, -1, kv_width, kv_width), key_heads_));
        if (key_scale_.defined()) {
            const auto key_scale = require(key_scale_.data<float>())[0];
            const auto value_scale = require(value_scale_.data<float>())[0];
            key_quantization = {{key_scale}, {0}, static_cast<std::size_t>(head_width_)};
            value_quantization = {{value_scale}, {0}, static_cast<std::size_t>(head_width_)};
            if (!byte_cache && context.precision() != core::InferencePrecision::Q8) {
                key = context.static_round(key, key_scale);
                value = context.static_round(value, value_scale);
            }
        }
        key = context.reshape(key, {1, length, key_heads_ * head_width_});
        value = context.reshape(value, {1, length, key_heads_ * head_width_});
    }
    const auto prefix = [&](const Tensor& memory, std::int64_t extent) {
        if (memory.dimensions() != 3 || memory.size(0) != 1)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Gemma 4 cache must contain one sequence"});
        auto rows = require(memory.select(0, 0));
        auto view = require(rows.narrow(0, 0, extent));
        return context.reshape(view, {1, extent, static_cast<std::int64_t>(memory.size(2))});
    };
    if (!cache_only) query = context.reshape(query, {1, length, heads_ * head_width_});
    std::vector<Tensor> outputs;
    Tensor single_output;
    if (segments.size() > 1) outputs.reserve(segments.size());
    std::size_t offset = 0;
    for (const auto& segment : segments) {
        auto& cache = *segment.cache;
        if (key_value_) {
            auto keys = context.slice(key, 1, offset, segment.length);
            auto values = context.slice(value, 1, offset, segment.length);
            if (byte_cache) {
                keys = context.cast(keys, tensor::DType::I8, key_quantization.scales[0]);
                values = context.cast(values, tensor::DType::I8, value_quantization.scales[0]);
                cache.key_quantization = key_quantization;
                cache.value_quantization = value_quantization;
            } else if (!segment.index) {
                // Scatter converts on write when the backend accepts the cache dtype; contiguous copies do not.
                keys = context.cast(keys, cache.key.dtype());
                values = context.cast(values, cache.value.dtype());
            }
            if (segment.index) {
                if (segment.unique_indices && context.device().kind == tensor::DeviceKind::CUDA) {
                    context.scatter_unique_(cache.key, keys, *segment.index);
                    context.scatter_unique_(cache.value, values, *segment.index);
                } else {
                    context.scatter_(cache.key, keys, *segment.index);
                    context.scatter_(cache.value, values, *segment.index);
                }
            } else {
                context.copy_slice_(cache.key, keys, 1, segment.position);
                context.copy_slice_(cache.value, values, 1, segment.position);
            }
        }
        if (cache_only) {
            offset += segment.length;
            continue;
        }
        const auto extent = segment.key_extent
                                ? segment.key_extent
                                : static_cast<std::int64_t>(segment.mask->size(-1)) + segment.key_start;
        if (extent <= segment.key_start || static_cast<std::size_t>(extent) > cache.key.size(1))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "attention segment key extent is outside its cache"});
        const auto segment_query = context.slice(query, 1, offset, segment.length);
        auto attended = segment.query_positions
                            ? context.grouped_query_attention_causal(
                                  segment_query, prefix(cache.key, extent), prefix(cache.value, extent), heads_,
                                  key_heads_, *segment.query_positions, segment.attention_window, 1.F,
                                  segment.key_start, cache.key_quantization, cache.value_quantization)
                            : context.grouped_query_attention(segment_query, prefix(cache.key, extent),
                                                              prefix(cache.value, extent), heads_, key_heads_,
                                                              *segment.mask, 1.F, segment.key_start,
                                                              cache.key_quantization, cache.value_quantization);
        if (segments.size() == 1)
            single_output = std::move(attended);
        else
            outputs.push_back(std::move(attended));
        offset += segment.length;
    }
    if (cache_only) return {};
    auto hidden = segments.size() == 1 ? single_output : context.concat(outputs, 1);
    return output_->forward(context, hidden);
}
Gemma4BlockImpl::Gemma4BlockImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t heads,
                                 std::int32_t key_heads, std::int32_t head_width, std::int32_t per_layer_width,
                                 float epsilon, bool shared, std::int32_t mlp_bits, std::int32_t attention_bits,
                                 std::int32_t per_layer_bits, std::int32_t mlp_group_size,
                                 std::int32_t attention_group_size, std::int32_t per_layer_group_size)
    : attention_(hidden, heads, key_heads, head_width, epsilon, shared, attention_bits, attention_group_size),
      feed_forward_(hidden, intermediate, mlp_bits, GatedActivation::GELU, mlp_group_size),
      input_norm_(hidden, epsilon),
      attention_norm_(hidden, epsilon),
      pre_feed_forward_norm_(hidden, epsilon),
      post_feed_forward_norm_(hidden, epsilon) {
    register_module("self_attn", attention_);
    register_module("mlp", feed_forward_);
    register_module("input_layernorm", input_norm_);
    register_module("post_attention_layernorm", attention_norm_);
    register_module("pre_feedforward_layernorm", pre_feed_forward_norm_);
    register_module("post_feedforward_layernorm", post_feed_forward_norm_);
    if (per_layer_width > 0) {
        per_layer_norm_ = RmsNorm(hidden, epsilon);
        per_layer_gate_ = Linear(hidden, per_layer_width, true, false, per_layer_bits, false, per_layer_group_size);
        per_layer_projection_ =
            Linear(per_layer_width, hidden, true, false, per_layer_bits, false, per_layer_group_size);
        register_module("post_per_layer_input_norm", per_layer_norm_);
        register_module("per_layer_input_gate", per_layer_gate_);
        register_module("per_layer_projection", per_layer_projection_);
    }
    register_parameter("layer_scalar", scalar_, {1}, tensor::DType::F32);
    if (scalar_.defined()) scalar_ = require(Tensor::from_host({1}, std::span<const float>(std::array{1.F}), device()));
}
auto Gemma4BlockImpl::forward(ops::Context& context, const Tensor& input, const Tensor& per_layer_input,
                              KeyValue& cache, std::size_t position, const Tensor& mask, const Tensor& cosine,
                              const Tensor& sine, std::int64_t key_start) const -> Tensor {
    const std::array segments{Gemma4AttentionSegment{&cache, position, input.size(1), &mask, key_start}};
    return forward_segments(context, input, per_layer_input, segments, cosine, sine);
}
auto Gemma4BlockImpl::forward_segments(ops::Context& context, const Tensor& input, const Tensor& per_layer_input,
                                       std::span<const Gemma4AttentionSegment> segments, const Tensor& cosine,
                                       const Tensor& sine, bool cache_only) const -> Tensor {
    // Prefill projection prologues avoid materializing their normalized inputs.
    auto attended = attention_->forward_segments(context, input, segments, cosine, sine, cache_only,
                                                 input_norm_->prologue());
    if (cache_only) return {};
    auto hidden = attention_norm_->forward_residual(context, attended, input);
    const auto feed_forward = feed_forward_->forward(context, hidden, pre_feed_forward_norm_->prologue());
    if (!per_layer_projection_)
        return post_feed_forward_norm_->forward_residual(context, feed_forward, hidden, scalar_);
    hidden = post_feed_forward_norm_->forward_residual(context, feed_forward, hidden);
    auto gate = per_layer_gate_->forward(context, hidden);
    auto projected = per_layer_projection_->forward(context, context.gelu_multiply(gate, per_layer_input));
    return per_layer_norm_->forward_residual(context, projected, hidden, scalar_);
}
} // namespace kidi::layers