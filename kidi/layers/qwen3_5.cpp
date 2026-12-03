#include "kidi/layers/qwen3_5.h"

#include <cmath>

namespace kidi::layers {

Qwen3_5GatedDeltaNetImpl::Qwen3_5GatedDeltaNetImpl(Qwen3_5Shape shape)
    : input_(shape.common.hidden,
             2 * shape.linear_key_heads * shape.linear_key_width +
                 2 * shape.linear_value_heads * shape.linear_value_width + 2 * shape.linear_value_heads,
             true, false),
      output_(shape.linear_value_heads * shape.linear_value_width, shape.common.hidden, true, false),
      norm_(shape.linear_value_width, shape.common.epsilon),
      key_heads_(shape.linear_key_heads),
      value_heads_(shape.linear_value_heads),
      key_width_(shape.linear_key_width),
      value_width_(shape.linear_value_width),
      convolution_width_(2 * shape.linear_key_heads * shape.linear_key_width +
                         shape.linear_value_heads * shape.linear_value_width),
      value_dim_(shape.linear_value_heads * shape.linear_value_width) {
    if (key_heads_ <= 0 || value_heads_ <= 0 || value_heads_ % key_heads_ || key_width_ <= 0 || value_width_ <= 0 ||
        shape.convolution_kernel < 2)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 linear attention dimensions"});
    register_module("in_proj", input_);
    register_module("out_proj", output_);
    register_module("norm", norm_);
    register_parameter("conv1d", convolution_, {convolution_width_, 1, shape.convolution_kernel}, tensor::DType::F32);
    register_parameter("A_log", a_log_, {value_heads_}, tensor::DType::F32);
    register_parameter("dt_bias", dt_bias_, {value_heads_}, tensor::DType::F32);
}

auto Qwen3_5GatedDeltaNetImpl::forward(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state) const
    -> Tensor {
    const auto batch = static_cast<std::int64_t>(input.size(0));
    const auto tokens = static_cast<std::int64_t>(input.size(1));
    const auto projected = input_->forward(context, input);
    const auto mixed = context.slice(projected, -1, 0, convolution_width_);
    const auto gate = context.slice(projected, -1, convolution_width_, value_dim_);
    const auto b = context.slice(projected, -1, convolution_width_ + value_dim_, value_heads_);
    const auto a = context.slice(projected, -1, convolution_width_ + value_dim_ + value_heads_, value_heads_);
    const auto weight =
        context.reshape(convolution_, {convolution_width_, static_cast<std::int64_t>(convolution_.size(2))});
    const auto convolved = context.causal_convolution_silu(mixed, weight, state.convolution);
    const auto core = context.gated_delta_rule(convolved, a, b, a_log_, dt_bias_, state.recurrent, key_heads_);
    const std::vector<std::int64_t> heads{batch, tokens, value_heads_, value_width_};
    const auto normed = norm_->forward(context, context.reshape(context.cast(core, gate.dtype()), heads));
    const auto gated = context.silu_multiply(context.reshape(gate, heads), normed);
    return output_->forward(context, context.reshape(gated, {batch, tokens, value_dim_}));
}

Qwen3_5AttentionImpl::Qwen3_5AttentionImpl(Qwen3_5Shape shape)
    : qkv_(shape.common.hidden, 2 * (shape.common.heads + shape.common.key_value_heads) * shape.common.head_width, true,
           false),
      output_(shape.common.heads * shape.common.head_width, shape.common.hidden, true, false),
      query_norm_(shape.common.head_width, shape.common.epsilon),
      key_norm_(shape.common.head_width, shape.common.epsilon),
      heads_(shape.common.heads),
      key_value_heads_(shape.common.key_value_heads),
      head_width_(shape.common.head_width),
      rotary_width_(shape.rotary_width) {
    if (heads_ <= 0 || key_value_heads_ <= 0 || heads_ % key_value_heads_ || head_width_ <= 0 || rotary_width_ <= 0 ||
        rotary_width_ % 2 || rotary_width_ > head_width_)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 attention dimensions"});
    register_module("qkv_proj", qkv_);
    register_module("o_proj", output_);
    register_module("q_norm", query_norm_);
    register_module("k_norm", key_norm_);
}

auto Qwen3_5AttentionImpl::rotate(ops::Context& context, const Tensor& input, const Qwen3_5Step& step) const -> Tensor {
    const auto rotated = context.rotary(context.slice(input, 3, 0, rotary_width_), *step.cosine, *step.sine);
    if (rotary_width_ == head_width_) return rotated;
    const std::array parts{rotated, context.slice(input, 3, rotary_width_, head_width_ - rotary_width_)};
    return context.concat(parts, 3);
}

auto Qwen3_5AttentionImpl::forward(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state,
                                   const Qwen3_5Step& step) const -> Tensor {
    const auto batch = static_cast<std::int64_t>(input.size(0));
    const auto tokens = static_cast<std::int64_t>(input.size(1));
    const auto query_width = 2 * heads_ * head_width_;
    const auto key_width = key_value_heads_ * head_width_;
    const auto projected = qkv_->forward(context, input);
    const auto query_gate =
        context.reshape(context.slice(projected, -1, 0, query_width), {batch, tokens, heads_, 2 * head_width_});
    const auto gate =
        context.reshape(context.slice(query_gate, 3, head_width_, head_width_), {batch, tokens, heads_ * head_width_});
    auto query = query_norm_->forward(context, context.slice(query_gate, 3, 0, head_width_));
    auto key = key_norm_->forward(context, context.reshape(context.slice(projected, -1, query_width, key_width),
                                                           {batch, tokens, key_value_heads_, head_width_}));
    query = context.reshape(rotate(context, query, step), {batch, tokens, heads_ * head_width_});
    key = context.reshape(rotate(context, key, step), {batch, tokens, key_width});
    const auto value = context.slice(projected, -1, query_width + key_width, key_width);

    auto& cache = state.cache;
    const float scale = 1.F / std::sqrt(static_cast<float>(head_width_));
    if (cache.key.dtype() == tensor::DType::I8) {
        const auto key_rows = ops::require(key.reshape({tokens, key_value_heads_, head_width_}));
        const auto value_rows = ops::require(value.reshape({tokens, key_value_heads_, head_width_}));
        context.quantize_cache_(cache.key, cache.key_quantization.dynamic_scales, key_rows, *step.positions);
        context.quantize_cache_(cache.value, cache.value_quantization.dynamic_scales, value_rows, *step.positions);
    } else {
        auto key_store = key.dtype() == cache.key.dtype() ? key : context.cast(key, cache.key.dtype());
        auto value_store = value.dtype() == cache.value.dtype() ? value : context.cast(value, cache.value.dtype());
        context.copy_slice_(cache.key, key_store, 1, static_cast<std::int64_t>(step.position));
        context.copy_slice_(cache.value, value_store, 1, static_cast<std::int64_t>(step.position));
    }
    const auto extent = static_cast<std::int64_t>(step.position) + tokens;
    const auto prefix = [&](const Tensor& memory) {
        return ops::require(
            ops::require(ops::require(memory.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, key_width}));
    };
    const auto keys = prefix(cache.key);
    const auto values = prefix(cache.value);
    const auto attended =
        step.mask->defined()
            ? context.grouped_query_attention(query, keys, values, heads_, key_value_heads_, *step.mask, scale, 0,
                                              cache.key_quantization, cache.value_quantization)
            : context.grouped_query_attention_causal(query, keys, values, heads_, key_value_heads_,
                                                     ops::require(step.positions->reshape({1, 1, tokens, 1})), 0, scale,
                                                     0, cache.key_quantization, cache.value_quantization);
    return output_->forward(context, context.sigmoid_multiply(gate, attended));
}

Qwen3_5BlockImpl::Qwen3_5BlockImpl(Qwen3_5Shape shape, bool linear)
    : feed_forward_(shape.common.hidden, shape.common.intermediate, 0, GatedActivation::SILU),
      input_norm_(shape.common.hidden, shape.common.epsilon),
      post_attention_norm_(shape.common.hidden, shape.common.epsilon) {
    if (linear) {
        linear_ = Qwen3_5GatedDeltaNet(shape);
        register_module("linear_attn", linear_);
    } else {
        attention_ = Qwen3_5Attention(shape);
        register_module("self_attn", attention_);
    }
    register_module("mlp", feed_forward_);
    register_module("input_layernorm", input_norm_);
    register_module("post_attention_layernorm", post_attention_norm_);
}

auto Qwen3_5BlockImpl::forward(ops::Context& context, Tensor input, Qwen3_5LayerState& state,
                               const Qwen3_5Step& step) const -> Tensor {
    const auto normed = input_norm_->forward(context, input);
    const auto mixed =
        linear_ ? linear_->forward(context, normed, state) : attention_->forward(context, normed, state, step);
    context.add_(input, mixed);
    return context.add_(input, feed_forward_->forward(context, post_attention_norm_->forward(context, input)));
}

} // namespace kidi::layers
