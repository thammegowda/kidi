#include "kidi/model/qwen3_5/layers.h"

#include <cmath>

namespace kidi::layers {

Qwen3_5GatedDeltaNetImpl::Qwen3_5GatedDeltaNetImpl(Qwen3_5Shape shape, bool sigmoid_gate)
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
      value_dim_(shape.linear_value_heads * shape.linear_value_width),
      sigmoid_gate_(sigmoid_gate) {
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
    const auto core =
        context.gated_delta_rule(convolved, a, b, a_log_, dt_bias_, state.recurrent, key_heads_, key_width_);
    const std::vector<std::int64_t> heads{batch, tokens, value_heads_, value_width_};
    const auto gate_heads = context.reshape(gate, heads);
    const auto core_heads = context.reshape(core, heads);
    const auto gated = [&] {
        if (sigmoid_gate_ && context.device().kind == tensor::DeviceKind::CUDA && value_width_ <= 256)
            return norm_->forward_sigmoid_gate(context, core_heads, gate_heads);
        const auto normed = norm_->forward(context, context.cast(core_heads, gate.dtype()));
        return sigmoid_gate_ ? context.sigmoid_multiply(gate_heads, normed) : context.silu_multiply(gate_heads, normed);
    }();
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
    query = context.reshape(context.rotary(query, *step.cosine, *step.sine, rotary_width_),
                            {batch, tokens, heads_ * head_width_});
    key = context.reshape(context.rotary(key, *step.cosine, *step.sine, rotary_width_), {batch, tokens, key_width});
    const auto value = context.slice(projected, -1, query_width + key_width, key_width);

    const auto attended = attend(context, query, key, value, state.cache, step);
    return output_->forward(context, context.sigmoid_multiply(gate, attended));
}

auto Qwen3_5AttentionImpl::attend(ops::Context& context, const Tensor& query, const Tensor& key, const Tensor& value,
                                  KeyValue& cache, const Qwen3_5Step& step) const -> Tensor {
    const auto& positions = *step.positions;
    const auto position = step.position;
    const auto tokens = static_cast<std::int64_t>(query.size(1));
    const auto key_width = key_value_heads_ * head_width_;
    const float scale = 1.F / std::sqrt(static_cast<float>(head_width_));
    if (context.device().kind == tensor::DeviceKind::CUDA) {
        const auto quantized =
            cache.key.dtype() == tensor::DType::I8 ||
            cache.key.dtype() == tensor::DType::U64 && cache.key_quantization.dynamic_scales.defined();
        if (step.cache_rows) {
            if (quantized) {
                const auto key_rows = ops::require(key.reshape({tokens, key_value_heads_, head_width_}));
                const auto value_rows = ops::require(value.reshape({tokens, key_value_heads_, head_width_}));
                context.quantize_cache_(cache.key, cache.key_quantization.dynamic_scales, key_rows, positions);
                context.quantize_cache_(cache.value, cache.value_quantization.dynamic_scales, value_rows, positions);
            } else {
                const auto stored = [&](const Tensor& update) { return context.cast(update, tensor::DType::BF16); };
                context.scatter_kv_batched_(cache.key, cache.value, stored(key), stored(value), positions,
                                            step.cache_rows);
            }
            return context.grouped_query_attention_batched(query, cache.key, cache.value, heads_, key_value_heads_,
                                                           positions, step.cache_rows, scale, cache.key_quantization,
                                                           cache.value_quantization);
        }
        // The cache holds just the rows a captured step may read, and positions alone select rows, so one capture
        // serves every position.
        if (quantized) {
            const auto key_rows = ops::require(key.reshape({tokens, key_value_heads_, head_width_}));
            const auto value_rows = ops::require(value.reshape({tokens, key_value_heads_, head_width_}));
            context.quantize_cache_(cache.key, cache.key_quantization.dynamic_scales, key_rows, positions);
            context.quantize_cache_(cache.value, cache.value_quantization.dynamic_scales, value_rows, positions);
        } else {
            context.scatter_unique_(cache.key, key, positions);
            context.scatter_unique_(cache.value, value, positions);
        }
        if (step.mask)
            return context.grouped_query_attention(query, cache.key, cache.value, heads_, key_value_heads_, *step.mask,
                                                   scale, 0, cache.key_quantization, cache.value_quantization);
        return context.grouped_query_attention_causal(query, cache.key, cache.value, heads_, key_value_heads_,
                                                      ops::require(positions.reshape({1, 1, tokens, 1})), 0, scale, 0,
                                                      cache.key_quantization, cache.value_quantization);
    }
    if (cache.key.dtype() == tensor::DType::I8) {
        const auto key_rows = ops::require(key.reshape({tokens, key_value_heads_, head_width_}));
        const auto value_rows = ops::require(value.reshape({tokens, key_value_heads_, head_width_}));
        context.quantize_cache_(cache.key, cache.key_quantization.dynamic_scales, key_rows, positions);
        context.quantize_cache_(cache.value, cache.value_quantization.dynamic_scales, value_rows, positions);
    } else {
        auto key_store = key.dtype() == cache.key.dtype() ? key : context.cast(key, cache.key.dtype());
        auto value_store = value.dtype() == cache.value.dtype() ? value : context.cast(value, cache.value.dtype());
        context.copy_slice_(cache.key, key_store, 1, static_cast<std::int64_t>(position));
        context.copy_slice_(cache.value, value_store, 1, static_cast<std::int64_t>(position));
    }
    const auto extent = static_cast<std::int64_t>(position) + tokens;
    const auto prefix = [&](const Tensor& memory) {
        return ops::require(
            ops::require(ops::require(memory.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, key_width}));
    };
    const auto keys = prefix(cache.key);
    const auto values = prefix(cache.value);
    return step.mask
               ? context.grouped_query_attention(query, keys, values, heads_, key_value_heads_, *step.mask, scale, 0,
                                                 cache.key_quantization, cache.value_quantization)
               : context.grouped_query_attention_causal(query, keys, values, heads_, key_value_heads_,
                                                        ops::require(positions.reshape({1, 1, tokens, 1})), 0, scale, 0,
                                                        cache.key_quantization, cache.value_quantization);
}

Qwen3_5MixerBlock::Qwen3_5MixerBlock(Qwen3_5Shape shape, bool linear, bool sigmoid_gate) {
    if (linear) {
        linear_ = Qwen3_5GatedDeltaNet(shape, sigmoid_gate);
        register_module("linear_attn", linear_);
    } else {
        attention_ = Qwen3_5Attention(shape);
        register_module("self_attn", attention_);
    }
}

auto Qwen3_5MixerBlock::mix(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state,
                            const Qwen3_5Step& step) const -> Tensor {
    return linear_ ? linear_->forward(context, input, state) : attention_->forward(context, input, state, step);
}

Qwen3_5BlockImpl::Qwen3_5BlockImpl(Qwen3_5Shape shape, bool linear)
    : Qwen3_5MixerBlock(shape, linear),
      feed_forward_(shape.common.hidden, shape.common.intermediate, 0, GatedActivation::SILU),
      input_norm_(shape.common.hidden, shape.common.epsilon),
      post_attention_norm_(shape.common.hidden, shape.common.epsilon) {
    register_module("mlp", feed_forward_);
    register_module("input_layernorm", input_norm_);
    register_module("post_attention_layernorm", post_attention_norm_);
}

auto Qwen3_5BlockImpl::forward(ops::Context& context, Tensor input, Qwen3_5LayerState& state,
                               const Qwen3_5Step& step) const -> Tensor {
    context.add_(input, mix(context, input_norm_->forward(context, input), state, step));
    return context.add_(input, feed_forward_->forward(context, post_attention_norm_->forward(context, input)));
}

} // namespace kidi::layers
