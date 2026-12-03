#include "kidi/model/qwen3_5.h"
#include "kidi/model/qwen_utils.h"
#include "kidi/ops/quantization.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {

auto shape_of(const YAML::Node& config) -> layers::Qwen3_5Shape {
    const auto head_width = config["head_dim"].as<std::int32_t>();
    const auto factor = config["rope_parameters"]["partial_rotary_factor"].as<float>(1.F);
    return {
        .common = qwen_shape(config),
        .rotary_width = static_cast<std::int32_t>(std::lround(static_cast<float>(head_width) * factor)),
        .linear_key_heads = config["linear_num_key_heads"].as<std::int32_t>(),
        .linear_value_heads = config["linear_num_value_heads"].as<std::int32_t>(),
        .linear_key_width = config["linear_key_head_dim"].as<std::int32_t>(),
        .linear_value_width = config["linear_value_head_dim"].as<std::int32_t>(),
        .convolution_kernel = config["linear_conv_kernel_dim"].as<std::int32_t>(),
    };
}

auto linear_layer(const YAML::Node& config, std::int32_t layer) -> bool {
    return config["layer_types"][static_cast<std::size_t>(layer)].as<std::string>() == "linear_attention";
}

auto mrope_of(const YAML::Node& config, std::int32_t rotary_width) -> QwenMRope {
    const auto parameters = config["rope_parameters"];
    if (!parameters["mrope_section"]) return {{rotary_width / 2, 0, 0}, false};
    const auto section = parameters["mrope_section"].as<std::vector<std::int32_t>>();
    if (section.size() != 3) return {};
    return {{section[0], section[1], section[2]}, parameters["mrope_interleaved"].as<bool>(false)};
}

// Qwen3.5 RMS norms scale by (1 + weight); the gated linear-attention norm is the exception.
auto zero_centered_norm(std::string_view name) -> bool {
    return name == "norm.weight" || name.ends_with("layernorm.weight") || name.ends_with(".q_norm.weight") ||
           name.ends_with(".k_norm.weight");
}

} // namespace

auto Qwen3_5State::cache_bytes() const noexcept -> std::size_t {
    std::size_t bytes = 0;
    for (const auto& layer : layers)
        for (const auto* value : {&layer.cache.key, &layer.cache.value, &layer.cache.key_quantization.dynamic_scales,
                                  &layer.cache.value_quantization.dynamic_scales, &layer.convolution, &layer.recurrent})
            if (value->defined()) bytes += value->nbytes();
    return bytes;
}

auto Qwen3_5State::attach_embeddings(std::vector<EmbeddingSpan> spans) -> Result<void> {
    for (const auto& span : spans)
        if (!span.embeddings.defined() || span.embeddings.dimensions() != 3 || span.embeddings.size(0) != 1 ||
            span.position + span.embeddings.size(1) > capacity)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 embedding span"});
    images = std::move(spans);
    return {};
}

auto Qwen3_5Impl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        if (!config.IsMap() || config["hidden_act"].as<std::string>() != "silu" ||
            !config["attn_output_gate"].as<bool>(true) || config["attention_bias"].as<bool>(false))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "expected a gated SiLU Qwen3.5 configuration"});
        if (auto valid = validate_qwen_config(config); !valid) return valid;
        const auto shape = shape_of(config);
        const auto vocabulary = config["vocab_size"].as<std::int32_t>();
        const auto unpadded = config["unpadded_vocab_size"].as<std::int32_t>(vocabulary);
        const auto layers = config["num_hidden_layers"].as<std::int32_t>();
        if (unpadded <= 0 || unpadded > vocabulary || shape.rotary_width <= 0 || shape.rotary_width % 2 ||
            shape.rotary_width > shape.common.head_width || shape.linear_key_heads <= 0 ||
            shape.linear_value_heads <= 0 || shape.linear_value_heads % shape.linear_key_heads ||
            shape.linear_key_width <= 0 || shape.linear_value_width <= 0 || shape.convolution_kernel < 2)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Qwen3.5 dimensions"});
        if (const auto mrope = mrope_of(config, shape.rotary_width);
            mrope.section[0] < 0 || mrope.section[1] < 0 || mrope.section[2] < 0 ||
            mrope.section[0] + mrope.section[1] + mrope.section[2] != shape.rotary_width / 2)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Qwen3.5 M-RoPE sections"});
        const auto types = config["layer_types"];
        if (!types || !types.IsSequence() || types.size() != static_cast<std::size_t>(layers))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "Qwen3.5 requires one layer type per layer"});
        for (const auto& type : types)
            if (const auto name = type.as<std::string>(); name != "linear_attention" && name != "full_attention")
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Qwen3.5 layer type: " + name});
        if (const auto only = config["mlp_only_layers"]; only && only.IsSequence() && only.size())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Qwen3.5 MLP-only layers are not supported"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

Qwen3_5Impl::Qwen3_5Impl(const YAML::Node& config)
    : hidden_(config["hidden_size"].as<std::int32_t>()),
      vocabulary_(config["unpadded_vocab_size"].as<std::int32_t>(config["vocab_size"].as<std::int32_t>())),
      padded_vocabulary_(config["vocab_size"].as<std::int32_t>()),
      layer_count_(config["num_hidden_layers"].as<std::int32_t>()),
      key_value_heads_(config["num_key_value_heads"].as<std::int32_t>()),
      head_width_(config["head_dim"].as<std::int32_t>()),
      rotary_width_(shape_of(config).rotary_width),
      max_positions_(config["max_position_embeddings"].as<std::size_t>()),
      rope_theta_(config["rope_parameters"]["rope_theta"].as<float>()),
      mrope_(mrope_of(config, rotary_width_)),
      shape_(shape_of(config)),
      parameter_dtype_(module_dtype),
      tokens_(padded_vocabulary_, hidden_, 1.F),
      norm_(hidden_, shape_.common.epsilon),
      lm_head_(hidden_, vocabulary_, true, false),
      context_(std::make_unique<ops::Context>(device())) {
    for (std::int32_t layer = 0; layer < layer_count_; ++layer)
        blocks_->push_back(layers::Qwen3_5Block(shape_, linear_layer(config, layer)));
    register_module("embed_tokens", tokens_);
    register_module("layers", blocks_);
    register_module("norm", norm_);
    register_module("lm_head", lm_head_);
}

auto Qwen3_5Impl::create(const YAML::Node& config) -> Result<Qwen3_5> {
    if (auto valid = validate_config(config); !valid) return std::unexpected(std::move(valid.error()));
    try {
        return Qwen3_5(config);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Qwen3_5Impl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    std::vector<checkpoint::StateMappingSpec> mappings{
        {.sources = {R"(^(?:mtp|model\.visual)\..*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.language_model\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^model\.(.+)$)"}, .destination = "$1"},
        // The head is narrowed to the tokenizer vocabulary in set_checkpoint.
        {.sources = {R"(^lm_head\.weight$)"}, .destination = "head_source"},
        {.sources = {R"(^layers\.(\d+)\.linear_attn\.in_proj_qkv\.weight$)", "layers.$1.linear_attn.in_proj_z.weight",
                     "layers.$1.linear_attn.in_proj_b.weight", "layers.$1.linear_attn.in_proj_a.weight"},
         .destination = "layers.$1.linear_attn.in_proj.weight"},
        {.sources = {R"(^layers\.(\d+)\.linear_attn\.conv1d\.weight$)"}, .destination = "layers.$1.linear_attn.conv1d"},
    };
    const auto projections = qwen_projection_mappings(false);
    mappings.insert(mappings.end(), projections.begin(), projections.end());
    return mappings;
}

auto Qwen3_5Impl::set_checkpoint(const checkpoint::Weights& weights) -> Result<void> {
    return set_checkpoint(weights, RuntimeQuantization{});
}

auto Qwen3_5Impl::set_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> {
    try {
        const auto bits = quantization.weight_bits;
        if ((bits != 0 && bits != 4 && bits != 8) || quantization.group_size <= 0)
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "weight bits must be 0, 4 or 8 and group size must be positive"});
        StateDict extras;
        auto state = require(prepare_checkpoint(weights, &extras));
        Tensor head;
        for (auto& [name, value] : extras) {
            if (name != "head_source")
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "unknown Qwen3.5 checkpoint parameter: " + name});
            head = std::move(value);
        }
        if (!head.defined()) {
            const auto found = state.find("embed_tokens.weight");
            if (found == state.end())
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Qwen3.5 checkpoint has no token embeddings"});
            head = found->second;
        }
        if (head.dimensions() != 2 || head.size(0) < static_cast<std::size_t>(vocabulary_) ||
            head.size(1) != static_cast<std::size_t>(hidden_) || head.dtype() != parameter_dtype_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Qwen3.5 output head does not match the model"});
        state.insert_or_assign("lm_head.weight", require(head.narrow(0, 0, vocabulary_)));
        for (auto& [name, value] : state) {
            if (!zero_centered_norm(name)) continue;
            if (value.dtype() != DType::F32)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Qwen3.5 norm weights must be F32: " + name});
            const auto bytes = require(value.copy_to_host());
            std::vector<float> shifted(bytes.size() / sizeof(float));
            std::memcpy(shifted.data(), bytes.data(), bytes.size());
            for (auto& weight : shifted) weight += 1.F;
            value = require(Tensor::from_host({value.shape().begin(), value.shape().end()},
                                              std::span<const float>(shifted), value.device()));
        }
        // Accelerators pack projections straight from the host checkpoint so their full-precision copies never
        // occupy device memory; prefill then runs the packed kernels too.
        const bool device_packing = bits && !device().profile().host;
        std::vector<std::pair<layers::LinearImpl*, ops::PackedWeight>> packed;
        if (device_packing)
            visit_modules([&](const std::string& name, core::Module& module) {
                auto* linear = dynamic_cast<layers::LinearImpl*>(&module);
                if (!linear) return;
                const auto found = state.find(name + ".weight");
                if (found == state.end()) return;
                const auto& weight = found->second;
                const bool grouped = bits == 4 && weight.size(1) % quantization.group_size == 0;
                const auto host = weight.is_host_accessible() ? weight : require(weight.to(tensor::Device::cpu()));
                auto values = require(
                    ops::pack_weight(host, grouped ? 4 : 8,
                                     grouped ? quantization.group_size : static_cast<std::int32_t>(weight.size(1))));
                values.values = require(values.values.to(device()));
                values.scales = require(values.scales.to(device()));
                packed.emplace_back(linear, std::move(values));
                state.erase(found);
            });
        require(set_state(state, !device_packing));
        for (auto& [linear, weight] : packed)
            linear->set_packed_weights(std::move(weight.values), std::move(weight.scales), weight.bits,
                                       weight.group_size);
        const bool low_bit = quantization.precision == core::InferencePrecision::Q4 ||
                             quantization.precision == core::InferencePrecision::Q8;
        const bool packed_prefill = low_bit || quantization.packed_prefill || device_packing;
        context_ = std::make_unique<ops::Context>(device(), packed_prefill, std::nullopt, parameter_dtype_);
        if (bits && !device_packing)
            for (const auto& [name, weight] : state_dict())
                if (weight.dimensions() == 2 && name != "embed_tokens.weight") {
                    const bool grouped = bits == 4 && weight.size(1) % quantization.group_size == 0;
                    context_->prepare_linear_weights(
                        weight, grouped ? 4 : 8,
                        grouped ? quantization.group_size : static_cast<std::int32_t>(weight.size(1)), packed_prefill,
                        low_bit);
                }
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Qwen3_5Impl::kv_cache_dtype(std::size_t capacity) const -> Result<tensor::DType> {
    if (!capacity || capacity > max_positions_)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 cache capacity"});
    const bool int8_supported =
        (device().kind == tensor::DeviceKind::A_GPU || device().kind == tensor::DeviceKind::CPU) && head_width_ <= 256;
    const auto activation = context_->activation_dtype();
    const bool bf16_supported = device().profile().accepts_cache(activation, DType::BF16);
    if (kv_cache_precision_ == core::KVCachePrecision::INT8) {
        if (!int8_supported)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Qwen3.5 INT8 KV cache requires CPU or Metal with head_dim <= 256"});
        return DType::I8;
    }
    if (kv_cache_precision_ == core::KVCachePrecision::BF16) {
        if (!bf16_supported)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Qwen3.5 BF16 KV cache is unsupported on this backend"});
        return DType::BF16;
    }
    if (kv_cache_precision_ != core::KVCachePrecision::AUTO)
        return std::unexpected(
            Error{ErrorCode::UNSUPPORTED, "Qwen3.5 KV cache requires INT8 or BF16; FP32 is disabled"});
    if (int8_supported) return DType::I8;
    if (bf16_supported) return DType::BF16;
    return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Qwen3.5 requires INT8 or BF16 KV-cache support"});
}

auto Qwen3_5Impl::create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> {
    try {
        if (!capacity || capacity > max_positions_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 cache capacity"});
        auto state = std::make_unique<Qwen3_5State>();
        state->capacity = capacity;
        const auto cache_dtype = require(kv_cache_dtype(capacity));
        const auto kv_width = static_cast<std::int64_t>(key_value_heads_) * head_width_;
        const auto group_width = std::gcd(std::int32_t{32}, head_width_);
        const auto channels = 2 * shape_.linear_key_heads * shape_.linear_key_width +
                              shape_.linear_value_heads * shape_.linear_value_width;
        for (const auto& block : *blocks_) {
            auto& layer = state->layers.emplace_back();
            if (block->linear()) {
                layer.convolution =
                    require(Tensor::zeros({shape_.convolution_kernel - 1, channels}, DType::F32, device()));
                layer.recurrent = require(
                    Tensor::zeros({shape_.linear_value_heads, shape_.linear_key_width, shape_.linear_value_width},
                                  DType::F32, device()));
            } else {
                const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(capacity), kv_width};
                layer.cache.key = require(Tensor::zeros(shape, cache_dtype, device()));
                layer.cache.value = require(Tensor::zeros(shape, cache_dtype, device()));
                if (cache_dtype == DType::I8) {
                    const std::vector<std::int64_t> scale_shape{static_cast<std::int64_t>(capacity),
                                                                kv_width / group_width};
                    layer.cache.key_quantization = {
                        .block_size = static_cast<std::size_t>(group_width),
                        .dynamic_scales = require(Tensor::zeros(scale_shape, DType::F32, device()))};
                    layer.cache.value_quantization = {
                        .block_size = static_cast<std::size_t>(group_width),
                        .dynamic_scales = require(Tensor::zeros(scale_shape, DType::F32, device()))};
                }
            }
        }
        return std::unique_ptr<LanguageModelState>(std::move(state));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Qwen3_5Impl::linear_states(Qwen3_5State& state) const -> std::vector<Tensor*> {
    std::vector<Tensor*> result;
    for (auto& layer : state.layers)
        if (layer.recurrent.defined()) {
            result.push_back(&layer.convolution);
            result.push_back(&layer.recurrent);
        }
    return result;
}

auto Qwen3_5Impl::grow_state(LanguageModelState& state, std::size_t capacity) -> Result<void> {
    auto* qwen = dynamic_cast<Qwen3_5State*>(&state);
    if (!qwen || !capacity || qwen->position > qwen->capacity || capacity > max_positions_)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 cache growth"});
    if (capacity <= qwen->capacity) return {};
    try {
        const auto valid = static_cast<std::int64_t>(qwen->position);
        const auto enlarge = [&](const Tensor& cache, std::int64_t axis) {
            if (!cache.defined()) return Tensor{};
            auto shape = std::vector(cache.shape().begin(), cache.shape().end());
            shape[axis] = static_cast<std::int64_t>(capacity);
            auto expanded = require(Tensor::zeros(std::move(shape), cache.dtype(), device()));
            if (valid) {
                const auto old_rows = static_cast<std::int64_t>(cache.size(axis));
                const auto width = static_cast<std::int64_t>(cache.size(-1));
                auto prefix = require(require(cache.reshape({old_rows, width})).narrow(0, 0, valid));
                if (axis == 1) prefix = require(prefix.reshape({1, valid, width}));
                context_->copy_slice_(expanded, prefix, axis, 0);
            }
            return expanded;
        };
        for (auto& layer : qwen->layers) {
            if (!layer.cache.key.defined()) continue;
            auto key = enlarge(layer.cache.key, 1);
            auto value = enlarge(layer.cache.value, 1);
            auto key_scales = enlarge(layer.cache.key_quantization.dynamic_scales, 0);
            auto value_scales = enlarge(layer.cache.value_quantization.dynamic_scales, 0);
            context_->synchronize();
            layer.cache.key = std::move(key);
            layer.cache.value = std::move(value);
            layer.cache.key_quantization.dynamic_scales = std::move(key_scales);
            layer.cache.value_quantization.dynamic_scales = std::move(value_scales);
        }
        qwen->capacity = capacity;
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Qwen3_5Impl::rewind(LanguageModelState& state, std::size_t position) -> Result<void> {
    auto* qwen = dynamic_cast<Qwen3_5State*>(&state);
    if (!qwen || position > qwen->position)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 rewind"});
    if (position == qwen->position) return {};
    const auto states = linear_states(*qwen);
    if (position == 0) {
        // Pending kernels may still update the recurrent states before zeroing directly on the buffer.
        context_->synchronize();
        for (auto* value : states) require(value->zero_());
    } else {
        const auto found =
            std::ranges::find_if(qwen->rewind_points, [&](const auto& point) { return point.position == position; });
        if (found == qwen->rewind_points.end() || found->states.size() != states.size())
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Qwen3.5 linear attention can rewind only to 0 or a marked point"});
        for (std::size_t index = 0; index < states.size(); ++index)
            context_->copy_slice_(*states[index], found->states[index], 0, 0);
    }
    qwen->position = position;
    std::erase_if(qwen->images, [&](const EmbeddingSpan& span) { return span.position >= position; });
    std::erase_if(qwen->rewind_points, [&](const auto& point) { return point.position > position; });
    return {};
}

auto Qwen3_5Impl::mark_rewind_point(LanguageModelState& state) -> Result<void> {
    auto* qwen = dynamic_cast<Qwen3_5State*>(&state);
    if (!qwen) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 state"});
    if (!qwen->position) return {};
    const auto states = linear_states(*qwen);
    auto found =
        std::ranges::find_if(qwen->rewind_points, [&](const auto& point) { return point.position == qwen->position; });
    Qwen3_5State::RewindPoint* target = nullptr;
    if (found != qwen->rewind_points.end()) {
        target = &*found;
    } else {
        constexpr std::size_t MAX_REWIND_POINTS = 4;
        if (qwen->rewind_points.size() >= MAX_REWIND_POINTS) {
            auto recycled = std::move(qwen->rewind_points.front());
            qwen->rewind_points.erase(qwen->rewind_points.begin());
            qwen->rewind_points.push_back(std::move(recycled));
        } else {
            qwen->rewind_points.emplace_back();
        }
        target = &qwen->rewind_points.back();
        target->position = qwen->position;
    }
    target->states.resize(states.size());
    for (std::size_t index = 0; index < states.size(); ++index) {
        const auto& source = *states[index];
        auto& saved = target->states[index];
        if (!saved.defined() || !std::ranges::equal(saved.shape(), source.shape()) || saved.device() != device())
            saved = require(Tensor::empty({source.shape().begin(), source.shape().end()}, DType::F32, device()));
        context_->copy_slice_(saved, source, 0, 0);
    }
    return {};
}

auto Qwen3_5Impl::rewind_floor(const LanguageModelState& state, std::size_t position) const -> std::size_t {
    const auto* qwen = dynamic_cast<const Qwen3_5State*>(&state);
    if (!qwen || position >= qwen->position) return position;
    std::size_t best = 0;
    for (const auto& point : qwen->rewind_points)
        if (point.position <= position && point.position > best) best = point.position;
    return best;
}

auto Qwen3_5Impl::run(std::span<const std::int32_t> tokens, Qwen3_5State& state, bool head, bool all_logits,
                      Tensor* hidden) -> Tensor {
    const auto count = tokens.size();
    if (!count || state.layers.size() != static_cast<std::size_t>(layer_count_) || state.position > state.capacity ||
        count > state.capacity - state.position)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 input or cache state"});
    for (const auto token : tokens)
        if (token < 0 || token >= padded_vocabulary_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "embedding token outside vocabulary"});
    auto& context = *context_;
    const auto length = static_cast<std::int64_t>(count);
    const auto rotary = state.images.empty()
                            ? qwen_rotary_tables(rope_theta_, rotary_width_, state.position, count, device())
                            : qwen_mrope_tables(rope_theta_, rotary_width_, mrope_,
                                                qwen_mrope_positions(state.images, state.position, count), device());
    // Causal attention reads these positions (4 bytes per token) instead of a tokens x keys mask that grows with
    // the context; only contexts without causal positions build the mask.
    std::vector<std::int32_t> indices(count);
    std::iota(indices.begin(), indices.end(), static_cast<std::int32_t>(state.position));
    const auto positions = require(Tensor::from_host({length}, std::span<const std::int32_t>(indices), device()));
    const auto masks =
        context.supports_causal_positions() ? Tensor{} : qwen_causal_mask(state.position, count, device());
    const layers::Qwen3_5Step step{state.position, &masks, &rotary.cosine, &rotary.sine, &positions};

    auto values = tokens_->forward(context, tokens);
    apply_embedding_spans(context, values, state.images, state.position, hidden_);
    for (std::size_t layer = 0; layer < state.layers.size(); ++layer)
        values = blocks_->at(layer)->forward(context, std::move(values), state.layers[layer], step);
    state.position += count;
    if (!head) {
        // Finish each prefill chunk so its temporaries are released; otherwise a long prompt queues every chunk.
        context.synchronize();
        return {};
    }
    if (!all_logits) values = context.slice(values, 1, length - 1, 1);
    const auto normed = norm_->forward(context, values);
    if (hidden) *hidden = normed;
    auto logits = lm_head_->forward(context, normed);
    if (logits.dtype() != DType::F32) logits = context.cast(logits, DType::F32);
    context.synchronize();
    return logits;
}

auto Qwen3_5Impl::prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> {
    auto* qwen = dynamic_cast<Qwen3_5State*>(&state);
    if (!qwen) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 state"});
    try {
        run(tokens, *qwen, false, false, nullptr);
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Qwen3_5Impl::forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits,
                          Tensor* hidden) -> Result<Tensor> {
    auto* qwen = dynamic_cast<Qwen3_5State*>(&state);
    if (!qwen) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 state"});
    try {
        return run(tokens, *qwen, true, all_logits, hidden);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

} // namespace kidi::model
