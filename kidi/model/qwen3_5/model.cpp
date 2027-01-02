#include "kidi/model/qwen3_5/model.h"
#include "kidi/model/decoder.h"
#include "kidi/ops/quantization.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <utility>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

auto qwen3_5_shape(const YAML::Node& config) -> layers::Qwen3_5Shape {
    const auto head_width = config["head_dim"].as<std::int32_t>();
    const auto factor = config["rope_parameters"]["partial_rotary_factor"].as<float>(1.F);
    return {
        .common = decoder_shape(config),
        .rotary_width = static_cast<std::int32_t>(std::lround(static_cast<float>(head_width) * factor)),
        .linear_key_heads = config["linear_num_key_heads"].as<std::int32_t>(),
        .linear_value_heads = config["linear_num_value_heads"].as<std::int32_t>(),
        .linear_key_width = config["linear_key_head_dim"].as<std::int32_t>(),
        .linear_value_width = config["linear_value_head_dim"].as<std::int32_t>(),
        .convolution_kernel = config["linear_conv_kernel_dim"].as<std::int32_t>(),
    };
}

auto qwen3_5_linear_layer(const YAML::Node& config, std::int32_t layer) -> bool {
    return config["layer_types"][static_cast<std::size_t>(layer)].as<std::string>() == "linear_attention";
}

namespace {
constexpr std::size_t DEFAULT_DEVICE_STEP = 512;

auto mrope_of(const YAML::Node& config, std::int32_t rotary_width) -> MRope {
    const auto parameters = config["rope_parameters"];
    if (!parameters["mrope_section"]) return {{rotary_width / 2, 0, 0}, false};
    const auto section = parameters["mrope_section"].as<std::vector<std::int32_t>>();
    if (section.size() != 3) return {};
    return {{section[0], section[1], section[2]}, parameters["mrope_interleaved"].as<bool>(false)};
}

// Decode steps are captured per batch size (1, 2, 4, 8, 16) and cache length.
constexpr std::size_t MAX_CAPTURED_STEPS = 24;

/// CUDA cache rows come in powers of two: a longer context doubles its buffers, and captured steps see few shapes.
auto cache_rows(std::size_t capacity, tensor::Device device) -> std::size_t {
    return device.kind == tensor::DeviceKind::CUDA ? std::bit_ceil(std::max<std::size_t>(capacity, 1024)) : capacity;
}

// Qwen RMS norms scale by (1 + weight); the gated linear-attention norm is the exception.
auto zero_centered_norm(std::string_view name) -> bool {
    return name == "norm.weight" || name.ends_with("layernorm.weight") || name.ends_with(".q_norm.weight") ||
           name.ends_with(".k_norm.weight") || name.ends_with(".hc_norm.weight") || name.contains(".ple.norm_");
}

} // namespace

auto Qwen3_5State::cache_bytes() const noexcept -> std::size_t {
    std::size_t bytes = 0;
    for (const auto& layer : layers)
        for (const auto* value : {&layer.cache.key, &layer.cache.value, &layer.cache.key_quantization.dynamic_scales,
                                  &layer.cache.value_quantization.dynamic_scales, &layer.convolution, &layer.recurrent,
                                  &layer.index_keys, &layer.ngrams, &layer.recent})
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
        if (auto valid = validate_decoder_config(config); !valid) return valid;
        const auto shape = qwen3_5_shape(config);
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
    : Qwen3_5Impl(
          config,
          [&] {
              Blocks blocks;
              const auto shape = qwen3_5_shape(config);
              for (std::int32_t layer = 0; layer < config["num_hidden_layers"].as<std::int32_t>(); ++layer)
                  blocks->push_back(layers::Qwen3_5Block(shape, qwen3_5_linear_layer(config, layer)));
              return blocks;
          }(),
          DEFAULT_DEVICE_STEP) {
    norm_ = layers::RmsNorm(hidden_size(), shape_.common.epsilon);
    register_module("norm", norm_);
}

Qwen3_5Impl::Qwen3_5Impl(const YAML::Node& config, Blocks blocks, std::size_t max_device_step)
    : CausalLanguageModel(
          {.hidden_size = config["hidden_size"].as<std::int32_t>(),
           .vocabulary_size = config["unpadded_vocab_size"].as<std::int32_t>(config["vocab_size"].as<std::int32_t>()),
           .max_positions = config["max_position_embeddings"].as<std::size_t>(),
           .state_recycling = true}),
      shape_(qwen3_5_shape(config)),
      rope_theta_(config["rope_parameters"]["rope_theta"].as<float>()),
      blocks_(std::move(blocks)),
      context_(std::make_unique<ops::Context>(device())),
      padded_vocabulary_(config["vocab_size"].as<std::int32_t>()),
      layer_count_(config["num_hidden_layers"].as<std::int32_t>()),
      key_value_heads_(config["num_key_value_heads"].as<std::int32_t>()),
      head_width_(config["head_dim"].as<std::int32_t>()),
      rotary_width_(shape_.rotary_width),
      max_device_step_(max_device_step),
      parameter_dtype_(module_dtype),
      tokens_(padded_vocabulary_, hidden_size(), 1.F),
      lm_head_(hidden_size(), vocabulary_size(), true, false) {
    mrope_ = mrope_of(config, rotary_width_);
    register_module("embed_tokens", tokens_);
    register_module("layers", blocks_);
    register_module("lm_head", lm_head_);
}

auto Qwen3_5Impl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    std::vector<checkpoint::StateMappingSpec> mappings{
        {.sources = {R"(^(?:mtp|model\.visual)\..*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.language_model\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^model\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^layers\.(\d+)\.linear_attn\.in_proj_qkv\.weight$)", "layers.$1.linear_attn.in_proj_z.weight",
                     "layers.$1.linear_attn.in_proj_b.weight", "layers.$1.linear_attn.in_proj_a.weight"},
         .destination = "layers.$1.linear_attn.in_proj.weight"},
        {.sources = {R"(^layers\.(\d+)\.linear_attn\.conv1d\.weight$)"}, .destination = "layers.$1.linear_attn.conv1d"},
    };
    const auto projections = fused_projection_mappings(false);
    mappings.insert(mappings.end(), projections.begin(), projections.end());
    return mappings;
}

auto Qwen3_5Impl::load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization)
    -> Result<void> {
    try {
        const auto bits = quantization.weight_bits;
        if ((bits != 0 && bits != 4 && bits != 8) || quantization.group_size <= 0)
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "weight bits must be 0, 4 or 8 and group size must be positive"});
        const auto center_norms = [](StateDict& state) {
            for (auto& [name, value] : state)
                if (zero_centered_norm(name)) value = centered_norm_weight(std::move(value), name);
        };
        clear_packed_linears();
        const auto exported = require(exported_format(weights, quantization));
        if (exported || quantization.format) {
            auto context = std::make_unique<ops::Context>(device(), true, std::nullopt, parameter_dtype_);
            auto state = require(prepare_packed_checkpoint(weights));
            center_norms(state);
            require(set_state(state, false));
            require(load_packed_linears(*context, weights, exported ? *exported : *quantization.format,
                                        quantization.group_size));
            context_ = std::move(context);
            return {};
        }
        auto state = require(prepare_checkpoint(weights));
        // Tied checkpoints have no separate head; either way it is narrowed to the tokenizer vocabulary.
        auto found_head = state.find("lm_head.weight");
        if (found_head == state.end()) found_head = state.find("embed_tokens.weight");
        if (found_head == state.end())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Qwen3.5 checkpoint has no token embeddings"});
        const auto head = found_head->second;
        if (head.dimensions() != 2 || head.size(0) < static_cast<std::size_t>(vocabulary_size()) ||
            head.size(1) != static_cast<std::size_t>(hidden_size()) || head.dtype() != parameter_dtype_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Qwen3.5 output head does not match the model"});
        state.insert_or_assign("lm_head.weight", require(head.narrow(0, 0, vocabulary_size())));
        center_norms(state);
        // Accelerators pack projections straight from the host checkpoint so their full-precision copies never
        // occupy device memory; prefill then runs the packed kernels too.
        const bool device_packing = bits && !device().profile().host;
        std::vector<std::pair<layers::LinearImpl*, ops::PackedWeight>> packed;
        if (device_packing)
            visit_modules([&](const std::string& name, core::Module& module) {
                auto* linear = dynamic_cast<layers::LinearImpl*>(&module);
                if (!linear || keeps_precision(name)) return;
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
        if (device().kind == tensor::DeviceKind::CUDA) context_->set_replay_capacity(MAX_CAPTURED_STEPS);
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
    if (!capacity || capacity > max_positions())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 cache capacity"});
    const bool int8_supported =
        (device().kind == tensor::DeviceKind::A_GPU || device().kind == tensor::DeviceKind::CPU) && head_width_ <= 256;
    const auto activation = context_->activation_dtype();
    const bool bf16_supported = device().profile().accepts_cache(activation, DType::BF16);
    if (kv_cache_precision() == core::KVCachePrecision::INT8) {
        if (!int8_supported)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Qwen3.5 INT8 KV cache requires CPU or Metal with head_dim <= 256"});
        return DType::I8;
    }
    if (kv_cache_precision() == core::KVCachePrecision::BF16) {
        if (!bf16_supported)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Qwen3.5 BF16 KV cache is unsupported on this backend"});
        return DType::BF16;
    }
    if (kv_cache_precision() != core::KVCachePrecision::AUTO)
        return std::unexpected(
            Error{ErrorCode::UNSUPPORTED, "Qwen3.5 KV cache requires INT8 or BF16; FP32 is disabled"});
    if (int8_supported) return DType::I8;
    if (bf16_supported) return DType::BF16;
    return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Qwen3.5 requires INT8 or BF16 KV-cache support"});
}

auto Qwen3_5Impl::create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> {
    try {
        auto state = std::make_unique<Qwen3_5State>();
        allocate(*state, capacity);
        return std::unique_ptr<LanguageModelState>(std::move(state));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Qwen3_5Impl::allocate(Qwen3_5State& state, std::size_t capacity) -> void {
    if (!capacity || capacity > max_positions())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen cache capacity"});
    state.capacity = capacity;
    const auto cache_dtype = require(kv_cache_dtype(capacity));
    const auto kv_width = static_cast<std::int64_t>(key_value_heads_) * head_width_;
    const auto group_width = std::gcd(std::int32_t{32}, head_width_);
    const auto channels =
        2 * shape_.linear_key_heads * shape_.linear_key_width + shape_.linear_value_heads * shape_.linear_value_width;
    const auto rows = static_cast<std::int64_t>(cache_rows(capacity, device()));
    for (const auto& block : *blocks_) {
        auto& layer = state.layers.emplace_back();
        if (block->linear()) {
            layer.convolution = require(Tensor::zeros({shape_.convolution_kernel - 1, channels}, DType::F32, device()));
            layer.recurrent = require(Tensor::zeros(
                {shape_.linear_value_heads, shape_.linear_key_width, shape_.linear_value_width}, DType::F32, device()));
        } else {
            const std::vector<std::int64_t> shape{1, rows, kv_width};
            layer.cache.key = require(Tensor::zeros(shape, cache_dtype, device()));
            layer.cache.value = require(Tensor::zeros(shape, cache_dtype, device()));
            if (cache_dtype == DType::I8) {
                const std::vector<std::int64_t> scale_shape{rows, kv_width / group_width};
                layer.cache.key_quantization = {
                    .block_size = static_cast<std::size_t>(group_width),
                    .dynamic_scales = require(Tensor::zeros(scale_shape, DType::F32, device()))};
                layer.cache.value_quantization = {
                    .block_size = static_cast<std::size_t>(group_width),
                    .dynamic_scales = require(Tensor::zeros(scale_shape, DType::F32, device()))};
            }
        }
    }
}

auto Qwen3_5Impl::linear_states(Qwen3_5State& state) const -> std::vector<Tensor*> {
    std::vector<Tensor*> result;
    for (auto& layer : state.layers)
        for (auto* value : {&layer.convolution, &layer.recurrent, &layer.ngrams, &layer.recent})
            if (value->defined()) result.push_back(value);
    return result;
}

auto Qwen3_5Impl::grow_state(LanguageModelState& state, std::size_t capacity) -> Result<void> {
    auto* qwen = dynamic_cast<Qwen3_5State*>(&state);
    if (!qwen || !capacity || qwen->position > qwen->capacity || capacity > max_positions())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 cache growth"});
    if (capacity <= qwen->capacity) return {};
    if (cache_rows(capacity, device()) == cache_rows(qwen->capacity, device())) {
        qwen->capacity = capacity;
        return {};
    }
    try {
        const auto valid = static_cast<std::int64_t>(qwen->position);
        const auto enlarge = [&](const Tensor& cache, std::int64_t axis) {
            if (!cache.defined()) return Tensor{};
            auto shape = std::vector(cache.shape().begin(), cache.shape().end());
            shape[axis] = static_cast<std::int64_t>(cache_rows(capacity, device()));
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
            auto index_keys = enlarge(layer.index_keys, 1);
            auto key_scales = enlarge(layer.cache.key_quantization.dynamic_scales, 0);
            auto value_scales = enlarge(layer.cache.value_quantization.dynamic_scales, 0);
            context_->synchronize();
            layer.cache.key = std::move(key);
            layer.cache.value = std::move(value);
            layer.index_keys = std::move(index_keys);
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
            saved = require(Tensor::empty({source.shape().begin(), source.shape().end()}, source.dtype(), device()));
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

auto Qwen3_5Impl::decode(Tensor values, const Tensor&, std::span<layers::Qwen3_5LayerState> layers,
                         const layers::Qwen3_5Step& step, Rows rows) -> Tensor {
    for (std::size_t layer = 0; layer < layers.size(); ++layer)
        values = blocks_->at(layer)->forward(*context_, std::move(values), layers[layer], step);
    if (rows == Rows::NONE) return {};
    if (rows == Rows::LAST) values = context_->slice(values, 1, static_cast<std::int64_t>(values.size(1)) - 1, 1);
    return norm_->forward(*context_, values);
}

auto Qwen3_5Impl::can_capture(const Qwen3_5State& state, std::size_t) const -> bool { return state.images.empty(); }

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
    if (device().kind == tensor::DeviceKind::CUDA) {
        const auto output = !head ? StepOutput::NONE : all_logits ? StepOutput::ALL_LOGITS : StepOutput::LOGITS;
        auto logits = device_steps(tokens, state, output, hidden);
        if (head) context.synchronize();
        return logits;
    }
    const auto length = static_cast<std::int64_t>(count);
    const auto rotary = state.images.empty()
                            ? rotary_tables(rope_theta_, rotary_width_, state.position, count, device())
                            : mrope_tables(rope_theta_, rotary_width_, mrope_,
                                           mrope_positions(state.images, state.position, count), device());
    std::vector<std::int32_t> indices(count);
    std::iota(indices.begin(), indices.end(), static_cast<std::int32_t>(state.position));
    const auto positions = require(Tensor::from_host({length}, std::span<const std::int32_t>(indices), device()));
    const layers::Qwen3_5Step step{state.position, &rotary.cosine, &rotary.sine, &positions};

    auto values = tokens_->forward(context, tokens);
    apply_embedding_spans(context, values, state.images, state.position, hidden_size());
    const auto normed = decode(std::move(values), {}, state.layers, step,
                               !head        ? Rows::NONE
                               : all_logits ? Rows::ALL
                                            : Rows::LAST);
    state.position += count;
    if (!head) {
        // Finish each prefill chunk so its temporaries are released; otherwise a long prompt queues every chunk.
        context.synchronize();
        return {};
    }
    if (hidden) *hidden = normed;
    auto logits = lm_head_->forward(context, normed);
    if (logits.dtype() != DType::F32) logits = context.cast(logits, DType::F32);
    context.synchronize();
    return logits;
}

namespace {
constexpr std::array RECURRENT_MEMBERS{&layers::Qwen3_5LayerState::convolution, &layers::Qwen3_5LayerState::recurrent,
                                       &layers::Qwen3_5LayerState::ngrams, &layers::Qwen3_5LayerState::recent};

/// Calls `visit` with every tensor of `layer` a step uses; caches are marked because steps see only their first rows.
auto visit_state_slots(auto& layer, const auto& visit) -> void {
    for (const auto member : RECURRENT_MEMBERS)
        visit(layer.*member, false);
    for (auto* cache : {&layer.cache.key, &layer.cache.value, &layer.index_keys})
        visit(*cache, true);
    for (auto* scale : {&layer.cache.key_quantization.dynamic_scales, &layer.cache.value_quantization.dynamic_scales})
        visit(*scale, true);
}

auto visit_state(auto& layer, const auto& visit) -> void {
    visit_state_slots(layer, [&](auto& value, bool cache) {
        if (value.defined()) visit(value, cache);
    });
}

auto leading_rows(const Tensor& cache, std::int64_t rows) -> Tensor {
    if (cache.dimensions() == 2) return require(cache.narrow(0, 0, rows));
    const auto width = static_cast<std::int64_t>(cache.size(2));
    return require(require(require(cache.select(0, 0)).narrow(0, 0, rows)).reshape({1, rows, width}));
}
} // namespace

auto qwen3_5_state_layout(const Qwen3_5State& state) -> std::string {
    std::string layout;
    for (const auto& layer : state.layers) {
        layout += "|";
        layout += std::to_string(layer.cache.key_quantization.block_size) + ",";
        layout += std::to_string(layer.cache.value_quantization.block_size) + ";";
        visit_state_slots(layer, [&](const Tensor& value, bool cache) {
            if (!value.defined()) {
                layout += "-;";
                return;
            }
            layout += std::to_string(static_cast<int>(value.dtype())) + "," +
                      std::to_string(static_cast<int>(value.device().kind)) + "," +
                      std::to_string(value.device().index) + "," + std::to_string(value.dimensions()) + ",";
            const auto row_axis = cache && value.dimensions() == 3 ? 1U : 0U;
            for (std::size_t axis = 0; axis < value.dimensions(); ++axis)
                layout += (cache && axis == row_axis ? "*" : std::to_string(value.shape()[axis])) + ",";
            layout += value.is_contiguous() ? "c;" : "n;";
            if (!value.is_contiguous())
                for (const auto stride : value.strides()) layout += std::to_string(stride) + ",";
        });
    }
    return layout;
}

auto Qwen3_5Impl::device_step(std::span<const std::int32_t> tokens, const Tensor* chained, Qwen3_5State& state,
                              StepOutput output, Tensor* hidden) -> Tensor {
    auto& context = *context_;
    const auto count = chained ? std::size_t{1} : tokens.size();
    const auto length = static_cast<std::int64_t>(count);
    const auto end = state.position + count;
    const auto rotary = mrope_tables(rope_theta_, rotary_width_, mrope_,
                                     mrope_positions(state.images, state.position, count), tensor::Device::cpu());
    std::vector<std::int32_t> indices(count);
    std::iota(indices.begin(), indices.end(), static_cast<std::int32_t>(state.position));
    std::vector<Tensor> host{require(Tensor::from_host({length}, std::span<const std::int32_t>(indices))),
                             rotary.cosine, rotary.sine};
    if (!chained) host.push_back(require(Tensor::from_host({length}, tokens)));
    auto operands = context.stage_inputs(host);
    if (chained) operands.push_back(*chained);

    // Recording a step keeps all its intermediates alive, which takes gigabytes for long prefill steps. Their kernels
    // are large enough that launching them eagerly costs little.
    const bool capture = count == 1 && !hidden && context.replay_enabled() && can_capture(state, end);
    const auto rows = static_cast<std::int64_t>(cache_rows(end, device()));
    const auto first_state = operands.size();
    for (auto& layer : state.layers)
        visit_state(layer,
                    [&](Tensor& value, bool cache) { operands.push_back(cache ? leading_rows(value, rows) : value); });

    Tensor normed;
    const auto run_step = [&](std::span<const Tensor> inputs) -> std::vector<Tensor> {
        auto layers = state.layers;
        auto next = first_state;
        for (auto& layer : layers) visit_state(layer, [&](Tensor& value, bool) { value = inputs[next++]; });
        layers::Qwen3_5Step step{state.position, &inputs[1], &inputs[2], &inputs[0]};
        step.state = &state;
        auto values = tokens_->forward(context, inputs[3]);
        if (!state.images.empty()) apply_embedding_spans(context, values, state.images, state.position, hidden_size());
        normed = decode(std::move(values), inputs[3], layers, step,
                        output == StepOutput::NONE         ? Rows::NONE
                        : output == StepOutput::ALL_LOGITS ? Rows::ALL
                                                           : Rows::LAST);
        if (output == StepOutput::NONE) return {};
        const auto logits = lm_head_->forward(context, normed);
        if (output == StepOutput::LOGITS || output == StepOutput::ALL_LOGITS) return {context.cast(logits, DType::F32)};
        return {context.greedy_token(context.reshape(logits, {1, vocabulary_size()}), output == StepOutput::DEVICE_TOKEN
                                                                                          ? ops::TokenOutput::DEVICE
                                                                                          : ops::TokenOutput::HOST)};
    };
    Tensor result;
    if (capture) {
        const auto key = "qwen_decode:" + std::to_string(rows) + ":" + std::to_string(static_cast<int>(output)) + ":" +
                         qwen3_5_state_layout(state);
        const auto outputs = context.replay(key, operands, run_step, false);
        if (!outputs.empty()) result = outputs[0];
    } else {
        auto outputs = run_step(operands);
        if (!outputs.empty()) result = std::move(outputs[0]);
    }
    state.position = end;
    if (hidden) *hidden = normed;
    return result;
}

// Long steps are cheaper per token: routed experts load most of their weights once per step, however short it is.
auto Qwen3_5Impl::device_steps(std::span<const std::int32_t> tokens, Qwen3_5State& state, StepOutput output,
                               Tensor* hidden) -> Tensor {
    while (output != StepOutput::ALL_LOGITS && tokens.size() > max_device_step_) {
        device_step(tokens.first(max_device_step_), nullptr, state, StepOutput::NONE, nullptr);
        tokens = tokens.subspan(max_device_step_);
    }
    return device_step(tokens, nullptr, state, output, hidden);
}

auto Qwen3_5Impl::prefill_chunk_size(std::size_t requested) const -> std::size_t {
    return device().kind == tensor::DeviceKind::CUDA ? std::max(requested, max_device_step_) : requested;
}

auto Qwen3_5Impl::supports_device_tokens() const -> bool {
    const auto& profile = device().profile();
    return device().kind == tensor::DeviceKind::CUDA && profile.embedding &&
           profile.supports(tensor::TokenSelection::CHAINED_DEVICE);
}

auto Qwen3_5Impl::select_token(std::span<const std::int32_t> tokens, LanguageModelState& base, bool all_tokens,
                               Tensor* hidden) -> Result<Tensor> {
    if (device().kind != tensor::DeviceKind::CUDA || all_tokens || hidden)
        return CausalLanguageModel::select_token(tokens, base, all_tokens, hidden);
    try {
        auto& state = dynamic_cast<Qwen3_5State&>(base);
        if (tokens.empty() || state.position + tokens.size() > state.capacity ||
            std::ranges::any_of(tokens, [&](auto token) { return token < 0 || token >= padded_vocabulary_; }))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen input or cache state"});
        return device_steps(tokens, state, StepOutput::HOST_TOKEN, nullptr);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::bad_cast&) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen state"});
    }
}

auto Qwen3_5Impl::forward_device_token(const Tensor& token, LanguageModelState& base) -> Result<Tensor> {
    if (!supports_device_tokens()) return CausalLanguageModel::forward_device_token(token, base);
    try {
        auto& state = dynamic_cast<Qwen3_5State&>(base);
        if (token.dtype() != DType::I32 || token.dimensions() != 1 || token.size(0) != 1 ||
            token.device() != device() || state.position >= state.capacity)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen device token or state"});
        const auto selected = device_step({}, &token, state, StepOutput::DEVICE_TOKEN, nullptr);
        return require(require(selected.to(device())).reshape({1}));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::bad_cast&) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen state"});
    }
}

auto Qwen3_5Impl::can_batch(std::span<Qwen3_5State* const> states) const -> bool {
    return device().kind == tensor::DeviceKind::CUDA && states.size() > 1 &&
           (head_width_ == 128 || head_width_ == 256 || head_width_ == 512) &&
           std::ranges::all_of(states, [&](const auto* state) { return can_capture(*state, state->position + 1); });
}

auto Qwen3_5Impl::select_batch_tokens(std::span<const std::int32_t> tokens,
                                      std::span<LanguageModelState* const> requests) -> Result<Tensor> {
    try {
        std::vector<Qwen3_5State*> states;
        for (auto* request : requests) {
            auto* state = dynamic_cast<Qwen3_5State*>(request);
            if (!state || state->layers.size() != blocks_->size() || state->position >= state->capacity ||
                std::ranges::contains(states, state))
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen batched decode state"});
            states.push_back(state);
        }
        if (tokens.size() != states.size() || tokens.empty() ||
            std::ranges::any_of(tokens, [&](auto token) { return token < 0 || token >= padded_vocabulary_; }))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen batched decode tokens"});
        if (!can_batch(states)) return CausalLanguageModel::select_batch_tokens(tokens, requests);
        const auto layout = qwen3_5_state_layout(*states.front());
        if (std::ranges::any_of(states, [&](const auto* state) {
                if (qwen3_5_state_layout(*state) != layout) return true;
                for (const auto& layer : state->layers) {
                    bool contiguous = true;
                    visit_state(layer, [&](const Tensor& value, bool) { contiguous &= value.is_contiguous(); });
                    if (!contiguous) return true;
                }
                return false;
            }))
            return CausalLanguageModel::select_batch_tokens(tokens, requests);

        // Batches are padded to a power of two, so few step shapes are captured. Padding rows all decode into one
        // unused state, whose contents do not matter.
        const auto rows = std::bit_ceil(states.size());
        if (rows > states.size() &&
            (!padding_ || qwen3_5_state_layout(static_cast<const Qwen3_5State&>(*padding_)) != layout)) {
            auto padding = std::make_unique<Qwen3_5State>();
            padding->capacity = 1;
            padding->layers = states.front()->layers;
            for (auto& layer : padding->layers)
                visit_state(layer, [&](Tensor& value, bool cache) {
                    auto shape = std::vector(value.shape().begin(), value.shape().end());
                    if (cache) shape[value.dimensions() == 3 ? 1 : 0] = cache_rows(1, device());
                    value = require(Tensor::zeros(std::move(shape), value.dtype(), value.device()));
                });
            padding_ = std::move(padding);
        }
        std::vector<std::int32_t> ids(tokens.begin(), tokens.end()), indices;
        std::vector<AxisPosition> axes;
        std::size_t end = 0;
        for (const auto* state : states) {
            end = std::max(end, state->position + 1);
            indices.push_back(static_cast<std::int32_t>(state->position));
        }
        ids.resize(rows), indices.resize(rows);
        for (const auto index : indices) axes.push_back({index, index, index});
        const auto rotary = mrope_tables(rope_theta_, rotary_width_, mrope_, axes, tensor::Device::cpu());

        // One [tables, rows] tensor holds the addresses of every request buffer.
        std::vector<Qwen3_5State*> padded = states;
        padded.resize(rows, static_cast<Qwen3_5State*>(padding_.get()));
        std::vector<std::vector<const Tensor*>> buffers;
        for (auto* state : padded) {
            auto& list = buffers.emplace_back();
            for (auto& layer : state->layers) visit_state(layer, [&](Tensor& value, bool) { list.push_back(&value); });
        }
        const auto tables = buffers.front().size();
        std::vector<std::uint64_t> addresses;
        addresses.reserve(tables * rows);
        for (std::size_t table = 0; table < tables; ++table)
            for (const auto& list : buffers) addresses.push_back(context_->device_address(*list[table]));

        const auto count = static_cast<std::int64_t>(rows);
        const std::array host{
            require(Tensor::from_host({count}, std::span<const std::int32_t>(ids))),
            require(Tensor::from_host({count}, std::span<const std::int32_t>(indices))),
            rotary.cosine,
            rotary.sine,
            require(Tensor::from_host({static_cast<std::int64_t>(tables), count},
                                      std::span<const std::uint64_t>(addresses))),
        };
        const auto cache_length = static_cast<std::int64_t>(cache_rows(end, device()));
        const auto run_step = [&](std::span<const Tensor> inputs) -> std::vector<Tensor> {
            auto layers = states.front()->layers; // for which tensors each layer has
            std::int64_t table = 0;
            for (auto& layer : layers)
                visit_state(layer, [&](Tensor& value, bool) { value = require(inputs[4].select(0, table++)); });
            const layers::Qwen3_5Step step{.position = 0,
                                           .cosine = &inputs[2],
                                           .sine = &inputs[3],
                                           .positions = &inputs[1],
                                           .cache_rows = cache_length};
            const auto normed = decode(tokens_->forward(*context_, inputs[0]), inputs[0], layers, step, Rows::ALL);
            return {context_->greedy_token(
                context_->reshape(lm_head_->forward(*context_, normed), {count, vocabulary_size()}))};
        };
        const auto staged = context_->stage_inputs(host);
        const auto key = "qwen_batch:" + std::to_string(rows) + ":" + std::to_string(cache_length) + ":" +
                         layout;
        const auto selected =
            context_->replay_enabled() ? context_->replay(key, staged, run_step, false)[0] : run_step(staged)[0];
        for (auto* state : states) ++state->position;
        return require(selected.narrow(0, 0, static_cast<std::int64_t>(states.size())));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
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
