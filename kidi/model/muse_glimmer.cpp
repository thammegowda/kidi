#include "kidi/model/muse_glimmer.h"

#include "kidi/checkpoint/quantization.h"
#include "kidi/model/qwen_utils.h"
#include "kidi/ops/quantization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {
auto scalar(float value, tensor::Device device) -> Tensor {
    return require(Tensor::from_host({}, std::span<const float>(&value, 1), device));
}

auto filled(std::int32_t width, float value, tensor::Device device) -> Tensor {
    const std::vector<float> values(static_cast<std::size_t>(width), value);
    return require(Tensor::from_host({width}, std::span<const float>(values), device));
}

auto rotary_slice(const Tensor& table, std::size_t position, std::int64_t length) -> Tensor {
    auto rows = require(table.narrow(0, position, length));
    return require(rows.reshape({1, length, 1, static_cast<std::int64_t>(table.size(1))}));
}

KIDI_MODULE(Block);
class BlockImpl : public Module {
public:
    BlockImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t heads, std::int32_t key_heads,
              std::int32_t width, float epsilon, float post_epsilon)
        : qkv_(hidden, (heads + 2 * key_heads) * width, true, false),
          gate_(hidden, heads * width, true, false),
          output_(heads * width, hidden, true, false),
          mlp_(hidden, intermediate, 0, layers::GatedActivation::SILU),
          input_norm_(hidden, epsilon),
          attention_norm_(hidden, post_epsilon),
          pre_mlp_norm_(hidden, epsilon),
          post_mlp_norm_(hidden, post_epsilon),
          heads_(heads),
          key_heads_(key_heads),
          width_(width),
          epsilon_(epsilon) {
        register_module("qkv_proj", qkv_);
        register_module("gate_proj", gate_);
        register_module("o_proj", output_);
        register_module("mlp", mlp_);
        register_module("input_layernorm", input_norm_);
        register_module("post_attention_layernorm", attention_norm_);
        register_module("pre_feedforward_layernorm", pre_mlp_norm_);
        register_module("post_feedforward_layernorm", post_mlp_norm_);
    }

    auto forward(ops::Context& context, Tensor input, layers::KeyValue& cache, const Tensor& positions,
                 std::int64_t first, const QwenRotaryTables& rotary, bool use_rotary, std::int64_t window,
                 const Tensor& query_scale, const Tensor& key_scale, std::int64_t extent, std::int64_t key_start,
                 bool indexed) const -> Tensor {
        const auto batch = static_cast<std::int64_t>(input.size(0)), tokens = static_cast<std::int64_t>(input.size(1));
        const auto normalized = input_norm_->forward(context, input);
        const auto projected = qkv_->forward(context, normalized);
        const auto q_width = heads_ * width_, kv_width = key_heads_ * width_;
        const auto shape = [&](std::int32_t heads) { return std::vector<std::int64_t>{batch, tokens, heads, width_}; };
        auto query = context.reshape(context.slice(projected, -1, 0, q_width), shape(heads_));
        auto key = context.reshape(context.slice(projected, -1, q_width, kv_width), shape(key_heads_));
        if (use_rotary) {
            query = context.rms_rotary(query, query_scale, rotary.cosine, rotary.sine, epsilon_);
            key = context.rms_rotary(key, key_scale, rotary.cosine, rotary.sine, epsilon_);
        } else {
            query = context.rms_norm(query, query_scale, epsilon_);
            key = context.rms_norm(key, key_scale, epsilon_);
        }
        query = context.reshape(query, {batch, tokens, q_width});
        key = context.reshape(key, {batch, tokens, kv_width});
        auto value = context.slice(projected, -1, q_width + kv_width, kv_width);
        if (cache.key.dtype() == DType::I8) {
            const auto key_rows = require(key.reshape({tokens, key_heads_, width_}));
            const auto value_rows = require(value.reshape({tokens, key_heads_, width_}));
            context.quantize_cache_(cache.key, cache.key_quantization.dynamic_scales, key_rows, positions);
            context.quantize_cache_(cache.value, cache.value_quantization.dynamic_scales, value_rows, positions);
        } else {
            const auto write = [&](Tensor& destination, const Tensor& source) {
                const auto stored =
                    source.dtype() == destination.dtype() ? source : context.cast(source, destination.dtype());
                if (indexed)
                    context.scatter_unique_(destination, stored, positions);
                else
                    context.copy_slice_(destination, stored, 1, first);
            };
            write(cache.key, key);
            write(cache.value, value);
        }
        const auto prefix = [&](const Tensor& memory) {
            return require(require(require(memory.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, kv_width}));
        };
        const auto attended = context.grouped_query_attention_causal(
            query, prefix(cache.key), prefix(cache.value), heads_, key_heads_,
            require(positions.reshape({1, 1, tokens, 1})), window, 1.F / std::sqrt(static_cast<float>(width_)),
            key_start, cache.key_quantization, cache.value_quantization);
        const auto gate = gate_->forward(context, normalized);
        const auto mixed = output_->forward(context, context.sigmoid_multiply(gate, attended));
        if (indexed)
            input = attention_norm_->forward_residual(context, mixed, input);
        else
            input = context.add_(input, attention_norm_->forward(context, mixed));
        const auto feed = mlp_->forward(context, pre_mlp_norm_->forward(context, input));
        return indexed ? post_mlp_norm_->forward_residual(context, feed, input)
                       : context.add_(input, post_mlp_norm_->forward(context, feed));
    }

private:
    layers::Linear qkv_, gate_, output_;
    layers::GatedFeedForward mlp_;
    layers::RmsNorm input_norm_, attention_norm_, pre_mlp_norm_, post_mlp_norm_;
    std::int32_t heads_, key_heads_, width_;
    float epsilon_;
};
} // namespace

struct MuseGlimmerImpl::State {
    ops::Context context{module_device, false, std::nullopt, module_dtype};
    DType parameter_dtype = module_dtype;
    std::int32_t layers, heads, key_heads, width, window;
    float epsilon, multiplier, cap, theta;
    Tensor query_scale, key_scale, inverse_cap_tensor, cap_tensor;
    std::vector<float> thetas;
    std::vector<float> rotary_thetas;
    std::vector<std::size_t> rotary_index;
    std::vector<bool> sliding;
    layers::TokenEmbedding tokens;
    layers::RmsNorm embedding_norm, norm;
    layers::Linear head;
    ModuleList<BlockImpl> blocks;

    explicit State(const YAML::Node& config)
        : layers(config["num_hidden_layers"].as<std::int32_t>()),
          heads(config["num_attention_heads"].as<std::int32_t>()),
          key_heads(config["num_key_value_heads"].as<std::int32_t>()),
          width(config["head_dim"].as<std::int32_t>()),
          window(config["sliding_window"].as<std::int32_t>(0)),
          epsilon(config["rms_norm_eps"].as<float>()),
          multiplier(config["output_multiplier"].as<float>(1.F)),
          cap(config["final_logit_softcapping"].as<float>(20.F)),
          theta(config["rope_parameters"]["rope_theta"].as<float>()),
          query_scale(filled(width, config["qk_scale_factor"].as<float>(3.87F), module_device)),
          key_scale(filled(width, 1.F, module_device)),
          inverse_cap_tensor(scalar(multiplier / cap, module_device)),
          cap_tensor(scalar(cap, module_device)),
          tokens(config["vocab_size"].as<std::int32_t>(), config["hidden_size"].as<std::int32_t>(), 1.F),
          embedding_norm(config["hidden_size"].as<std::int32_t>(), epsilon, false),
          norm(config["hidden_size"].as<std::int32_t>(), epsilon),
          head(config["hidden_size"].as<std::int32_t>(), config["vocab_size"].as<std::int32_t>(), true, false) {
        const auto hidden = config["hidden_size"].as<std::int32_t>();
        const auto intermediate = config["intermediate_size"].as<std::int32_t>();
        const auto post_epsilon = config["post_norm_eps"].as<float>(1e-8F);
        for (std::int32_t index = 0; index < layers; ++index) {
            const auto theta = config["layer_rope_theta"] && config["layer_rope_theta"][index]
                                   ? config["layer_rope_theta"][index].as<float>()
                                   : config["rope_parameters"]["rope_theta"].as<float>();
            thetas.push_back(theta);
            std::size_t rotary = 0;
            if (theta > 0) {
                const auto found = std::ranges::find(rotary_thetas, theta);
                rotary = static_cast<std::size_t>(found - rotary_thetas.begin());
                if (found == rotary_thetas.end()) rotary_thetas.push_back(theta);
            }
            rotary_index.push_back(rotary);
            sliding.push_back(config["layer_types"][index].as<std::string>() == "sliding_attention");
            blocks->push_back(Block(hidden, intermediate, heads, key_heads, width, epsilon, post_epsilon));
        }
    }
};

auto MuseGlimmerState::cache_bytes() const noexcept -> std::size_t {
    std::size_t total = 0;
    for (const auto& cache : caches)
        total += cache.key.nbytes() + cache.value.nbytes() + cache.key_quantization.dynamic_scales.nbytes() +
                 cache.value_quantization.dynamic_scales.nbytes();
    return total;
}

auto MuseGlimmerState::attach_embeddings(std::vector<EmbeddingSpan> spans) -> Result<void> {
    for (const auto& span : spans)
        if (!span.embeddings.defined() || span.embeddings.dimensions() != 3 || span.embeddings.size(0) != 1 ||
            span.position + span.embeddings.size(1) > capacity)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer embedding span"});
    images = std::move(spans);
    return {};
}

auto MuseGlimmerImpl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        if (!config.IsMap() || config["model_type"].as<std::string>() != "muse_glimmer_text" ||
            config["hidden_activation"].as<std::string>() != "silu" || config["attention_bias"].as<bool>(false))
            return std::unexpected(
                Error{ErrorCode::INVALID_MANIFEST, "expected a bias-free SiLU Muse Glimmer text model"});
        if (auto valid = validate_qwen_config(config); !valid) return valid;
        const auto count = config["num_hidden_layers"].as<std::int32_t>();
        const auto width = config["head_dim"].as<std::int32_t>();
        const auto types = config["layer_types"];
        const auto thetas = config["layer_rope_theta"];
        if (width % 2 || config["sliding_window"].as<std::int32_t>(0) <= 0 || !types || !types.IsSequence() ||
            types.size() != static_cast<std::size_t>(count) ||
            (thetas && (!thetas.IsSequence() || thetas.size() != static_cast<std::size_t>(count))) ||
            config["post_norm_eps"].as<float>(1e-8F) <= 0 || config["qk_scale_factor"].as<float>(3.87F) <= 0 ||
            config["output_multiplier"].as<float>(1.F) <= 0 || config["final_logit_softcapping"].as<float>(20.F) <= 0)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Muse Glimmer attention configuration"});
        for (const auto& type : types)
            if (const auto name = type.as<std::string>(); name != "sliding_attention" && name != "full_attention")
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Muse Glimmer layer: " + name});
        if (thetas)
            for (const auto& theta : thetas)
                if (const auto value = theta.as<float>(); !std::isfinite(value) || value < 0)
                    return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Muse Glimmer rotary theta"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

MuseGlimmerImpl::MuseGlimmerImpl(const YAML::Node& config)
    : CausalLanguageModel({.hidden_size = config["hidden_size"].as<std::int32_t>(),
                           .vocabulary_size = config["vocab_size"].as<std::int32_t>(),
                           .max_positions = config["max_position_embeddings"].as<std::size_t>(),
                           .state_recycling = true}),
      impl_(std::make_unique<State>(config)) {
    register_module("embed_tokens", impl_->tokens);
    register_module("norm", impl_->norm);
    register_module("lm_head", impl_->head);
    register_module("layers", impl_->blocks);
}
MuseGlimmerImpl::~MuseGlimmerImpl() = default;

auto MuseGlimmerImpl::create(const YAML::Node& config) -> Result<MuseGlimmer> {
    if (auto valid = validate_config(config); !valid) return std::unexpected(valid.error());
    try {
        return MuseGlimmer(config);
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto MuseGlimmerImpl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    std::vector<checkpoint::StateMappingSpec> mappings{
        {.sources = {R"(^model\.(?:vision_tower|vision_adapter|vision_projection)\..*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.language_model\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^model\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^layers\.(\d+)\.self_attn\.gate_proj\.(.+)$)"}, .destination = "layers.$1.gate_proj.$2"},
        {.sources = {R"(^layers\.(\d+)\.self_attn\.o_proj\.(.+)$)"}, .destination = "layers.$1.o_proj.$2"},
    };
    const auto projections = qwen_projection_mappings(false);
    mappings.insert(mappings.end(), projections.begin(), projections.end());
    mappings.push_back(
        {.sources = {R"(^layers\.(\d+)\.self_attn\.qkv_proj\.(.+)$)"}, .destination = "layers.$1.qkv_proj.$2"});
    return mappings;
}

auto MuseGlimmerImpl::load_checkpoint(const checkpoint::Weights& weights,
                                      RuntimeQuantization quantization) -> Result<void> {
    try {
        const auto targets = require(quantization_targets(weights));
        std::optional<ops::WeightFormat> checkpoint_format;
        for (const auto& target : targets)
            if (const auto format = checkpoint::packed_weight_format(weights, target)) {
                checkpoint_format = format;
                break;
            }
        if (!checkpoint_format && std::ranges::any_of(targets, [&](const auto& target) {
                return checkpoint::is_packed_weight(weights, target);
            }))
            throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported packed checkpoint format"});
        if (checkpoint_format && quantization.format && *checkpoint_format != *quantization.format)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "checkpoint and requested quantization formats differ"});
        if ((quantization.weight_bits != 0 && quantization.weight_bits != 4 && quantization.weight_bits != 8) ||
            quantization.group_size <= 0 ||
            (checkpoint_format && quantization.weight_bits == 4 && *checkpoint_format == ops::WeightFormat::Q8))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer runtime quantization"});
        const auto format = checkpoint_format.value_or(quantization.format.value_or(ops::WeightFormat::Q8));
        if (checkpoint_format || quantization.weight_bits == 8 || quantization.format) {
            load_packed_checkpoint(weights, quantization, format, checkpoint_format.has_value());
            return {};
        }
        impl_->tokens->clear_packed_weights();
        visit_modules([&](const std::string&, core::Module& module) {
            if (auto* linear = dynamic_cast<layers::LinearImpl*>(&module)) {
                linear->clear_block_scaled_weights();
                linear->clear_packed_weights();
            }
        });
        auto state = require(prepare_checkpoint(weights));
        for (auto& [name, value] : state) {
            if (!name.ends_with("layernorm.weight")) continue;
            value = centered_norm_weight(std::move(value), name);
        }
        const auto bits = quantization.weight_bits;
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
        if (bits && !device_packing)
            for (const auto& [name, weight] : state_dict())
                if (weight.dimensions() == 2 && name != "embed_tokens.weight") {
                    const bool grouped = bits == 4 && weight.size(1) % quantization.group_size == 0;
                    impl_->context.prepare_linear_weights(
                        weight, grouped ? 4 : 8,
                        grouped ? quantization.group_size : static_cast<std::int32_t>(weight.size(1)), true,
                        quantization.precision == core::InferencePrecision::Q4 ||
                            quantization.precision == core::InferencePrecision::Q8);
                }
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto MuseGlimmerImpl::load_packed_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization,
                                             ops::WeightFormat format, bool portable) -> void {
    const auto specs = parameter_specs();
    constexpr auto embedding = "embed_tokens.weight";
    const auto& slot = specs.at(embedding);
    const auto embedding_name =
        require(checkpoint::resolve_weight_name(weights, "model.language_model.embed_tokens.weight"));
    if (portable || format != ops::WeightFormat::Q8) {
        impl_->tokens->clear_packed_weights();
        require(set_state({{embedding, require(weights.tensor(embedding_name))}}, false));
    } else {
        const std::array<std::string, 1> sources{embedding_name};
        auto packed = require(checkpoint::load_packed_linear(impl_->context, weights, sources, slot.shape[0],
                                                             slot.shape[1], ops::WeightFormat::Q8));
        impl_->tokens->set_packed_weights(std::move(packed.values), std::move(packed.scales), 8);
    }
    for (const auto& [name, parameter] : specs) {
        if (!name.ends_with("layernorm.weight") && name != "norm.weight") continue;
        const auto raw = require(checkpoint::resolve_weight_name(weights, "model.language_model." + name));
        auto value = require(weights.float32_tensor(raw));
        if (name.ends_with("layernorm.weight")) value = centered_norm_weight(std::move(value), name);
        require(set_state({{name, std::move(value)}}, false));
    }
    visit_modules([&](const std::string& name, core::Module& module) {
        auto* linear = dynamic_cast<layers::LinearImpl*>(&module);
        if (!linear) return;
        const auto found = specs.find(name + ".weight");
        if (found == specs.end()) return;
        const auto sources = linear_weight_sources(name, weights);
        if (format == ops::WeightFormat::NVFP4) {
            linear->set_block_scaled_weights(
                require(checkpoint::load_block_scaled_linear(impl_->context, weights, sources)));
            return;
        }
        const auto group = format == ops::WeightFormat::Q4_ASYM
                               ? std::gcd(quantization.group_size, static_cast<std::int32_t>(found->second.shape[1]))
                               : 128;
        auto packed = require(checkpoint::load_packed_linear(impl_->context, weights, sources, found->second.shape[0],
                                                             found->second.shape[1], format, group));
        linear->set_packed_weights(std::move(packed.values), std::move(packed.scales), packed.bits, packed.group_size,
                                   std::move(packed.zeros));
    });
}

auto MuseGlimmerImpl::create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> {
    if (!capacity || capacity > max_positions())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer cache capacity"});
    try {
        auto state = std::make_unique<MuseGlimmerState>();
        state->capacity = capacity;
        if (device().kind == tensor::DeviceKind::CUDA) {
            const std::array<std::int32_t, 1> one{1};
            state->positions = require(Tensor::zeros({1}, DType::I32, device()));
            state->position_step = require(Tensor::from_host({1}, std::span<const std::int32_t>(one), device()));
            for (const auto theta : impl_->rotary_thetas) {
                auto tables = qwen_rotary_tables(theta, impl_->width, 0, capacity, device());
                const std::vector<std::int64_t> shape{static_cast<std::int64_t>(capacity), impl_->width / 2};
                state->rotary.push_back({require(tables.cosine.reshape(shape)), require(tables.sine.reshape(shape))});
            }
        }
        const auto dtype = require(kv_cache_dtype(capacity));
        for (std::int32_t layer = 0; layer < impl_->layers; ++layer) {
            const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(capacity),
                                                  impl_->key_heads * impl_->width};
            auto& cache = state->caches.emplace_back();
            cache.key = require(Tensor::zeros(shape, dtype, device()));
            cache.value = require(Tensor::zeros(shape, dtype, device()));
            if (dtype == DType::I8) {
                const auto group = std::gcd(std::int32_t{32}, impl_->width);
                const std::vector<std::int64_t> scales{static_cast<std::int64_t>(capacity),
                                                       impl_->key_heads * (impl_->width / group)};
                cache.key_quantization = {.block_size = static_cast<std::size_t>(group),
                                          .dynamic_scales = require(Tensor::zeros(scales, DType::F32, device()))};
                cache.value_quantization = {.block_size = static_cast<std::size_t>(group),
                                            .dynamic_scales = require(Tensor::zeros(scales, DType::F32, device()))};
            }
        }
        return std::unique_ptr<LanguageModelState>(std::move(state));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto MuseGlimmerImpl::kv_cache_dtype(std::size_t capacity) const -> Result<DType> {
    if (!capacity || capacity > max_positions())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer cache capacity"});
    const auto activation = impl_->context.activation_dtype();
    if (kv_cache_precision() == core::KVCachePrecision::INT8) {
        if (!impl_->context.supports_causal_positions())
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Muse Glimmer INT8 KV cache requires CPU, CUDA, or Metal"});
        return DType::I8;
    }
    if (kv_cache_precision() == core::KVCachePrecision::FP32) {
        if (!device().profile().accepts_cache(activation, DType::F32))
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Muse Glimmer FP32 KV cache is unsupported on this backend"});
        return DType::F32;
    }
    if (kv_cache_precision() == core::KVCachePrecision::BF16) {
        if (!device().profile().accepts_cache(activation, DType::BF16))
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Muse Glimmer BF16 KV cache is unsupported on this backend"});
        return DType::BF16;
    }
    if (kv_cache_precision() != core::KVCachePrecision::AUTO)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Muse Glimmer KV caches support FP32, BF16, and INT8"});
    return impl_->parameter_dtype == DType::BF16 && device().profile().accepts_cache(activation, DType::BF16)
               ? DType::BF16
               : DType::F32;
}

auto MuseGlimmerImpl::rewind(LanguageModelState& state, std::size_t position) -> Result<void> {
    auto* muse = dynamic_cast<MuseGlimmerState*>(&state);
    if (!muse || position > muse->position)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer rewind"});
    muse->position = position;
    std::erase_if(muse->images, [&](const auto& span) { return span.position >= position; });
    return {};
}

auto MuseGlimmerImpl::run(std::span<const std::int32_t> tokens, MuseGlimmerState& state, bool head, bool all_logits,
                          Tensor* hidden) -> Tensor {
    if (tokens.empty() || state.position > state.capacity || tokens.size() > state.capacity - state.position ||
        state.caches.size() != static_cast<std::size_t>(impl_->layers))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer input or cache state"});
    for (const auto token : tokens)
        if (token < 0 || token >= vocabulary_size())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Muse Glimmer token outside vocabulary"});
    auto& context = impl_->context;
    const auto length = static_cast<std::int64_t>(tokens.size());
    context.profile_phase(head && length == 1 ? "decode" : "prefill");
    if (device().kind == tensor::DeviceKind::CUDA && context.replay_enabled() && length == 1 && head && !all_logits &&
        !hidden && state.images.empty()) {
        auto token = require(Tensor::from_host({1}, tokens));
        return decode(token, state, {});
    }
    std::vector<std::int32_t> indices(tokens.size());
    std::iota(indices.begin(), indices.end(), static_cast<std::int32_t>(state.position));
    const auto positions = require(Tensor::from_host({length}, std::span<const std::int32_t>(indices), device()));
    std::vector<Tensor> rotary;
    for (std::size_t index = 0; index < impl_->rotary_thetas.size(); ++index) {
        if (state.rotary.empty()) {
            auto tables =
                qwen_rotary_tables(impl_->rotary_thetas[index], impl_->width, state.position, tokens.size(), device());
            rotary.push_back(std::move(tables.cosine));
            rotary.push_back(std::move(tables.sine));
        } else {
            const auto& tables = state.rotary[index];
            rotary.push_back(rotary_slice(tables.cosine, state.position, length));
            rotary.push_back(rotary_slice(tables.sine, state.position, length));
        }
    }
    auto values = impl_->embedding_norm->forward(context, impl_->tokens->forward(context, tokens));
    apply_embedding_spans(context, values, state.images, state.position, hidden_size());
    values = execute(values, positions, rotary, state.caches, state.position, state.position + length, 0, false);
    state.position += tokens.size();
    if (!head) {
        context.synchronize();
        return {};
    }
    if (!all_logits) values = context.slice(values, 1, length - 1, 1);
    auto logits = project(values, hidden, {});
    context.synchronize();
    return logits;
}

auto MuseGlimmerImpl::execute(const Tensor& input, const Tensor& positions, std::span<const Tensor> rotary,
                              std::span<layers::KeyValue> caches, std::int64_t first, std::int64_t extent,
                              std::int64_t sliding_start, bool indexed) -> Tensor {
    auto& context = impl_->context;
    auto values = input;
    for (std::size_t index = 0; index < caches.size(); ++index) {
        const auto theta = impl_->thetas[index];
        const auto r = impl_->rotary_index[index] * 2;
        const QwenRotaryTables tables{theta > 0 ? rotary[r] : Tensor{}, theta > 0 ? rotary[r + 1] : Tensor{}};
        const auto window = impl_->sliding[index] ? impl_->window : 0;
        values = impl_->blocks->at(index)->forward(context, std::move(values), caches[index], positions, first, tables,
                                                   theta > 0, window, impl_->query_scale, impl_->key_scale, extent,
                                                   window ? sliding_start : 0, indexed);
    }
    return values;
}

auto MuseGlimmerImpl::project(const Tensor& input, Tensor* hidden, std::optional<ops::TokenOutput> select) -> Tensor {
    auto& context = impl_->context;
    auto values = input;
    values = impl_->norm->forward(context, values);
    if (hidden) *hidden = values;
    auto logits = impl_->head->forward(context, values);
    if (logits.dtype() != DType::F32) logits = context.cast(logits, DType::F32);
    logits = context.multiply(logits, impl_->inverse_cap_tensor);
    logits = context.multiply(context.tanh(logits), impl_->cap_tensor);
    if (select) return context.greedy_token(context.reshape(logits, {1, vocabulary_size()}), *select);
    return logits;
}

auto MuseGlimmerImpl::supports_device_tokens() const -> bool {
    return device().kind == tensor::DeviceKind::CUDA && impl_->context.replay_enabled() &&
           device().profile().embedding && device().profile().supports(tensor::TokenSelection::CHAINED_DEVICE) &&
           !impl_->tokens->external();
}

auto MuseGlimmerImpl::decode(const Tensor& token, MuseGlimmerState& state, std::optional<ops::TokenOutput> select)
    -> Tensor {
    auto& context = impl_->context;
    if (token.dtype() != DType::I32 || token.dimensions() != 1 || token.size(0) != 1 ||
        state.position >= state.capacity)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer decode token or cache state"});
    context.profile_phase("decode");
    if (state.position_value != state.position) {
        const auto position = static_cast<std::int32_t>(state.position);
        require(state.positions.copy_from_host(std::as_bytes(std::span(&position, 1))));
        state.position_value = state.position;
    }
    const auto token_device = token.device() == device() ? token : require(token.to(device()));
    const bool indexed = context.replay_enabled();
    const auto extent = indexed ? static_cast<std::int64_t>(context.step_extent(state.position + 1, state.capacity))
                                : static_cast<std::int64_t>(state.position + 1);
    const auto sliding = indexed && impl_->window > 0 && state.position + 1 > static_cast<std::size_t>(impl_->window)
                             ? ((state.position + 1 - impl_->window) / 128) * 128
                             : 0;
    auto& inputs = state.step_inputs;
    inputs.assign({token_device, state.positions});
    for (const auto& tables : state.rotary) {
        inputs.push_back(rotary_slice(tables.cosine, state.position, 1));
        inputs.push_back(rotary_slice(tables.sine, state.position, 1));
    }
    const auto scaled = state.caches.front().key.dtype() == DType::I8;
    const auto cache_start = inputs.size();
    for (const auto& cache : state.caches) {
        inputs.push_back(cache.key);
        inputs.push_back(cache.value);
        if (scaled) {
            inputs.push_back(cache.key_quantization.dynamic_scales);
            inputs.push_back(cache.value_quantization.dynamic_scales);
        }
    }
    const auto mode = !select ? "logits" : *select == ops::TokenOutput::DEVICE ? "device" : "host";
    if (state.step_extent != extent || state.step_start != sliding || state.step_scaled != scaled ||
        state.step_output != select) {
        state.step_key = "muse_decode:" + std::to_string(state.capacity) + ":" + std::to_string(extent) + ":" +
                         std::to_string(sliding) + ":" + (scaled ? "int8:" : "float:") + mode;
        state.step_extent = extent;
        state.step_start = sliding;
        state.step_scaled = scaled;
        state.step_output = select;
    }
    const auto output = context.replay(state.step_key, inputs, [&](std::span<const Tensor> operands) {
        std::vector<layers::KeyValue> caches;
        caches.reserve(state.caches.size());
        const auto stride = scaled ? 4U : 2U;
        for (std::size_t index = 0; index < state.caches.size(); ++index) {
            const auto base = cache_start + index * stride;
            auto& cache = caches.emplace_back();
            cache.key = operands[base];
            cache.value = operands[base + 1];
            if (scaled) {
                cache.key_quantization = state.caches[index].key_quantization;
                cache.value_quantization = state.caches[index].value_quantization;
                cache.key_quantization.dynamic_scales = operands[base + 2];
                cache.value_quantization.dynamic_scales = operands[base + 3];
            }
        }
        auto values = impl_->tokens->forward(context, operands[0]);
        values = impl_->embedding_norm->forward(context, values);
        values = execute(values, operands[1], operands.subspan(2, cache_start - 2), caches,
                         indexed ? 0 : state.position, extent, sliding, indexed);
        return std::vector{project(values, nullptr, select)};
    });
    auto selected = output[0];
    context.add_(state.positions, state.position_step);
    if (!select || *select == ops::TokenOutput::HOST) context.synchronize();
    ++state.position;
    state.position_value = state.position;
    return selected;
}

auto MuseGlimmerImpl::select_token(std::span<const std::int32_t> tokens, LanguageModelState& base, bool all_tokens,
                                   Tensor* hidden) -> Result<Tensor> {
    auto* state = dynamic_cast<MuseGlimmerState*>(&base);
    if (!state) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer state"});
    if (device().kind == tensor::DeviceKind::CUDA && impl_->context.replay_enabled() && tokens.size() == 1 && !hidden &&
        state->images.empty()) {
        try {
            return decode(require(Tensor::from_host({1}, tokens)), *state, ops::TokenOutput::HOST);
        } catch (const ops::Failure& error) {
            return std::unexpected(error.error());
        }
    }
    return LanguageModel::select_token(tokens, base, all_tokens, hidden);
}

auto MuseGlimmerImpl::forward_device_token(const Tensor& token, LanguageModelState& base) -> Result<Tensor> {
    if (device().kind != tensor::DeviceKind::CUDA || !impl_->context.replay_enabled())
        return CausalLanguageModel::forward_device_token(token, base);
    auto* state = dynamic_cast<MuseGlimmerState*>(&base);
    if (!state || !state->images.empty() || token.device() != device())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer device token or state"});
    try {
        return decode(token, *state, ops::TokenOutput::DEVICE);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto MuseGlimmerImpl::prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> {
    auto* muse = dynamic_cast<MuseGlimmerState*>(&state);
    if (!muse) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer state"});
    try {
        run(tokens, *muse, false, false, nullptr);
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto MuseGlimmerImpl::forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits,
                              Tensor* hidden) -> Result<Tensor> {
    auto* muse = dynamic_cast<MuseGlimmerState*>(&state);
    if (!muse) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Muse Glimmer state"});
    try {
        return run(tokens, *muse, true, all_logits, hidden);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto MuseGlimmerImpl::release_model_workspaces() -> void { impl_->context.release_workspaces(); }
auto MuseGlimmerImpl::trim_model_workspaces() -> void { impl_->context.trim_workspaces(); }
} // namespace kidi::model
