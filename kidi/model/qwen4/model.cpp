#include "kidi/model/qwen4/model.h"
#include "kidi/log/log.h"

#include <algorithm>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {

constexpr std::size_t DEVICE_NGRAM_CONTEXT_LIMIT = 512 * 1024;

/// Expresses a Qwen4 configuration in Qwen3.5 terms. The shared expert is the only dense MLP, and newer exports name
/// full attention after its token indexer.
auto qwen3_5_config(const YAML::Node& config) -> YAML::Node {
    auto result = YAML::Clone(config);
    result["intermediate_size"] = config["shared_expert_intermediate_size"];
    auto types = result["layer_types"].as<std::vector<std::string>>();
    std::ranges::replace(types, "indexed_attention", "full_attention");
    result["layer_types"] = types;
    return result;
}

auto qwen4_shape(const YAML::Node& config) -> layers::Qwen4Shape {
    const auto get = [&](const char* key) { return config[key].as<std::int32_t>(); };
    return {
        .mixer = qwen3_5_shape(qwen3_5_config(config)),
        .streams = get("hc_count"),
        .mix_rank = get("hc_lowrank"),
        .experts = get("num_experts"),
        .routed_experts = get("num_experts_per_tok"),
        .expert_width = get("moe_intermediate_size"),
        .index_heads = get("indexer_n_heads"),
        .index_width = get("indexer_head_dim"),
        .index_group = get("indexer_compress_ratio"),
        .index_budget = get("indexer_budget"),
        .ngram_size = get("ngram_size"),
        .ngram_width = config["ple_embed_dim"].as<std::int32_t>(config["hidden_size"].as<std::int32_t>()),
        .ngram_kernel = get("ple_conv_kernel_size"),
        .eos = get("eos_token_id"),
    };
}

/// One-indexed decoder layers with n-gram memory.
auto ngram_layers(const YAML::Node& config) -> std::vector<std::int32_t> {
    return config["ple_layer_ids"].as<std::vector<std::int32_t>>(std::vector<std::int32_t>{});
}

auto qwen4_blocks(const YAML::Node& config) -> ModuleList<layers::Qwen3_5MixerBlock> {
    ModuleList<layers::Qwen3_5MixerBlock> blocks;
    const auto shape = qwen4_shape(config);
    const auto ngrams = ngram_layers(config);
    const bool sigmoid_gate = config["output_gate_type"].as<std::string>("silu") == "sigmoid";
    for (std::int32_t layer = 0; layer < config["num_hidden_layers"].as<std::int32_t>(); ++layer)
        blocks->push_back(layers::Qwen4Block(shape, qwen3_5_linear_layer(config, layer), sigmoid_gate,
                                             std::ranges::contains(ngrams, layer + 1)));
    return blocks;
}

} // namespace

auto Qwen4Impl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        if (auto valid = Qwen3_5Impl::validate_config(qwen3_5_config(config)); !valid) return valid;
        const auto shape = qwen4_shape(config);
        const auto& common = shape.mixer.common;
        const auto gate = config["output_gate_type"].as<std::string>("silu");
        const auto ngrams = ngram_layers(config);
        if (std::ranges::min({shape.streams, shape.mix_rank, shape.experts, shape.routed_experts, shape.expert_width,
                              shape.index_heads, shape.index_width, shape.index_group, shape.ngram_width}) <= 0 ||
            shape.routed_experts > std::min(shape.experts, 32) || shape.experts > 1024 || common.hidden % 32 ||
            shape.expert_width % 32 || shape.index_budget < shape.index_group ||
            shape.index_width < shape.mixer.rotary_width || shape.ngram_size < 2 || shape.ngram_kernel < 2 ||
            (gate != "silu" && gate != "sigmoid"))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Qwen4 dimensions"});
        if (!config["norm_topk_prob"].as<bool>(true) || config["indexer_kv_heads"].as<std::int32_t>(1) != 1 ||
            ngrams.size() > 1)
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Qwen4 routing, indexer or n-gram setup"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

Qwen4Impl::Qwen4Impl(const YAML::Node& config)
    : Qwen3_5Impl(qwen3_5_config(config), qwen4_blocks(config), 1024),
      qwen4_(qwen4_shape(config)),
      output_streams_(qwen4_, false) {
    const std::vector<float> ones(static_cast<std::size_t>(qwen4_.streams), 1.F);
    ones_ = require(Tensor::from_host({1, qwen4_.streams, 1}, std::span<const float>(ones), device()));
    register_module("hyper_connection_mixer", output_streams_);
}

auto Qwen4Impl::block(std::size_t layer) const -> layers::Qwen4BlockImpl& {
    return static_cast<layers::Qwen4BlockImpl&>(*blocks_->at(layer));
}

auto Qwen4Impl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    // load_checkpoint reads the experts, the n-gram table and its convolution directly.
    std::vector<checkpoint::StateMappingSpec> mappings{
        {.sources = {R"(^model\.language_model\.layers\.\d+\.(?:mlp\.experts|ple\.ple_embedding|ple\.conv1d)\..*)"},
         .op = checkpoint::StateMappingOp::IGNORE}};
    const auto shared = Qwen3_5Impl::state_mapping_specs();
    mappings.insert(mappings.end(), shared.begin(), shared.end());
    mappings.push_back(
        {.sources = {R"(^layers\.(\d+)\.self_attn\.indexer\.(.+)$)"}, .destination = "layers.$1.indexer.$2"});
    mappings.push_back({.sources = {R"(^layers\.(\d+)\.mlp\.shared_expert\.gate_proj\.weight$)",
                                    "layers.$1.mlp.shared_expert.up_proj.weight"},
                        .destination = "layers.$1.mlp.shared_expert.gate_up_proj.weight"});
    mappings.push_back({.sources = {R"(^(layers\.\d+\.(?:attn|mlp)_hyper_connection)\.input_mix_weight_down\.weight$)",
                                    "$1.block_inject_weight.weight"},
                        .destination = "$1.input_mix_weight_down_inject.weight"});
    return mappings;
}

auto Qwen4Impl::keeps_precision(std::string_view projection) const -> bool {
    return projection.contains("hyper_connection") || projection.contains(".ple.") ||
           projection.contains(".indexer.") || projection.ends_with(".mlp.gate") ||
           projection.ends_with(".shared_expert_gate");
}

auto Qwen4Impl::load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> {
    if (device().kind != tensor::DeviceKind::CUDA)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Qwen4 experts require CUDA"});
    if (quantization.format || (quantization.weight_bits && quantization.weight_bits != 8))
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Qwen4 supports checkpoint precision and Q8"});
    if (auto loaded = Qwen3_5Impl::load_checkpoint(weights, quantization); !loaded) return loaded;
    precision_ = quantization.precision;
    try {
        const bool host_ngrams = quantization.context_size > DEVICE_NGRAM_CONTEXT_LIMIT;
        host_ngrams_ = false;
        for (std::size_t layer = 0; layer < blocks_->size(); ++layer) {
            const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".";
            auto& experts = block(layer).experts();
            experts.load_experts(weights, prefix + "mlp.experts.");
            if (auto* ngrams = block(layer).ngrams()) {
                ngrams->load_table(weights, prefix + "ple.", experts.weight_format(), host_ngrams);
                host_ngrams_ = host_ngrams;
            }
        }
        if (host_ngrams_)
            log::info("Qwen4: staging n-grams from CPU for a {}-token context", quantization.context_size);
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Qwen4Impl::kv_cache_dtype(std::size_t capacity) const -> Result<tensor::DType> {
    if (!capacity || capacity > max_positions())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen4 cache capacity"});
    const auto selected = kv_cache_precision();
    if (selected != core::KVCachePrecision::AUTO && selected != core::KVCachePrecision::INT8)
        return Qwen3_5Impl::kv_cache_dtype(capacity);
    if (selected == core::KVCachePrecision::AUTO && precision_ == core::InferencePrecision::BF16)
        return Qwen3_5Impl::kv_cache_dtype(capacity);
    if (device().kind != tensor::DeviceKind::CUDA || shape_.common.head_width % 32 ||
        (shape_.common.head_width != 128 && shape_.common.head_width != 256 && shape_.common.head_width != 512))
        return std::unexpected(
            Error{ErrorCode::UNSUPPORTED, "Qwen4 INT8 KV requires CUDA and 128, 256 or 512 channels per head"});
    return DType::I8;
}

auto Qwen4Impl::create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> {
    try {
        auto state = std::make_unique<Qwen4State>();
        allocate(*state, capacity);
        const auto cache_dtype = require(kv_cache_dtype(capacity));
        if (logged_kv_cache_ != cache_dtype) {
            if (cache_dtype == DType::I8)
                log::info("Qwen4: INT8 KV cache (group-32 F32 scales)");
            else
                log::info("Qwen4: {} KV cache", tensor::to_string(cache_dtype));
            logged_kv_cache_ = cache_dtype;
        }
        for (std::size_t layer = 0; layer < blocks_->size(); ++layer) {
            if (!block(layer).linear())
                state->layers[layer].index_keys = require(Tensor::zeros(
                    {1, static_cast<std::int64_t>(state->layers[layer].cache.key.size(1)), qwen4_.index_width},
                    DType::BF16, device()));
            if (const auto* ngrams = block(layer).ngrams()) ngrams->reset(state->layers[layer]);
        }
        return std::unique_ptr<LanguageModelState>(std::move(state));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

// Host n-gram lookup and indexer group selection need host round trips and run eagerly.
auto Qwen4Impl::can_capture(const Qwen3_5State& state, std::size_t length) const -> bool {
    return !host_ngrams_ && Qwen3_5Impl::can_capture(state, length) &&
           length <= static_cast<std::size_t>(qwen4_.index_budget);
}

auto Qwen4Impl::decode(Tensor embeddings, const Tensor& tokens, std::span<layers::Qwen3_5LayerState> layers,
                       const layers::Qwen3_5Step& step, Rows rows) -> Tensor {
    auto& context = *context_;
    const auto count = static_cast<std::int64_t>(tokens.size(0));
    const RotaryTables* groups = nullptr;
    if (step.state && step.position + tokens.size(0) > static_cast<std::size_t>(qwen4_.index_budget)) {
        auto& state = dynamic_cast<Qwen4State&>(*step.state);
        if (state.group_capacity != state.capacity || state.group_images != state.images.size()) {
            const auto positions = mrope_positions(state.images, 0, state.capacity);
            std::vector<AxisPosition> starts;
            for (std::size_t row = 0; row < positions.size(); row += qwen4_.index_group)
                starts.push_back(positions[row]);
            state.groups = mrope_tables(rope_theta_, shape_.rotary_width, mrope_, starts, device());
            state.group_capacity = state.capacity, state.group_images = state.images.size();
        }
        groups = &state.groups;
    }

    layers::Qwen4BlockImpl::PendingStreams pending{
        .streams = context.multiply(
            context.cast(context.reshape(embeddings, {count, 1, qwen4_.mixer.common.hidden}), DType::F32), ones_)};
    for (std::size_t layer = 0; layer < blocks_->size(); ++layer) {
        if (const auto* ngrams = block(layer).ngrams()) {
            pending = {.streams = pending.materialize(context)};
            ngrams->forward(context, pending.streams, tokens, layers[layer]);
        }
        block(layer).set_groups(groups);
        pending = block(layer).forward_pending(context, std::move(pending), layers[layer], step);
    }
    if (rows == Rows::NONE) return {};
    if (rows == Rows::LAST) {
        pending.streams = context.slice(pending.streams, 0, count - 1, 1);
        pending.update = context.slice(pending.update, 0, count - 1, 1);
        pending.shares = context.slice(pending.shares, 0, count - 1, 1);
    }
    return output_streams_->forward_after_add(context, pending.streams, pending.update, pending.shares).second.input;
}

} // namespace kidi::model
