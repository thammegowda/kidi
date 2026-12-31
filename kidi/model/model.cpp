#include "kidi/model/model.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include "kidi/audio/wav.h"
#include "kidi/checkpoint/ggml/dequantize.h"
#include "kidi/checkpoint/quantization.h"
#include "kidi/core/memory.h"
#include "kidi/layers/linear.h"
#include "kidi/ops/context.h"

namespace kidi::model {
namespace {

constexpr std::string_view HEAD = "lm_head";

auto expand_to_float32(const tensor::Tensor& value) -> Result<tensor::Tensor> {
    if (!value.is_host_accessible()) {
        try {
            ops::Context context(value.device());
            auto cast = context.cast(value, tensor::DType::F32);
            context.synchronize();
            return cast;
        } catch (const ops::Failure& error) {
            return std::unexpected(error.error());
        }
    }
    const auto bytes = value.host_bytes();
    if (!bytes) return std::unexpected(bytes.error());
    auto output = tensor::Tensor::empty({value.shape().begin(), value.shape().end()}, tensor::DType::F32);
    if (!output) return std::unexpected(output.error());
    auto destination = output->data<float>();
    if (!destination) return std::unexpected(destination.error());
    for (std::size_t index = 0; index < destination->size(); ++index) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, bytes->data() + index * sizeof(bits), sizeof(bits));
        (*destination)[index] = value.dtype() == tensor::DType::F16
                                    ? checkpoint::ggml::detail::fp16_to_fp32(bits)
                                    : std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
    value.release_pages(false);
    return output;
}

// BF16 slots round wider checkpoint floats, e.g. F32 projections that QAT exports keep beside BF16 weights.
auto narrow_to_bfloat16(const tensor::Tensor& value) -> Result<tensor::Tensor> {
    auto wide = value.dtype() == tensor::DType::F32 ? Result<tensor::Tensor>(value) : expand_to_float32(value);
    if (!wide) return wide;
    try {
        ops::Context context(wide->device());
        auto cast = context.cast(*wide, tensor::DType::BF16);
        context.synchronize();
        return cast;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto normalize_for_slot(std::string_view name, tensor::Tensor value, const core::ParameterSpec& slot)
    -> Result<tensor::Tensor> {
    if (slot.dtype == tensor::DType::U8 && value.dtype() == tensor::DType::I8) {
        const auto bytes = std::as_const(value).host_bytes();
        if (!bytes) return std::unexpected(bytes.error());
        return tensor::Tensor::from_blob({value.shape().begin(), value.shape().end()}, tensor::DType::U8, *bytes,
                                         std::make_shared<tensor::Tensor>(std::move(value)));
    }
    const bool compact_scale = slot.dtype == tensor::DType::F32 && value.dtype() == tensor::DType::F16 &&
                               (name.ends_with("weight_scale") || name.ends_with("embedding_scale"));
    if (!compact_scale && slot.dtype == tensor::DType::F32 &&
        (value.dtype() == tensor::DType::F16 || value.dtype() == tensor::DType::BF16)) {
        return expand_to_float32(value);
    }
    if (slot.dtype == tensor::DType::BF16 &&
        (value.dtype() == tensor::DType::F32 || value.dtype() == tensor::DType::F16))
        return narrow_to_bfloat16(value);
    if (!compact_scale && slot.dtype == tensor::DType::F32 && value.dtype() != tensor::DType::F32) {
        return std::unexpected(
            Error{ErrorCode::UNSUPPORTED, "unsupported checkpoint parameter dtype: " + std::string(name)});
    }
    return value;
}

} // namespace

auto current_error() -> Error {
    try {
        throw;
    } catch (const ops::Failure& error) {
        return error.error();
    } catch (const YAML::Exception& error) {
        return {ErrorCode::INVALID_MANIFEST, error.what()};
    } catch (const std::exception& error) {
        return {ErrorCode::RUNTIME, error.what()};
    }
}

auto zero_embedding_tokens(std::span<const std::int32_t> tokens, std::span<const EmbeddingSpan> spans,
                           std::size_t position, std::int32_t placeholder) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> result(tokens.begin(), tokens.end());
    for (const auto& span : spans) {
        if (!span.embeddings.defined() || span.embeddings.dimensions() != 3 || span.embeddings.size(0) != 1)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid multimodal embedding span"});
        const auto start = std::max(position, span.position);
        const auto end = std::min(position + tokens.size(), span.position + span.embeddings.size(1));
        if (start < end) std::ranges::fill(std::span(result).subspan(start - position, end - start), placeholder);
    }
    return result;
}

auto apply_embedding_spans(ops::Context& context, tensor::Tensor& target, std::span<const EmbeddingSpan> spans,
                           std::size_t position, std::int32_t hidden_size, std::int64_t sequence_axis,
                           std::optional<tensor::DType> expected_dtype) -> void {
    if (!target.defined() || target.dimensions() < 2) {
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "embedding target must have at least two dimensions"});
    }
    if (sequence_axis < 0) sequence_axis += target.dimensions();
    if (sequence_axis < 0 || sequence_axis >= target.dimensions() - 1 ||
        target.size(target.dimensions() - 1) != hidden_size || target.device() != context.device()) {
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid embedding target shape or device"});
    }
    const auto length = static_cast<std::size_t>(target.size(sequence_axis));
    for (const auto& span : spans) {
        if (!span.embeddings.defined() || span.embeddings.dimensions() != 3 || span.embeddings.size(0) != 1 ||
            span.embeddings.size(2) != hidden_size || span.embeddings.device() != target.device() ||
            (expected_dtype && span.embeddings.dtype() != *expected_dtype)) {
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid multimodal embedding span"});
        }
        const auto start = std::max(position, span.position);
        const auto end = std::min(position + length, span.position + static_cast<std::size_t>(span.embeddings.size(1)));
        if (start >= end) continue;
        auto rows = context.slice(span.embeddings, 1, static_cast<std::int64_t>(start - span.position),
                                  static_cast<std::int64_t>(end - start));
        if (sequence_axis == 0) rows = context.reshape(rows, {static_cast<std::int64_t>(end - start), hidden_size});
        if (!expected_dtype && rows.dtype() != target.dtype()) rows = context.cast(rows, target.dtype());
        context.copy_slice_(target, rows, sequence_axis, static_cast<std::int64_t>(start - position));
    }
}

auto Model::map_checkpoint(const checkpoint::Weights& weights) const -> Result<checkpoint::Weights> {
    const auto specs = state_mapping_specs();
    return weights.mapped(specs);
}

auto Model::linear_sources(const checkpoint::Weights& weights, bool tied)
    -> std::map<std::string, std::vector<std::string>> {
    const auto names = checkpoint::logical_weight_names(weights);
    const auto traced = checkpoint::trace_state_mappings(names, state_mapping_specs());
    std::map<std::string, std::vector<std::string>> sources;
    visit_modules([&](const std::string& name, core::Module& module) {
        if (!dynamic_cast<layers::LinearImpl*>(&module)) return;
        auto found = traced.find(name + ".weight");
        if (tied && found == traced.end() && name == HEAD) found = traced.find("embed_tokens.weight");
        if (found != traced.end() && !found->second.empty()) sources.emplace(name, found->second);
    });
    return sources;
}

auto Model::quantization_targets(const checkpoint::Weights& weights) -> Result<std::vector<std::string>> {
    try {
        std::set<std::string> targets;
        for (const auto& [name, sources] : linear_sources(weights)) targets.insert(sources.begin(), sources.end());
        if (targets.empty())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model has no checkpoint linear weights to quantize"});
        return std::vector<std::string>(targets.begin(), targets.end());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Model::exported_format(const checkpoint::Weights& weights, const RuntimeQuantization& quantization)
    -> Result<std::optional<ops::WeightFormat>> {
    std::optional<ops::WeightFormat> format;
    for (const auto& name : checkpoint::logical_weight_names(weights)) {
        if (!checkpoint::is_packed_weight(weights, name)) continue;
        const auto found = checkpoint::packed_weight_format(weights, name);
        if (!found || (format && *format != *found))
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported packed checkpoint format: " + name});
        format = found;
    }
    if (!format) return format;
    const auto bits = *format == ops::WeightFormat::Q8 ? 8 : 4;
    if ((quantization.format && *quantization.format != *format) ||
        (quantization.weight_bits && quantization.weight_bits != bits))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "checkpoint is already quantized to " +
                                                                      std::string(ops::to_string(*format)) +
                                                                      "; load it with checkpoint precision"});
    return format;
}

auto Model::prepare_packed_checkpoint(const checkpoint::Weights& weights) -> Result<StateDict> {
    try {
        std::vector<std::string> stored;
        for (const auto& [name, sources] : linear_sources(weights))
            for (const auto& source : sources)
                for (auto& part : checkpoint::weight_storage_names(source)) stored.push_back(std::move(part));
        auto state = prepare_checkpoint(weights.without(stored));
        if (!state) return state;
        const auto linears = linear_sources(weights, true);
        for (const auto& [name, spec] : parameter_specs()) {
            const bool linear = name.ends_with(".weight") && linears.contains(name.substr(0, name.size() - 7));
            if (spec.alias.empty() && !linear && !state->contains(name))
                return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "missing parameter: " + name});
        }
        return state;
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Model::load_packed_linears(ops::Context& context, const checkpoint::Weights& weights, ops::WeightFormat format,
                                std::int32_t group_size) -> Result<void> {
    try {
        const auto specs = parameter_specs();
        const auto linears = linear_sources(weights, true);
        const auto rows_of = [&](const std::string& source) {
            return checkpoint::is_packed_weight(weights, source)
                       ? ops::require(checkpoint::packed_weight_shape(weights, source)).front()
                       : static_cast<std::int64_t>(ops::require(weights.tensor(source)).size(0));
        };
        visit_modules([&](const std::string& name, core::Module& module) {
            auto* linear = dynamic_cast<layers::LinearImpl*>(&module);
            const auto found = linears.find(name);
            if (!linear || found == linears.end()) return;
            const auto& sources = found->second;
            const auto& shape = specs.at(name + ".weight").shape;
            const auto rows = shape[0], width = shape[1];
            const auto stored = name == HEAD && sources.size() == 1 ? std::max(rows, rows_of(sources[0])) : rows;
            const auto trim = [&](tensor::Tensor& value) {
                if (value.defined() && stored != rows) value = ops::require(value.narrow(0, 0, rows));
            };
            if (format == ops::WeightFormat::NVFP4) {
                auto blocks = ops::require(checkpoint::load_block_scaled_linear(context, weights, sources));
                if (stored != rows) {
                    trim(blocks.front().values);
                    trim(blocks.front().scales);
                }
                if (context.device().kind == tensor::DeviceKind::A_GPU) {
                    // Metal has group-scaled INT8 kernels but none for E2M1.
                    auto packed = ops::require(ops::widen_nvfp4(blocks));
                    linear->set_packed_weights(ops::require(packed.values.to(context.device())),
                                               ops::require(packed.scales.to(context.device())), packed.bits,
                                               packed.group_size);
                    return;
                }
                linear->set_block_scaled_weights(std::move(blocks));
                return;
            }
            auto packed =
                ops::require(checkpoint::load_packed_linear(context, weights, sources, stored, width, format,
                                                            std::gcd(group_size, static_cast<std::int32_t>(width))));
            for (auto* value : {&packed.values, &packed.scales, &packed.zeros, &packed.global}) trim(*value);
            linear->set_packed_weights(std::move(packed.values), std::move(packed.scales), packed.bits,
                                       packed.group_size, std::move(packed.zeros), std::move(packed.global));
        });
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Model::clear_packed_linears() -> void {
    visit_modules([](const std::string&, core::Module& module) {
        if (auto* linear = dynamic_cast<layers::LinearImpl*>(&module)) {
            linear->clear_block_scaled_weights();
            linear->clear_packed_weights();
        }
    });
}

auto Model::prepare_checkpoint(const checkpoint::Weights& weights, StateDict* extras) const -> Result<StateDict> {
    auto mapped = map_checkpoint(weights);
    if (!mapped) return std::unexpected(std::move(mapped.error()));
    const auto slots = parameter_specs();
    StateDict state;
    for (const auto& name : mapped->names()) {
        auto value = mapped->tensor(name);
        if (!value) return std::unexpected(std::move(value.error()));
        const auto slot = slots.find(name);
        if (slot == slots.end()) {
            if (!extras)
                return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "unexpected checkpoint parameter: " + name});
            extras->emplace(name, std::move(*value));
            continue;
        }
        auto normalized = normalize_for_slot(name, std::move(*value), slot->second);
        if (!normalized) return std::unexpected(std::move(normalized.error()));
        state.emplace(name, std::move(*normalized));
    }
    return state;
}

auto Model::set_checkpoint(const checkpoint::Weights& weights) -> Result<void> {
    auto state = prepare_checkpoint(weights);
    if (!state) return std::unexpected(std::move(state.error()));
    return set_state(*state);
}

auto SpeechSynthesisModel::decode_reference(std::span<const std::int32_t>) -> Result<audio::Waveform> {
    return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not decode voice references"});
}

auto LanguageModel::rewind(LanguageModelState&, std::size_t) -> Result<void> {
    return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support KV cache rewind"});
}

auto LanguageModel::prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> {
    if (tokens.empty()) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "prefill requires nonempty tokens"});
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        auto logits = forward(tokens.subspan(index, 1), state, false);
        if (!logits) return std::unexpected(std::move(logits.error()));
    }
    return {};
}

auto LanguageModel::select_token(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_tokens,
                                 tensor::Tensor* hidden) -> Result<tensor::Tensor> {
    auto logits = forward(tokens, state, all_tokens, hidden);
    if (!logits) return std::unexpected(std::move(logits.error()));
    try {
        ops::Context context(logits->device());
        const auto rows = all_tokens ? static_cast<std::int64_t>(tokens.size()) : std::int64_t{1};
        auto flat = context.reshape(*logits, {rows, vocabulary_size()});
        auto selected = context.greedy_token(flat);
        context.synchronize();
        return selected.to(tensor::Device::cpu());
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto LanguageModel::forward_token(std::span<const std::int32_t> tokens, LanguageModelState& state,
                                  tensor::Tensor* hidden) -> Result<std::int32_t> {
    auto selected = select_token(tokens, state, false, hidden);
    if (!selected) return std::unexpected(std::move(selected.error()));
    const auto values = std::as_const(*selected).data<std::int32_t>();
    if (!values || values->empty() || (*values)[0] < 0)
        return std::unexpected(Error{ErrorCode::RUNTIME, "invalid selected token score"});
    return (*values)[0];
}

auto CausalLanguageModel::load_checkpoint(const checkpoint::Weights& weights,
                                          RuntimeQuantization quantization) -> Result<void> {
    if (quantization.weight_bits)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support load-time weight packing"});
    return Model::set_checkpoint(weights);
}

auto CausalLanguageModel::configure_vision(const YAML::Node& vision_config, const YAML::Node& model_config,
                                           const VisionDescriptor& descriptor,
                                           tensor::DType parameter_dtype) -> Result<void> {
    try {
        if (!vision_config.IsMap())
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "vision config must be a mapping"});
        if (!descriptor.validate_config || !descriptor.create || !descriptor.image_tokens)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "incomplete vision descriptor"});
        if (auto valid = descriptor.validate_config(vision_config); !valid) return valid;
        auto config = YAML::Clone(vision_config);
        const core::ModuleScope scope(parameter_dtype == tensor::DType::BF16 ? tensor::DType::BF16 : tensor::DType::F32,
                                      false, device());
        auto vision = descriptor.create(config, model_config);
        if (!vision) return std::unexpected(vision.error());
        if (!*vision || (*vision)->output_dim() != hidden_size())
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "vision output does not match the text model"});
        vision_config_ = std::move(config);
        vision_descriptor_ = descriptor;
        vision_ = std::move(*vision);
        vision_loaded_ = false;
        vision_->set_precision(vision_precision_);
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

auto CausalLanguageModel::set_checkpoint(const checkpoint::Weights& weights,
                                         RuntimeQuantization quantization) -> Result<void> {
    if (vision_) vision_loaded_ = false;
    if (auto loaded = load_checkpoint(weights, quantization); !loaded) return loaded;
    if (vision_) {
        const core::MemoryScope memory("load:vision");
        if (auto loaded = vision_->set_checkpoint(weights); !loaded) return loaded;
        set_vision_precision(quantization.precision);
        vision_loaded_ = true;
    }
    return {};
}

auto CausalLanguageModel::set_precision(core::InferencePrecision precision) noexcept -> void {
    set_model_precision(precision);
    set_vision_precision(precision);
}

auto CausalLanguageModel::set_vision_precision(core::InferencePrecision precision) -> void {
    if (vision_precision_ == precision) return;
    vision_precision_ = precision;
    if (vision_) vision_->set_precision(precision);
}

auto CausalLanguageModel::image_tokens(std::span<const std::uint8_t> encoded,
                                       const VisionModel::ImageRequest& request) const -> Result<std::size_t> {
    if (!vision_descriptor_)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "this checkpoint has no supported vision tower"});
    try {
        return vision_descriptor_->image_tokens(vision_config_, encoded, request);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto CausalLanguageModel::encode_image(std::span<const std::uint8_t> encoded,
                                       const VisionModel::ImageRequest& request) -> Result<EmbeddingSpan> {
    if (!vision_ || !vision_loaded_)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "this model does not have a loaded vision encoder"});
    try {
        auto result = vision_->encode_image(encoded, request);
        if (vision_->device().profile().host || vision_->device().kind == tensor::DeviceKind::A_GPU)
            vision_->release_workspaces();
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto CausalLanguageModel::release_workspaces() -> void {
    release_model_workspaces();
    if (vision_) vision_->release_workspaces();
}

auto CausalLanguageModel::trim_workspaces() -> void {
    trim_model_workspaces();
    if (vision_) vision_->release_workspaces();
}

auto CausalLanguageModel::fork_state(const LanguageModelState&, std::size_t, std::size_t)
    -> Result<std::unique_ptr<LanguageModelState>> {
    return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support prefix cache forking"});
}

auto CausalLanguageModel::select_batch_tokens(std::span<const std::int32_t> tokens,
                                              std::span<LanguageModelState* const> states) -> Result<tensor::Tensor> {
    if (tokens.size() != states.size() || tokens.empty())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "batch token count must match states"});
    std::vector<std::int32_t> chosen;
    chosen.reserve(tokens.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (!states[index]) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "null request state in batch"});
        auto token = forward_token(tokens.subspan(index, 1), *states[index]);
        if (!token) return std::unexpected(std::move(token.error()));
        chosen.push_back(*token);
    }
    return tensor::Tensor::from_host({static_cast<std::int64_t>(chosen.size())}, std::span<const std::int32_t>(chosen));
}

auto CausalLanguageModel::forward_device_token(const tensor::Tensor& token, LanguageModelState& state)
    -> Result<tensor::Tensor> {
    auto host = token.to(tensor::Device::cpu());
    if (!host) return std::unexpected(std::move(host.error()));
    const auto ids = std::as_const(*host).data<std::int32_t>();
    if (!ids || ids->size() != 1)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "expected scalar I32 token tensor"});
    auto selected = select_token(*ids, state, false);
    if (!selected) return std::unexpected(std::move(selected.error()));
    return selected->to(device());
}

auto CausalLanguageModel::forward_batch_tokens(std::span<const std::int32_t> tokens,
                                               std::span<LanguageModelState* const> states)
    -> Result<std::vector<std::int32_t>> {
    auto selected = select_batch_tokens(tokens, states);
    if (!selected) return std::unexpected(std::move(selected.error()));
    const auto values = std::as_const(*selected).data<std::int32_t>();
    if (!values || values->size() != tokens.size() ||
        std::ranges::any_of(*values, [](auto token) { return token < 0; }))
        return std::unexpected(Error{ErrorCode::RUNTIME, "invalid batched token selection"});
    return std::vector<std::int32_t>(values->begin(), values->end());
}

auto EncoderDecoderModel::forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits,
                                  tensor::Tensor* hidden) -> Result<tensor::Tensor> {
    if (all_logits || hidden)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "encoder-decoder decode returns next-token logits only"});
    const auto* bound = dynamic_cast<const EncoderDecoderState*>(&state);
    if (!bound || !bound->memory)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "decoder state is not bound to encoder memory"});
    if (bound->batch != 1)
        return std::unexpected(
            Error{ErrorCode::INVALID_ARGUMENT, "single-sequence forward requires batch size 1; use decode_step"});
    return decode_step(*bound->memory, tokens, 1, &state, nullptr);
}

auto SpeechRecognitionModel::select_token(const tensor::Tensor& logits, const tensor::Tensor& mask) -> tensor::Tensor {
    ops::Context context(logits.device());
    return select_masked_token(context, logits, mask);
}

auto SpeechRecognitionModel::select_language(const tensor::Tensor& logits, const tensor::Tensor& allowed_ids)
    -> tensor::Tensor {
    ops::Context context(logits.device());
    return select_allowed_token(context, logits, allowed_ids);
}

auto SpeechRecognitionModel::select_masked_token(ops::Context& context, const tensor::Tensor& logits,
                                                 const tensor::Tensor& mask) const -> tensor::Tensor {
    auto selected = context.greedy_token(context.add(logits, mask));
    context.synchronize();
    return selected;
}

auto SpeechRecognitionModel::select_allowed_token(ops::Context& context, const tensor::Tensor& logits,
                                                  const tensor::Tensor& allowed_ids) const -> tensor::Tensor {
    const auto rows = context.reshape(logits, {vocabulary_size()});
    const auto allowed = context.gather(rows, allowed_ids);
    auto selected = context.greedy_token(context.reshape(allowed, {1, static_cast<std::int64_t>(allowed_ids.numel())}));
    context.synchronize();
    return selected;
}

} // namespace kidi::model
