#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "kidi/checkpoint/weights.h"
#include "kidi/core/module.h"
#include "kidi/core/precision.h"
#include "kidi/ops/quantization.h"

namespace kidi::audio {
struct Waveform;
struct WhisperFeatures;
}
namespace kidi::inference {
struct InferenceStats;
class SynthesisSession;
struct SynthesisOptions;
} // namespace kidi::inference
namespace kidi::ops {
class Context;
}

namespace kidi::model {

enum class ModelKind {
    CAUSAL_LM,
    DRAFT_LM,
    SEQ2SEQ_LM,
    SPEECH_RECOGNITION_LM,
    VISION_ENCODER,
    SPEECH_SYNTHESIS,
};

struct RuntimeQuantization {
    std::int32_t weight_bits = 0; // 0 = checkpoint precision; 4 or 8 = load-time packing
    std::int32_t group_size = 128;
    bool packed_prefill = false;
    core::InferencePrecision precision = core::InferencePrecision::CHECKPOINT;
    std::optional<ops::WeightFormat> format;
    std::size_t context_size = 0; // Load-time placement hint; zero leaves the model's default unchanged.
};

/// Base class for all top-level inference models.
/// Owns checkpoint mapping (`state_mapping_specs`), loading (`set_checkpoint`),
/// compilation telemetry, and workspace cleanup without template-method callback soup.
class Model : public core::Module {
public:
    ~Model() override = default;

    virtual auto kind() const noexcept -> ModelKind = 0;

    /// Declarative checkpoint rename, projection fusion, scalar equality, and ignore rules.
    virtual auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> { return {}; }

    auto map_checkpoint(const checkpoint::Weights& weights) const -> Result<checkpoint::Weights>;

    /// Loads an external checkpoint into this model.
    virtual auto set_checkpoint(const checkpoint::Weights& weights) -> Result<void>;
    /// Checkpoint names of the linear weights that `kidi export` quantizes, derived from `state_mapping_specs`.
    auto quantization_targets(const checkpoint::Weights& weights) -> Result<std::vector<std::string>>;
    virtual auto supports_weight_format(ops::WeightFormat) const noexcept -> bool { return false; }

    virtual auto preparation_ns() const noexcept -> std::uint64_t { return 0; }
    virtual auto release_workspaces() -> void {}

protected:
    /// Concrete helper: applies `state_mapping_specs()`, matches against `parameter_specs()`
    /// (routing unmatched keys into `extras` when non-null), and normalizes I8->U8 and F16/BF16->F32.
    auto prepare_checkpoint(const checkpoint::Weights& weights, StateDict* extras = nullptr) const -> Result<StateDict>;

    /// Weight format of an exported checkpoint, or nothing at full precision. Fails when `quantization` asks for
    /// another.
    auto exported_format(const checkpoint::Weights& weights, const RuntimeQuantization& quantization)
        -> Result<std::optional<ops::WeightFormat>>;
    /// Mapped parameters other than linear weights, checked for completeness. Pass them to `set_state` without copying,
    /// then call `load_packed_linears`; that order matters when the head is tied to the embedding.
    auto prepare_packed_checkpoint(const checkpoint::Weights& weights) -> Result<StateDict>;
    /// Streams every linear layer in from an exported checkpoint, or packs a full-precision one, as `format`.
    /// An `lm_head` missing from the checkpoint is tied to `embed_tokens`; its padded vocabulary rows are dropped.
    auto load_packed_linears(ops::Context& context, const checkpoint::Weights& weights, ops::WeightFormat format,
                             std::int32_t group_size) -> Result<void>;
    /// Returns linear layers to full-precision storage before a checkpoint is reloaded.
    auto clear_packed_linears() -> void;

private:
    /// Checkpoint sources of each linear layer's fused weight, by module name. A tied head has none unless `tied`.
    auto linear_sources(const checkpoint::Weights& weights, bool tied = false)
        -> std::map<std::string, std::vector<std::string>>;
};

/// Describes the exception being handled; call only from a `catch` block.
auto current_error() -> Error;

/// The one factory for models: validates `config`, then calls the constructor and returns what it throws as an error.
/// `context` holds what else a constructor may want, such as the model that a vision tower or draft model serves.
/// `Base` selects the returned pointer type, so that `create<Gemma4Impl, Model>` fits a descriptor.
template <std::derived_from<Model> Implementation, typename Base = Implementation, typename... Context>
auto create(const YAML::Node& config, const Context&... context) -> Result<std::shared_ptr<Base>> {
    try {
        if (const auto valid = Implementation::validate_config(config); !valid) return std::unexpected(valid.error());
        if constexpr (std::constructible_from<Implementation, const YAML::Node&, const Context&...>)
            return std::make_shared<Implementation>(config, context...);
        else
            return std::make_shared<Implementation>(config);
    } catch (...) {
        return std::unexpected(current_error());
    }
}

/// Modality-agnostic soft-token span (from a VisionModel or AudioEncoder) spliced at `position` during prefill.
struct EmbeddingSpan {
    std::size_t position = 0;
    tensor::Tensor embeddings; // [1, span_tokens, hidden_size]
    /// Merged (time, height, width) token grid for models with multi-axis positions (M-RoPE); zero otherwise.
    std::array<std::int32_t, 3> grid{};
};

auto zero_embedding_tokens(std::span<const std::int32_t> tokens, std::span<const EmbeddingSpan> spans,
                           std::size_t position, std::int32_t placeholder) -> std::vector<std::int32_t>;
auto apply_embedding_spans(ops::Context& context, tensor::Tensor& target, std::span<const EmbeddingSpan> spans,
                           std::size_t position, std::int32_t hidden_size, std::int64_t sequence_axis = 1,
                           std::optional<tensor::DType> expected_dtype = std::nullopt) -> void;

/// Request-scoped autoregressive state allocated once per sequence.
struct LanguageModelState {
    virtual ~LanguageModelState() = default;
    virtual auto sequence_position() const noexcept -> std::size_t = 0;
    virtual auto sequence_capacity() const noexcept -> std::size_t = 0;
    virtual auto cache_bytes() const noexcept -> std::size_t { return 0; }
    virtual auto attach_embeddings(std::vector<EmbeddingSpan>) -> Result<void> {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not accept multimodal embedding spans"});
    }
};

/// Common base for all models that predict target-text tokens P(y_t | y_<t, state).
class LanguageModel : public Model {
public:
    virtual auto hidden_size() const noexcept -> std::int32_t = 0;
    virtual auto vocabulary_size() const noexcept -> std::int32_t = 0;
    virtual auto max_positions() const noexcept -> std::size_t = 0;

    virtual auto configure_lm_head(const std::filesystem::path&) -> Result<void> {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support external lm_head index"});
    }
    virtual auto set_precision(core::InferencePrecision) noexcept -> void {}
    virtual auto validate_precision(core::InferencePrecision precision) const -> Result<void> {
        if (precision == core::InferencePrecision::VQ3D_COMPACT)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "selected precision is not implemented for this model"});
        return {};
    }
    virtual auto set_kv_cache_precision(core::KVCachePrecision precision) noexcept -> void {
        kv_cache_precision_ = precision;
    }
    /// Storage dtype `create_state(capacity)` would allocate for the selected KV-cache precision.
    virtual auto kv_cache_dtype(std::size_t) const -> Result<tensor::DType> {
        if (kv_cache_precision() == core::KVCachePrecision::AUTO ||
            kv_cache_precision() == core::KVCachePrecision::FP32)
            return tensor::DType::F32;
        return std::unexpected(
            Error{ErrorCode::UNSUPPORTED, "selected KV-cache precision is not implemented for this model"});
    }
    /// Whether a completed request state can be reset and reused for a new request.
    virtual auto supports_state_recycling() const noexcept -> bool { return false; }
    virtual auto supports_prompt_lookup() const noexcept -> bool { return false; }
    virtual auto supports_assistant_model() const noexcept -> bool { return false; }
    virtual auto supports_self_draft() const noexcept -> bool { return false; }
    virtual auto load_draft_head(const std::filesystem::path&) -> Result<void> {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support built-in MTP drafting"});
    }
    virtual auto self_draft(LanguageModelState&, std::int32_t /*last_token*/, std::size_t /*limit*/,
                            std::vector<std::int32_t>& /*drafts*/) -> Result<void> {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support built-in MTP drafting"});
    }

    virtual auto rewind(LanguageModelState& state, std::size_t position) -> Result<void>;
    /// Records the state's current position as a rewind target (for models whose rewind is otherwise limited).
    virtual auto mark_rewind_point(LanguageModelState&) -> Result<void> { return {}; }
    /// Largest position <= `position` that `rewind` accepts for this state.
    virtual auto rewind_floor(const LanguageModelState&, std::size_t position) const -> std::size_t { return position; }
    /// Whether non-zero rewind requires an explicit marked point (e.g. recurrent linear-attention states).
    virtual auto supports_sparse_rewind() const noexcept -> bool { return false; }
    virtual auto prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void>;
    virtual auto forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits = false,
                         tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> = 0;

    /// Returns I32 [1] or [tokens.size()] greedy token IDs (default: argmax over `forward`).
    virtual auto select_token(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_tokens = false,
                              tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor>;

    auto forward_token(std::span<const std::int32_t> tokens, LanguageModelState& state,
                       tensor::Tensor* hidden = nullptr) -> Result<std::int32_t>;

protected:
    auto kv_cache_precision() const noexcept -> core::KVCachePrecision { return kv_cache_precision_; }

private:
    core::KVCachePrecision kv_cache_precision_ = core::KVCachePrecision::AUTO;
};

/// Encodes non-text media into `[1, N, output_dim]` soft-token embeddings for `CausalLanguageModel`.
class ModalityEncoder : public Model {
public:
    virtual auto output_dim() const noexcept -> std::int32_t = 0;
    virtual auto set_precision(core::InferencePrecision) noexcept -> void {}
};

class VisionModel : public ModalityEncoder {
public:
    static constexpr std::int32_t DEFAULT_IMAGE_TOKENS = 280;
    auto kind() const noexcept -> ModelKind final { return ModelKind::VISION_ENCODER; }
    auto output_dim() const noexcept -> std::int32_t final { return output_dim_; }
    struct ImageRequest {
        std::int32_t tokens = DEFAULT_IMAGE_TOKENS; // model-specific soft-token budget
        std::size_t max_pixels = 0;                 // resize limit
    };
    /// Decodes and preprocesses encoded PNG/JPEG/PPM bytes, then encodes them into a span at position 0.
    virtual auto encode_image(std::span<const std::uint8_t> encoded,
                              const ImageRequest& request) -> Result<EmbeddingSpan> = 0;

protected:
    explicit VisionModel(std::int32_t output_dim) : output_dim_(output_dim) {}

private:
    const std::int32_t output_dim_;
};

/// A model family's vision construction and lightweight token-budget policy.
struct VisionDescriptor {
    auto (*validate_config)(const YAML::Node& vision_config) -> Result<void>;
    auto (*create)(const YAML::Node& vision_config,
                   const YAML::Node& model_config) -> Result<std::shared_ptr<VisionModel>>;
    /// Soft tokens an encoded image expands to, without constructing or running the tower.
    auto (*image_tokens)(const YAML::Node& vision_config, std::span<const std::uint8_t> encoded,
                         const VisionModel::ImageRequest& request) -> Result<std::size_t>;
};

/// The descriptor of a vision tower class, from its constructor and static `validate_config` and `image_tokens`.
template <std::derived_from<VisionModel> Tower>
inline constexpr VisionDescriptor VISION{
    .validate_config = Tower::validate_config,
    .create = create<Tower, VisionModel>,
    .image_tokens = Tower::image_tokens,
};

struct CausalModelConfig {
    std::int32_t hidden_size, vocabulary_size;
    std::size_t max_positions;
    bool state_recycling = false;
};

/// Decoder-only (and multimodal soft-token) causal language models -> driven by `inference::Generator`.
class CausalLanguageModel : public LanguageModel {
public:
    auto kind() const noexcept -> ModelKind final { return ModelKind::CAUSAL_LM; }
    auto model_config() const noexcept -> const CausalModelConfig& { return model_config_; }
    auto hidden_size() const noexcept -> std::int32_t final { return model_config().hidden_size; }
    auto vocabulary_size() const noexcept -> std::int32_t final { return model_config().vocabulary_size; }
    auto max_positions() const noexcept -> std::size_t final { return model_config().max_positions; }
    auto supports_state_recycling() const noexcept -> bool final { return model_config().state_recycling; }

    auto set_checkpoint(const checkpoint::Weights& weights) -> Result<void> final {
        return set_checkpoint(weights, {});
    }
    auto set_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void>;
    /// Binds optional checkpoint vision; absent vision is text-only. The registry supplies the family descriptor.
    auto configure_vision(const YAML::Node& vision_config, const YAML::Node& model_config,
                          const VisionDescriptor& descriptor, tensor::DType parameter_dtype) -> Result<void>;
    auto vision_enabled() const noexcept -> bool { return static_cast<bool>(vision_); }
    auto image_tokens(std::span<const std::uint8_t> encoded,
                      const VisionModel::ImageRequest& request) const -> Result<std::size_t>;
    auto encode_image(std::span<const std::uint8_t> encoded,
                      const VisionModel::ImageRequest& request) -> Result<EmbeddingSpan>;
    auto set_precision(core::InferencePrecision precision) noexcept -> void final;
    auto release_workspaces() -> void final;
    virtual auto trim_workspaces() -> void final;

    virtual auto configure_cache(const std::filesystem::path&, const std::filesystem::path&) -> void {}
    virtual auto accelerator() const -> std::string_view { return {}; }
    virtual auto prefill_chunk_size(std::size_t requested) const -> std::size_t { return requested; }
    virtual auto last_token_prefill() const -> bool { return false; }
    virtual auto shared_prefill_tail() const -> bool { return false; }
    virtual auto supports_device_tokens() const -> bool { return false; }

    virtual auto create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> = 0;
    /// Increases a retained request's capacity without discarding its prefix.
    virtual auto grow_state(LanguageModelState&, std::size_t) -> Result<void> {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support growing a retained state"});
    }
    virtual auto configure_state(LanguageModelState&, bool /*full_attention_cache*/, bool /*capture_prefill*/) -> void {
    }
    virtual auto fork_state(const LanguageModelState& source, std::size_t prefix_length, std::size_t capacity)
        -> Result<std::unique_ptr<LanguageModelState>>;

    virtual auto select_batch_tokens(std::span<const std::int32_t> tokens, std::span<LanguageModelState* const> states)
        -> Result<tensor::Tensor>;
    virtual auto forward_device_token(const tensor::Tensor& token, LanguageModelState& state) -> Result<tensor::Tensor>;
    auto forward_batch_tokens(std::span<const std::int32_t> tokens, std::span<LanguageModelState* const> states)
        -> Result<std::vector<std::int32_t>>;

protected:
    explicit CausalLanguageModel(CausalModelConfig config) : model_config_(config) {}
    /// Overrides only when checkpoint loading or runtime quantization needs model-specific handling.
    virtual auto load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void>;
    virtual auto set_model_precision(core::InferencePrecision) noexcept -> void {}
    virtual auto release_model_workspaces() -> void {}
    virtual auto trim_model_workspaces() -> void { release_model_workspaces(); }

private:
    const CausalModelConfig model_config_;
    YAML::Node vision_config_;
    std::optional<VisionDescriptor> vision_descriptor_;
    std::shared_ptr<VisionModel> vision_;
    core::InferencePrecision vision_precision_ = core::InferencePrecision::CHECKPOINT;
    bool vision_loaded_ = false;
    auto set_vision_precision(core::InferencePrecision precision) -> void;
};

/// Speculative MTP / Eagle assistant paired with a `LanguageModel`.
class DraftLanguageModel : public Model {
public:
    auto kind() const noexcept -> ModelKind final { return ModelKind::DRAFT_LM; }

    virtual auto draft(LanguageModel& target, const tensor::Tensor& hidden, std::int32_t last_token,
                       LanguageModelState& state, std::size_t max_drafts,
                       const std::function<bool(std::int32_t)>& is_stop, std::vector<std::int32_t>& drafts)
        -> Result<void> = 0;
};

struct EncoderMemory {
    virtual ~EncoderMemory() = default;
};

struct EncoderDecoderState : public LanguageModelState {
    std::shared_ptr<const EncoderMemory> memory;
    std::size_t batch = 1;
};

/// Encoder-decoder autoregressive language models (Translation and Speech Recognition).
class EncoderDecoderModel : public LanguageModel {
public:
    virtual auto create_decoder_state(std::shared_ptr<const EncoderMemory> memory, std::size_t batch,
                                      std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> = 0;

    virtual auto decode_step(const EncoderMemory& memory, std::span<const std::int32_t> tokens, std::size_t batch,
                             LanguageModelState* state = nullptr, inference::InferenceStats* stats = nullptr)
        -> Result<tensor::Tensor> = 0;

    auto forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits = false,
                 tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
};

/// Text-to-text encoder-decoder (`TRANSLATION`) -> driven by `inference::Translator`.
class Seq2SeqModel : public EncoderDecoderModel {
public:
    auto kind() const noexcept -> ModelKind final { return ModelKind::SEQ2SEQ_LM; }

    virtual auto source_vocabulary_size() const noexcept -> std::int32_t = 0;
    virtual auto encode_text(std::span<const std::vector<std::int32_t>> sources,
                             inference::InferenceStats* stats = nullptr) -> Result<std::shared_ptr<EncoderMemory>> = 0;
};

/// Audio-to-text encoder-decoder (`SPEECH_RECOGNITION`) -> driven by `inference::Transcriber`.
class SpeechRecognitionModel : public EncoderDecoderModel {
public:
    auto kind() const noexcept -> ModelKind final { return ModelKind::SPEECH_RECOGNITION_LM; }

    virtual auto mel_bins() const noexcept -> std::int32_t = 0;
    virtual auto encode_audio(const audio::WhisperFeatures& features, std::size_t frames = 0,
                              const std::function<bool()>& cancelled = {})
        -> Result<std::shared_ptr<EncoderMemory>> = 0;
    virtual auto select_token(const tensor::Tensor& logits, const tensor::Tensor& mask) -> tensor::Tensor;
    virtual auto select_language(const tensor::Tensor& logits, const tensor::Tensor& allowed_ids) -> tensor::Tensor;

    using LanguageModel::select_token;

protected:
    auto select_masked_token(ops::Context& context, const tensor::Tensor& logits, const tensor::Tensor& mask) const
        -> tensor::Tensor;
    auto select_allowed_token(ops::Context& context, const tensor::Tensor& logits,
                              const tensor::Tensor& allowed_ids) const -> tensor::Tensor;
};

/// Text-to-speech (`TTS`) -> driven by `inference::Synthesizer`.
class SpeechSynthesisModel : public Model {
public:
    auto kind() const noexcept -> ModelKind final { return ModelKind::SPEECH_SYNTHESIS; }

    virtual auto sample_rate() const noexcept -> std::uint32_t = 0;
    virtual auto supports_voice_prompt() const noexcept -> bool { return false; }
    virtual auto voice_reference_chunk(std::span<const std::string>, const inference::SynthesisOptions&) const
        -> Result<std::optional<std::size_t>> {
        return std::optional<std::size_t>{};
    }
    /// Decodes host codebook-major reference tokens, for playing back a stored voice prompt.
    virtual auto decode_reference(std::span<const std::int32_t> /*tokens*/) -> Result<audio::Waveform>;
    virtual auto start_synthesis(std::string_view text, const inference::SynthesisOptions& options)
        -> Result<std::unique_ptr<inference::SynthesisSession>> = 0;
    virtual auto execution() const -> std::string = 0;
};

} // namespace kidi::model
