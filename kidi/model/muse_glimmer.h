#pragma once

#include "kidi/layers/gemma4.h"
#include "kidi/model/model.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace kidi::model {

struct MuseGlimmerState : LanguageModelState {
    std::vector<layers::KeyValue> caches;
    std::vector<EmbeddingSpan> images;
    struct Rotary {
        tensor::Tensor cosine, sine;
    };
    std::vector<Rotary> rotary;
    tensor::Tensor positions, position_step;
    std::vector<tensor::Tensor> step_inputs;
    std::string step_key;
    std::int64_t step_extent = -1, step_start = -1;
    std::optional<ops::TokenOutput> step_output;
    std::size_t position = 0, capacity = 0, position_value = 0;
    bool step_scaled = false;

    auto sequence_position() const noexcept -> std::size_t override { return position; }
    auto sequence_capacity() const noexcept -> std::size_t override { return capacity; }
    auto cache_bytes() const noexcept -> std::size_t override;
    auto attach_embeddings(std::vector<EmbeddingSpan> spans) -> Result<void> override;
};

KIDI_MODULE(MuseGlimmer);
class MuseGlimmerImpl : public CausalLanguageModel {
public:
    explicit MuseGlimmerImpl(const YAML::Node& config);
    ~MuseGlimmerImpl() override;
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    static auto create(const YAML::Node& config) -> Result<MuseGlimmer>;
    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto supports_weight_format(ops::WeightFormat format) const noexcept -> bool override {
        return format == ops::WeightFormat::Q8 || format == ops::WeightFormat::Q4_ASYM ||
               format == ops::WeightFormat::NVFP4;
    }
    auto kv_cache_dtype(std::size_t capacity) const -> Result<tensor::DType> override;
    auto create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> override;
    auto rewind(LanguageModelState& state, std::size_t position) -> Result<void> override;
    auto prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> override;
    auto forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits = false,
                 tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
    auto select_token(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_tokens = false,
                      tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
    auto forward_device_token(const tensor::Tensor& token, LanguageModelState& state)
        -> Result<tensor::Tensor> override;
    auto supports_device_tokens() const -> bool override;

private:
    struct State;
    auto load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> override;
    auto load_packed_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization,
                                ops::WeightFormat format, bool portable) -> void;
    auto release_model_workspaces() -> void override;
    auto trim_model_workspaces() -> void override;
    auto run(std::span<const std::int32_t> tokens, MuseGlimmerState& state, bool head, bool all_logits,
             tensor::Tensor* hidden) -> tensor::Tensor;
    auto decode(const tensor::Tensor& token, MuseGlimmerState& state, std::optional<ops::TokenOutput> select)
        -> tensor::Tensor;
    auto execute(const tensor::Tensor& values, const tensor::Tensor& positions, std::span<const tensor::Tensor> rotary,
                 std::span<layers::KeyValue> caches, std::int64_t first, std::int64_t extent,
                 std::int64_t sliding_start, bool indexed) -> tensor::Tensor;
    auto project(const tensor::Tensor& values, tensor::Tensor* hidden, std::optional<ops::TokenOutput> select)
        -> tensor::Tensor;
    std::unique_ptr<State> impl_;
};

} // namespace kidi::model
