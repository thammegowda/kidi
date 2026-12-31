#pragma once

#include "kidi/layers/gemma4.h"
#include "kidi/model/model.h"

#include <memory>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace kidi::model {

struct MuseGlimmerState : LanguageModelState {
    std::vector<layers::KeyValue> caches;
    std::vector<EmbeddingSpan> images;
    std::size_t position = 0, capacity = 0;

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

private:
    struct State;
    auto load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> override;
    auto load_packed_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization,
                                ops::WeightFormat format, bool portable) -> void;
    auto release_model_workspaces() -> void override;
    auto run(std::span<const std::int32_t> tokens, MuseGlimmerState& state, bool head, bool all_logits,
             tensor::Tensor* hidden) -> tensor::Tensor;
    std::unique_ptr<State> impl_;
};

} // namespace kidi::model
