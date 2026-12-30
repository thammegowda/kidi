#include "kidi/model/registry.h"

#include <array>
#include <filesystem>

#include <gtest/gtest.h>

namespace {
using kidi::model::supports_task;
using kidi::model::Task;
using kidi::model::validate_model_config;

TEST(RegistryTest, SupportsTasks) {
    EXPECT_TRUE(supports_task("rtg_transformer_nmt", Task::TRANSLATION));
    EXPECT_TRUE(supports_task("gemma4", Task::TEXT_GENERATION));
    EXPECT_TRUE(supports_task("whisper", Task::SPEECH_RECOGNITION));
    EXPECT_TRUE(supports_task("omnivoice", Task::TTS));
    EXPECT_TRUE(supports_task("kokoro", Task::TTS));
    EXPECT_FALSE(supports_task("gemma4_assistant", Task::TEXT_GENERATION));
    EXPECT_FALSE(supports_task("omnivoice", Task::TEXT_GENERATION));
    EXPECT_FALSE(supports_task("unknown", Task::TTS));
}

TEST(RegistryTest, RejectsInvalidModelConfigs) {
    YAML::Node moe_gemma;
    moe_gemma["type"] = "gemma4";
    moe_gemma["enable_moe_block"] = true;
    EXPECT_FALSE(validate_model_config(moe_gemma));

    YAML::Node bad_assistant;
    bad_assistant["type"] = "gemma4_assistant";
    bad_assistant["text_config"]["enable_moe_block"] = true;
    EXPECT_FALSE(validate_model_config(bad_assistant));

    YAML::Node bad_whisper;
    bad_whisper["type"] = "whisper";
    bad_whisper["model_type"] = "whisper";
    EXPECT_FALSE(validate_model_config(bad_whisper));
}

class DefaultCausalModel : public kidi::model::CausalLanguageModel {
public:
    explicit DefaultCausalModel(bool recycling = false)
        : CausalLanguageModel(
              {.hidden_size = 3, .vocabulary_size = 7, .max_positions = 16, .state_recycling = recycling}) {
        register_parameter("weight", weight_, {1}, kidi::tensor::DType::F32);
    }
    auto create_state(std::size_t) -> kidi::Result<std::unique_ptr<kidi::model::LanguageModelState>> override {
        return std::unexpected(kidi::Error{kidi::ErrorCode::UNSUPPORTED, "state not implemented"});
    }
    auto forward(std::span<const std::int32_t>, kidi::model::LanguageModelState&, bool,
                 kidi::tensor::Tensor*) -> kidi::Result<kidi::tensor::Tensor> override {
        return std::unexpected(kidi::Error{kidi::ErrorCode::UNSUPPORTED, "forward not implemented"});
    }

private:
    kidi::tensor::Tensor weight_;
};

TEST(RegistryTest, CausalModelDefaultsAndCheckpointDispatch) {
    using namespace kidi;
    DefaultCausalModel model;
    EXPECT_EQ(model.model_config().hidden_size, 3);
    EXPECT_EQ(model.vocabulary_size(), 7);
    EXPECT_EQ(model.max_positions(), 16U);
    EXPECT_FALSE(model.supports_state_recycling());
    EXPECT_TRUE(DefaultCausalModel(true).supports_state_recycling());
    EXPECT_FALSE(model.vision_enabled());
    EXPECT_FALSE(model.image_tokens({}, {}));
    EXPECT_FALSE(model.encode_image({}, {}));
    const auto path = std::filesystem::temp_directory_path() / "kidi-registry-causal-checkpoint.safetensors";
    const std::array<float, 1> value{7.F};
    auto tensor = tensor::Tensor::from_host({1}, std::span<const float>(value));
    ASSERT_TRUE(tensor);
    ASSERT_TRUE(checkpoint::Weights::save(path, {{"weight", std::move(*tensor)}}));
    auto weights = checkpoint::Weights::load(path);
    ASSERT_TRUE(weights);
    model::Model& base = model;
    ASSERT_TRUE(base.set_checkpoint(*weights));
    const auto state = model.state_dict();
    auto loaded_value = state.at("weight").data<float>();
    ASSERT_TRUE(loaded_value);
    EXPECT_EQ(loaded_value->front(), 7.F);
    EXPECT_FALSE(model.set_checkpoint(*weights, {.weight_bits = 8}));
    model.set_kv_cache_precision(core::KVCachePrecision::BF16);
    EXPECT_FALSE(model.kv_cache_dtype(16));
    model.set_kv_cache_precision(core::KVCachePrecision::AUTO);
    EXPECT_EQ(model.kv_cache_dtype(16).value(), tensor::DType::F32);
    std::error_code error;
    std::filesystem::remove(path, error);
}
} // namespace
