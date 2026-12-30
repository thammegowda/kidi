#include "kidi/model/muse_glimmer.h"
#include "kidi/model/registry.h"
#include "kidi/checkpoint/config.h"
#include "kidi/inference/generator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <gtest/gtest.h>

namespace {
using kidi::ops::require;
using kidi::tensor::Tensor;
constexpr std::int32_t PATCH_TOKEN = 20;

template <typename T>
auto values(const Tensor& tensor) -> std::vector<T> {
    const auto bytes = require(tensor.copy_to_host());
    std::vector<T> output(bytes.size() / sizeof(T));
    std::memcpy(output.data(), bytes.data(), bytes.size());
    return output;
}

auto difference(std::span<const float> actual, std::span<const float> expected) -> float {
    if (actual.size() != expected.size()) return INFINITY;
    float maximum = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index])) return INFINITY;
        maximum = std::max(maximum, std::abs(actual[index] - expected[index]));
    }
    return maximum;
}

auto base64(std::span<const std::uint8_t> bytes) -> std::string {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    for (std::size_t index = 0; index < bytes.size(); index += 3) {
        const std::uint32_t value = (static_cast<std::uint32_t>(bytes[index]) << 16) |
                                    (index + 1 < bytes.size() ? static_cast<std::uint32_t>(bytes[index + 1]) << 8 : 0) |
                                    (index + 2 < bytes.size() ? static_cast<std::uint32_t>(bytes[index + 2]) : 0);
        encoded.push_back(alphabet[(value >> 18) & 63]);
        encoded.push_back(alphabet[(value >> 12) & 63]);
        encoded.push_back(index + 1 < bytes.size() ? alphabet[(value >> 6) & 63] : '=');
        encoded.push_back(index + 2 < bytes.size() ? alphabet[value & 63] : '=');
    }
    return encoded;
}

class MuseGlimmerTest : public ::testing::Test {
protected:
    void SetUp() override {
        directory = KIDI_MUSE_GLIMMER_FIXTURE;
        config = require(kidi::checkpoint::load_config(directory));
        const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
        model = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
            config["model"], {.device = kidi::tensor::Device::cpu(),
                              .parameter_dtype = kidi::tensor::DType::F32,
                              .vision_config = config["vision"]}));
        require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
        const auto reference = require(kidi::checkpoint::Weights::load(directory / "reference.safetensors"));
        tokens = values<std::int32_t>(require(reference.tensor("tokens")));
        logits = values<float>(require(reference.tensor("logits")));
        image = values<std::uint8_t>(require(reference.tensor("image")));
        features = values<float>(require(reference.tensor("features")));
        multimodal_tokens = values<std::int32_t>(require(reference.tensor("multimodal_tokens")));
        multimodal_logits = values<float>(require(reference.tensor("multimodal_logits")));
    }
    auto row(std::size_t index) -> std::span<const float> {
        return std::span(logits).subspan(index * model->vocabulary_size(), model->vocabulary_size());
    }

    std::filesystem::path directory;
    YAML::Node config;
    std::shared_ptr<kidi::model::CausalLanguageModel> model;
    std::vector<std::int32_t> tokens, multimodal_tokens;
    std::vector<float> logits, features, multimodal_logits;
    std::vector<std::uint8_t> image;
};

TEST_F(MuseGlimmerTest, PrefillDecodeAndRewindMatchReference) {
    EXPECT_EQ(require(model->kv_cache_dtype(16)), kidi::tensor::DType::F32);
    auto state = require(model->create_state(16));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *state, true))), logits), 1e-3F);
    require(model->rewind(*state, 0));
    require(model->prefill(std::span(tokens).first(3), *state));
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t index = 3; index < tokens.size(); ++index) {
            const auto output = values<float>(require(model->forward(std::span(tokens).subspan(index, 1), *state)));
            EXPECT_LT(difference(output, row(index)), 1e-3F) << index;
        }
        require(model->rewind(*state, 3));
    }
}

TEST_F(MuseGlimmerTest, NopeAndSlidingAttentionAreConfiguredPerLayer) {
    auto invalid = YAML::Clone(config["model"]);
    invalid["layer_types"][0] = "linear_attention";
    EXPECT_FALSE(kidi::model::MuseGlimmerImpl::validate_config(invalid));
    invalid = YAML::Clone(config["model"]);
    invalid["layer_rope_theta"][0] = -1;
    EXPECT_FALSE(kidi::model::MuseGlimmerImpl::validate_config(invalid));
    const auto* descriptor = kidi::model::find_model("muse_glimmer");
    ASSERT_NE(descriptor, nullptr);
    ASSERT_NE(descriptor->vision, nullptr);
}

TEST_F(MuseGlimmerTest, RuntimeQuantizationPreservesPrefillAndDecodeParity) {
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    require(model->set_checkpoint(weights, {.weight_bits = 4, .group_size = 8, .packed_prefill = true}));
    auto full = require(model->create_state(16));
    const auto expected = values<float>(require(model->forward(tokens, *full, true)));
    auto decode = require(model->create_state(16));
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto output = values<float>(require(model->forward(std::span(tokens).subspan(index, 1), *decode)));
        const auto reference = std::span(expected).subspan(index * model->vocabulary_size(), model->vocabulary_size());
        EXPECT_LT(difference(output, reference), 1e-3F);
    }
}

TEST_F(MuseGlimmerTest, Int8StreamingPacksEmbeddingsAndFusedProjections) {
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    require(model->set_checkpoint(weights, {.weight_bits = 8, .group_size = 8}));
    const auto state = model->state_dict();
    EXPECT_EQ(state.at("embed_tokens.weight").dtype(), kidi::tensor::DType::U8);
    EXPECT_EQ(state.at("layers.0.qkv_proj.weight").dtype(), kidi::tensor::DType::U8);
    EXPECT_EQ(state.at("layers.0.mlp.gate_up_proj.weight").dtype(), kidi::tensor::DType::U8);
    auto cache = require(model->create_state(16));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *cache, true))), logits), 0.02F);
}

TEST_F(MuseGlimmerTest, Bf16CheckpointAndCache) {
    const kidi::ModuleScope scope(kidi::tensor::DType::BF16, false, kidi::tensor::Device::cpu());
    auto bf16 = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
        config["model"], {.device = kidi::tensor::Device::cpu(),
                          .parameter_dtype = kidi::tensor::DType::BF16,
                          .vision_config = config["vision"]}));
    require(bf16->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    EXPECT_EQ(require(bf16->kv_cache_dtype(16)), kidi::tensor::DType::BF16);
    auto state = require(bf16->create_state(16));
    EXPECT_LT(difference(values<float>(require(bf16->forward(tokens, *state, true))), logits), 0.02F);
    EXPECT_TRUE(bf16->vision_enabled());
    const auto span = require(bf16->encode_image(image, {2, 0}));
    kidi::ops::Context context;
    auto widened = context.cast(span.embeddings, kidi::tensor::DType::F32);
    context.synchronize();
    EXPECT_LT(difference(values<float>(widened), features), 0.02F);
}

TEST_F(MuseGlimmerTest, VisionAndChatMatchReference) {
    ASSERT_TRUE(model->vision_enabled());
    EXPECT_EQ(require(model->image_tokens(image, {2, 0})), 2U);
    auto span = require(model->encode_image(image, {2, 0}));
    EXPECT_LT(difference(values<float>(span.embeddings), features), 1e-3F);
    const auto patch = std::ranges::find(multimodal_tokens, PATCH_TOKEN);
    ASSERT_NE(patch, multimodal_tokens.end());
    span.position = static_cast<std::size_t>(patch - multimodal_tokens.begin());
    auto state = require(model->create_state(16));
    require(state->attach_embeddings({span}));
    const auto logits = values<float>(require(model->forward(multimodal_tokens, *state, true)));
    EXPECT_LT(difference(logits, multimodal_logits), 1e-3F);

    auto generator = require(kidi::inference::Generator::load(directory, kidi::tensor::Device::cpu()));
    EXPECT_TRUE(generator.vision_supported());
    require(generator.configure_serving({1, 4, 16, 2}));
    const auto messages = nlohmann::ordered_json::array(
        {{{"role", "user"},
          {"content", nlohmann::ordered_json::array(
                          {{{"type", "text"}, {"text", "t2 t5"}},
                           {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + base64(image)}}}},
                           {{"type", "text"}, {"text", "t7 t3 t8"}}})}}});
    kidi::inference::GenerationOptions options{
        .maximum_new_tokens = 1, .context_size = 16, .ignore_eos = true, .image_tokens = 2};
    EXPECT_EQ(require(generator.chat_prompt_tokens(messages, {}, options)), multimodal_tokens.size());
    require(generator.enqueue_chat(messages, options));
    const auto last = std::span(multimodal_logits)
                          .subspan((multimodal_tokens.size() - 1) * model->vocabulary_size(), model->vocabulary_size());
    const auto predicted = static_cast<std::int32_t>(std::ranges::max_element(last) - last.begin());
    bool completed = false;
    while (generator.pending_requests())
        for (auto& event : require(generator.step()).events)
            if (event.completed) {
                EXPECT_EQ(event.completed->generation.token_ids, (std::vector<std::int32_t>{predicted}));
                completed = true;
            }
    EXPECT_TRUE(completed);
}

TEST_F(MuseGlimmerTest, HubRegistersShardedCheckpoint) {
    const auto raw = YAML::Load("model_type: muse_glimmer\ntext_config: {}\n");
    const auto files = require(kidi::checkpoint::hub_files(raw, false));
    EXPECT_NE(std::ranges::find(files, "model.safetensors.index.json"), files.end());
    EXPECT_NE(std::ranges::find(files, "tokenizer.json"), files.end());
}

} // namespace
