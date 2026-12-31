#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <vector>

#include "kidi/checkpoint/hub.h"
#include "kidi/checkpoint/weights.h"
#include "kidi/text/tokenizer.h"
#include "tests/kidi/checkpoint/package_test.h"

namespace {

namespace fs = std::filesystem;
using kidi::test::PackageTest;
using kidi::test::write;

TEST_F(PackageTest, VisionMarkersAndAlias) {
    for (const auto* type : {"qwen3_5", "qwen3_5_text"}) expect_vision_markers(type, "<|image_pad|>");
    expect_text_alias("qwen3_5", "qwen3_5_text");
}

TEST_F(PackageTest, HubWeightCandidatesRespectOverride) {
    auto config = YAML::Load(R"({"model_type":"qwen3_5","text_config":{}})");
    const auto preferred = kidi::checkpoint::hub_files(config);
    const auto candidates = kidi::checkpoint::hub_files(config, true);
    ASSERT_TRUE(preferred) << preferred.error().message;
    ASSERT_TRUE(candidates) << candidates.error().message;
    EXPECT_TRUE(std::ranges::contains(*preferred, "model.safetensors.index.json"));
    EXPECT_FALSE(std::ranges::contains(*preferred, "model.safetensors"));
    EXPECT_TRUE(std::ranges::contains(*candidates, "model.safetensors"));

    config["weights_file"] = "custom.safetensors";
    const auto explicit_weights = kidi::checkpoint::hub_files(config, true);
    ASSERT_TRUE(explicit_weights) << explicit_weights.error().message;
    EXPECT_TRUE(std::ranges::contains(*explicit_weights, "custom.safetensors"));
    EXPECT_FALSE(std::ranges::contains(*explicit_weights, "model.safetensors.index.json"));
    EXPECT_FALSE(std::ranges::contains(*explicit_weights, "model.safetensors"));
}

TEST(HubTest, ResolvesCompleteChatCacheOffline) {
    const auto root = fs::temp_directory_path() / "kidi-hub-cached-chat-test";
    const auto* original = std::getenv("PATH");
    struct Cleanup {
        fs::path root;
        std::optional<std::string> path;
        ~Cleanup() {
#if defined(_WIN32)
            _putenv_s("PATH", path ? path->c_str() : "");
#else
            if (path)
                setenv("PATH", path->c_str(), 1);
            else
                unsetenv("PATH");
#endif
            std::error_code error;
            fs::remove_all(root, error);
        }
    } cleanup{root, original ? std::optional<std::string>(original) : std::nullopt};
    fs::remove_all(root);
    const auto model = root / "owner/model";
    fs::create_directories(model);
    std::ofstream(model / "config.json") << R"({"model_type":"qwen3_5","text_config":{"eos_token_id":248044}})";
    std::ofstream(model / "model.safetensors.index.json")
        << R"({"weight_map":{"a":"a.safetensors","b":"b.safetensors"}})";
    for (const auto* name : {"a.safetensors", "b.safetensors"}) std::ofstream(model / name) << "{}";
    const std::array<float, 4> weight{1, 2, 3, 4};
    const auto matrix = kidi::tensor::Tensor::from_host({2, 2}, std::span<const float>(weight));
    ASSERT_TRUE(matrix) << matrix.error().message;
    ASSERT_TRUE(kidi::checkpoint::Weights::save(model / "model.safetensors", {{"weight", *matrix}}));
    std::ofstream(model / "tokenizer.json")
        << R"({"version":"1.0","pre_tokenizer":{"type":"WhitespaceSplit"},)"
           R"("model":{"type":"WordLevel","unk_token":"[UNK]","vocab":{"[UNK]":0,"hello":1}}})";
    std::ofstream(model / "tokenizer_config.json")
        << R"({"chat_template":[{"name":"default","template":"{{ messages[0].role }}:{{ messages[0].content }}"}]})";
    std::ofstream(model / "generation_config.json") << "[]";
#if defined(_WIN32)
    ASSERT_EQ(_putenv_s("PATH", root.string().c_str()), 0);
#else
    ASSERT_EQ(setenv("PATH", root.c_str(), 1), 0);
#endif

    const kidi::checkpoint::Hub hub{"https://huggingface.co", root.lexically_relative(fs::current_path())};
    const auto cached = hub.download("owner/model");
    ASSERT_TRUE(cached) << cached.error().message;
    EXPECT_TRUE(fs::equivalent(*cached, model));
    auto tokenizer = kidi::text::Tokenizer::load(*cached / "tokenizer.json");
    ASSERT_TRUE(tokenizer) << tokenizer.error().message;
    const std::array messages{kidi::text::ChatMessage{"user", "hello"}};
    const auto rendered = tokenizer->format_chat(messages);
    ASSERT_TRUE(rendered) << rendered.error().message;
    EXPECT_EQ(*rendered, "user:hello");

    fs::remove(model / "b.safetensors");
    const auto incomplete = hub.download("owner/model");
    ASSERT_FALSE(incomplete);
#if !defined(__EMSCRIPTEN__)
    EXPECT_NE(incomplete.error().message.find("'hf' was not found in PATH"), std::string::npos);
#endif
    fs::remove(model / "model.safetensors.index.json");
    const auto single = hub.download("owner/model");
    ASSERT_TRUE(single) << single.error().message;
    const auto checkpoint = kidi::checkpoint::Weights::load(*single / "model.safetensors");
    ASSERT_TRUE(checkpoint) << checkpoint.error().message;
    const auto tensor = checkpoint->tensor("weight");
    ASSERT_TRUE(tensor) << tensor.error().message;
    EXPECT_EQ(tensor->dtype(), kidi::tensor::DType::F32);
    EXPECT_TRUE(std::ranges::equal(tensor->shape(), std::array<std::int64_t, 2>{2, 2}));
    const auto values = tensor->data<float>();
    ASSERT_TRUE(values) << values.error().message;
    EXPECT_TRUE(std::ranges::equal(*values, std::array<float, 4>{1, 2, 3, 4}));
    fs::remove(model / "model.safetensors");
    const auto missing_weights = hub.download("owner/model");
    ASSERT_FALSE(missing_weights);
#if !defined(__EMSCRIPTEN__)
    EXPECT_NE(missing_weights.error().message.find("'hf' was not found in PATH"), std::string::npos);
#endif
}

} // namespace
