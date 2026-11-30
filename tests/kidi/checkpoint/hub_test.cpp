#include "kidi/checkpoint/hub.h"
#include "kidi/text/tokenizer.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

namespace {

namespace fs = std::filesystem;

TEST(HubTest, ResolvesLocalModels) {
    const auto root = fs::temp_directory_path() / "kidi-hub-test";
    std::error_code error;
    fs::remove_all(root, error);
    fs::create_directories(root / "owner/model");
    std::ofstream(root / "owner/model/config.json") << "{}\n";
    fs::create_directories(root / "owner/model/tokenizer");
    std::ofstream(root / "owner/model/tokenizer/tokenizer.json") << "{}\n";
    {
        const kidi::checkpoint::Hub hub{"https://huggingface.co", root};
        const auto model = hub.resolve("owner/model");
        const auto file = hub.get_file("owner/model", "config.json");
        ASSERT_TRUE(model.has_value()) << model.error().message;
        EXPECT_EQ(*model, root / "owner/model");
        ASSERT_TRUE(file.has_value()) << file.error().message;
        EXPECT_EQ(*file, *model / "config.json");
        const auto reference_model = hub.resolve("@owner/model");
        const auto reference_file = hub.resolve("@owner/model/config.json");
        ASSERT_TRUE(reference_model.has_value()) << reference_model.error().message;
        ASSERT_TRUE(reference_file.has_value()) << reference_file.error().message;
        EXPECT_EQ(*reference_model, *model);
        EXPECT_EQ(*reference_file, *file);
        const auto tokenizer = hub.resolve("@owner/model/tokenizer/tokenizer.json");
        ASSERT_TRUE(tokenizer.has_value()) << tokenizer.error().message;
        EXPECT_EQ(*tokenizer, *model / "tokenizer/tokenizer.json");
        EXPECT_FALSE(hub.resolve("@owner/model/missing.json"));
        EXPECT_FALSE(hub.resolve("@owner/missing"));
        EXPECT_FALSE(hub.resolve("@owner/model/../../secret"));
        EXPECT_FALSE(hub.resolve("@owner/model/"));
        EXPECT_EQ(hub.remote(), "https://huggingface.co");
        EXPECT_EQ(hub.local(), root);
        EXPECT_FALSE(hub.resolve("../model"));
        EXPECT_FALSE(hub.resolve("owner/.."));
        EXPECT_FALSE(hub.resolve("owner/model", "../main"));
        EXPECT_FALSE(hub.get_file("owner/model", "../secret"));
        EXPECT_FALSE(hub.download("owner/model@"));
    }
    fs::remove_all(root, error);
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
    for (const auto* name : {"a.safetensors", "b.safetensors", "model.safetensors"})
        std::ofstream(model / name) << "{}";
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
    EXPECT_TRUE(hub.download("owner/model")) << "the selected single-file checkpoint is complete";
    fs::remove(model / "model.safetensors");
    const auto missing_weights = hub.download("owner/model");
    ASSERT_FALSE(missing_weights);
#if !defined(__EMSCRIPTEN__)
    EXPECT_NE(missing_weights.error().message.find("'hf' was not found in PATH"), std::string::npos);
#endif
}

#if !defined(__EMSCRIPTEN__)
TEST(HubTest, DownloadsSingleFileCheckpoint) {
    const auto root = fs::temp_directory_path() /
                      ("kidi-hub-download-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ASSERT_TRUE(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(root, error);
        }
    } cleanup{root};

    const kidi::checkpoint::Hub hub{"https://huggingface.co", root};
    const auto result = hub.download("tiny-random/qwen3.5@07ad2f323e908adc8d023136610ded7656a40ff0");
    if (!result && result.error().message.starts_with("'hf' was not found")) GTEST_SKIP() << result.error().message;
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_TRUE(fs::exists(*result / "model.safetensors"));
    EXPECT_FALSE(fs::exists(*result / "model.safetensors.index.json"));
}
#endif

TEST(HubTest, DefaultCacheOverride) {
    const auto* original = std::getenv("KIDI_HUB");
    struct RestoreEnvironment {
        std::optional<std::string> value;
        ~RestoreEnvironment() {
#if defined(_WIN32)
            _putenv_s("KIDI_HUB", value ? value->c_str() : "");
#else
            if (value)
                setenv("KIDI_HUB", value->c_str(), 1);
            else
                unsetenv("KIDI_HUB");
#endif
        }
    } restore{original ? std::optional<std::string>(original) : std::nullopt};
    const auto root = fs::temp_directory_path() / "kidi-default-hub-test";
    fs::create_directories(root / "owner/model");
    std::ofstream(root / "owner/model/tokenizer.json") << "{}\n";
#if defined(_WIN32)
    ASSERT_EQ(_putenv_s("KIDI_HUB", root.string().c_str()), 0);
#else
    ASSERT_EQ(setenv("KIDI_HUB", root.c_str(), 1), 0);
#endif
    const auto file = kidi::checkpoint::Hub{}.resolve("@owner/model/tokenizer.json");
    ASSERT_TRUE(file.has_value()) << file.error().message;
    EXPECT_EQ(*file, root / "owner/model/tokenizer.json");
    fs::remove_all(root);
#if defined(_WIN32)
    ASSERT_EQ(_putenv_s("KIDI_HUB", ""), 0);
#else
    ASSERT_EQ(unsetenv("KIDI_HUB"), 0);
#endif
    EXPECT_EQ(kidi::checkpoint::Hub{}.local(),
              kidi::checkpoint::Hub::expand_home("~/.cache/kidi/model-hub"));
}

TEST(HubTest, ExpandsHome) {
    const auto home = kidi::checkpoint::Hub::expand_home("~");
    EXPECT_FALSE(home.empty());
    EXPECT_EQ(kidi::checkpoint::Hub::expand_home("~/models/gemma"), home / "models/gemma");
    EXPECT_EQ(kidi::checkpoint::Hub::expand_home("/abs/path"), "/abs/path");
    EXPECT_THROW((void)kidi::checkpoint::Hub::expand_home("~other/model"), std::invalid_argument);
}

} // namespace
