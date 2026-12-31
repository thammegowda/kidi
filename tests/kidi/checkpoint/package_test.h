#pragma once
// Fixture for tests of a model's packages.jsonl entry; each model folder has its own cases.

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include "kidi/checkpoint/config.h"

namespace kidi::test {

inline auto write(const std::filesystem::path& path, std::string_view content = {}) -> void {
    std::ofstream(path) << content;
}

class PackageTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Model test binaries run in parallel and may reuse test names.
        const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
        directory = std::filesystem::temp_directory_path() / ("kidi-package-test-" + std::to_string(unique));
        std::filesystem::remove_all(directory);
        std::filesystem::create_directories(directory);
        write(directory / "model.safetensors");
        write(directory / "src.json");
        write(directory / "tgt.json.gz");
    }

    void TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }

    // Files a Hugging Face checkpoint directory needs besides config.json and the weights.
    auto write_hub_files(bool sharded) const -> void {
        write(directory / "tokenizer.json");
        write(directory / "preprocessor_config.json");
        write(directory / "generation_config.json", "{}");
        if (sharded) write(directory / "model-00001-of-00001.safetensors");
    }

    /// Image markers come from packages.jsonl, unless the checkpoint sets its own; a null vision config means text
    /// only.
    auto expect_vision_markers(const std::string& type, const std::string& placeholder, const std::string& prefix = {},
                               const std::string& suffix = {}) const -> void {
        SCOPED_TRACE(type);
        write_hub_files(true);
        YAML::Node config;
        config["model_type"] = type;
        config["vision_config"]["hidden_size"] = 16;
        write(directory / "config.json", YAML::Dump(config));
        auto loaded = checkpoint::load_config(directory);
        ASSERT_TRUE(loaded) << loaded.error().message;
        const auto markers = (*loaded)["vision"]["tokenizer"];
        EXPECT_EQ(markers["placeholder"].as<std::string>(), placeholder);
        EXPECT_EQ(markers["prefix"].as<std::string>(), prefix);
        EXPECT_EQ(markers["suffix"].as<std::string>(), suffix);
        config["vision_config"]["tokenizer"]["placeholder"] = "<custom>";
        write(directory / "config.json", YAML::Dump(config));
        loaded = checkpoint::load_config(directory);
        ASSERT_TRUE(loaded) << loaded.error().message;
        EXPECT_EQ((*loaded)["vision"]["tokenizer"]["placeholder"].as<std::string>(), "<custom>");
        config["vision_config"] = YAML::Node(YAML::NodeType::Null);
        write(directory / "config.json", YAML::Dump(config));
        loaded = checkpoint::load_config(directory);
        ASSERT_TRUE(loaded) << loaded.error().message;
        EXPECT_FALSE((*loaded)["vision"]);
    }

    /// A Hugging Face `*_text` type loads like its canonical package, in flat, wrapped and nested layouts.
    auto expect_text_alias(const std::string& canonical, const std::string& alias) const -> void {
        SCOPED_TRACE(alias);
        write_hub_files(true);
        YAML::Node canonical_document;
        canonical_document["model_type"] = canonical;
        const auto canonical_files = checkpoint::hub_files(canonical_document, true);
        ASSERT_TRUE(canonical_files) << canonical_files.error().message;
        for (const auto* layout : {"flat", "wrapped", "nested"}) {
            SCOPED_TRACE(layout);
            YAML::Node document;
            document["model_type"] = alias;
            YAML::Node model;
            model["model_type"] = alias;
            model["hidden_size"] = 16;
            if (std::string_view(layout) == "flat") {
                document["hidden_size"] = 16;
            } else if (std::string_view(layout) == "wrapped") {
                document["model"] = model;
            } else {
                document["text_config"] = model;
            }
            const auto alias_files = checkpoint::hub_files(document, true);
            ASSERT_TRUE(alias_files) << alias_files.error().message;
            EXPECT_EQ(*alias_files, *canonical_files);
            write(directory / "config.json", YAML::Dump(document));
            const auto loaded = checkpoint::load_config(directory);
            ASSERT_TRUE(loaded) << loaded.error().message;
            EXPECT_EQ((*loaded)["model"]["type"].as<std::string>(), canonical);
            EXPECT_EQ((*loaded)["model"]["model_type"].as<std::string>(), alias);
            EXPECT_EQ((*loaded)["model"]["hidden_size"].as<int>(), 16);
        }
    }

    std::filesystem::path directory;
};

} // namespace kidi::test
