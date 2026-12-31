#include <algorithm>
#include <array>
#include <vector>

#include "tests/kidi/checkpoint/package_test.h"

namespace {

using kidi::test::PackageTest;
using kidi::test::write;

TEST_F(PackageTest, ImportsWhisperHubConfig) {
    write_hub_files(true);
    write(directory / "config.json", R"({"model_type":"whisper","d_model":384})");
    auto whisper = kidi::checkpoint::load_config(directory);
    ASSERT_TRUE(whisper.has_value()) << whisper.error().message;
    EXPECT_EQ((*whisper)["model"]["type"].as<std::string>(), "whisper");
    EXPECT_EQ((*whisper)["model"]["d_model"].as<int>(), 384);
    EXPECT_EQ((*whisper)["weights_file"].as<std::string>(), (directory / "model.safetensors").string());
    EXPECT_EQ((*whisper)["tokenizer_file"].as<std::string>(), (directory / "tokenizer.json").string());
    std::filesystem::remove(directory / "generation_config.json");
    EXPECT_FALSE(kidi::checkpoint::load_config(directory));
}

} // namespace
