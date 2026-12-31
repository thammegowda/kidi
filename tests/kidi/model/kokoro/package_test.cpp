#include <algorithm>
#include <array>
#include <vector>

#include "tests/kidi/checkpoint/package_test.h"

namespace {

using kidi::test::PackageTest;
using kidi::test::write;

TEST_F(PackageTest, LoadsKokoroManifest) {
    YAML::Node kokoro;
    kokoro["model_type"] = "kokoro";
    kokoro["weights_file"] = "model.safetensors";
    kokoro["synthesis"]["default_voice"] = "af_heart";
    kokoro["lexicon_file"] = "src.json";
    kokoro["sentence_prefixes_file"] = "src.json";
    kokoro["license_files"].push_back("src.json");
    write(directory / "kokoro.json", YAML::Dump(kokoro));
    auto kokoro_config = kidi::checkpoint::load_config(directory / "kokoro.json");
    ASSERT_TRUE(kokoro_config.has_value()) << kokoro_config.error().message;
    EXPECT_EQ((*kokoro_config)["lexicon_file"].as<std::string>(), (directory / "src.json").string());
    kokoro["lexicon_file"] = "../outside";
    write(directory / "invalid-kokoro.json", YAML::Dump(kokoro));
    EXPECT_FALSE(kidi::checkpoint::load_config(directory / "invalid-kokoro.json"));
}

} // namespace
