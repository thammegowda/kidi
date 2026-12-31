#include <algorithm>
#include <array>
#include <vector>

#include "tests/kidi/checkpoint/package_test.h"

namespace {

using kidi::test::PackageTest;
using kidi::test::write;

TEST_F(PackageTest, LoadsOmniVoiceManifest) {
    YAML::Node omnivoice;
    omnivoice["model_type"] = "omnivoice";
    omnivoice["weights_file"] = "model.safetensors";
    omnivoice["tokenizer_file"] = "src.json";
    omnivoice["synthesis"]["steps"] = 32;
    omnivoice["license_files"].push_back("src.json");
    omnivoice["template_file"] = "src.json";
    omnivoice["sentence_prefixes_file"] = "src.json";
    write(directory / "omnivoice.json", YAML::Dump(omnivoice));
    auto omnivoice_config = kidi::checkpoint::load_config(directory / "omnivoice.json");
    ASSERT_TRUE(omnivoice_config.has_value()) << omnivoice_config.error().message;
    EXPECT_EQ((*omnivoice_config)["tokenizer_file"].as<std::string>(), (directory / "src.json").string());
    auto unlicensed_omnivoice = YAML::Clone(omnivoice);
    unlicensed_omnivoice.remove("license_files");
    write(directory / "unlicensed-omnivoice.json", YAML::Dump(unlicensed_omnivoice));
    EXPECT_FALSE(kidi::checkpoint::load_config(directory / "unlicensed-omnivoice.json"));
    omnivoice.remove("synthesis");
    write(directory / "invalid-omnivoice.json", YAML::Dump(omnivoice));
    auto missing_synthesis = kidi::checkpoint::load_config(directory / "invalid-omnivoice.json");
    ASSERT_FALSE(missing_synthesis);
    EXPECT_EQ(missing_synthesis.error().code, kidi::ErrorCode::INVALID_MANIFEST);
    EXPECT_EQ(missing_synthesis.error().message.find("invalid node"), std::string::npos)
        << missing_synthesis.error().message;
}

TEST_F(PackageTest, LegacyOmniVoice) {
    const auto legacy_dir = directory / "legacy-omnivoice";
    std::filesystem::create_directories(legacy_dir / "licenses");
    write(legacy_dir / "model.safetensors");
    write(legacy_dir / "tokenizer.json.gz");
    write(legacy_dir / "sentence-prefixes.tsv");
    write(legacy_dir / "synthesis_template.jinja");
    write(legacy_dir / "NOTICE");
    write(legacy_dir / "licenses/OMNIVOICE-CC-BY-NC-4.0.txt");
    write(legacy_dir / "licenses/META-LLAMA-3-LICENSE.txt");
    write(legacy_dir / "licenses/META-LLAMA-3-USE-POLICY.md");
    write(legacy_dir / "licenses/HIGGS-AUDIO-2-LICENSE.txt");
    write(legacy_dir / "config.json", R"({
      "name": "OmniVoice-q8",
      "model_type": "kidi_omnivoice",
      "architectures": ["KidiOmniVoiceForTextToSpeech"]
    })");
    YAML::Node legacy_manifest;
    legacy_manifest["weights_file"] = "model.safetensors";
    legacy_manifest["tokenizer_file"] = "tokenizer.json.gz";
    legacy_manifest["template_file"] = "synthesis_template.jinja";
    legacy_manifest["sentence_prefixes_file"] = "sentence-prefixes.tsv";
    legacy_manifest["license_files"].push_back("NOTICE");
    legacy_manifest["model"]["type"] = "omnivoice";
    legacy_manifest["synthesis"]["steps"] = 32;
    write(legacy_dir / "model.yaml", YAML::Dump(legacy_manifest));
    const auto legacy_hub = kidi::checkpoint::hub_files(YAML::LoadFile((legacy_dir / "config.json").string()));
    ASSERT_TRUE(legacy_hub.has_value()) << legacy_hub.error().message;
    EXPECT_TRUE(std::ranges::contains(*legacy_hub, "model.yaml"));
    const auto legacy_config = kidi::checkpoint::load_config(legacy_dir);
    ASSERT_TRUE(legacy_config.has_value()) << legacy_config.error().message;
    EXPECT_EQ((*legacy_config)["model"]["type"].as<std::string>(), "omnivoice");
    EXPECT_EQ((*legacy_config)["tokenizer_file"].as<std::string>(), (legacy_dir / "tokenizer.json.gz").string());
    EXPECT_EQ((*legacy_config)["synthesis"]["steps"].as<int>(), 32);
    std::filesystem::remove(legacy_dir / "model.yaml");
    const auto missing_fallback = kidi::checkpoint::load_config(legacy_dir);
    ASSERT_FALSE(missing_fallback);
    EXPECT_EQ(missing_fallback.error().code, kidi::ErrorCode::IO);
}

} // namespace
