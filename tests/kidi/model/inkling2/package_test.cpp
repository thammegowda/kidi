#include <algorithm>
#include <array>
#include <vector>

#include "tests/kidi/checkpoint/package_test.h"

namespace {

using kidi::test::PackageTest;
using kidi::test::write;

TEST_F(PackageTest, ImportsInklingHubConfig) {
    write_hub_files(false);
    write(directory / "config.json", R"({
      "model_type":"inkling2_loop", "dtype":"bfloat16", "eos_token_id":200006,
      "quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"},
      "text_config":{"model_max_length":1048576,"eos_token_id":1,"torch_dtype":"bfloat16"}
    })");
    write(directory / "model-00001-of-00001.safetensors");
    write(directory / "generation_config.json", "[]");
    auto inkling = kidi::checkpoint::load_config(directory);
    ASSERT_TRUE(inkling.has_value()) << inkling.error().message;
    EXPECT_EQ((*inkling)["model"]["dtype"].as<std::string>(), "bfloat16");
    EXPECT_EQ((*inkling)["model"]["max_position_embeddings"].as<int>(), 1048576);
    EXPECT_EQ((*inkling)["model"]["quantization_config"]["quant_algo"].as<std::string>(), "NVFP4");
    EXPECT_FALSE(kidi::checkpoint::native_qat((*inkling)["model"]));
    EXPECT_EQ((*inkling)["generation"]["eos_token_id"].as<int>(), 200006) << "generation_config.json must be ignored";
    EXPECT_FALSE((*inkling)["generation"]["stop_tokens"]);
    EXPECT_FALSE((*inkling)["special_tokens"]);
    EXPECT_FALSE((*inkling)["parameter_tensor"]);
}

TEST_F(PackageTest, VisionMarkers) { expect_vision_markers("inkling2_loop", "<|unused_200054|>"); }

} // namespace
