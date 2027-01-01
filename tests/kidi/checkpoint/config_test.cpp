#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>
#include <tuple>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <gtest/gtest.h>

#include "kidi/checkpoint/config.h"
#include "kidi/checkpoint/prepare.h"
#include "kidi/checkpoint/packages.h"
#include "kidi/checkpoint/weights.h"
#include "tests/kidi/checkpoint/package_test.h"

namespace {
struct FixtureModel {
    inline static int conversions = 0;

    static auto preparation(const YAML::Node& config) -> kidi::Result<kidi::checkpoint::Preparation> {
        return kidi::checkpoint::Preparation{
            .source = config["weights_file"].as<std::string>(),
            .cache_directory = config["model"]["cache"].as<std::string>(),
            .format = "fixture-v1",
            .files = {"config.json", "tokenizer.json", "preprocessor_config.json", "generation_config.json"},
            .metadata = {{"kind", config["model"]["kind"].as<std::string>("fixture")}},
            .convert = [](const YAML::Node& model,
                          const kidi::checkpoint::Weights& weights) -> kidi::Result<kidi::StateDict> {
                ++conversions;
                if (model["fail"].as<bool>(false)) return kidi::StateDict{};
                return weights.state_dict();
            },
        };
    }
};
const auto RTG_MANIFEST = R"({
      "model_type": "rtg_transformer_nmt",
      "weights_file": "model.safetensors",
      "tokenizers": {"source": "src.json", "target": "tgt.json.gz"},
      "io": {"input_format": "moses_tokenized", "output_format": "moses_tokenized"},
      "hidden_size": 768,
      "decode": {"beam_size": 4}
    })";

using ConfigTest = kidi::test::PackageTest;
using kidi::test::write;

TEST_F(ConfigTest, LoadsManifest) {
    write(directory / "config.json", YAML::Dump(YAML::Load(RTG_MANIFEST)));
    auto loaded = kidi::checkpoint::load_config(directory);
    ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
    EXPECT_EQ((*loaded)["model"]["hidden_size"].as<int>(), 768);
    EXPECT_EQ((*loaded)["model"]["type"].as<std::string>(), "rtg_transformer_nmt");
    EXPECT_EQ((*loaded)["weights_file"].as<std::string>(), (directory / "model.safetensors").string());
    EXPECT_EQ((*loaded)["tokenizers"]["target"].as<std::string>(), (directory / "tgt.json.gz").string());
}

TEST_F(ConfigTest, RejectsInvalidManifestPaths) {
    const auto config = YAML::Load(RTG_MANIFEST);
    for (const auto* field : {"weights_file", "source", "target"}) {
        for (const auto* bad_path : {"../outside", "/outside", "missing"}) {
            SCOPED_TRACE(::testing::Message() << field << "=" << bad_path);
            auto invalid = YAML::Clone(config);
            if (std::string_view(field) == "weights_file")
                invalid[field] = bad_path;
            else
                invalid["tokenizers"][field] = bad_path;
            write(directory / "invalid.json", YAML::Dump(invalid));
            auto result = kidi::checkpoint::load_config(directory / "invalid.json");
            ASSERT_FALSE(result);
            EXPECT_EQ(result.error().code, std::string_view(bad_path) == "missing" ? kidi::ErrorCode::IO
                                                                                   : kidi::ErrorCode::INVALID_MANIFEST);
        }
    }
}

TEST_F(ConfigTest, LoadsGemmaManifest) {
    YAML::Node gemma;
    gemma["model_type"] = "gemma4_text";
    gemma["weights_file"] = "model.safetensors";
    gemma["tokenizer_file"] = "src.json";
    gemma["hidden_size"] = 768;
    gemma["decode"]["beam_size"] = 1;
    write(directory / "gemma.json", YAML::Dump(gemma));
    auto gemma_config = kidi::checkpoint::load_config(directory / "gemma.json");
    ASSERT_TRUE(gemma_config.has_value()) << gemma_config.error().message;
    EXPECT_EQ((*gemma_config)["tokenizer_file"].as<std::string>(), (directory / "src.json").string());
    gemma["tokenizer_file"] = "../outside";
    write(directory / "invalid-gemma.json", YAML::Dump(gemma));
    EXPECT_FALSE(kidi::checkpoint::load_config(directory / "invalid-gemma.json"));
}

TEST_F(ConfigTest, SampleModelVisionMarkersAndAlias) {
    for (const auto* type : {"gemma4", "gemma4_text"}) expect_vision_markers(type, "<|image|>", "<|image>", "<image|>");
    expect_text_alias("gemma4", "gemma4_text");
}

TEST_F(ConfigTest, OpensShardedExportsOfSingleFileModels) {
    write_hub_files(true);
    std::filesystem::remove(directory / "model.safetensors");
    write(directory / "model.safetensors.index.json", R"({"weight_map": {}})");
    write(directory / "config.json", R"({"model_type": "gemma4", "hidden_size": 16})");
    const auto loaded = kidi::checkpoint::load_config(directory);
    ASSERT_TRUE(loaded) << loaded.error().message;
    EXPECT_TRUE((*loaded)["weights_file"].as<std::string>().ends_with("model.safetensors.index.json"));
}

TEST_F(ConfigTest, ImportsGemmaHubConfig) {
    write_hub_files(false);
    for (const int hidden : {1536, 2560})
        for (const bool quantized : {false, true}) {
            YAML::Node document;
            document["model_type"] = "gemma4";
            document["text_config"]["model_type"] = "gemma4_text";
            document["text_config"]["hidden_size"] = hidden;
            document["text_config"]["max_position_embeddings"] = 131072;
            document["tie_word_embeddings"] = true;
            if (quantized) {
                document["quantization_config"]["quant_method"] = "gemma";
                document["quantization_config"]["num_bits"] = 4;
            } else
                document["quantization_config"] = YAML::Null;
            write(directory / "config.json", YAML::Dump(document));
            const auto imported = kidi::checkpoint::load_config(directory);
            SCOPED_TRACE(::testing::Message()
                         << "Gemma runtime import failed for hidden=" << hidden << " quantized=" << quantized << ": "
                         << (imported ? YAML::Dump(*imported) : imported.error().message));
            ASSERT_TRUE(imported.has_value());
            EXPECT_EQ((*imported)["model"]["type"].as<std::string>(), "gemma4");
            EXPECT_EQ((*imported)["model"]["hidden_size"].as<int>(), hidden);
            EXPECT_TRUE((*imported)["model"]["tie_word_embeddings"].as<bool>());
            EXPECT_EQ(static_cast<bool>((*imported)["model"]["quantization_config"]), quantized);
            EXPECT_EQ((*imported)["weights_file"].as<std::string>(), (directory / "model.safetensors").string());
        }
    write(directory / "config.json",
          R"({"model_type":"gemma4_text","hidden_size":2048,"tie_word_embeddings":true,"quantization_config":null})");
    const auto text_only = kidi::checkpoint::load_config(directory);
    ASSERT_TRUE(text_only.has_value()) << "Gemma text config import failed: " << text_only.error().message;
    EXPECT_EQ((*text_only)["model"]["hidden_size"].as<int>(), 2048)
        << "Gemma text config import failed: " << YAML::Dump(*text_only);
    EXPECT_FALSE((*text_only)["model"]["quantization_config"])
        << "Gemma text config import failed: " << YAML::Dump(*text_only);
}

TEST_F(ConfigTest, ImportsGemmaConfig) {
    write_hub_files(true);
    write(directory / "config.json", R"({
      "model_type":"gemma4", "dtype":"bfloat16", "eos_token_id":[1,106],
      "quantization_config":{"quant_method":"gemma","num_bits":4},
      "text_config":{"eos_token_id":1,"dtype":null,"quantization_config":null}
    })");
    const auto gemma_generation = kidi::checkpoint::load_config(directory);
    ASSERT_TRUE(gemma_generation.has_value()) << gemma_generation.error().message;
    EXPECT_TRUE(kidi::checkpoint::native_qat((*gemma_generation)["model"]));
    EXPECT_EQ((*gemma_generation)["model"]["dtype"].as<std::string>(), "bfloat16");
    EXPECT_EQ((*gemma_generation)["generation"]["eos_token_id"].as<std::vector<int>>(), (std::vector<int>{1, 106}));
    EXPECT_EQ((*gemma_generation)["generation"]["stop_tokens"].as<std::vector<std::string>>(),
              (std::vector<std::string>{"<|tool_response>"}));
    const auto chat_files = kidi::checkpoint::hub_files(YAML::LoadFile((directory / "config.json").string()));
    ASSERT_TRUE(chat_files.has_value()) << chat_files.error().message;
    EXPECT_TRUE(std::ranges::contains(*chat_files, "tokenizer_config.json"));
    EXPECT_FALSE(std::ranges::contains(*chat_files, "generation_config.json"));
    EXPECT_FALSE(std::ranges::contains(*chat_files, "chat_template.jinja"));
    auto relocated_tokenizer = YAML::LoadFile((directory / "config.json").string());
    relocated_tokenizer["tokenizer_file"] = "text/tokenizer.json";
    const auto relocated_files = kidi::checkpoint::hub_files(relocated_tokenizer);
    ASSERT_TRUE(relocated_files.has_value()) << relocated_files.error().message;
    EXPECT_TRUE(std::ranges::contains(*relocated_files, "text/tokenizer_config.json"));
}

TEST_F(ConfigTest, RejectsMalformedConfigs) {
    write(directory / "missing-type.json", R"({"hidden_size": 768})");
    EXPECT_FALSE(kidi::checkpoint::load_config(directory / "missing-type.json"));
    write(directory / "malformed.json", "{\"model_type\": [");
    EXPECT_FALSE(kidi::checkpoint::load_config(directory / "malformed.json"));
}

TEST_F(ConfigTest, PreparesCachedCheckpoint) {
    write_hub_files(true);
    FixtureModel::conversions = 0;
    write(directory / "generation_config.json");
    auto tensor = kidi::tensor::Tensor::zeros({1}, kidi::tensor::DType::F32, kidi::tensor::Device::cpu());
    const auto source = directory / "model.safetensors";
    std::filesystem::remove(source);
    ASSERT_TRUE(tensor.has_value()) << tensor.error().message;
    ASSERT_TRUE(kidi::checkpoint::Weights::save(source, {{"weight", *tensor}}));
    write(directory / "config.json", R"({"model_type":"gemma4","cache":"prepared-fixture"})");
    const auto prepare_fixture = [&] { return kidi::checkpoint::prepare(directory, FixtureModel::preparation); };
    auto prepared = prepare_fixture();
    ASSERT_TRUE(prepared.has_value()) << prepared.error().message;
    EXPECT_EQ(*prepared, directory / "prepared-fixture");
    EXPECT_EQ(FixtureModel::conversions, 1);
    EXPECT_TRUE(kidi::checkpoint::Weights::load(*prepared / "model.safetensors"));
    EXPECT_TRUE(std::filesystem::is_regular_file(*prepared / "config.json"));
    EXPECT_TRUE(prepare_fixture());
    EXPECT_EQ(FixtureModel::conversions, 1);
    std::filesystem::last_write_time(source, std::filesystem::last_write_time(source) + std::chrono::seconds(1));
    EXPECT_TRUE(prepare_fixture());
    EXPECT_EQ(FixtureModel::conversions, 2);
    write(directory / "config.json", R"({"model_type":"gemma4","cache":"prepared-fixture","kind":"changed"})");
    EXPECT_TRUE(prepare_fixture());
    EXPECT_EQ(FixtureModel::conversions, 3);
    EXPECT_TRUE(prepare_fixture());
    EXPECT_EQ(FixtureModel::conversions, 3);
    write(directory / "config.json", R"({"model_type":"gemma4","cache":"failed-fixture","fail":true})");
    EXPECT_FALSE(prepare_fixture());
    EXPECT_FALSE(std::filesystem::exists(directory / "failed-fixture"));
    EXPECT_EQ(FixtureModel::conversions, 4);
    for (const auto& entry : std::filesystem::directory_iterator(directory))
        EXPECT_FALSE(entry.path().filename().string().starts_with(".kidi-checkpoint-")) << entry.path();
}

#if defined(__unix__) || defined(__APPLE__)
TEST_F(ConfigTest, ConcurrentProcessesSharePreparedCheckpoint) {
    write_hub_files(false);
    auto tensor = kidi::tensor::Tensor::zeros({1}, kidi::tensor::DType::F32, kidi::tensor::Device::cpu());
    ASSERT_TRUE(tensor);
    std::filesystem::remove(directory / "model.safetensors");
    ASSERT_TRUE(kidi::checkpoint::Weights::save(directory / "model.safetensors", {{"weight", *tensor}}));
    auto config = YAML::Load(R"({"model_type":"gemma4","cache":"prepared-fixture"})");
    config["marker"] = (directory / "conversions.log").string();
    write(directory / "config.json", YAML::Dump(config));
    const auto policy = [](const YAML::Node& config) -> kidi::Result<kidi::checkpoint::Preparation> {
        auto result = FixtureModel::preparation(config);
        if (!result) return result;
        result->convert = [](const YAML::Node& model,
                             const kidi::checkpoint::Weights& weights) -> kidi::Result<kidi::StateDict> {
            std::ofstream(model["marker"].as<std::string>(), std::ios::app) << "converted\n";
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return weights.state_dict();
        };
        return result;
    };
    pid_t children[2];
    for (auto& child : children) {
        child = ::fork();
        ASSERT_GE(child, 0);
        if (!child) ::_exit(kidi::checkpoint::prepare(directory, policy) ? 0 : 1);
    }
    for (const auto child : children) {
        int status = 0;
        ASSERT_EQ(::waitpid(child, &status, 0), child);
        ASSERT_TRUE(WIFEXITED(status));
        EXPECT_EQ(WEXITSTATUS(status), 0);
    }
    std::ifstream marker(directory / "conversions.log");
    std::string line;
    ASSERT_TRUE(std::getline(marker, line));
    EXPECT_EQ(line, "converted");
    EXPECT_FALSE(std::getline(marker, line)) << "concurrent callers must not convert twice";
}
#endif

TEST(PackageExamplesTest, ListsExampleIdsByTask) {
    const auto all = kidi::checkpoint::package_examples();
    EXPECT_FALSE(all.empty());
    for (const auto& entry : all) {
        EXPECT_FALSE(entry.type.empty());
        EXPECT_FALSE(entry.examples.empty());
        for (const auto& id : entry.examples) EXPECT_TRUE(id.starts_with('@')) << id;
    }
    const auto chat = kidi::checkpoint::package_examples("chat");
    EXPECT_FALSE(chat.empty());
    EXPECT_TRUE(std::ranges::all_of(chat, [](const auto& entry) { return entry.task == "chat"; }));
}

TEST_F(ConfigTest, ReasoningEffortsComeFromPackagesWithFirstAsDefault) {
    using namespace kidi::checkpoint;
    const std::vector<std::string> qwen{"low", "high", "xhigh", "off"};
    const auto* spec = find_package_spec("qwen4_moe");
    ASSERT_NE(spec, nullptr);
    EXPECT_EQ(spec, find_package_spec("qwen4"));
    EXPECT_EQ(spec->reasoning_efforts, qwen);
    EXPECT_EQ(spec->default_reasoning_effort(), "low");
    const auto* inkling_spec = find_package_spec("inkling2");
    ASSERT_NE(inkling_spec, nullptr);
    EXPECT_EQ(inkling_spec->default_reasoning_effort(), "high");
    const auto* whisper_spec = find_package_spec("whisper");
    ASSERT_NE(whisper_spec, nullptr);
    EXPECT_TRUE(whisper_spec->default_reasoning_effort().empty());
    EXPECT_EQ(package_reasoning_efforts("qwen4_moe"), qwen);
    EXPECT_EQ(package_reasoning_efforts("qwen4"), qwen);
    EXPECT_EQ(package_reasoning_efforts("@nvidia/Qwen4-35B-A3B-NVFP4"), qwen);
    EXPECT_EQ(package_reasoning_efforts("/cache/Qwen4-35B-A3B-NVFP4/"), qwen);
    EXPECT_TRUE(package_reasoning_efforts("@another/Qwen4-35B-A3B-NVFP4").empty());
    EXPECT_EQ(normalize_reasoning_effort(qwen, {}), "low");
    EXPECT_EQ(normalize_reasoning_effort(qwen, "none"), "off");
    EXPECT_EQ(normalize_reasoning_effort(qwen, "off"), "off");
    const auto inkling = package_reasoning_efforts("inkling2");
    EXPECT_EQ(normalize_reasoning_effort(inkling, {}), "high");
    EXPECT_EQ(normalize_reasoning_effort(inkling, "off"), "none");
    EXPECT_EQ(normalize_reasoning_effort(inkling, "max"), "max");
    const auto boolean = package_reasoning_efforts("gemma4_text");
    EXPECT_EQ(boolean, (std::vector<std::string>{"off", "on"}));
    EXPECT_EQ(package_reasoning_efforts("qwen3_5"), boolean);
    EXPECT_TRUE(package_reasoning_efforts("whisper").empty());
    EXPECT_TRUE(std::ranges::contains(package_reasoning_efforts(), "on"));

    write_hub_files(true);
    write(directory / "config.json", R"({"model_type":"gemma4_text","hidden_size":16})");
    const auto loaded = load_config(directory);
    ASSERT_TRUE(loaded) << loaded.error().message;
    EXPECT_EQ((*loaded)["model"]["reasoning_efforts"].as<std::vector<std::string>>(), boolean);
}

} // namespace
