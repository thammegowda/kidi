#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include "kidi/checkpoint/quantization.h"
#include "kidi/checkpoint/weights.h"
#include "kidi/ops/context.h"
#include "kidi/ops/quantization.h"

namespace {

using kidi::checkpoint::StateMappingOp;
using kidi::checkpoint::StateMappingSpec;
using kidi::checkpoint::Weights;
using kidi::ops::require;
using kidi::ops::WeightFormat;
using kidi::tensor::DType;
using kidi::tensor::Tensor;

TEST(StateMappingTraceTest, FollowsRenamesAndFusionsToSourceTensors) {
    const std::vector<std::string> names{
        "model.layers.0.a.weight", "model.layers.0.b.weight", "model.layers.0.c.weight", "model.zero.weight",
        "model.left.weight",       "model.right.weight",      "vision.a.weight",         "model.alone.weight"};
    const std::vector<StateMappingSpec> mappings{
        {.sources = {R"(^vision\..*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^layers\.(\d+)\.a\.weight$)", "layers.$1.b.weight"}, .destination = "layers.$1.ab.weight"},
        {.sources = {R"(^layers\.(\d+)\.ab\.weight$)", "layers.$1.c.weight"}, .destination = "layers.$1.abc.weight"},
        {.sources = {R"(^zero\.weight$)", "0:zero.weight"}, .destination = "padded.weight"},
        {.sources = {R"(^left\.weight$)", "right.weight"}, .destination = "columns.weight", .concat_axis = 1},
        {.sources = {R"(^alone\.weight$)", "absent.weight"}, .destination = "never.weight"},
    };
    const auto traced = kidi::checkpoint::trace_state_mappings(names, mappings);
    const std::map<std::string, std::vector<std::string>> expected{
        {"alone.weight", {"model.alone.weight"}},
        {"columns.weight", {}},
        {"layers.0.abc.weight", {"model.layers.0.a.weight", "model.layers.0.b.weight", "model.layers.0.c.weight"}},
        {"padded.weight", {}},
    };
    EXPECT_EQ(traced, expected);
}

class QuantizedExportTest : public ::testing::Test {
protected:
    void SetUp() override {
        root = std::filesystem::temp_directory_path() / ("kidi-quantized-export-" + std::to_string(::getpid()));
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root / "source");
        std::ofstream(root / "source/config.json") << "{}";
    }
    void TearDown() override { std::filesystem::remove_all(root); }

    auto save(std::int64_t rows, std::int64_t width) -> Weights {
        std::vector<float> data(static_cast<std::size_t>(rows * width));
        for (std::size_t index = 0; index < data.size(); ++index)
            data[index] = static_cast<float>(static_cast<int>(index * 37 % 19) - 9);
        raw = require(Tensor::from_host({rows, width}, std::span<const float>(data)));
        require(Weights::save(root / "source/model.safetensors", {{"linear.weight", raw}, {"other.weight", raw}}));
        return require(Weights::load(root / "source/model.safetensors"));
    }
    auto export_to(const std::string& name, const std::filesystem::path& source, const Weights& weights,
                   kidi::checkpoint::ExportOptions options) -> Weights {
        require(kidi::checkpoint::export_quantized(source, root / name, weights, TARGETS, options));
        return require(Weights::load(root / name / "model.safetensors.index.json"));
    }
    static auto bytes(const Tensor& value) -> std::vector<std::byte> { return require(value.copy_to_host()); }

    static inline const std::vector<std::string> TARGETS{"linear.weight"};
    std::filesystem::path root;
    Tensor raw;
};

TEST_F(QuantizedExportTest, Q8MatchesRuntimePackingAndCopiesUnchanged) {
    const auto source = save(5, 8);
    const auto exported = export_to("q8", root / "source", source, {.rows = 2, .shard_bytes = 64});
    EXPECT_EQ(require(exported.tensor("linear.weight_packed")).dtype(), DType::I32);
    EXPECT_EQ(require(exported.tensor("linear.weight_scale")).dtype(), DType::F32);
    EXPECT_EQ(bytes(require(exported.tensor("other.weight"))), bytes(raw));
    EXPECT_EQ(kidi::checkpoint::logical_weight_names(exported),
              (std::vector<std::string>{"linear.weight", "other.weight"}));
    const auto runtime = require(kidi::ops::pack_rows_int8(raw));
    const auto portable = require(kidi::checkpoint::packed_int8_rows(exported, "linear.weight", 0, 5));
    EXPECT_EQ(bytes(portable.values), bytes(runtime.values));
    EXPECT_EQ(bytes(portable.scales), bytes(runtime.scales));
    const auto config = YAML::LoadFile((root / "q8/config.json").string());
    EXPECT_EQ(config["quantization_config"]["quant_method"].as<std::string>(), "compressed-tensors");

    const auto copied = export_to("copy", root / "q8", exported, {});
    EXPECT_EQ(bytes(require(copied.tensor("linear.weight_packed"))),
              bytes(require(exported.tensor("linear.weight_packed"))));

    kidi::ops::Context context(kidi::tensor::Device::cpu());
    auto fused = require(kidi::checkpoint::load_packed_linear(
        context, exported, std::vector<std::string>{"linear.weight", "other.weight"}, 10, 8, WeightFormat::Q8));
    auto expected = bytes(runtime.values);
    expected.insert(expected.end(), expected.begin(), expected.end());
    EXPECT_EQ(bytes(fused.values), expected) << "packed and full-precision sources must fuse in order";
}

TEST_F(QuantizedExportTest, FailedReplacementKeepsTheExistingExport) {
    const auto source = save(4, 8);
    export_to("q8", root / "source", source, {});
    const std::vector<std::string> invalid{"linear.weight", "missing.weight"};
    EXPECT_FALSE(kidi::checkpoint::export_quantized(root / "source", root / "q8", source, invalid, {.force = true}));
    EXPECT_TRUE(std::filesystem::exists(root / "q8/config.json"));
    for (const auto& entry : std::filesystem::directory_iterator(root))
        EXPECT_FALSE(entry.path().filename().string().starts_with(".kidi-export-"));
}

TEST_F(QuantizedExportTest, AffinePackingPreservesPartialWordsAcrossRowChunks) {
    const auto source = save(3, 6);
    const auto exported =
        export_to("q4", root / "source", source, {.format = WeightFormat::Q4_ASYM, .group_size = 2, .rows = 1});
    const auto actual = bytes(require(exported.tensor("linear.weight_packed")));
    const auto expected = bytes(require(kidi::ops::pack_asymmetric_int4(raw, 2)).values);
    ASSERT_EQ(actual.size(), 12U);
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t byte = 0; byte < 3; ++byte)
            EXPECT_EQ(actual[row * 4 + byte], expected[row * 3 + byte] ^ std::byte{0x88});
        EXPECT_EQ(actual[row * 4 + 3], std::byte{0});
    }
    const auto config = YAML::LoadFile((root / "q4/config.json").string());
    EXPECT_FALSE(config["quantization_config"]["config_groups"]["group_0"]["weights"]["symmetric"].as<bool>());
}

TEST_F(QuantizedExportTest, Nvfp4UsesStandardTensors) {
    const auto exported = export_to("nvfp4", root / "source", save(4, 32), {.format = WeightFormat::NVFP4});
    EXPECT_EQ(require(exported.tensor("linear.weight_packed")).dtype(), DType::U8);
    EXPECT_EQ(require(exported.tensor("linear.weight_scale")).dtype(), DType::E4M3);
    EXPECT_EQ(require(exported.tensor("linear.weight_global_scale")).dtype(), DType::F32);
    EXPECT_EQ(require(kidi::checkpoint::packed_weight_shape(exported, "linear.weight")),
              (std::vector<std::int64_t>{4, 32}));
    const auto config = YAML::LoadFile((root / "nvfp4/config.json").string());
    EXPECT_EQ(config["quantization_config"]["format"].as<std::string>(), "nvfp4-pack-quantized");
}

TEST_F(QuantizedExportTest, PreparedExportKeepsPackageLayout) {
    std::ofstream(root / "source/config.json", std::ios::trunc)
        << R"({"model_type": "gemma4", "weights_file": "model-00001-of-00001.safetensors"})";
    std::ofstream(root / "source/tokenizer.json") << "{}";
    std::ofstream(root / "source/notes.txt") << "kept";
    std::filesystem::remove(root / "source/model.safetensors");
    const std::vector<float> data{1, 2};
    const auto value = require(Tensor::from_host({2}, std::span<const float>(data)));
    constexpr auto WEIGHTS = "model-00001-of-00001.safetensors";
    require(Weights::save(root / "source" / WEIGHTS, {{"weight", value}}));
    const auto preparation = [](const YAML::Node& config) -> kidi::Result<kidi::checkpoint::Preparation> {
        return kidi::checkpoint::Preparation{
            .source = config["weights_file"].as<std::string>(),
            .cache_directory = "converted",
            .format = "test",
            .convert = [](const YAML::Node&, const Weights& weights) -> kidi::Result<kidi::StateDict> {
                return kidi::StateDict{{"converted", require(weights.tensor("weight"))}};
            }};
    };
    require(kidi::checkpoint::export_prepared(root / "source", root / "out", preparation));
    EXPECT_TRUE(require(Weights::load(root / "out" / WEIGHTS)).contains("converted"));
    EXPECT_TRUE(std::filesystem::exists(root / "out/notes.txt"));
    EXPECT_TRUE(std::filesystem::exists(root / "out/tokenizer.json"));
    EXPECT_FALSE(std::filesystem::exists(root / "out/converted"));
    EXPECT_FALSE(kidi::checkpoint::export_prepared(root / "source", root / "out", preparation)) << "needs force";
    require(kidi::checkpoint::export_prepared(root / "source", root / "out", preparation, true));
}

} // namespace
