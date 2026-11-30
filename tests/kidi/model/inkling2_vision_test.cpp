#include "kidi/image/inkling2.h"
#include "kidi/model/inkling2_vision.h"
#include "kidi/ops/context.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>

#include <gtest/gtest.h>

namespace {
using kidi::ops::require;

template <typename T>
auto values_of(const kidi::tensor::Tensor& tensor) -> std::vector<T> {
    const auto bytes = require(tensor.copy_to_host());
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
}

auto max_difference(std::span<const float> actual, std::span<const float> expected) -> float {
    float largest = 0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const auto difference = std::abs(actual[index] - expected[index]);
        if (!std::isfinite(difference)) return difference;
        largest = std::max(largest, difference);
    }
    return largest;
}

TEST(Inkling2VisionParityTest, NonFiniteValuesFailComparison) {
    const std::array<float, 1> finite{0};
    for (const auto value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        const std::array nonfinite{value};
        EXPECT_FALSE(std::isfinite(max_difference(nonfinite, finite)));
        EXPECT_FALSE(std::isfinite(max_difference(finite, nonfinite)));
    }
}

class Inkling2VisionTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path directory(KIDI_INKLING2_VISION_FIXTURE);
        config = YAML::LoadFile((directory / "config.json").string())["vision_config"];
        weights.emplace(require(kidi::checkpoint::Weights::load(directory / "model.safetensors")));
        reference.emplace(require(kidi::checkpoint::Weights::load(directory / "reference.safetensors")));
        image = values_of<std::uint8_t>(require(reference->tensor("image")));
        grid = values_of<std::int32_t>(require(reference->tensor("grid")));
    }

    YAML::Node config;
    std::optional<kidi::checkpoint::Weights> weights, reference;
    std::vector<std::uint8_t> image;
    std::vector<std::int32_t> grid;
};

// The fixture is RGBA and not a whole number of blocks: covers checkerboard compositing and -1 padding.
TEST_F(Inkling2VisionTest, PreprocessingMatchesProcessor) {
    const auto options = kidi::model::inkling2_image_options(config, {});
    const auto prepared = require(kidi::image::prepare_inkling2(image, options));
    EXPECT_EQ(prepared.rows, grid[1]);
    EXPECT_EQ(prepared.columns, grid[2]);
    // The processor keeps each block as one (y, x, channel) row; kidi splits it into its merge x merge patches.
    const auto expected = values_of<float>(require(reference->tensor("patches")));
    ASSERT_EQ(prepared.patches.size(), expected.size());
    const auto patch = options.patch, merge = options.merge, block = patch * merge;
    float largest = 0;
    for (std::size_t token = 0; token < static_cast<std::size_t>(grid[1] * grid[2]); ++token)
        for (std::int32_t y = 0; y < block; ++y)
            for (std::int32_t x = 0; x < block; ++x)
                for (std::int32_t channel = 0; channel < 3; ++channel) {
                    const auto source = ((token * block + y) * block + x) * 3 + channel;
                    const auto target =
                        (((token * merge + y / patch) * merge + x / patch) * patch + y % patch) * patch * 3 +
                        (x % patch) * 3 + channel;
                    const auto difference = std::abs(prepared.patches[target] - expected[source]);
                    largest = std::isfinite(difference) ? std::max(largest, difference)
                                                        : std::numeric_limits<float>::infinity();
                }
    EXPECT_LT(largest, 1e-6F);
    EXPECT_EQ(require(kidi::image::inkling2_image_tokens(image, options)), static_cast<std::size_t>(grid[1] * grid[2]));
}

TEST_F(Inkling2VisionTest, TokenLimitDownscales) {
    const auto options = kidi::model::inkling2_image_options(config, {.tokens = 20});
    const auto prepared = require(kidi::image::prepare_inkling2(image, options));
    EXPECT_LE(prepared.rows * prepared.columns, 20);
    EXPECT_GE(prepared.rows * prepared.columns, 12) << "the downscale should use most of the budget";
    EXPECT_EQ(require(kidi::image::inkling2_image_tokens(image, options)),
              static_cast<std::size_t>(prepared.rows * prepared.columns));
}

TEST_F(Inkling2VisionTest, FeaturesMatchReference) {
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
    auto vision = kidi::model::Inkling2Vision(config);
    require(vision->set_checkpoint(*weights));
    const auto span = require(vision->encode_image(image, {}));
    EXPECT_EQ(span.grid, (std::array<std::int32_t, 3>{1, grid[1], grid[2]}));
    const auto actual = values_of<float>(span.embeddings);
    const auto expected = values_of<float>(require(reference->tensor("features")));
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_LT(max_difference(actual, expected), 1e-4F);
}
} // namespace
