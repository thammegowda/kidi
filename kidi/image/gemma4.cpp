#include "kidi/image/gemma4.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace kidi::image {
namespace {
auto gemma4_budget(std::size_t encoded_size, std::int32_t soft_tokens,
                   std::size_t max_resized_pixels) -> Result<std::int32_t> {
    constexpr std::array allowed{70, 140, 280, 560, 1120};
    if (!encoded_size || encoded_size > 32 * 1024 * 1024 || std::ranges::find(allowed, soft_tokens) == allowed.end())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid image size or Gemma image token budget"});
    if (max_resized_pixels < MIN_RESIZED_PIXELS || max_resized_pixels > MAX_RESIZED_PIXELS)
        return std::unexpected(
            Error{ErrorCode::INVALID_ARGUMENT, "image resize limit must be 161280 to 3000000 pixels"});
    std::int32_t budget = 0;
    for (const auto candidate : allowed)
        if (candidate <= soft_tokens && static_cast<std::size_t>(candidate) * 48 * 48 <= max_resized_pixels)
            budget = candidate;
    return budget;
}

auto gemma4_target(std::int32_t source_width, std::int32_t source_height,
                   std::int32_t budget) -> std::pair<std::int32_t, std::int32_t> {
    const auto factor = std::sqrt(static_cast<double>(budget) * 9 * 16 * 16 / (source_width * source_height));
    auto height = static_cast<std::int32_t>(std::floor(source_height * factor / 48)) * 48;
    auto width = static_cast<std::int32_t>(std::floor(source_width * factor / 48)) * 48;
    if (!height) {
        height = 48;
        width = static_cast<std::int32_t>(std::min<std::int64_t>((source_width / source_height) * 48, budget * 48));
    } else if (!width) {
        width = 48;
        height = static_cast<std::int32_t>(std::min<std::int64_t>((source_height / source_width) * 48, budget * 48));
    }
    return {width, height};
}
} // namespace

auto prepare_gemma4(std::span<const std::uint8_t> encoded, std::int32_t soft_tokens,
                    std::size_t max_resized_pixels) -> Result<Gemma4Image> {
    const auto budget = gemma4_budget(encoded.size(), soft_tokens, max_resized_pixels);
    if (!budget) return std::unexpected(budget.error());
    auto resized = decode_resized(
        encoded, [&](std::int32_t width, std::int32_t height) { return gemma4_target(width, height, *budget); });
    if (!resized) return std::unexpected(std::move(resized.error()));
    const auto width = resized->width, height = resized->height;
    Gemma4Image result{height / 16, width / 16, std::vector<float>(static_cast<std::size_t>(height) * width * 3)};
    for (std::int32_t row = 0; row < height; ++row)
        for (std::int32_t column = 0; column < width; ++column)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto patch = (row / 16) * result.patch_columns + column / 16;
                const auto pixel = ((row % 16) * 16 + column % 16) * 3 + channel;
                result.patches[patch * 768 + pixel] =
                    resized->pixels[(static_cast<std::size_t>(row) * width + column) * 3 + channel];
            }
    return result;
}

auto gemma4_image_tokens(std::span<const std::uint8_t> encoded, std::int32_t soft_tokens,
                         std::size_t max_resized_pixels) -> Result<std::size_t> {
    const auto budget = gemma4_budget(encoded.size(), soft_tokens, max_resized_pixels);
    if (!budget) return std::unexpected(budget.error());
    const auto size = decoded_size(encoded);
    if (!size) return std::unexpected(size.error());
    const auto [width, height] = gemma4_target(size->first, size->second, *budget);
    return static_cast<std::size_t>(width / 48) * (height / 48);
}
} // namespace kidi::image
