#include "kidi/image/gemma4.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace kidi::image {
auto prepare_gemma4(std::span<const std::uint8_t> encoded, std::int32_t soft_tokens, std::size_t max_resized_pixels)
    -> Result<Gemma4Image> {
    constexpr std::array allowed{70, 140, 280, 560, 1120};
    if (encoded.empty() || encoded.size() > 32 * 1024 * 1024 ||
        std::ranges::find(allowed, soft_tokens) == allowed.end())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid image size or Gemma image token budget"});
    if (max_resized_pixels < MIN_RESIZED_PIXELS || max_resized_pixels > MAX_RESIZED_PIXELS)
        return std::unexpected(
            Error{ErrorCode::INVALID_ARGUMENT, "image resize limit must be 161280 to 3000000 pixels"});
    std::int32_t budget = 0;
    for (const auto candidate : allowed)
        if (candidate <= soft_tokens && static_cast<std::size_t>(candidate) * 48 * 48 <= max_resized_pixels)
            budget = candidate;
    soft_tokens = budget;
    auto resized = decode_resized(encoded, [&](std::int32_t source_width, std::int32_t source_height) {
        const auto factor = std::sqrt(static_cast<double>(soft_tokens) * 9 * 16 * 16 / (source_width * source_height));
        auto height = static_cast<std::int32_t>(std::floor(source_height * factor / 48)) * 48;
        auto width = static_cast<std::int32_t>(std::floor(source_width * factor / 48)) * 48;
        if (!height) {
            height = 48;
            width = static_cast<std::int32_t>(
                std::min<std::int64_t>((source_width / source_height) * 48, soft_tokens * 48));
        } else if (!width) {
            width = 48;
            height = static_cast<std::int32_t>(
                std::min<std::int64_t>((source_height / source_width) * 48, soft_tokens * 48));
        }
        return std::pair{width, height};
    });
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
} // namespace kidi::image
