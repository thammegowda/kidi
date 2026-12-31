#include "kidi/model/qwen3_5/image.h"

#include <algorithm>
#include <cmath>

namespace kidi::image {
auto qwen3_5_resize(std::int32_t width, std::int32_t height, const Qwen3_5ImageOptions& options)
    -> Result<std::pair<std::int32_t, std::int32_t>> {
    if (width <= 0 || height <= 0 || options.patch <= 0 || options.merge <= 0 || options.temporal <= 0 ||
        options.min_pixels > options.max_pixels)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 image resize request"});
    const auto factor = static_cast<double>(options.patch) * options.merge;
    if (factor * factor > static_cast<double>(options.max_pixels))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Qwen3.5 image pixel limit is too small"});
    if (static_cast<double>(std::max(width, height)) / std::min(width, height) > 200)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "image aspect ratio must be at most 200"});
    const double h = height, w = width;
    auto resized_h = std::max(factor, std::nearbyint(h / factor) * factor);
    auto resized_w = std::max(factor, std::nearbyint(w / factor) * factor);
    if (resized_h * resized_w > static_cast<double>(options.max_pixels)) {
        const auto beta = std::sqrt(h * w / static_cast<double>(options.max_pixels));
        resized_h = std::max(factor, std::floor(h / beta / factor) * factor);
        resized_w = std::max(factor, std::floor(w / beta / factor) * factor);
    } else if (resized_h * resized_w < static_cast<double>(options.min_pixels)) {
        const auto beta = std::sqrt(static_cast<double>(options.min_pixels) / (h * w));
        resized_h = std::ceil(h * beta / factor) * factor;
        resized_w = std::ceil(w * beta / factor) * factor;
    }
    if (resized_h * resized_w > static_cast<double>(options.max_pixels)) {
        // Rounding and the minimum dimension can exceed the cap, especially for narrow images.
        if (resized_h >= resized_w) {
            resized_w = std::min(resized_w, std::floor(options.max_pixels / factor / factor) * factor);
            resized_h = std::floor(options.max_pixels / resized_w / factor) * factor;
        } else {
            resized_h = std::min(resized_h, std::floor(options.max_pixels / factor / factor) * factor);
            resized_w = std::floor(options.max_pixels / resized_h / factor) * factor;
        }
    }
    return std::pair{static_cast<std::int32_t>(resized_w), static_cast<std::int32_t>(resized_h)};
}

auto qwen3_5_patchify(const RgbImage& image, const Qwen3_5ImageOptions& options) -> Result<Qwen3_5Image> {
    const auto patch = options.patch, merge = options.merge, temporal = options.temporal;
    const auto unit = patch * merge;
    if (image.width <= 0 || image.height <= 0 || image.width % unit || image.height % unit || temporal <= 0 ||
        image.pixels.size() != static_cast<std::size_t>(image.width) * image.height * 3)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 image dimensions"});
    Qwen3_5Image result{1, image.height / patch, image.width / patch, {}};
    const auto row_width = static_cast<std::size_t>(3) * temporal * patch * patch;
    result.patches.resize(static_cast<std::size_t>(result.grid_h) * result.grid_w * row_width);
    const auto blocks_w = result.grid_w / merge;
    std::size_t row = 0;
    for (std::int32_t block_y = 0; block_y < result.grid_h / merge; ++block_y)
        for (std::int32_t block_x = 0; block_x < blocks_w; ++block_x)
            for (std::int32_t inner_y = 0; inner_y < merge; ++inner_y)
                for (std::int32_t inner_x = 0; inner_x < merge; ++inner_x, ++row) {
                    auto* out = result.patches.data() + row * row_width;
                    const auto top = (block_y * merge + inner_y) * patch, left = (block_x * merge + inner_x) * patch;
                    for (std::int32_t channel = 0; channel < 3; ++channel)
                        for (std::int32_t frame = 0; frame < temporal; ++frame)
                            for (std::int32_t y = 0; y < patch; ++y)
                                for (std::int32_t x = 0; x < patch; ++x)
                                    *out++ = 2.F * image.pixels[((static_cast<std::size_t>(top + y)) * image.width +
                                                                 left + x) *
                                                                    3 +
                                                                channel] -
                                             1.F;
                }
    return result;
}

auto prepare_qwen3_5(std::span<const std::uint8_t> encoded, const Qwen3_5ImageOptions& options)
    -> Result<Qwen3_5Image> {
    Error failure{};
    auto resized = decode_resized(
        encoded,
        [&](std::int32_t width, std::int32_t height) {
            auto target = qwen3_5_resize(width, height, options);
            if (!target) {
                failure = target.error();
                return std::pair{0, 0};
            }
            return *target;
        },
        Resample::Pillow);
    if (!resized) return std::unexpected(failure.message.empty() ? std::move(resized.error()) : failure);
    return qwen3_5_patchify(*resized, options);
}

auto qwen3_5_image_tokens(std::span<const std::uint8_t> encoded, const Qwen3_5ImageOptions& options)
    -> Result<std::size_t> {
    const auto size = decoded_size(encoded);
    if (!size) return std::unexpected(size.error());
    const auto target = qwen3_5_resize(size->first, size->second, options);
    if (!target) return std::unexpected(target.error());
    const auto unit = static_cast<std::size_t>(options.patch) * options.merge;
    return (static_cast<std::size_t>(target->first) / unit) * (static_cast<std::size_t>(target->second) / unit);
}
} // namespace kidi::image
