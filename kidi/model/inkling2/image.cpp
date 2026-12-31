#include "kidi/model/inkling2/image.h"

#include <algorithm>
#include <cmath>

namespace kidi::image {
namespace {
auto blocks(std::int64_t pixels, std::int32_t block) -> std::int64_t { return (pixels + block - 1) / block; }
} // namespace

auto inkling2_resize(std::int32_t width, std::int32_t height, const Inkling2ImageOptions& options)
    -> Result<std::pair<std::int32_t, std::int32_t>> {
    const auto block = options.patch * options.merge;
    if (width <= 0 || height <= 0 || options.patch <= 0 || options.merge <= 0 || !options.max_pixels)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 image resize request"});
    const auto fits = [&](std::int64_t w, std::int64_t h) {
        return static_cast<std::size_t>(w * h) <= options.max_pixels &&
               (!options.max_tokens ||
                static_cast<std::size_t>(blocks(w, block) * blocks(h, block)) <= options.max_tokens);
    };
    if (fits(width, height)) return std::pair{width, height};
    const double area = static_cast<double>(width) * height;
    auto scale = std::sqrt(static_cast<double>(options.max_pixels) / area);
    if (options.max_tokens)
        scale = std::min(scale, std::sqrt(static_cast<double>(options.max_tokens) * block * block / area));
    for (;; scale *= 0.99) {
        const auto w = std::max<std::int64_t>(1, static_cast<std::int64_t>(width * scale));
        const auto h = std::max<std::int64_t>(1, static_cast<std::int64_t>(height * scale));
        if (fits(w, h)) return std::pair{static_cast<std::int32_t>(w), static_cast<std::int32_t>(h)};
        if (w == 1 && h == 1)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Inkling-2 image limits are too small"});
    }
}

auto inkling2_patchify(const RgbImage& image, const Inkling2ImageOptions& options) -> Result<Inkling2Image> {
    const auto patch = options.patch, merge = options.merge, block = patch * merge;
    if (image.width <= 0 || image.height <= 0 || patch <= 0 || merge <= 0 ||
        image.pixels.size() != static_cast<std::size_t>(image.width) * image.height * 3)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 image dimensions"});
    Inkling2Image result{static_cast<std::int32_t>(blocks(image.height, block)),
                         static_cast<std::int32_t>(blocks(image.width, block)),
                         {}};
    const auto row_width = static_cast<std::size_t>(patch) * patch * 3;
    result.patches.resize(static_cast<std::size_t>(result.rows) * result.columns * merge * merge * row_width);
    // Padding is -1 before rescaling, i.e. (-1 / 255 - 0.5) / 0.5 after normalization.
    constexpr float PAD = -257.F / 255.F;
    auto* out = result.patches.data();
    for (std::int32_t row = 0; row < result.rows; ++row)
        for (std::int32_t column = 0; column < result.columns; ++column)
            for (std::int32_t inner_y = 0; inner_y < merge; ++inner_y)
                for (std::int32_t inner_x = 0; inner_x < merge; ++inner_x)
                    for (std::int32_t y = 0; y < patch; ++y)
                        for (std::int32_t x = 0; x < patch; ++x) {
                            const auto top = row * block + inner_y * patch + y;
                            const auto left = column * block + inner_x * patch + x;
                            if (top < image.height && left < image.width) {
                                const auto* pixel =
                                    image.pixels.data() + (static_cast<std::size_t>(top) * image.width + left) * 3;
                                for (std::int32_t channel = 0; channel < 3; ++channel)
                                    *out++ = 2.F * pixel[channel] - 1.F;
                            } else {
                                std::fill_n(out, 3, PAD);
                                out += 3;
                            }
                        }
    return result;
}

auto prepare_inkling2(std::span<const std::uint8_t> encoded, const Inkling2ImageOptions& options)
    -> Result<Inkling2Image> {
    Error failure{};
    auto resized = decode_resized(
        encoded,
        [&](std::int32_t width, std::int32_t height) {
            auto target = inkling2_resize(width, height, options);
            if (!target) {
                failure = target.error();
                return std::pair{0, 0};
            }
            return *target;
        },
        Resample::Pillow, Alpha::Checkerboard);
    if (!resized) return std::unexpected(failure.message.empty() ? std::move(resized.error()) : failure);
    return inkling2_patchify(*resized, options);
}

auto inkling2_image_tokens(std::span<const std::uint8_t> encoded, const Inkling2ImageOptions& options)
    -> Result<std::size_t> {
    const auto size = decoded_size(encoded);
    if (!size) return std::unexpected(size.error());
    const auto target = inkling2_resize(size->first, size->second, options);
    if (!target) return std::unexpected(target.error());
    const auto block = options.patch * options.merge;
    return static_cast<std::size_t>(blocks(target->first, block) * blocks(target->second, block));
}
} // namespace kidi::image
