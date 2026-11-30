#pragma once

#include "kidi/core/error.h"
#include "kidi/image/resize.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace kidi::image {
struct Qwen3_5ImageOptions {
    std::int32_t patch = 16, merge = 2, temporal = 2;
    std::size_t min_pixels = 65'536, max_pixels = MAX_RESIZED_PIXELS;
};

/// Normalized pixel patches for the Qwen3.5 vision tower.
struct Qwen3_5Image {
    /// Patch grid before spatial merging.
    std::int32_t grid_t = 1, grid_h = 0, grid_w = 0;
    /// [grid_t * grid_h * grid_w, 3 * temporal * patch * patch] rows in spatial-merge block order.
    std::vector<float> patches;
};

/// Qwen2-VL `smart_resize`: returns multiples of `patch * merge` within the pixel cap.
/// Rounding to the cap can result in fewer than min_pixels.
auto qwen3_5_resize(std::int32_t width, std::int32_t height, const Qwen3_5ImageOptions& options)
    -> Result<std::pair<std::int32_t, std::int32_t>>;
/// Normalizes a resized image with mean = std = 0.5 and repeats it across the temporal patch.
auto qwen3_5_patchify(const RgbImage& image, const Qwen3_5ImageOptions& options) -> Result<Qwen3_5Image>;
auto prepare_qwen3_5(std::span<const std::uint8_t> encoded, const Qwen3_5ImageOptions& options) -> Result<Qwen3_5Image>;
/// Number of language-model tokens an encoded image expands to.
auto qwen3_5_image_tokens(std::span<const std::uint8_t> encoded, const Qwen3_5ImageOptions& options)
    -> Result<std::size_t>;
} // namespace kidi::image
