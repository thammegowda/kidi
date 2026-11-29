#pragma once

#include "kidi/core/error.h"
#include "kidi/image/resize.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace kidi::image {
struct Inkling2ImageOptions {
    std::int32_t patch = 20, merge = 2;
    /// Images above either limit are downscaled; 0 tokens means no token limit.
    std::size_t max_tokens = 0, max_pixels = MAX_RESIZED_PIXELS;
};

/// Normalized native patches for the Inkling-2 vision tower. Each language-model token covers a
/// `patch * merge` square block; blocks are in raster order and the `merge x merge` patches of a block are adjacent.
struct Inkling2Image {
    /// Token grid.
    std::int32_t rows = 0, columns = 0;
    /// [rows * columns * merge^2, patch * patch * 3] rows of (y, x, channel) values in [-1, 1].
    std::vector<float> patches;
};

/// Returns (width, height): the decoded size, or an aspect-preserving downscale that fits the limits.
auto inkling2_resize(std::int32_t width, std::int32_t height, const Inkling2ImageOptions& options)
    -> Result<std::pair<std::int32_t, std::int32_t>>;
/// Pads the image to whole blocks (the HF processor pads with -1 before rescaling) and normalizes with
/// mean = std = 0.5.
auto inkling2_patchify(const RgbImage& image, const Inkling2ImageOptions& options) -> Result<Inkling2Image>;
auto prepare_inkling2(std::span<const std::uint8_t> encoded, const Inkling2ImageOptions& options)
    -> Result<Inkling2Image>;
/// Number of language-model tokens an encoded image expands to.
auto inkling2_image_tokens(std::span<const std::uint8_t> encoded, const Inkling2ImageOptions& options)
    -> Result<std::size_t>;
} // namespace kidi::image
