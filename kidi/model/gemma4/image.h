#pragma once

#include "kidi/core/error.h"
#include "kidi/image/resize.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kidi::image {
struct Gemma4Image {
    std::int32_t patch_rows = 0, patch_columns = 0;
    std::vector<float> patches;
};

auto prepare_gemma4(std::span<const std::uint8_t> encoded, std::int32_t soft_tokens = 280,
                    std::size_t max_resized_pixels = MAX_RESIZED_PIXELS) -> Result<Gemma4Image>;
/// Exact number of pooled soft tokens produced by `prepare_gemma4`, without decoding the pixels.
auto gemma4_image_tokens(std::span<const std::uint8_t> encoded, std::int32_t soft_tokens = 280,
                         std::size_t max_resized_pixels = MAX_RESIZED_PIXELS) -> Result<std::size_t>;
} // namespace kidi::image
