#pragma once

#include "kidi/core/error.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace kidi::image {
inline constexpr std::size_t MAX_IMAGE_PIXELS = 24'000'000;
inline constexpr std::size_t MAX_RESIZED_PIXELS = 3'000'000;
inline constexpr std::size_t MIN_RESIZED_PIXELS = 70 * 48 * 48;

/// Interleaved RGB rows with values in [0, 1], quantized to 8-bit levels.
struct RgbImage {
    std::int32_t width = 0, height = 0;
    std::vector<float> pixels;
};

/// Maps decoded (width, height) to the resized (width, height).
using ResizeTarget = std::function<std::pair<std::int32_t, std::int32_t>(std::int32_t, std::int32_t)>;

/// Bicubic (a = -0.5) antialiased resampling arithmetic.
enum class Resample {
    /// Float passes, rounded once at the end.
    Float,
    /// Pillow's 8-bit fixed-point passes with a clamped uint8 intermediate (HF `*ImageProcessorPil`); torchvision's
    /// uint8 path stays within one level of it.
    Pillow,
};

/// How transparent pixels are flattened to RGB.
enum class Alpha {
    /// Keep the color channels.
    Drop,
    /// Composite over an 8-pixel 204/153 gray checkerboard (Inkling-2 `convert_to_rgb`).
    Checkerboard,
};

/// Decodes PNG/JPEG/PPM bytes and returns the decoded (width, height).
auto decoded_size(std::span<const std::uint8_t> encoded) -> Result<std::pair<std::int32_t, std::int32_t>>;
/// Decodes PNG/JPEG/PPM bytes and resizes them with an antialiased bicubic filter; the decoded size is kept exactly.
auto decode_resized(std::span<const std::uint8_t> encoded, const ResizeTarget& target,
                    Resample resample = Resample::Float, Alpha alpha = Alpha::Drop) -> Result<RgbImage>;
} // namespace kidi::image
