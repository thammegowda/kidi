#include "kidi/image/resize.h"

#include <tahoma/vision/codec.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace kidi::image {
namespace {
struct Filter {
    std::int32_t start;
    std::vector<double> weights;
};

auto cubic(double value) -> double {
    value = std::abs(value);
    if (value < 1) return ((1.5 * value - 2.5) * value) * value + 1;
    if (value < 2) return ((-0.5 * value + 2.5) * value - 4) * value + 2;
    return 0;
}

auto filters(std::int32_t input, std::int32_t output) -> std::vector<Filter> {
    std::vector<Filter> result;
    const double ratio = static_cast<double>(input) / output;
    const double scale = std::max(1.0, ratio);
    for (std::int32_t index = 0; index < output; ++index) {
        const auto center = (index + 0.5) * ratio;
        const auto start = std::max(0, static_cast<int>(center - 2 * scale + 0.5));
        const auto end = std::min(input, static_cast<int>(center + 2 * scale + 0.5));
        Filter filter{start, {}};
        double total = 0;
        for (auto source = start; source < end; ++source) {
            const auto weight = cubic((source + 0.5 - center) / scale);
            filter.weights.push_back(weight);
            total += weight;
        }
        for (auto& weight : filter.weights) weight /= total;
        result.push_back(std::move(filter));
    }
    return result;
}

// Pillow `ImagingResample` on 8-bit images: coefficients scaled to PRECISION bits, each pass rounds and clamps.
constexpr int PRECISION = 32 - 8 - 2;

auto fixed_point(const std::vector<Filter>& filters) -> std::vector<std::vector<std::int32_t>> {
    std::vector<std::vector<std::int32_t>> result;
    result.reserve(filters.size());
    for (const auto& filter : filters) {
        auto& weights = result.emplace_back();
        for (const auto weight : filter.weights)
            weights.push_back(static_cast<std::int32_t>(weight * (1 << PRECISION) + (weight < 0 ? -0.5 : 0.5)));
    }
    return result;
}

auto clip8(std::int64_t sum) -> std::uint8_t {
    if (sum <= 0) return 0;
    if (sum >= (std::int64_t{256} << PRECISION)) return 255;
    return static_cast<std::uint8_t>(sum >> PRECISION);
}

auto pillow_resize(const tahoma::vision::Image& decoded, std::int32_t width, std::int32_t height) -> RgbImage {
    const auto horizontal = filters(decoded.width, width), vertical = filters(decoded.height, height);
    const auto horizontal_weights = fixed_point(horizontal), vertical_weights = fixed_point(vertical);
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(decoded.height) * width * 3);
    for (std::int64_t row = 0; row < decoded.height; ++row)
        for (std::int32_t column = 0; column < width; ++column)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                std::int64_t sum = std::int64_t{1} << (PRECISION - 1);
                const auto& weights = horizontal_weights[column];
                for (std::size_t offset = 0; offset < weights.size(); ++offset)
                    sum += std::int64_t{weights[offset]} *
                           decoded.pixels[row * decoded.row_stride + (horizontal[column].start + offset) * 3 + channel];
                intermediate[(row * width + column) * 3 + channel] = clip8(sum);
            }
    RgbImage result{width, height, std::vector<float>(static_cast<std::size_t>(height) * width * 3)};
    for (std::int32_t row = 0; row < height; ++row)
        for (std::int32_t column = 0; column < width; ++column)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                std::int64_t sum = std::int64_t{1} << (PRECISION - 1);
                const auto& weights = vertical_weights[row];
                for (std::size_t offset = 0; offset < weights.size(); ++offset)
                    sum += std::int64_t{weights[offset]} *
                           intermediate[((vertical[row].start + offset) * width + column) * 3 + channel];
                result.pixels[(static_cast<std::size_t>(row) * width + column) * 3 + channel] = clip8(sum) / 255.0F;
            }
    return result;
}

auto decode(std::span<const std::uint8_t> encoded, Alpha alpha = Alpha::Drop) -> tahoma::vision::Image {
    using tahoma::vision::PixelFormat;
    auto decoded =
        tahoma::vision::decode(encoded, {.output_format = alpha == Alpha::Drop ? PixelFormat::RGB8 : PixelFormat::RGBA8,
                                         .max_pixels = MAX_IMAGE_PIXELS,
                                         .max_decoded_bytes = MAX_IMAGE_PIXELS * 4});
    if (static_cast<std::uint64_t>(decoded.width) * decoded.height > MAX_IMAGE_PIXELS)
        throw tahoma::vision::CodecError(tahoma::vision::CodecErrorCode::ResourceLimit,
                                         "image exceeds 24000000 pixels");
    if (decoded.width > 16384 || decoded.height > 16384)
        throw tahoma::vision::CodecError(tahoma::vision::CodecErrorCode::ResourceLimit,
                                         "image dimensions exceed 16384 pixels");
    if (alpha == Alpha::Drop) return decoded;
    tahoma::vision::Image rgb{decoded.width, decoded.height, PixelFormat::RGB8,
                              static_cast<std::size_t>(decoded.width) * 3,
                              std::vector<std::uint8_t>(static_cast<std::size_t>(decoded.width) * decoded.height * 3)};
    for (std::int64_t row = 0; row < decoded.height; ++row)
        for (std::int64_t column = 0; column < decoded.width; ++column) {
            const auto* input = decoded.pixels.data() + row * decoded.row_stride + column * 4;
            const int background = (row / 8 + column / 8) % 2 ? 153 : 204, opacity = input[3];
            for (int channel = 0; channel < 3; ++channel)
                rgb.pixels[(row * decoded.width + column) * 3 + channel] =
                    static_cast<std::uint8_t>((input[channel] * opacity + background * (255 - opacity) + 127) / 255);
        }
    return rgb;
}

auto unscaled(const tahoma::vision::Image& decoded) -> RgbImage {
    RgbImage result{static_cast<std::int32_t>(decoded.width), static_cast<std::int32_t>(decoded.height),
                    std::vector<float>(static_cast<std::size_t>(decoded.width) * decoded.height * 3)};
    for (std::int64_t row = 0; row < decoded.height; ++row)
        for (std::int64_t index = 0; index < decoded.width * 3; ++index)
            result.pixels[row * decoded.width * 3 + index] = decoded.pixels[row * decoded.row_stride + index] / 255.0F;
    return result;
}
} // namespace

namespace {
auto read_be16(std::span<const std::uint8_t> bytes, std::size_t offset) -> std::uint16_t {
    return static_cast<std::uint16_t>((static_cast<std::uint16_t>(bytes[offset]) << 8) | bytes[offset + 1]);
}

auto read_be32(std::span<const std::uint8_t> bytes, std::size_t offset) -> std::uint32_t {
    return (static_cast<std::uint32_t>(bytes[offset]) << 24) | (static_cast<std::uint32_t>(bytes[offset + 1]) << 16) |
           (static_cast<std::uint32_t>(bytes[offset + 2]) << 8) | bytes[offset + 3];
}

auto image_dimensions(std::span<const std::uint8_t> bytes) -> Result<std::pair<std::int32_t, std::int32_t>> {
    constexpr std::array<std::uint8_t, 8> PNG_SIGNATURE{137, 80, 78, 71, 13, 10, 26, 10};
    std::uint32_t width = 0, height = 0;
    if (bytes.size() >= 24 && std::ranges::equal(bytes.first(PNG_SIGNATURE.size()), PNG_SIGNATURE) &&
        read_be32(bytes, 8) == 13 &&
        std::ranges::equal(bytes.subspan(12, 4), std::array<std::uint8_t, 4>{73, 72, 68, 82})) {
        width = read_be32(bytes, 16);
        height = read_be32(bytes, 20);
    } else if (bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8) {
        std::size_t offset = 2;
        bool found = false;
        while (offset + 1 < bytes.size()) {
            if (bytes[offset++] != 0xff)
                return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid JPEG marker"});
            while (offset < bytes.size() && bytes[offset] == 0xff) ++offset;
            if (offset >= bytes.size()) break;
            const auto marker = bytes[offset++];
            if (marker == 0xd8 || marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
            if (marker == 0xd9 || marker == 0xda) break;
            if (offset + 2 > bytes.size())
                return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "truncated JPEG segment"});
            const auto length = read_be16(bytes, offset);
            if (length < 2 || length > bytes.size() - offset)
                return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid JPEG segment length"});
            const bool sof = (marker >= 0xc0 && marker <= 0xc3) || (marker >= 0xc5 && marker <= 0xc7) ||
                             (marker >= 0xc9 && marker <= 0xcb) || (marker >= 0xcd && marker <= 0xcf);
            if (sof) {
                if (length < 7) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid JPEG frame header"});
                height = read_be16(bytes, offset + 3);
                width = read_be16(bytes, offset + 5);
                found = true;
                break;
            }
            offset += length;
        }
        if (!found) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "JPEG frame header is missing"});
    } else if (bytes.size() >= 2 && bytes[0] == 'P' && (bytes[1] == '5' || bytes[1] == '6')) {
        std::size_t offset = 2;
        const auto number = [&]() -> std::optional<std::uint32_t> {
            while (offset < bytes.size()) {
                if (std::isspace(bytes[offset])) {
                    ++offset;
                } else if (bytes[offset] == '#') {
                    while (offset < bytes.size() && bytes[offset] != '\n') ++offset;
                } else {
                    break;
                }
            }
            const auto start = offset;
            std::uint64_t value = 0;
            while (offset < bytes.size() && bytes[offset] >= '0' && bytes[offset] <= '9') {
                const auto digit = bytes[offset++] - '0';
                if (value > (std::numeric_limits<std::uint32_t>::max() - digit) / 10) return std::nullopt;
                value = value * 10 + digit;
            }
            if (start == offset) return std::nullopt;
            return static_cast<std::uint32_t>(value);
        };
        const auto parsed_width = number(), parsed_height = number();
        if (!parsed_width || !parsed_height)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid PPM dimensions"});
        width = *parsed_width;
        height = *parsed_height;
    } else {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "image dimensions require PNG, JPEG or PPM"});
    }

    if (!width || !height || width > 16384 || height > 16384 ||
        static_cast<std::uint64_t>(width) * height > MAX_IMAGE_PIXELS)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "image dimensions exceed pixel limits"});
    return std::pair{static_cast<std::int32_t>(width), static_cast<std::int32_t>(height)};
}
} // namespace

auto decoded_size(std::span<const std::uint8_t> encoded) -> Result<std::pair<std::int32_t, std::int32_t>> {
    return image_dimensions(encoded);
}

auto decode_resized(std::span<const std::uint8_t> encoded, const ResizeTarget& target, Resample resample, Alpha alpha)
    -> Result<RgbImage> {
    try {
        const auto decoded = decode(encoded, alpha);
        const auto [width, height] =
            target(static_cast<std::int32_t>(decoded.width), static_cast<std::int32_t>(decoded.height));
        if (width <= 0 || height <= 0 || static_cast<std::size_t>(width) * height > MAX_IMAGE_PIXELS)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid resized image dimensions"});
        if (width == decoded.width && height == decoded.height) return unscaled(decoded);
        if (resample == Resample::Pillow) return pillow_resize(decoded, width, height);
        const auto horizontal = filters(decoded.width, width), vertical = filters(decoded.height, height);
        std::vector<float> intermediate(static_cast<std::size_t>(decoded.height) * width * 3);
        for (std::int64_t row = 0; row < decoded.height; ++row)
            for (std::int32_t column = 0; column < width; ++column)
                for (std::int32_t channel = 0; channel < 3; ++channel) {
                    double sum = 0;
                    const auto& filter = horizontal[column];
                    for (std::size_t offset = 0; offset < filter.weights.size(); ++offset)
                        sum += filter.weights[offset] *
                               decoded.pixels[row * decoded.row_stride + (filter.start + offset) * 3 + channel];
                    intermediate[(row * width + column) * 3 + channel] = static_cast<float>(sum);
                }
        RgbImage result{width, height, std::vector<float>(static_cast<std::size_t>(height) * width * 3)};
        for (std::int32_t row = 0; row < height; ++row)
            for (std::int32_t column = 0; column < width; ++column)
                for (std::int32_t channel = 0; channel < 3; ++channel) {
                    double sum = 0;
                    const auto& filter = vertical[row];
                    for (std::size_t offset = 0; offset < filter.weights.size(); ++offset)
                        sum += filter.weights[offset] *
                               intermediate[((filter.start + offset) * width + column) * 3 + channel];
                    result.pixels[(static_cast<std::size_t>(row) * width + column) * 3 + channel] =
                        static_cast<float>(std::clamp(std::nearbyint(sum), 0.0, 255.0) / 255.0);
                }
        return result;
    } catch (const tahoma::vision::CodecError& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}
} // namespace kidi::image
