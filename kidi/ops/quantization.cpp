#include "kidi/ops/quantization.h"
#include "kidi/checkpoint/ggml/dequantize.h"
#include "kidi/ops/context.h"
#include "kidi/ops/cpu_kernels.h"
#include "kidi/runtime/ynn/graph.h"
#include "ynnpack/composites/vq_linear.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace kidi::ops {
namespace {
constexpr std::array<float, 9> MSE_FRACS{1.00F, 0.96F, 0.92F, 0.88F, 0.84F, 0.80F, 0.76F, 0.72F, 0.68F};
constexpr std::array<float, 16> E2M1{0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F,
                                     -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};

auto pack_storage(tensor::DType dtype) -> cpu::Rows::Storage {
    if (dtype == tensor::DType::F32) return cpu::Rows::Storage::F32;
    if (dtype == tensor::DType::BF16) return cpu::Rows::Storage::BF16;
    if (dtype == tensor::DType::F16) return cpu::Rows::Storage::F16;
    throw Failure({ErrorCode::INVALID_ARGUMENT, "packed weights require F16, BF16 or F32 input"});
}

auto weight_value(const std::byte* source, tensor::DType dtype, std::size_t index) -> float {
    if (dtype == tensor::DType::F32) return reinterpret_cast<const float*>(source)[index];
    const auto raw = reinterpret_cast<const std::uint16_t*>(source)[index];
    return dtype == tensor::DType::BF16 ? std::bit_cast<float>(static_cast<std::uint32_t>(raw) << 16)
                                        : checkpoint::ggml::detail::fp16_to_fp32(raw);
}

auto decode_e4m3(std::uint8_t byte) -> float {
    const int exponent = (byte >> 3) & 15, mantissa = byte & 7;
    if (exponent == 15 && mantissa == 7) return std::numeric_limits<float>::quiet_NaN();
    const auto value = exponent ? std::ldexp(1.F + mantissa / 8.F, exponent - 7) : mantissa / 512.F;
    return byte & 128 ? -value : value;
}

auto e4m3_code(float value) -> std::uint8_t {
    if (value <= 0.F) return 0;
    if (value >= 448.F) return 126;
    int exponent = 0;
    (void)std::frexp(value, &exponent);
    const int biased = std::clamp(exponent + 6, 0, 15);
    std::uint8_t best = 0;
    float error = std::numeric_limits<float>::infinity();
    for (int exp = std::max(0, biased - 1); exp <= std::min(15, biased + 1); ++exp) {
        const float mantissa = exp ? (std::ldexp(value, 7 - exp) - 1.F) * 8.F : value * 512.F;
        const int center = static_cast<int>(std::clamp(std::round(mantissa), 0.F, 7.F));
        for (int m = std::max(0, center - 1); m <= std::min(7, center + 1); ++m) {
            const auto candidate = decode_e4m3(static_cast<std::uint8_t>(exp * 8 + m));
            const auto difference = std::abs(candidate - value);
            if (difference < error || (difference == error && (exp * 8 + m) % 2 == 0)) {
                error = difference;
                best = static_cast<std::uint8_t>(exp * 8 + m);
            }
        }
    }
    return best == 127 ? 126 : best;
}

auto e2m1_code(float value) -> std::uint8_t {
    const auto magnitude = std::abs(value);
    std::uint8_t best = 0;
    float error = std::numeric_limits<float>::infinity();
    for (std::uint8_t index = 0; index < 8; ++index) {
        const auto difference = std::abs(E2M1[index] - magnitude);
        if (difference < error || (difference == error && index % 2 == 0)) {
            error = difference;
            best = index;
        }
    }
    return best | (std::signbit(value) ? 8U : 0U);
}
} // namespace

auto pack_asymmetric_int4(const tensor::Tensor& weight, std::int32_t group_size) -> Result<PackedWeight> {
    try {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.is_host_accessible() ||
            !weight.size(0) || !weight.size(1) || group_size <= 0 || group_size % 2 || weight.size(1) % group_size)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid asymmetric INT4 group geometry"});
        (void)pack_storage(weight.dtype());
        const auto rows = static_cast<std::int64_t>(weight.size(0)), width = static_cast<std::int64_t>(weight.size(1));
        const auto groups = width / group_size;
        auto values = require(tensor::Tensor::zeros({rows, width / 2}, tensor::DType::U8));
        auto scales = require(tensor::Tensor::empty({rows, groups}, tensor::DType::F32));
        auto zeros = require(tensor::Tensor::empty({rows, groups}, tensor::DType::F32));
        const auto source = require(std::as_const(weight).host_bytes());
        auto codes = require(values.data<std::uint8_t>());
        auto steps = require(scales.data<float>());
        auto points = require(zeros.data<float>());
        require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t first, std::size_t last) {
            std::vector<float> group(static_cast<std::size_t>(group_size));
            for (auto row = first; row < last; ++row) {
                for (std::int64_t g = 0; g < groups; ++g) {
                    float minimum = 0.F, maximum = 0.F;
                    for (std::int32_t column = 0; column < group_size; ++column) {
                        const auto value =
                            weight_value(source.data(), weight.dtype(), row * width + g * group_size + column);
                        if (!std::isfinite(value))
                            throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite INT4 weight"});
                        group[static_cast<std::size_t>(column)] = value;
                        minimum = std::min(minimum, value);
                        maximum = std::max(maximum, value);
                    }
                    float best_error = std::numeric_limits<float>::infinity(), best_scale = 1.F;
                    int best_zero = 0;
                    for (const auto fraction : MSE_FRACS) {
                        const float low = minimum * fraction, high = maximum * fraction;
                        const float scale = (high - low) / 15.F;
                        if (scale <= 0.F) continue;
                        const int zero = static_cast<int>(std::clamp(std::round(-low / scale), 0.F, 15.F));
                        float error = 0.F;
                        for (const auto value : group) {
                            const auto code = std::clamp(std::round(value / scale + zero), 0.F, 15.F);
                            const auto difference = value - (code - zero) * scale;
                            error += difference * difference;
                        }
                        if (error < best_error) {
                            best_error = error;
                            best_scale = scale;
                            best_zero = zero;
                        }
                    }
                    const auto index = row * groups + g;
                    steps[index] = best_scale;
                    points[index] = static_cast<float>(8 - best_zero) * best_scale;
                    for (std::int32_t column = 0; column < group_size; ++column) {
                        const auto code = static_cast<std::uint8_t>(
                            std::clamp(std::round(group[static_cast<std::size_t>(column)] / best_scale + best_zero),
                                       0.F, 15.F));
                        const auto position = row * width + g * group_size + column;
                        codes[position / 2] |= static_cast<std::uint8_t>((code ^ 8U) << ((position % 2) * 4));
                    }
                }
            }
        }));
        return PackedWeight{std::move(values), std::move(scales), std::move(zeros), 4, group_size};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto nvfp4_global_scale(const tensor::Tensor& weight) -> Result<float> {
    try {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.is_host_accessible() ||
            !weight.numel())
            throw Failure({ErrorCode::INVALID_ARGUMENT, "NVFP4 global scale requires a host matrix"});
        (void)pack_storage(weight.dtype());
        const auto source = require(std::as_const(weight).host_bytes());
        const auto rows = weight.size(0), width = weight.size(1);
        std::vector<float> maxima(rows, 0.F);
        require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t first, std::size_t last) {
            for (auto row = first; row < last; ++row)
                for (std::size_t column = 0; column < width; ++column) {
                    const auto value = weight_value(source.data(), weight.dtype(), row * width + column);
                    if (!std::isfinite(value))
                        throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite NVFP4 weight"});
                    maxima[row] = std::max(maxima[row], std::abs(value));
                }
        }));
        const auto maximum = *std::ranges::max_element(maxima);
        return maximum ? maximum / (6.F * 448.F) : 1.F;
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_nvfp4(const tensor::Tensor& weight, std::optional<float> global_scale) -> Result<BlockScaledWeight> {
    try {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.is_host_accessible() ||
            !weight.size(0) || !weight.size(1) || weight.size(1) % 16)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "NVFP4 requires a host matrix with width divisible by 16"});
        (void)pack_storage(weight.dtype());
        const auto global = global_scale ? *global_scale : require(nvfp4_global_scale(weight));
        if (!std::isfinite(global) || global <= 0.F)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "NVFP4 global scale must be finite and positive"});
        const auto rows = static_cast<std::int64_t>(weight.size(0)), width = static_cast<std::int64_t>(weight.size(1));
        const auto groups = width / 16;
        auto values = require(tensor::Tensor::zeros({rows, width / 2}, tensor::DType::U8));
        auto scales = require(tensor::Tensor::empty({rows, groups}, tensor::DType::E4M3));
        auto global_tensor = require(tensor::Tensor::from_host({}, std::span<const float>(&global, 1)));
        const auto source = require(std::as_const(weight).host_bytes());
        auto codes = require(values.data<std::uint8_t>());
        auto factors = require(scales.host_bytes());
        require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t first, std::size_t last) {
            std::array<float, 16> group{};
            for (auto row = first; row < last; ++row) {
                for (std::int64_t g = 0; g < groups; ++g) {
                    float maximum = 0.F;
                    for (int column = 0; column < 16; ++column) {
                        const auto value = weight_value(source.data(), weight.dtype(), row * width + g * 16 + column);
                        if (!std::isfinite(value))
                            throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite NVFP4 weight"});
                        group[static_cast<std::size_t>(column)] = value;
                        maximum = std::max(maximum, std::abs(value));
                    }
                    const auto scale_code = e4m3_code(maximum / (6.F * global));
                    const int exponent = (scale_code >> 3) & 15, mantissa = scale_code & 7;
                    const float scale = exponent ? std::ldexp(1.F + mantissa / 8.F, exponent - 7) : mantissa / 512.F;
                    factors[static_cast<std::size_t>(row * groups + g)] = std::byte(scale_code);
                    for (int column = 0; column < 16; ++column) {
                        const auto position = row * width + g * 16 + column;
                        const auto value = scale ? group[static_cast<std::size_t>(column)] / (scale * global) : 0.F;
                        codes[position / 2] |= static_cast<std::uint8_t>(e2m1_code(value) << ((position % 2) * 4));
                    }
                }
            }
        }));
        return BlockScaledWeight{BlockScaledFormat::NVFP4, std::move(values), std::move(scales),
                                 std::move(global_tensor), 16};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_weight_format(const tensor::Tensor& weight, WeightFormat format, std::int32_t group_size,
                        std::optional<float> global_scale)
    -> Result<QuantizedWeight> {
    if (format == WeightFormat::Q8) {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.size(1))
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Q8 weight"});
        auto packed = pack_weight(weight, 8, static_cast<std::int32_t>(weight.size(1)));
        if (!packed) return std::unexpected(packed.error());
        return QuantizedWeight{std::move(*packed), {}};
    }
    if (format == WeightFormat::Q4_ASYM) {
        auto packed = pack_asymmetric_int4(weight, group_size);
        if (!packed) return std::unexpected(packed.error());
        return QuantizedWeight{std::move(*packed), {}};
    }
    auto packed = pack_nvfp4(weight, global_scale);
    if (!packed) return std::unexpected(packed.error());
    return QuantizedWeight{{}, std::move(*packed)};
}

auto pack_expert_weights(const tensor::Tensor& values, const tensor::Tensor& scales, const tensor::Tensor& global,
                         bool interleaved) -> Result<PackedWeight> {
    using tensor::DType;
    using tensor::Tensor;
    try {
        const bool nvfp4 = values.dtype() == DType::U8;
        if (values.dimensions() != 3 || scales.dimensions() != 3 || !values.is_contiguous() ||
            !scales.is_contiguous() || (!nvfp4 && values.dtype() != DType::E4M3) || !values.size(0) ||
            !values.size(1) || !values.size(2) || scales.size(0) != values.size(0) ||
            scales.size(1) != values.size(1) ||
            (scales.dtype() != DType::U8 && !(nvfp4 && scales.dtype() == DType::E4M3)) ||
            (interleaved && values.size(1) % 2))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid expert weight format or dimensions"});
        const auto experts = static_cast<std::int64_t>(values.size(0));
        const auto rows = static_cast<std::int64_t>(values.size(1));
        const auto width = static_cast<std::int64_t>(values.size(2)) * (nvfp4 ? 2 : 1);
        const auto block = nvfp4 ? 16 : 32;
        if (width > INT32_MAX || width % block || scales.size(2) != width / block ||
            (nvfp4 && (!global.defined() || global.dtype() != DType::F32 || global.dimensions() != 1 ||
                       global.numel() != values.size(0))) ||
            (!nvfp4 && global.defined()))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid expert block scales or global scales"});
        const auto source = require(values.host_bytes());
        const auto blocks = require(scales.host_bytes());
        const auto globals = nvfp4 ? require(global.data<float>()) : std::span<float>{};
        std::array<float, 256> decoded{}, block_scales{};
        for (std::size_t byte = 0; byte < decoded.size(); ++byte) {
            decoded[byte] = decode_e4m3(static_cast<std::uint8_t>(byte));
            block_scales[byte] = nvfp4 ? decoded[byte]
                                       : (byte == 255 ? std::numeric_limits<float>::quiet_NaN()
                                                      : std::ldexp(1.F, static_cast<int>(byte) - 127));
        }
        auto packed = require(Tensor::empty({experts, rows, width}, DType::U8));
        auto row_scales = require(Tensor::empty({experts, rows, 1}, DType::F32));
        const auto target = require(packed.data<std::uint8_t>());
        const auto steps = require(row_scales.data<float>());
        require(runtime::ynn::parallel_ranges(experts * rows, 32, [&](std::size_t begin, std::size_t end) {
            std::vector<float> expanded(static_cast<std::size_t>(width));
            for (auto item = begin; item < end; ++item) {
                const auto expert = item / rows;
                const auto row = item % rows;
                if (nvfp4 && !std::isfinite(globals[expert]))
                    throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite expert global scale"});
                const auto source_row = interleaved ? (row % (rows / 2)) * 2 + row / (rows / 2) : row;
                const auto base = (expert * rows + source_row) * width;
                for (std::int64_t column = 0; column < width; column += block) {
                    const auto scale = block_scales[std::to_integer<std::uint8_t>(blocks[(base + column) / block])];
                    for (std::int64_t channel = 0; channel < block; ++channel) {
                        const auto c = column + channel;
                        const auto byte = std::to_integer<std::uint8_t>(source[(base + c) / (nvfp4 ? 2 : 1)]);
                        expanded[c] = nvfp4 ? E2M1[c % 2 ? byte >> 4 : byte & 15] * scale * globals[expert]
                                            : decoded[byte] * scale;
                    }
                }
                if (!cpu::pack_int8_rows({expanded.data(), cpu::Rows::Storage::F32, width}, 1,
                                         target.data() + item * width, steps.data() + item))
                    throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite weight or quantization scale underflow"});
            }
        }));
        return PackedWeight{std::move(packed), std::move(row_scales), {}, 8, static_cast<std::int32_t>(width)};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_rows_int8(const tensor::Tensor& weight) -> Result<PackedWeight> {
    try {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.is_host_accessible() ||
            !weight.size(0) || !weight.size(1))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "row packing needs a nonempty contiguous host matrix"});
        const auto storage = pack_storage(weight.dtype());
        const auto rows = static_cast<std::int64_t>(weight.size(0));
        const auto width = static_cast<std::int64_t>(weight.size(1));
        auto values = require(tensor::Tensor::empty({rows, width}, tensor::DType::U8));
        auto scales = require(tensor::Tensor::empty({rows, 1}, tensor::DType::F32));
        const auto target_values = require(values.data<std::uint8_t>());
        const auto target_scales = require(scales.data<float>());
        const auto source = require(weight.host_bytes());
        const auto element_bytes = tensor::element_size(weight.dtype());
        require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t begin, std::size_t end) {
            if (!cpu::pack_int8_rows({source.data() + begin * width * element_bytes, storage, width},
                                     static_cast<std::int64_t>(end - begin), target_values.data() + begin * width,
                                     target_scales.data() + begin))
                throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite weight or quantization scale underflow"});
        }));
        return PackedWeight{std::move(values), std::move(scales), {}, 8, static_cast<std::int32_t>(width)};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_weight(const tensor::Tensor& weight, std::int32_t bits, std::int32_t group_size) -> Result<PackedWeight> {
    try {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() ||
            (weight.dtype() != tensor::DType::F16 && weight.dtype() != tensor::DType::BF16 &&
             weight.dtype() != tensor::DType::F32) ||
            (bits != 2 && bits != 4 && bits != 8) || group_size <= 0 || group_size % (8 / bits) ||
            weight.size(1) % group_size || !weight.size(0) || !weight.size(1))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed weight dimensions, precision or group size"});
        const auto rows = weight.size(0), width = weight.size(1), groups = width / group_size;
        if (bits == 8 && group_size == width) return pack_rows_int8(weight);
        if (bits == 8) {
            auto values = require(tensor::Tensor::empty(
                {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width)}, tensor::DType::U8));
            auto scales = require(tensor::Tensor::empty(
                {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(groups)}, tensor::DType::F32));
            const auto bytes = require(weight.host_bytes());
            auto packed = require(values.data<std::uint8_t>());
            auto scale_values = require(scales.data<float>());
            const auto storage = pack_storage(weight.dtype());
            const auto element_bytes = tensor::element_size(weight.dtype());
            require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t begin, std::size_t end) {
                if (!cpu::pack_int8_rows({bytes.data() + begin * width * element_bytes, storage, group_size},
                                         static_cast<std::int64_t>((end - begin) * groups),
                                         packed.data() + begin * width, scale_values.data() + begin * groups))
                    throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite weight or quantization scale underflow"});
            }));
            return PackedWeight{std::move(values), std::move(scales), {}, 8, group_size};
        }
        auto values = require(tensor::Tensor::zeros(
            {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width / (8 / bits))}, tensor::DType::U8));
        auto scales = require(tensor::Tensor::empty(
            {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(groups)}, tensor::DType::F32));
        const auto bytes = require(weight.host_bytes());
        auto packed = require(values.data<std::uint8_t>());
        auto scale_values = require(scales.data<float>());
        const auto limit = (1 << (bits - 1)) - 1;
        // Same results as std::round(value / scale) clamped, without a libm call per element: truncation is exact, and
        // the remainder decides rounding half away from zero.
        const auto quantize = [&](float value, float scale) {
            const auto quotient = value / scale;
            auto rounded = std::trunc(quotient);
            if (std::abs(quotient - rounded) >= 0.5F) rounded += std::copysign(1.F, quotient);
            return static_cast<int>(std::clamp(rounded, -float(limit), float(limit)));
        };
        const auto pack = [&](auto read) {
            require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t first, std::size_t last) {
                std::vector<float> buf(bits == 4 ? static_cast<std::size_t>(group_size) : 0U);
                for (std::size_t row = first; row < last; ++row)
                    for (std::size_t group = 0; group < groups; ++group) {
                        const auto begin = row * width + group * group_size;
                        float maximum = 0.F;
                        bool finite = true;
                        for (std::int32_t channel = 0; channel < group_size; ++channel) {
                            const auto value = read(begin + channel);
                            finite &= std::isfinite(value);
                            maximum = std::max(maximum, std::abs(value));
                            if (bits == 4) buf[static_cast<std::size_t>(channel)] = value;
                        }
                        if (!finite)
                            throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite weight cannot be quantized"});
                        float scale = maximum == 0.F ? 1.F : maximum / limit;
                        if (scale == 0.F) throw Failure({ErrorCode::INVALID_ARGUMENT, "quantization scale underflow"});
                        if (bits == 4 && maximum > 0.F) {
                            float best_err = std::numeric_limits<float>::infinity();
                            for (float frac : MSE_FRACS) {
                                const float cand = (maximum * frac) / limit;
                                if (cand <= 0.F) continue;
                                float err = 0.F;
                                for (std::int32_t channel = 0; channel < group_size; ++channel) {
                                    const float v = buf[static_cast<std::size_t>(channel)];
                                    const float d = v - static_cast<float>(quantize(v, cand)) * cand;
                                    err += d * d;
                                }
                                if (err < best_err) {
                                    best_err = err;
                                    scale = cand;
                                    if (err == 0.F) break;
                                }
                            }
                        }
                        scale_values[row * groups + group] = scale;
                        for (std::int32_t channel = 0; channel < group_size; ++channel) {
                            const auto offset = begin + channel;
                            const float value = bits == 4 ? buf[static_cast<std::size_t>(channel)] : read(offset);
                            packed[offset / (8 / bits)] |= (quantize(value, scale) & ((1 << bits) - 1))
                                                           << ((offset % (8 / bits)) * bits);
                        }
                    }
            }));
        };
        if (weight.dtype() == tensor::DType::F32) {
            const auto* source = reinterpret_cast<const float*>(bytes.data());
            pack([source](std::size_t offset) { return source[offset]; });
        } else {
            const auto* source = reinterpret_cast<const std::uint16_t*>(bytes.data());
            const bool fp16 = weight.dtype() == tensor::DType::F16;
            pack([source, fp16](std::size_t offset) {
                return fp16 ? checkpoint::ggml::detail::fp16_to_fp32(source[offset])
                            : std::bit_cast<float>(static_cast<std::uint32_t>(source[offset]) << 16);
            });
        }
        return PackedWeight{std::move(values), std::move(scales), {}, bits, group_size};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto vq_default_codebook(BlockScaledFormat format) -> Result<tensor::Tensor> {
    const auto dim = vq_dim(format);
    if (!dim) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "vq_default_codebook requires a VQ format"});
    const float (*table)[4] = dim == 3 ? ynn::vq3d_codebook() : ynn::vq4d_codebook();
    return tensor::Tensor::from_host({128, 4}, std::span<const float>(&table[0][0], 128 * 4));
}

auto vq_codebook_from_checkpoint(BlockScaledFormat format, const tensor::Tensor& raw) -> Result<tensor::Tensor> {
    const auto dim = vq_dim(format);
    if (!dim) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "expected a VQ format for codebook"});
    if (!raw.defined() || raw.dtype() != tensor::DType::F32 || raw.dimensions() != 2 || raw.size(0) != 128 ||
        (raw.size(1) != static_cast<std::size_t>(dim) && raw.size(1) != 4))
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid VQ checkpoint codebook shape or dtype"});
    const auto host = raw.is_host_accessible() ? raw : require(raw.to(tensor::Device::cpu()));
    const auto src = require(std::as_const(host).data<float>());
    const auto cols = raw.size(1);
    std::array<float, 128 * 4> padded{};
    for (std::size_t i = 0; i < 128; ++i) {
        for (std::size_t c = 0; c < static_cast<std::size_t>(dim); ++c) {
            const float value = src[i * cols + c];
            if (!std::isfinite(value))
                return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "non-finite VQ checkpoint codebook entry"});
            padded[i * 4 + c] = value;
        }
    }
    return tensor::Tensor::from_host({128, 4}, std::span<const float>(padded));
}

auto vq_codebook_for_checkpoint(BlockScaledFormat format, const tensor::Tensor& padded) -> Result<tensor::Tensor> {
    const auto dim = vq_dim(format);
    if (!dim) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "expected a VQ format for codebook export"});
    if (!padded.defined() || padded.dtype() != tensor::DType::F32 || padded.dimensions() != 2 ||
        padded.size(0) != 128 || padded.size(1) != 4)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "expected F32 [128, 4] VQ codebook"});
    const auto host = padded.is_host_accessible() ? padded : require(padded.to(tensor::Device::cpu()));
    const auto src = require(std::as_const(host).data<float>());
    std::vector<float> compact(static_cast<std::size_t>(128 * dim));
    for (std::size_t i = 0; i < 128; ++i)
        for (std::int32_t c = 0; c < dim; ++c) compact[i * static_cast<std::size_t>(dim) + c] = src[i * 4 + c];
    return tensor::Tensor::from_host({128, dim}, std::span<const float>(compact));
}

auto pack_vq_expert_weights(const tensor::Tensor& values, const tensor::Tensor& scales, const tensor::Tensor& global,
                            bool interleaved, BlockScaledFormat format) -> Result<BlockScaledWeight> {
    using tensor::DType;
    using tensor::Tensor;
    try {
        const std::int32_t dim = vq_dim(format);
        if (!dim) throw Failure({ErrorCode::INVALID_ARGUMENT, "pack_vq_expert_weights requires VQ3D or VQ4D format"});
        const bool nvfp4 = values.dtype() == DType::U8;
        if (values.dimensions() != 3 || scales.dimensions() != 3 || !values.is_contiguous() ||
            !scales.is_contiguous() || (!nvfp4 && values.dtype() != DType::E4M3) || !values.size(0) ||
            !values.size(1) || !values.size(2) || scales.size(0) != values.size(0) ||
            scales.size(1) != values.size(1) ||
            (scales.dtype() != DType::U8 && !(nvfp4 && scales.dtype() == DType::E4M3)) ||
            (interleaved && values.size(1) % 2))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid expert weight format or dimensions"});
        const auto experts = static_cast<std::int64_t>(values.size(0));
        const auto rows = static_cast<std::int64_t>(values.size(1));
        const auto width = static_cast<std::int64_t>(values.size(2)) * (nvfp4 ? 2 : 1);
        const auto block = nvfp4 ? 16 : 32;
        if (width > INT32_MAX || width % block || scales.size(2) != width / block ||
            (nvfp4 && (!global.defined() || global.dtype() != DType::F32 || global.dimensions() != 1 ||
                       global.numel() != values.size(0))) ||
            (!nvfp4 && global.defined()))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid expert block scales or global scales"});

        const auto group = static_cast<std::int32_t>(ynn::vq_group_size(dim));
        const auto k_pad = static_cast<std::int64_t>(ynn::vq_padded_cols(dim, static_cast<std::size_t>(width)));
        const auto n_groups = k_pad / group;
        const auto row_codes = k_pad / dim;
        auto out_values = require(Tensor::empty({experts, rows, row_codes}, DType::U8));
        auto out_scales = require(Tensor::empty({experts, rows, n_groups}, DType::U8));
        auto out_global = require(Tensor::empty({experts, rows}, DType::F32));

        const auto source = require(values.host_bytes());
        const auto blocks = require(scales.host_bytes());
        const auto globals = nvfp4 ? require(global.data<float>()) : std::span<float>{};
        const auto dst_vals = require(out_values.data<std::uint8_t>());
        const auto dst_scales = require(out_scales.data<std::uint8_t>());
        const auto dst_global = require(out_global.data<float>());

        std::array<float, 256> decoded{}, block_scales{};
        for (std::size_t byte = 0; byte < decoded.size(); ++byte) {
            decoded[byte] = decode_e4m3(static_cast<std::uint8_t>(byte));
            block_scales[byte] = nvfp4 ? decoded[byte]
                                       : (byte == 255 ? std::numeric_limits<float>::quiet_NaN()
                                                      : std::ldexp(1.F, static_cast<int>(byte) - 127));
        }

        // Decode 64-row chunks to F32 and pack them directly, without expanding the whole bank.
        const auto row_chunk = static_cast<std::size_t>(rows % 64 == 0 ? 64 : 32);
        const auto chunks_per_expert = (static_cast<std::size_t>(rows) + row_chunk - 1) / row_chunk;
        require(runtime::ynn::parallel_ranges(
            static_cast<std::size_t>(experts) * chunks_per_expert, 1, [&](std::size_t c_begin, std::size_t c_end) {
                std::vector<float> f32_slice;
                for (std::size_t c = c_begin; c < c_end; ++c) {
                    const auto expert = c / chunks_per_expert;
                    const auto r_begin = (c % chunks_per_expert) * row_chunk;
                    const auto r_end = std::min(static_cast<std::size_t>(rows), r_begin + row_chunk);
                    if (nvfp4 && !std::isfinite(globals[expert]))
                        throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite expert global scale"});
                    f32_slice.resize((r_end - r_begin) * static_cast<std::size_t>(width));
                    for (std::size_t lr = 0; lr < r_end - r_begin; ++lr) {
                        const auto row = static_cast<std::int64_t>(r_begin + lr);
                        const auto source_row = interleaved ? (row % (rows / 2)) * 2 + row / (rows / 2) : row;
                        const auto base = (static_cast<std::int64_t>(expert) * rows + source_row) * width;
                        float* dst_row = f32_slice.data() + lr * static_cast<std::size_t>(width);
                        for (std::int64_t column = 0; column < width; column += block) {
                            const auto scale =
                                block_scales[std::to_integer<std::uint8_t>(blocks[(base + column) / block])];
                            const float eff_scale = nvfp4 ? scale * globals[expert] : scale;
                            for (std::int64_t channel = 0; channel < block; ++channel) {
                                const auto col = column + channel;
                                const auto byte = std::to_integer<std::uint8_t>(source[(base + col) / (nvfp4 ? 2 : 1)]);
                                dst_row[col] = nvfp4 ? E2M1[col % 2 ? byte >> 4 : byte & 15] * eff_scale
                                                     : decoded[byte] * eff_scale;
                            }
                        }
                    }
                    const auto first_row = expert * static_cast<std::size_t>(rows);
                    ynn::vq_pack_row_block_f32(dim, static_cast<std::size_t>(rows), static_cast<std::size_t>(width),
                                               r_begin, r_end, f32_slice.data(),
                                               dst_vals.data() + first_row * static_cast<std::size_t>(row_codes),
                                               dst_scales.data() + first_row * static_cast<std::size_t>(n_groups),
                                               dst_global.data() + first_row);
                }
            }));
        return BlockScaledWeight{format,
                                 std::move(out_values),
                                 std::move(out_scales),
                                 std::move(out_global),
                                 group,
                                 require(vq_default_codebook(format))};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_vq_weight(const tensor::Tensor& weight, BlockScaledFormat format) -> Result<BlockScaledWeight> {
    using tensor::DType;
    using tensor::Tensor;
    try {
        const std::int32_t dim = vq_dim(format);
        if (!dim) throw Failure({ErrorCode::INVALID_ARGUMENT, "pack_vq_weight requires VQ3D or VQ4D format"});
        if (!weight.defined() || (weight.dimensions() != 2 && weight.dimensions() != 3) || !weight.is_contiguous() ||
            !weight.is_host_accessible() ||
            (weight.dtype() != DType::F32 && weight.dtype() != DType::BF16 && weight.dtype() != DType::F16))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "VQ packing requires contiguous host F16/BF16/F32 weights"});
        const bool is_3d = weight.dimensions() == 3;
        const auto experts = is_3d ? static_cast<std::int64_t>(weight.size(0)) : std::int64_t{1};
        const auto rows = static_cast<std::int64_t>(weight.size(is_3d ? 1 : 0));
        const auto cols = static_cast<std::int64_t>(weight.size(is_3d ? 2 : 1));
        if (!experts || !rows || !cols)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "VQ packing requires nonempty weight dimensions"});

        const auto group = static_cast<std::int32_t>(ynn::vq_group_size(dim));
        const auto k_pad = static_cast<std::int64_t>(ynn::vq_padded_cols(dim, static_cast<std::size_t>(cols)));
        const auto n_groups = k_pad / group;
        const auto row_codes = k_pad / dim;
        const auto shape = [&](std::int64_t width) {
            return is_3d ? std::vector<std::int64_t>{experts, rows, width} : std::vector<std::int64_t>{rows, width};
        };
        auto values = require(Tensor::empty(shape(row_codes), DType::U8));
        auto scales = require(Tensor::empty(shape(n_groups), DType::U8));
        auto global = require(is_3d ? Tensor::empty({experts, rows}, DType::F32) : Tensor::empty({rows}, DType::F32));

        const auto src_bytes = require(weight.host_bytes());
        const auto dst_vals = require(values.data<std::uint8_t>());
        const auto dst_scales = require(scales.data<std::uint8_t>());
        const auto dst_global = require(global.data<float>());
        const auto row_chunk = static_cast<std::size_t>(rows % 64 == 0 ? 64 : 32);
        const auto chunks_per_expert = (static_cast<std::size_t>(rows) + row_chunk - 1) / row_chunk;
        require(runtime::ynn::parallel_ranges(
            static_cast<std::size_t>(experts) * chunks_per_expert, 1, [&](std::size_t c_begin, std::size_t c_end) {
                std::vector<float> f32_slice;
                for (std::size_t c = c_begin; c < c_end; ++c) {
                    const auto expert = c / chunks_per_expert;
                    const auto r_begin = (c % chunks_per_expert) * row_chunk;
                    const auto r_end = std::min(static_cast<std::size_t>(rows), r_begin + row_chunk);
                    const auto first_row = expert * static_cast<std::size_t>(rows);
                    const auto elem_offset = (first_row + r_begin) * static_cast<std::size_t>(cols);
                    const auto count = (r_end - r_begin) * static_cast<std::size_t>(cols);
                    const float* f32_ptr = nullptr;
                    if (weight.dtype() == DType::F32) {
                        f32_ptr = reinterpret_cast<const float*>(src_bytes.data()) + elem_offset;
                    } else {
                        f32_slice.resize(count);
                        const auto* raw16 = reinterpret_cast<const std::uint16_t*>(src_bytes.data()) + elem_offset;
                        for (std::size_t i = 0; i < count; ++i)
                            f32_slice[i] = weight.dtype() == DType::BF16
                                               ? std::bit_cast<float>(static_cast<std::uint32_t>(raw16[i]) << 16)
                                               : checkpoint::ggml::detail::fp16_to_fp32(raw16[i]);
                        f32_ptr = f32_slice.data();
                    }
                    ynn::vq_pack_row_block_f32(dim, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                                               r_begin, r_end, f32_ptr,
                                               dst_vals.data() + first_row * static_cast<std::size_t>(row_codes),
                                               dst_scales.data() + first_row * static_cast<std::size_t>(n_groups),
                                               dst_global.data() + first_row);
                }
            }));
        return BlockScaledWeight{format,
                                 std::move(values),
                                 std::move(scales),
                                 std::move(global),
                                 group,
                                 require(vq_default_codebook(format))};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_vq_experts_tiled(const BlockScaledWeight& weight, bool gated) -> Result<BlockScaledWeight> {
    using tensor::DType;
    using tensor::Tensor;
    try {
        const auto is_cpu_tensor = [](const Tensor& t) {
            return t.defined() && t.is_contiguous() && t.is_host_accessible() &&
                   t.device().kind == tensor::DeviceKind::CPU;
        };
        if (weight.format != BlockScaledFormat::VQ3D && weight.format != BlockScaledFormat::VQ4D)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "pack_vq_experts_tiled requires VQ3D or VQ4D format"});
        if (!is_cpu_tensor(weight.values) || !is_cpu_tensor(weight.scales) || !is_cpu_tensor(weight.global) ||
            weight.values.dtype() != DType::U8 || weight.scales.dtype() != DType::U8 ||
            weight.global.dtype() != DType::F32 || weight.values.dimensions() != 3 || weight.scales.dimensions() != 3 ||
            weight.global.dimensions() != 2)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "pack_vq_experts_tiled requires contiguous host VQ tensors"});
        const auto experts = static_cast<std::int64_t>(weight.values.size(0));
        const auto rows = static_cast<std::int64_t>(weight.values.size(1));
        const auto n_groups = static_cast<std::int64_t>(weight.scales.size(2));
        if (experts <= 0 || rows <= 0 || n_groups <= 0 || rows % 64 != 0 || (gated && (rows / 2) % 64 != 0) ||
            static_cast<std::int64_t>(weight.values.size(2)) != n_groups * 16 ||
            static_cast<std::int64_t>(weight.scales.size(0)) != experts ||
            static_cast<std::int64_t>(weight.scales.size(1)) != rows ||
            static_cast<std::int64_t>(weight.global.size(0)) != experts ||
            static_cast<std::int64_t>(weight.global.size(1)) != rows)
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid VQ expert dimensions for 64-row tiling"});

        const auto blocks = static_cast<std::int64_t>(rows / 64);
        auto out_values = require(Tensor::empty({experts, blocks, n_groups, 1024}, DType::U8));
        auto out_scales = require(Tensor::empty({experts, blocks, n_groups, 64}, DType::U8));
        auto out_global = require(Tensor::empty({experts, rows}, DType::F32));

        const auto src_values = require(weight.values.data<std::uint8_t>());
        const auto src_scales = require(weight.scales.data<std::uint8_t>());
        const auto src_global = require(weight.global.data<float>());
        const auto dst_values = require(out_values.data<std::uint8_t>());
        const auto dst_scales = require(out_scales.data<std::uint8_t>());
        const auto dst_global = require(out_global.data<float>());

        const auto row_codes = n_groups * 16;
        const auto total_blocks = static_cast<std::size_t>(experts * blocks);
        require(runtime::ynn::parallel_ranges(total_blocks, 1, [&](std::size_t b_begin, std::size_t b_end) {
            for (std::size_t item = b_begin; item < b_end; ++item) {
                const auto expert = static_cast<std::int64_t>(item) / blocks;
                const auto blk = static_cast<std::int64_t>(item) % blocks;
                const auto pair_b = blk / 2;
                const auto src_row_base = gated ? ((blk & 1) == 0 ? pair_b * 64 : (rows / 2) + pair_b * 64) : blk * 64;
                auto* out_val_blk = dst_values.data() + item * static_cast<std::size_t>(n_groups * 1024);
                auto* out_scl_blk = dst_scales.data() + item * static_cast<std::size_t>(n_groups * 64);
                auto* out_glb_blk = dst_global.data() + static_cast<std::size_t>(expert * rows + blk * 64);
                for (std::int64_t r = 0; r < 64; ++r) {
                    const auto src_row = src_row_base + r;
                    const auto src_idx = static_cast<std::size_t>(expert * rows + src_row);
                    out_glb_blk[r] = src_global[src_idx];
                    const auto* sv = src_values.data() + src_idx * static_cast<std::size_t>(row_codes);
                    const auto* ss = src_scales.data() + src_idx * static_cast<std::size_t>(n_groups);
                    for (std::int64_t g = 0; g < n_groups; ++g) {
                        std::memcpy(out_val_blk + static_cast<std::size_t>(g * 1024 + r * 16), sv + g * 16, 16);
                        out_scl_blk[g * 64 + r] = ss[g];
                    }
                }
            }
        }));

        const std::int32_t group_size =
            weight.group_size ? weight.group_size : (weight.format == BlockScaledFormat::VQ3D ? 48 : 64);
        return BlockScaledWeight{weight.format, std::move(out_values), std::move(out_scales), std::move(out_global),
                                 group_size,    weight.codebook};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}
} // namespace kidi::ops