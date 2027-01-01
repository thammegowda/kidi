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

auto decode_e4m3(std::uint8_t byte) -> float {
    const int exponent = (byte >> 3) & 15, mantissa = byte & 7;
    if (exponent == 15 && mantissa == 7) return std::numeric_limits<float>::quiet_NaN();
    const auto value = exponent ? std::ldexp(1.F + mantissa / 8.F, exponent - 7) : mantissa / 512.F;
    return byte & 128 ? -value : value;
}

auto weight_value(const std::byte* source, tensor::DType dtype, std::size_t index) -> float {
    if (dtype == tensor::DType::F32) return reinterpret_cast<const float*>(source)[index];
    if (dtype == tensor::DType::E4M3) return decode_e4m3(std::to_integer<std::uint8_t>(source[index]));
    const auto raw = reinterpret_cast<const std::uint16_t*>(source)[index];
    return dtype == tensor::DType::BF16 ? std::bit_cast<float>(static_cast<std::uint32_t>(raw) << 16)
                                        : checkpoint::ggml::detail::fp16_to_fp32(raw);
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

auto pack_code(std::span<std::uint8_t> packed, std::size_t position, std::int32_t bits, int code) -> void {
    const auto per_byte = static_cast<std::size_t>(8 / bits);
    packed[position / per_byte] |=
        static_cast<std::uint8_t>((code & ((1 << bits) - 1)) << ((position % per_byte) * bits));
}

struct AffineRange {
    float scale = 0.F;
    int zero = 0;
};

auto affine_code(float value, AffineRange range) -> int {
    return static_cast<int>(std::clamp(std::round(value / range.scale + static_cast<float>(range.zero)), 0.F, 15.F));
}

/// MSE-best clipped range of one group; its scale is 0 when every value is 0. A nonzero `unit` rounds each candidate
/// scale up to a U8 multiple of it.
auto affine_range(std::span<const float> group, float unit) -> AffineRange {
    const auto [low, high] = std::ranges::minmax(group);
    const float minimum = std::min(low, 0.F), maximum = std::max(high, 0.F);
    float best_error = std::numeric_limits<float>::infinity();
    AffineRange best;
    for (const auto fraction : MSE_FRACS) {
        AffineRange range{(maximum * fraction - minimum * fraction) / 15.F};
        if (range.scale <= 0.F) continue;
        if (unit > 0.F) range.scale = std::clamp(std::ceil(range.scale / unit), 1.F, 255.F) * unit;
        range.zero = static_cast<int>(std::clamp(std::round(-minimum * fraction / range.scale), 0.F, 15.F));
        float error = 0.F;
        for (const auto value : group) {
            const auto difference = value - static_cast<float>(affine_code(value, range) - range.zero) * range.scale;
            error += difference * difference;
        }
        if (error < best_error) {
            best_error = error;
            best = range;
        }
    }
    return best;
}

struct ExpertSource {
    std::int64_t experts = 0, rows = 0, width = 0, block = 0;
    bool nvfp4, interleaved;
    std::span<const std::byte> source, blocks;
    std::span<const float> globals;
    std::array<float, 256> decoded{}, block_scales{};

    ExpertSource(const tensor::Tensor& values, const tensor::Tensor& scales, const tensor::Tensor& global,
                 bool interleaved)
        : nvfp4(values.dtype() == tensor::DType::U8), interleaved(interleaved) {
        using tensor::DType;
        if (values.dimensions() != 3 || scales.dimensions() != 3 || !values.is_contiguous() ||
            !scales.is_contiguous() || (!nvfp4 && values.dtype() != DType::E4M3) || !values.size(0) ||
            !values.size(1) || !values.size(2) || scales.size(0) != values.size(0) ||
            scales.size(1) != values.size(1) ||
            (scales.dtype() != DType::U8 && !(nvfp4 && scales.dtype() == DType::E4M3)) ||
            (interleaved && values.size(1) % 2))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid expert weight format or dimensions"});
        experts = static_cast<std::int64_t>(values.size(0));
        rows = static_cast<std::int64_t>(values.size(1));
        width = static_cast<std::int64_t>(values.size(2)) * (nvfp4 ? 2 : 1);
        block = nvfp4 ? 16 : 32;
        if (width > INT32_MAX || width % block || scales.size(2) != static_cast<std::size_t>(width / block) ||
            (nvfp4 && (!global.defined() || global.dtype() != DType::F32 || global.dimensions() != 1 ||
                       global.numel() != values.size(0))) ||
            (!nvfp4 && global.defined()))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid expert block scales or global scales"});
        source = require(values.host_bytes());
        blocks = require(scales.host_bytes());
        if (nvfp4) {
            globals = require(global.data<float>());
            if (std::ranges::any_of(globals, [](float value) { return !std::isfinite(value); }))
                throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite expert global scale"});
        }
        for (std::size_t byte = 0; byte < decoded.size(); ++byte) {
            decoded[byte] = decode_e4m3(static_cast<std::uint8_t>(byte));
            block_scales[byte] = nvfp4 ? decoded[byte]
                                       : (byte == 255 ? std::numeric_limits<float>::quiet_NaN()
                                                      : std::ldexp(1.F, static_cast<int>(byte) - 127));
        }
    }

    auto row(std::int64_t expert, std::int64_t index, std::span<float> destination) const -> void {
        const auto source_row = interleaved ? (index % (rows / 2)) * 2 + index / (rows / 2) : index;
        const auto base = (expert * rows + source_row) * width;
        for (std::int64_t column = 0; column < width; column += block) {
            const auto scale = block_scales[std::to_integer<std::uint8_t>(blocks[(base + column) / block])];
            const auto effective = nvfp4 ? scale * globals[expert] : scale;
            for (std::int64_t channel = 0; channel < block; ++channel) {
                const auto c = column + channel;
                const auto byte = std::to_integer<std::uint8_t>(source[(base + c) / (nvfp4 ? 2 : 1)]);
                destination[c] = nvfp4 ? E2M1[c % 2 ? byte >> 4 : byte & 15] * effective : decoded[byte] * effective;
            }
        }
    }
};

template <typename Callback>
auto for_vq_chunks(std::size_t experts, std::size_t rows, Callback callback) -> void {
    const auto row_chunk = rows % 64 == 0 ? 64U : 32U;
    const auto chunks_per_expert = (rows + row_chunk - 1) / row_chunk;
    require(runtime::ynn::parallel_ranges(experts * chunks_per_expert, 1, [&](std::size_t begin, std::size_t end) {
        std::vector<float> slice;
        for (auto chunk = begin; chunk < end; ++chunk) {
            const auto first = (chunk % chunks_per_expert) * row_chunk;
            callback(chunk / chunks_per_expert, first, std::min(rows, first + row_chunk), slice);
        }
    }));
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
        auto scales = require(tensor::Tensor::empty({rows, groups}, tensor::DType::U8));
        auto zeros = require(tensor::Tensor::empty({rows, groups}, tensor::DType::U8));
        auto global = require(tensor::Tensor::empty({rows, 1}, tensor::DType::F32));
        const auto source = require(std::as_const(weight).host_bytes());
        auto codes = require(values.data<std::uint8_t>());
        auto steps = require(scales.data<std::uint8_t>());
        auto points = require(zeros.data<std::uint8_t>());
        auto factors = require(global.data<float>());
        require(runtime::ynn::parallel_ranges(rows, 8, [&](std::size_t first, std::size_t last) {
            std::vector<float> data(static_cast<std::size_t>(width));
            std::vector<AffineRange> ranges(static_cast<std::size_t>(groups));
            for (auto row = first; row < last; ++row) {
                for (std::int64_t column = 0; column < width; ++column) {
                    data[column] = weight_value(source.data(), weight.dtype(), row * width + column);
                    if (!std::isfinite(data[column]))
                        throw Failure({ErrorCode::INVALID_ARGUMENT, "non-finite INT4 weight"});
                }
                const auto group = [&](std::int64_t g) {
                    return std::span<const float>(data).subspan(g * group_size, group_size);
                };
                float peak = 0.F;
                for (std::int64_t g = 0; g < groups; ++g) {
                    ranges[g] = affine_range(group(g), 0.F);
                    peak = std::max(peak, ranges[g].scale);
                }
                if (peak / 255.F < std::numeric_limits<float>::min()) {
                    peak = 1.F;
                    std::ranges::fill(ranges, AffineRange{peak, 0});
                }
                const float unit = peak / 255.F;
                factors[row] = unit;
                for (std::int64_t g = 0; g < groups; ++g) {
                    float code = 255.F;
                    if (ranges[g].scale != peak) {
                        ranges[g] = affine_range(group(g), unit);
                        code = std::max(1.F, std::round(ranges[g].scale / unit));
                    }
                    ranges[g].scale = code * unit;
                    steps[row * groups + g] = static_cast<std::uint8_t>(code);
                    points[row * groups + g] = static_cast<std::uint8_t>(ranges[g].zero);
                    for (std::int64_t column = g * group_size; column < (g + 1) * group_size; ++column)
                        pack_code(codes, row * width + column, 4, affine_code(data[column], ranges[g]) ^ 8);
                }
            }
        }));
        return PackedWeight{std::move(values), std::move(scales), std::move(zeros), 4, group_size, std::move(global)};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto expand_affine_scales(const tensor::Tensor& scales, const tensor::Tensor& zeros, const tensor::Tensor& global)
    -> Result<std::pair<tensor::Tensor, tensor::Tensor>> {
    using tensor::DType;
    try {
        if (scales.dtype() != DType::U8 || zeros.dtype() != DType::U8 || global.dtype() != DType::F32 ||
            scales.dimensions() != 2 || !std::ranges::equal(scales.shape(), zeros.shape()) ||
            global.numel() != scales.size(0))
            throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid affine INT4 scales"});
        const auto steps = require(scales.copy_to_host()), points = require(zeros.copy_to_host());
        const auto factor_bytes = require(global.copy_to_host());
        const auto* factors = reinterpret_cast<const float*>(factor_bytes.data());
        const std::vector<std::int64_t> shape(scales.shape().begin(), scales.shape().end());
        auto wide_scales = require(tensor::Tensor::empty(shape, DType::F32));
        auto offsets = require(tensor::Tensor::empty(shape, DType::F32));
        auto scale_values = require(wide_scales.data<float>()), offset_values = require(offsets.data<float>());
        const auto groups = scales.size(1);
        for (std::size_t index = 0; index < scale_values.size(); ++index) {
            scale_values[index] = std::to_integer<int>(steps[index]) * factors[index / groups];
            offset_values[index] = static_cast<float>(8 - std::to_integer<int>(points[index])) * scale_values[index];
        }
        return std::pair{std::move(wide_scales), std::move(offsets)};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto nvfp4_global_scale(const tensor::Tensor& weight) -> Result<float> {
    try {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.is_host_accessible() ||
            !weight.numel())
            throw Failure({ErrorCode::INVALID_ARGUMENT, "NVFP4 global scale requires a host matrix"});
        if (weight.dtype() != tensor::DType::E4M3) (void)pack_storage(weight.dtype());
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
        if (weight.dtype() != tensor::DType::E4M3) (void)pack_storage(weight.dtype());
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

auto widen_nvfp4(std::span<const BlockScaledWeight> segments) -> Result<PackedWeight> {
    using tensor::DType;
    using tensor::Tensor;
    try {
        std::int64_t rows = 0;
        for (const auto& segment : segments) {
            if (segment.format != BlockScaledFormat::NVFP4 || segment.values.dtype() != DType::U8 ||
                segment.scales.dtype() != DType::E4M3 || segment.values.dimensions() != 2 ||
                segment.scales.dimensions() != 2 || segment.values.size(1) != segments.front().values.size(1) ||
                segment.values.size(0) != segment.scales.size(0) ||
                segment.values.size(1) != segment.scales.size(1) * 8 || segment.global.numel() != 1)
                throw Failure({ErrorCode::INVALID_ARGUMENT, "invalid NVFP4 segment"});
            rows += static_cast<std::int64_t>(segment.values.size(0));
        }
        if (!rows) throw Failure({ErrorCode::INVALID_ARGUMENT, "NVFP4 widening requires weights"});
        const auto groups = static_cast<std::int64_t>(segments.front().scales.size(1)), width = groups * 16;
        auto values = require(Tensor::empty({rows, width}, DType::U8));
        auto scales = require(Tensor::empty({rows, groups}, DType::F32));
        auto* codes = require(values.data<std::uint8_t>()).data();
        auto* steps = require(scales.data<float>()).data();
        for (const auto& segment : segments) {
            const auto source = require(segment.values.host_bytes()), blocks = require(segment.scales.host_bytes());
            const auto global = require(segment.global.data<float>()).front();
            const auto count = segment.values.size(0);
            require(runtime::ynn::parallel_ranges(count, 32, [&](std::size_t first, std::size_t last) {
                for (auto index = first * groups; index < last * groups; ++index)
                    steps[index] = decode_e4m3(std::to_integer<std::uint8_t>(blocks[index])) * global * 0.5F;
                for (auto index = first * width; index < last * width; ++index) {
                    const auto code = std::to_integer<int>(source[index / 2]) >> (index % 2 * 4) & 15;
                    codes[index] = static_cast<std::uint8_t>(static_cast<std::int8_t>(2.F * E2M1[code]));
                }
            }));
            codes += count * width;
            steps += count * groups;
        }
        return PackedWeight{std::move(values), std::move(scales), {}, 8, 16};
    } catch (const Failure& error) {
        return std::unexpected(error.error());
    }
}

auto pack_expert_weights(const tensor::Tensor& values, const tensor::Tensor& scales, const tensor::Tensor& global,
                         bool interleaved) -> Result<PackedWeight> {
    using tensor::DType;
    using tensor::Tensor;
    try {
        const ExpertSource source(values, scales, global, interleaved);
        const auto experts = source.experts, rows = source.rows, width = source.width;
        auto packed = require(Tensor::empty({experts, rows, width}, DType::U8));
        auto row_scales = require(Tensor::empty({experts, rows, 1}, DType::F32));
        const auto target = require(packed.data<std::uint8_t>());
        const auto steps = require(row_scales.data<float>());
        require(runtime::ynn::parallel_ranges(experts * rows, 32, [&](std::size_t begin, std::size_t end) {
            std::vector<float> expanded(static_cast<std::size_t>(width));
            for (auto item = begin; item < end; ++item) {
                const auto expert = item / rows;
                source.row(expert, item % rows, expanded);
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
                            pack_code(packed, offset, bits, quantize(value, scale));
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
        const ExpertSource source(values, scales, global, interleaved);
        const auto experts = source.experts, rows = source.rows, width = source.width;

        const auto group = static_cast<std::int32_t>(ynn::vq_group_size(dim));
        const auto k_pad = static_cast<std::int64_t>(ynn::vq_padded_cols(dim, static_cast<std::size_t>(width)));
        const auto n_groups = k_pad / group;
        const auto row_codes = k_pad / dim;
        auto out_values = require(Tensor::empty({experts, rows, row_codes}, DType::U8));
        auto out_scales = require(Tensor::empty({experts, rows, n_groups}, DType::U8));
        auto out_global = require(Tensor::empty({experts, rows}, DType::F32));

        const auto dst_vals = require(out_values.data<std::uint8_t>());
        const auto dst_scales = require(out_scales.data<std::uint8_t>());
        const auto dst_global = require(out_global.data<float>());

        // Decode chunks to F32 and pack them directly, without expanding the whole bank.
        for_vq_chunks(experts, rows, [&](std::size_t expert, std::size_t begin, std::size_t end, auto& slice) {
            slice.resize((end - begin) * static_cast<std::size_t>(width));
            for (std::size_t row = 0; row < end - begin; ++row)
                source.row(expert, begin + row, std::span(slice).subspan(row * static_cast<std::size_t>(width), width));
            const auto first_row = expert * static_cast<std::size_t>(rows);
            ynn::vq_pack_row_block_f32(dim, static_cast<std::size_t>(rows), static_cast<std::size_t>(width), begin, end,
                                       slice.data(), dst_vals.data() + first_row * static_cast<std::size_t>(row_codes),
                                       dst_scales.data() + first_row * static_cast<std::size_t>(n_groups),
                                       dst_global.data() + first_row);
        });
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
        for_vq_chunks(experts, rows, [&](std::size_t expert, std::size_t begin, std::size_t end, auto& slice) {
            const auto first_row = expert * static_cast<std::size_t>(rows);
            const auto elem_offset = (first_row + begin) * static_cast<std::size_t>(cols);
            const auto count = (end - begin) * static_cast<std::size_t>(cols);
            const float* data = nullptr;
            if (weight.dtype() == DType::F32) {
                data = reinterpret_cast<const float*>(src_bytes.data()) + elem_offset;
            } else {
                slice.resize(count);
                const auto* raw16 = reinterpret_cast<const std::uint16_t*>(src_bytes.data()) + elem_offset;
                for (std::size_t i = 0; i < count; ++i)
                    slice[i] = weight.dtype() == DType::BF16
                                   ? std::bit_cast<float>(static_cast<std::uint32_t>(raw16[i]) << 16)
                                   : checkpoint::ggml::detail::fp16_to_fp32(raw16[i]);
                data = slice.data();
            }
            ynn::vq_pack_row_block_f32(dim, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), begin, end,
                                       data, dst_vals.data() + first_row * static_cast<std::size_t>(row_codes),
                                       dst_scales.data() + first_row * static_cast<std::size_t>(n_groups),
                                       dst_global.data() + first_row);
        });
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