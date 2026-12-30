#include "kidi/checkpoint/quantization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <utility>

#include <nlohmann/json.hpp>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "kidi/log/log.h"
#include "kidi/ops/context.h"
#if defined(KIDI_HAS_CUDA)
#include "cuda/runtime.h"
#endif

namespace kidi::checkpoint {
namespace {
using ops::require;
using tensor::DType;
using tensor::Tensor;

auto base_name(std::string_view weight) -> std::string {
    constexpr std::string_view suffix = ".weight";
    if (!weight.ends_with(suffix))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "quantized checkpoint target must end in .weight"});
    return std::string(weight.substr(0, weight.size() - suffix.size()));
}

auto packed_shape(const Weights& weights, const std::string& base) -> std::vector<std::int64_t>;

auto packed_format(const Weights& weights, const std::string& base) -> std::optional<ops::WeightFormat> {
    if (!weights.contains(base + ".weight_packed")) return std::nullopt;
    const auto packed = require(weights.tensor(base + ".weight_packed"));
    if (packed.dtype() == DType::U8) return ops::WeightFormat::NVFP4;
    if (packed.dtype() == DType::I32) {
        if (weights.contains(base + ".weight_zero_point")) return ops::WeightFormat::Q4_ASYM;
        if (weights.contains(base + ".weight_shape")) {
            const auto shape = packed_shape(weights, base);
            if (shape[1] % 4 == 0 && packed.dimensions() == 2 &&
                packed.size(1) == static_cast<std::size_t>(shape[1] / 4))
                return ops::WeightFormat::Q8;
            return std::nullopt;
        }
        return std::nullopt;
    }
    throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "unsupported packed checkpoint dtype: " + base});
}

auto packed_shape(const Weights& weights, const std::string& base) -> std::vector<std::int64_t> {
    auto shape = require(weights.tensor(base + ".weight_shape"));
    if (shape.dtype() != DType::I64 || shape.numel() != 2)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed weight shape: " + base});
    const auto bytes = require(shape.copy_to_host());
    std::array<std::int64_t, 2> values{};
    std::memcpy(values.data(), bytes.data(), bytes.size());
    if (values[0] <= 0 || values[1] <= 0)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed weight geometry: " + base});
    return {values[0], values[1]};
}

auto packed_scales(const Weights& weights, const std::string& base, std::int64_t rows) -> Tensor {
    auto scales = require(weights.tensor(base + ".weight_scale"));
    if (scales.dtype() != DType::F32 || scales.dimensions() < 1 || scales.dimensions() > 2 ||
        scales.size(0) != static_cast<std::size_t>(rows) || (scales.dimensions() == 2 && scales.size(1) != 1))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed INT8 weight scales: " + base});
    return scales.dimensions() == 1 ? require(scales.reshape({rows, 1})) : scales;
}

auto offset_bytes(std::span<const std::byte> source, std::span<std::byte> destination) -> void {
    if (source.size() != destination.size() || source.size() % 4)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed INT8 byte range"});
    std::size_t index = 0;
#if defined(__SSE2__)
    const auto mask = _mm_set1_epi8(static_cast<char>(0x80));
    for (; index + 16 <= source.size(); index += 16) {
        const auto value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(source.data() + index));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(destination.data() + index), _mm_xor_si128(value, mask));
    }
#endif
    for (; index < source.size(); index += 4) {
        std::uint32_t value;
        std::memcpy(&value, source.data() + index, sizeof(value));
        value ^= 0x80808080U;
        std::memcpy(destination.data() + index, &value, sizeof(value));
    }
}

auto pack_checkpoint_rows(ops::Context& context, const Tensor& raw, std::int64_t chunk) -> std::pair<Tensor, Tensor> {
    const auto rows = static_cast<std::int64_t>(raw.size(0)), width = static_cast<std::int64_t>(raw.size(1));
    if (width > std::numeric_limits<std::int32_t>::max())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "INT8 checkpoint projection is too wide"});
    auto packed = require(Tensor::empty({rows, width / 4}, DType::I32));
    auto scales = require(Tensor::empty({rows, 1}, DType::F32));
    auto output = require(packed.host_bytes());
    auto factors = require(scales.data<float>());
    for (std::int64_t start = 0; start < rows; start += chunk) {
        const auto length = std::min(chunk, rows - start);
        auto part = context.pack_weight_format(require(raw.narrow(0, start, length)), ops::WeightFormat::Q8)
                        .packed.value();
        const auto codes = require(part.values.copy_to_host());
        const auto steps = require(part.scales.copy_to_host());
        offset_bytes(codes, output.subspan(static_cast<std::size_t>(start * width), codes.size()));
        std::memcpy(factors.data() + start, steps.data(), steps.size());
    }
    return {std::move(packed), std::move(scales)};
}

auto pack_asymmetric_checkpoint_rows(ops::Context& context, const Tensor& raw, std::int64_t chunk, std::int32_t group)
    -> std::tuple<Tensor, Tensor, Tensor> {
    const auto rows = static_cast<std::int64_t>(raw.size(0)), width = static_cast<std::int64_t>(raw.size(1));
    const auto groups = width / group;
    auto packed = require(Tensor::zeros({rows, (width + 7) / 8}, DType::I32));
    auto scales = require(Tensor::empty({rows, groups}, DType::F32));
    auto zeros = require(Tensor::zeros({(rows + 7) / 8, groups}, DType::I32));
    auto output = require(packed.host_bytes());
    auto factors = require(scales.host_bytes());
    auto points = require(zeros.host_bytes());
    for (std::int64_t start = 0; start < rows; start += chunk) {
        const auto length = std::min(chunk, rows - start);
        auto part = context.pack_weight_format(require(raw.narrow(0, start, length)),
                                               ops::WeightFormat::Q4_ASYM, group).packed.value();
        const auto codes = require(part.values.copy_to_host());
        const auto steps = require(part.scales.copy_to_host());
        const auto zp = require(part.zeros.copy_to_host());
        const auto* source = reinterpret_cast<const std::uint8_t*>(codes.data());
        auto* destination = reinterpret_cast<std::uint32_t*>(output.data() + start * ((width + 7) / 8) * 4);
        for (std::size_t index = 0; index < codes.size(); ++index) {
            const auto byte = static_cast<std::uint8_t>(source[index] ^ 0x88U);
            destination[index / 4] |= static_cast<std::uint32_t>(byte) << ((index % 4) * 8);
        }
        std::memcpy(factors.data() + start * groups * sizeof(float), steps.data(), steps.size());
        const auto* zero_values = reinterpret_cast<const float*>(zp.data());
        const auto* scale_values = reinterpret_cast<const float*>(steps.data());
        auto* packed_zeros = reinterpret_cast<std::uint32_t*>(points.data());
        for (std::int64_t row = 0; row < length; ++row)
            for (std::int64_t g = 0; g < groups; ++g) {
                const auto position = start + row;
                const auto zero = static_cast<std::uint32_t>(
                    std::round(8.F - zero_values[row * groups + g] / scale_values[row * groups + g]));
                packed_zeros[(position / 8) * groups + g] |= zero << ((position % 8) * 4);
            }
    }
    return {std::move(packed), std::move(scales), std::move(zeros)};
}

auto pack_nvfp4_checkpoint_rows(ops::Context& context, const Tensor& raw, std::int64_t chunk) -> ops::BlockScaledWeight {
    const auto rows = static_cast<std::int64_t>(raw.size(0)), width = static_cast<std::int64_t>(raw.size(1));
    const auto global = require(ops::nvfp4_global_scale(raw));
    auto values = require(Tensor::empty({rows, width / 2}, DType::U8));
    auto scales = require(Tensor::empty({rows, width / 16}, DType::E4M3));
    auto output = require(values.host_bytes());
    auto factors = require(scales.host_bytes());
    for (std::int64_t start = 0; start < rows; start += chunk) {
        const auto length = std::min(chunk, rows - start);
        auto part = context.pack_weight_format(require(raw.narrow(0, start, length)),
                                               ops::WeightFormat::NVFP4, 16, global).block.value();
        const auto codes = require(part.values.copy_to_host());
        const auto steps = require(part.scales.copy_to_host());
        std::memcpy(output.data() + start * (width / 2), codes.data(), codes.size());
        std::memcpy(factors.data() + start * (width / 16), steps.data(), steps.size());
    }
    return {ops::BlockScaledFormat::NVFP4, std::move(values), std::move(scales),
            require(Tensor::from_host({}, std::span<const float>(&global, 1))), 16};
}

auto temporary_directory(const std::filesystem::path& parent) -> std::filesystem::path {
    std::random_device random;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const auto path = parent / (".kidi-export-" + std::to_string(random()));
        if (std::filesystem::create_directory(path)) return path;
    }
    throw ops::Failure({ErrorCode::IO, "cannot create checkpoint export staging directory"});
}

auto shard_name(std::size_t shard) -> std::string {
    const auto number = std::to_string(shard);
    return "model-" + std::string(number.size() < 5 ? 5 - number.size() : 0, '0') + number + ".safetensors";
}

auto write_staged(const std::filesystem::path& path, const std::string& text) -> void {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << text;
    stream.close();
    if (!stream) throw ops::Failure({ErrorCode::IO, "cannot write staged checkpoint file: " + path.string()});
}

auto publish(const std::filesystem::path& temporary, const std::filesystem::path& destination, bool force) -> void {
    if (!std::filesystem::exists(destination)) {
        std::filesystem::rename(temporary, destination);
        return;
    }
    if (!force || !std::filesystem::is_directory(destination))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "export destination exists; use --force to replace it"});
    const auto backup = temporary.string() + "-old";
    std::filesystem::rename(destination, backup);
    try {
        std::filesystem::rename(temporary, destination);
    } catch (...) {
        std::filesystem::rename(backup, destination);
        throw;
    }
    std::filesystem::remove_all(backup);
}

} // namespace

auto is_packed_weight(const Weights& weights, std::string_view weight) -> bool {
    return weight.ends_with(".weight") && weights.contains(base_name(weight) + ".weight_packed");
}

auto resolve_weight_name(const Weights& weights, std::string_view weight) -> Result<std::string> {
    if (weights.contains(weight) || is_packed_weight(weights, weight)) return std::string(weight);
    if (weight.starts_with("model.language_model.")) {
        const auto legacy = "model." + std::string(weight.substr(std::string_view("model.language_model.").size()));
        if (weights.contains(legacy) || is_packed_weight(weights, legacy)) return legacy;
    }
    return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "missing checkpoint tensor: " + std::string(weight)});
}

auto packed_weight_format(const Weights& weights, std::string_view weight) -> std::optional<ops::WeightFormat> {
    return weight.ends_with(".weight") ? packed_format(weights, base_name(weight)) : std::nullopt;
}

auto packed_weight_shape(const Weights& weights, std::string_view weight) -> Result<std::vector<std::int64_t>> {
    try {
        auto shape = packed_shape(weights, base_name(weight));
        if (packed_weight_format(weights, weight) == ops::WeightFormat::Q8 && shape[1] % 4)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed INT8 weight width"});
        return shape;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto packed_int8_rows(const Weights& weights, std::string_view weight, std::int64_t start, std::int64_t rows)
    -> Result<ops::PackedWeight> {
    try {
        const auto base = base_name(weight);
        const auto shape = packed_shape(weights, base);
        if (shape[1] % 4 || start < 0 || rows <= 0 || start > shape[0] || rows > shape[0] - start)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "packed INT8 row slice is out of bounds: " + base});
        auto packed = require(weights.tensor(base + ".weight_packed"));
        auto scales = packed_scales(weights, base, shape[0]);
        if (packed.dtype() != DType::I32 || packed.dimensions() != 2 ||
            packed.size(0) != static_cast<std::size_t>(shape[0]) ||
            packed.size(1) != static_cast<std::size_t>(shape[1] / 4))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed INT8 weight: " + base});
        auto chunk = require(packed.narrow(0, start, rows));
        const auto bytes = require(std::as_const(chunk).host_bytes());
        auto values = require(Tensor::empty({rows, shape[1]}, DType::U8));
        auto output = require(values.host_bytes());
        offset_bytes(bytes, output);
        chunk.release_pages(false);
        return ops::PackedWeight{std::move(values), require(scales.narrow(0, start, rows)), {}, 8,
                                 static_cast<std::int32_t>(shape[1])};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto packed_q4_rows(const Weights& weights, std::string_view weight, std::int64_t start, std::int64_t rows,
                    std::int32_t group_size) -> Result<ops::PackedWeight> {
    try {
        const auto base = base_name(weight);
        const auto shape = packed_shape(weights, base);
        if (group_size <= 0 || group_size % 2 || shape[1] % group_size || start < 0 || rows <= 0 ||
            start > shape[0] || rows > shape[0] - start)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid asymmetric INT4 row slice: " + base});
        const auto groups = shape[1] / group_size;
        auto packed = require(weights.tensor(base + ".weight_packed"));
        auto scales = require(weights.tensor(base + ".weight_scale"));
        auto zeros = require(weights.tensor(base + ".weight_zero_point"));
        if (packed.dtype() != DType::I32 || packed.dimensions() != 2 || packed.size(0) != static_cast<std::size_t>(shape[0]) ||
            packed.size(1) != static_cast<std::size_t>((shape[1] + 7) / 8) ||
            scales.dtype() != DType::F32 || scales.dimensions() != 2 ||
            scales.size(0) != static_cast<std::size_t>(shape[0]) || scales.size(1) != static_cast<std::size_t>(groups) ||
            zeros.dtype() != DType::I32 || zeros.dimensions() != 2 ||
            zeros.size(0) != static_cast<std::size_t>((shape[0] + 7) / 8) ||
            zeros.size(1) != static_cast<std::size_t>(groups))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid asymmetric INT4 checkpoint tensors: " + base});
        auto values = require(Tensor::empty({rows, shape[1] / 2}, DType::U8));
        auto points = require(Tensor::empty({rows, groups}, DType::F32));
        const auto source = require(std::as_const(packed).host_bytes());
        const auto zero_source = require(std::as_const(zeros).host_bytes());
        const auto scale_source = require(std::as_const(scales).host_bytes());
        auto destination = require(values.data<std::uint8_t>());
        auto zero_destination = require(points.data<float>());
        const auto* words = reinterpret_cast<const std::uint32_t*>(source.data());
        const auto* zero_words = reinterpret_cast<const std::uint32_t*>(zero_source.data());
        const auto* scale_values = reinterpret_cast<const float*>(scale_source.data());
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t column = 0; column < shape[1] / 2; ++column) {
                const auto position = (start + row) * ((shape[1] + 7) / 8) + column / 4;
                const auto byte = static_cast<std::uint8_t>(words[position] >> ((column % 4) * 8));
                destination[row * (shape[1] / 2) + column] = byte ^ 0x88U;
            }
            for (std::int64_t group = 0; group < groups; ++group) {
                const auto position = ((start + row) / 8) * groups + group;
                const auto zero = (zero_words[position] >> (((start + row) % 8) * 4)) & 15U;
                zero_destination[row * groups + group] =
                    (8.F - static_cast<float>(zero)) * scale_values[(start + row) * groups + group];
            }
        }
        return ops::PackedWeight{std::move(values), require(scales.narrow(0, start, rows)), std::move(points), 4,
                                 group_size};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto packed_q4_group_size(const Weights& weights, std::string_view weight) -> Result<std::int32_t> {
    try {
        const auto base = base_name(weight);
        const auto shape = packed_shape(weights, base);
        auto scales = require(weights.tensor(base + ".weight_scale"));
        if (scales.dimensions() != 2 || !scales.size(1) || shape[1] % scales.size(1))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid asymmetric INT4 group scales: " + base});
        const auto group = shape[1] / static_cast<std::int64_t>(scales.size(1));
        if (group <= 0 || group > INT32_MAX || group % 2)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid asymmetric INT4 group size: " + base});
        return static_cast<std::int32_t>(group);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto nvfp4_weight(const Weights& weights, std::string_view weight, tensor::Device device)
    -> Result<ops::BlockScaledWeight> {
    try {
        const auto base = base_name(weight);
        auto values = require(weights.tensor(base + ".weight_packed", device));
        auto scales = require(weights.tensor(base + ".weight_scale", device));
        auto global = require(weights.tensor(base + ".weight_global_scale", device));
        if (values.dtype() != DType::U8 || values.dimensions() != 2 || !values.size(0) || !values.size(1) ||
            scales.dtype() != DType::E4M3 || scales.dimensions() != 2 || scales.size(0) != values.size(0) ||
            scales.size(1) * 8 != values.size(1) || global.dtype() != DType::F32 || global.numel() != 1)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid NVFP4 checkpoint tensors: " + base});
        return ops::BlockScaledWeight{ops::BlockScaledFormat::NVFP4, std::move(values), std::move(scales),
                                      std::move(global), 16};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto load_packed_linear(ops::Context& context, const Weights& weights, std::span<const std::string> sources,
                        std::int64_t rows, std::int64_t width, ops::WeightFormat format, std::int32_t group)
    -> Result<ops::PackedWeight> {
    try {
        if (format == ops::WeightFormat::NVFP4 || rows <= 0 || width <= 0)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed linear geometry"});
        const bool q8 = format == ops::WeightFormat::Q8;
        if (!q8 && !sources.empty() && packed_weight_format(weights, sources.front()) == ops::WeightFormat::Q4_ASYM)
            group = require(packed_q4_group_size(weights, sources.front()));
        if (!q8 && (group <= 0 || width % group || group % 2))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed linear group"});
        const auto groups = q8 ? 1 : width / group;
        auto values = require(Tensor::empty({rows, q8 ? width : width / 2}, DType::U8, context.device()));
        auto scales = require(Tensor::empty({rows, groups}, DType::F32, context.device()));
        auto zeros = q8 ? Tensor{} : require(Tensor::empty({rows, groups}, DType::F32, context.device()));
        constexpr std::int64_t chunk = 4096;
        std::int64_t offset = 0;
        for (const auto& source : sources) {
            const auto name = require(resolve_weight_name(weights, source));
            const bool packed = is_packed_weight(weights, name);
            auto raw = packed ? Tensor{} : require(weights.tensor(name));
            if (!packed && raw.dimensions() != 2)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "checkpoint projection must be a matrix: " + name});
            const auto shape = packed ? require(packed_weight_shape(weights, name))
                                      : std::vector<std::int64_t>{static_cast<std::int64_t>(raw.size(0)),
                                                                   static_cast<std::int64_t>(raw.size(1))};
            if (offset > rows || shape.size() != 2 || shape[1] != width || shape[0] > rows - offset)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "checkpoint projection geometry mismatch: " + name});
            for (std::int64_t start = 0; start < shape[0]; start += chunk) {
                const auto length = std::min(chunk, shape[0] - start);
                if (packed && q8) {
                    require(copy_packed_int8_rows(weights, name, start, length, values, scales, offset + start, context));
                    continue;
                }
                auto part = packed ? require(packed_q4_rows(weights, name, start, length, group))
                                   : context.pack_weight_format(require(raw.narrow(0, start, length)), format,
                                                                q8 ? static_cast<std::int32_t>(width) : group)
                                         .packed.value();
                context.copy_slice_(values, require(part.values.to(context.device())), 0, offset + start);
                context.copy_slice_(scales, require(part.scales.to(context.device())), 0, offset + start);
                if (!q8) context.copy_slice_(zeros, require(part.zeros.to(context.device())), 0, offset + start);
            }
            offset += shape[0];
            if (!packed) raw.release_pages(false);
        }
        if (offset != rows)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "fused checkpoint projection rows mismatch"});
        return ops::PackedWeight{std::move(values), std::move(scales), std::move(zeros), q8 ? 8 : 4,
                                 q8 ? static_cast<std::int32_t>(width) : group};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto load_block_scaled_linear(ops::Context& context, const Weights& weights, std::span<const std::string> sources)
    -> Result<std::vector<ops::BlockScaledWeight>> {
    try {
        std::vector<ops::BlockScaledWeight> result;
        for (const auto& source : sources) {
            const auto name = require(resolve_weight_name(weights, source));
            if (is_packed_weight(weights, name)) {
                result.push_back(require(nvfp4_weight(weights, name, context.device())));
                continue;
            }
            auto raw = require(weights.tensor(name));
            result.push_back(context.pack_weight_format(raw, ops::WeightFormat::NVFP4).block.value());
            raw.release_pages(false);
        }
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto copy_packed_int8_rows(const Weights& weights, std::string_view weight, std::int64_t start, std::int64_t rows,
                           Tensor& values, Tensor& scales, std::int64_t offset, ops::Context& context) -> Result<void> {
    try {
        const auto base = base_name(weight);
        const auto shape = packed_shape(weights, base);
        if (shape[1] % 4 || start < 0 || rows <= 0 || start > shape[0] || rows > shape[0] - start || offset < 0 ||
            offset > static_cast<std::int64_t>(values.size(0)) ||
            rows > static_cast<std::int64_t>(values.size(0)) - offset ||
            values.size(1) != static_cast<std::size_t>(shape[1]) || values.dtype() != DType::U8 ||
            scales.size(0) != values.size(0) || scales.size(1) != 1 || scales.dtype() != DType::F32 ||
            values.device() != context.device() || scales.device() != context.device())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed INT8 destination: " + base});
        auto packed = require(weights.tensor(base + ".weight_packed"));
        if (packed.dtype() != DType::I32 || packed.dimensions() != 2 ||
            packed.size(0) != static_cast<std::size_t>(shape[0]) ||
            packed.size(1) != static_cast<std::size_t>(shape[1] / 4))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed INT8 weight: " + base});
        auto factors = packed_scales(weights, base, shape[0]);
        auto chunk = require(packed.narrow(0, start, rows));
        auto scale_chunk = require(factors.narrow(0, start, rows));
        const auto bytes = require(std::as_const(chunk).host_bytes());
        const auto scale_bytes = require(std::as_const(scale_chunk).host_bytes());
#if defined(KIDI_HAS_CUDA)
        if (context.device().kind == tensor::DeviceKind::CUDA) {
            const auto address = context.device_address(values);
            if (!address)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA packed INT8 destination has no address"});
            kidi::cuda::copy_offset_int8(reinterpret_cast<void*>(address + offset * shape[1]), bytes.data(),
                                         bytes.size(), context.device().index);
        } else
#endif
        {
            auto decoded = require(Tensor::empty({rows, shape[1]}, DType::U8));
            offset_bytes(bytes, require(decoded.host_bytes()));
            require(values.copy_from_host(require(std::as_const(decoded).host_bytes()),
                                          static_cast<std::size_t>(offset * shape[1])));
        }
        require(scales.copy_from_host(scale_bytes, static_cast<std::size_t>(offset * sizeof(float))));
        chunk.release_pages(false);
        scale_chunk.release_pages(false);
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto export_quantized(const std::filesystem::path& source_input, const std::filesystem::path& destination_input,
                      const Weights& weights, std::span<const std::string> targets, ExportOptions options) -> Result<void> {
    std::filesystem::path temporary;
    try {
        const auto root = std::filesystem::is_directory(source_input) ? source_input : source_input.parent_path();
        const auto source = std::filesystem::absolute(root).lexically_normal();
        const auto destination = std::filesystem::absolute(destination_input).lexically_normal();
        if (targets.empty() || options.rows <= 0 || !options.shard_bytes || destination_input.empty() ||
            (options.format == ops::WeightFormat::Q4_ASYM && (options.group_size <= 0 || options.group_size % 2)) ||
            (std::filesystem::exists(destination) && std::filesystem::equivalent(source, destination)))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid quantized checkpoint export options"});
        const auto parent = destination.parent_path();
        if (parent.empty()) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "export destination needs a parent"});
        std::filesystem::create_directories(parent);
        if (std::filesystem::exists(destination) && !options.force)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "export destination exists; use --force to replace it"});
        temporary = temporary_directory(parent);
        std::set<std::string> selected(targets.begin(), targets.end()), consumed;
        StateDict pending;
        std::map<std::string, std::string> index;
        std::size_t shard = 0, pending_bytes = 0;
        const auto flush = [&] {
            if (pending.empty()) return;
            const auto filename = shard_name(++shard);
            require(Weights::save(temporary / filename, pending));
            for (const auto& [name, value] : pending) {
                index.emplace(name, filename);
                value.release_pages(false);
            }
            log::info("saved {} ({} MiB)", filename, (pending_bytes + (1U << 20) - 1) >> 20);
            pending.clear();
            pending_bytes = 0;
        };
        const auto add = [&](std::string name, Tensor value) {
            if (pending_bytes && pending_bytes + value.nbytes() > options.shard_bytes) flush();
            pending_bytes += value.nbytes();
            pending.emplace(std::move(name), std::move(value));
        };
        ops::Context context(options.device);
        for (const auto& name : selected) {
            const auto base = base_name(name);
            for (const auto& suffix : {".weight", ".weight_packed", ".weight_scale", ".weight_shape",
                                       ".weight_zero_point", ".weight_global_scale"})
                consumed.insert(base + suffix);
            if (const auto existing = packed_format(weights, base)) {
                if (*existing != options.format)
                    throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "cannot re-encode a different packed format: " + name});
                for (const auto& suffix : {".weight_packed", ".weight_scale", ".weight_shape",
                                           ".weight_zero_point", ".weight_global_scale"})
                    if (weights.contains(base + suffix)) add(base + suffix, require(weights.tensor(base + suffix)));
                continue;
            }
            auto raw = require(weights.tensor(name));
            if (raw.dimensions() != 2 || !raw.size(0) || !raw.size(1) ||
                (raw.dtype() != DType::F32 && raw.dtype() != DType::BF16 && raw.dtype() != DType::F16))
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid quantized export weight: " + name});
            const auto width = static_cast<std::int64_t>(raw.size(1));
            const std::array<std::int64_t, 2> shape{static_cast<std::int64_t>(raw.size(0)), width};
            if (options.format == ops::WeightFormat::Q8) {
                if (width % 4) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "INT8 packing requires width divisible by 4"});
                auto [values, scales] = pack_checkpoint_rows(context, raw, options.rows);
                add(base + ".weight_packed", std::move(values));
                add(base + ".weight_scale", std::move(scales));
            } else if (options.format == ops::WeightFormat::Q4_ASYM) {
                if (width % options.group_size)
                    throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "asymmetric INT4 group must divide weight width"});
                auto [values, scales, zeros] = pack_asymmetric_checkpoint_rows(context, raw, options.rows, options.group_size);
                add(base + ".weight_packed", std::move(values));
                add(base + ".weight_scale", std::move(scales));
                add(base + ".weight_zero_point", std::move(zeros));
            } else {
                if (width % 16)
                    throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "NVFP4 requires width divisible by 16"});
                auto packed = pack_nvfp4_checkpoint_rows(context, raw, options.rows);
                add(base + ".weight_packed", std::move(packed.values));
                add(base + ".weight_scale", std::move(packed.scales));
                add(base + ".weight_global_scale", std::move(packed.global));
            }
            if (options.format != ops::WeightFormat::NVFP4)
                add(base + ".weight_shape", require(Tensor::from_host({2}, std::span<const std::int64_t>(shape))));
            raw.release_pages(false);
        }
        for (const auto& name : weights.names())
            if (!consumed.contains(name)) add(name, require(weights.tensor(name)));
        flush();
        nlohmann::json document;
        std::ifstream config_stream(source / "config.json");
        config_stream >> document;
        if (!config_stream || !document.is_object())
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "cannot read export config.json"});
        nlohmann::json weight_config{{"num_bits", options.format == ops::WeightFormat::Q8 ? 8 : 4},
                                     {"type", options.format == ops::WeightFormat::NVFP4 ? "float" : "int"},
                                     {"symmetric", options.format != ops::WeightFormat::Q4_ASYM},
                                     {"strategy", options.format == ops::WeightFormat::Q8 ? "channel" : "group"},
                                     {"dynamic", false}};
        if (options.format != ops::WeightFormat::Q8)
            weight_config["group_size"] = options.format == ops::WeightFormat::NVFP4 ? 16 : options.group_size;
        if (options.format == ops::WeightFormat::NVFP4) weight_config["scale_dtype"] = "float8_e4m3fn";
        document["quantization_config"] = {
            {"quant_method", "compressed-tensors"},
            {"format", options.format == ops::WeightFormat::NVFP4 ? "nvfp4-pack-quantized" : "pack-quantized"},
            {"quantization_status", "frozen"},
            {"config_groups", {{"group_0", {{"targets", {"Linear", "ParallelLMHead"}},
                                             {"weights", weight_config},
                                             {"input_activations", nullptr}, {"output_activations", nullptr}}}}},
            {"ignore", nlohmann::json::array()}};
        write_staged(temporary / "config.json", document.dump(2) + "\n");
        for (const auto& entry : std::filesystem::directory_iterator(source)) {
            const auto name = entry.path().filename().string();
            if (!entry.is_regular_file() || name == "config.json" || name == "quantization.json" ||
                name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json"))
                continue;
            std::filesystem::copy_file(entry.path(), temporary / name);
        }
        std::uint64_t total = 0;
        for (std::size_t item = 1; item <= shard; ++item) {
            const auto filename = shard_name(item);
            total += std::filesystem::file_size(temporary / filename);
        }
        const nlohmann::json manifest{{"metadata", {{"total_size", total}}}, {"weight_map", index}};
        write_staged(temporary / "model.safetensors.index.json", manifest.dump(2) + "\n");
        publish(temporary, destination, options.force);
        temporary.clear();
        return {};
    } catch (const ops::Failure& error) {
        if (!temporary.empty()) std::filesystem::remove_all(temporary);
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        if (!temporary.empty()) std::filesystem::remove_all(temporary);
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

} // namespace kidi::checkpoint
