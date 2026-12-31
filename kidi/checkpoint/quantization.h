#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kidi/checkpoint/prepare.h"
#include "kidi/checkpoint/weights.h"
#include "kidi/ops/context.h"
#include "kidi/ops/quantization.h"

namespace kidi::checkpoint {

struct ExportOptions {
    tensor::Device device = tensor::Device::cpu();
    ops::WeightFormat format = ops::WeightFormat::Q8;
    std::int32_t group_size = 128;
    std::int64_t rows = 4096;
    std::size_t shard_bytes = 512U << 20;
    bool force = false;
};

/// Standard compressed-tensors pack-quantized INT8: `weight_packed` (I32, four offset-128 bytes), `weight_scale`
/// (F32 [rows, 1]) and `weight_shape` (I64 [2]). The names are unchanged from the source checkpoint.
auto is_packed_weight(const Weights& weights, std::string_view weight) -> bool;
auto packed_weight_format(const Weights& weights, std::string_view weight) -> std::optional<ops::WeightFormat>;
/// Checkpoint tensor names with each packed weight listed once, under its original `.weight` name.
auto logical_weight_names(const Weights& weights) -> std::vector<std::string>;
/// Every tensor that can store `weight`: itself and its packed parts.
auto weight_storage_names(std::string_view weight) -> std::vector<std::string>;
auto packed_weight_shape(const Weights& weights, std::string_view weight) -> Result<std::vector<std::int64_t>>;
auto packed_int8_rows(const Weights& weights, std::string_view weight, std::int64_t start, std::int64_t rows)
    -> Result<ops::PackedWeight>;
auto copy_packed_int8_rows(const Weights& weights, std::string_view weight, std::int64_t start, std::int64_t rows,
                           tensor::Tensor& values, tensor::Tensor& scales, std::int64_t offset, ops::Context& context)
    -> Result<void>;
/// `compact` recovers the packer's U8 scales; it needs a weight whose FP32 scales came from ops::pack_asymmetric_int4.
auto packed_q4_rows(const Weights& weights, std::string_view weight, std::int64_t start, std::int64_t rows,
                    std::int32_t group_size, bool compact) -> Result<ops::PackedWeight>;
auto packed_q4_group_size(const Weights& weights, std::string_view weight) -> Result<std::int32_t>;
auto nvfp4_weight(const Weights& weights, std::string_view weight, tensor::Device device)
    -> Result<ops::BlockScaledWeight>;
/// Fuses checkpoint projections in source order; NVFP4 keeps independent global scales per segment.
auto load_packed_linear(ops::Context& context, const Weights& weights, std::span<const std::string> sources,
                        std::int64_t rows, std::int64_t width, ops::WeightFormat format, std::int32_t group = 128)
    -> Result<ops::PackedWeight>;
auto load_block_scaled_linear(ops::Context& context, const Weights& weights, std::span<const std::string> sources)
    -> Result<std::vector<ops::BlockScaledWeight>>;

/// Streams weights through the same packer as inference and writes a portable, sharded safetensors package.
auto export_quantized(const std::filesystem::path& source, const std::filesystem::path& destination,
                      const Weights& weights, std::span<const std::string> targets, ExportOptions options = {})
    -> Result<void>;

/// Writes a loadable package from a model's own converted checkpoint: the cached conversion of `source` (see
/// `prepare`) under the original weight file name, plus the source package's other files. `source` is a directory.
auto export_prepared(const std::filesystem::path& source, const std::filesystem::path& destination,
                     PreparationHook preparation, bool force = false) -> Result<void>;

} // namespace kidi::checkpoint
