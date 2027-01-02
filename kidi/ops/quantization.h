#pragma once

#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include "kidi/core/enum.h"
#include "kidi/tensor/tensor.h"

namespace kidi::ops {
KIDI_DEFINE_ENUM(WeightFormat, Q8, Q4_ASYM, NVFP4);

enum class BlockScaledFormat { NVFP4, MXFP8, INT4, VQ3D, VQ4D };
/// A composite weight format, not a scalar tensor dtype: packed values, block scales, optional global scale, and
/// (for VQ3D/VQ4D) the 128x4 F32 codebook loaded from the checkpoint.
/// VQ3D/VQ4D store 3 or 4 Hadamard-rotated weights per byte with U8 group scales and F32 row scales.
struct BlockScaledWeight {
    BlockScaledFormat format;
    tensor::Tensor values, scales, global;
    std::int32_t group_size = 0;         // 0 selects NVFP4:16, MXFP8:32, symmetric INT4:128, VQ3D:48, VQ4D:64.
    tensor::Tensor codebook;             // Required for VQ formats: F32 [128, 4] with trailing lanes zero-padded.
    tensor::Tensor nvfp4_scale_lut = {}; // Optional BF16 [experts, 256] factors for grouped NVFP4 projections.
    // Routed experts only: depth-first tiles of 64 rows, with 32 input values or 4 scale bytes per row.
    bool nvfp4_tiled = false;
};
constexpr auto vq_dim(BlockScaledFormat format) noexcept -> std::int32_t {
    if (format == BlockScaledFormat::VQ3D) return 3;
    if (format == BlockScaledFormat::VQ4D) return 4;
    return 0;
}
constexpr auto vq_format_name(BlockScaledFormat format) noexcept -> std::string_view {
    if (format == BlockScaledFormat::VQ3D) return "vq3d";
    if (format == BlockScaledFormat::VQ4D) return "vq4d";
    return {};
}
/// Returns the packer's default F32 [128, 4] codebook tensor for a VQ format (used when packing raw weights).
auto vq_default_codebook(BlockScaledFormat format) -> Result<tensor::Tensor>;
/// Normalizes a checkpoint F32 [128, dim] (or [128, 4]) codebook tensor into F32 [128, 4] with zero-padded tail lanes.
auto vq_codebook_from_checkpoint(BlockScaledFormat format, const tensor::Tensor& raw) -> Result<tensor::Tensor>;
/// Extracts the compact F32 [128, dim] codebook tensor for saving into a safetensors checkpoint.
auto vq_codebook_for_checkpoint(BlockScaledFormat format, const tensor::Tensor& padded) -> Result<tensor::Tensor>;
struct PackedWeight {
    /// Affine INT4 stores each group's scale and zero point as U8 [rows, groups], and one F32 factor per row in
    /// `global` [rows, 1]: weight = global * scale * (code - zero). Without `global`, `zeros` are additive F32/F16
    /// offsets already multiplied by their F32/F16 scales, as GGUF stores them. Nibbles are signed (code - 8) in both.
    tensor::Tensor values, scales, zeros;
    std::int32_t bits, group_size;
    tensor::Tensor global = {};
};
struct QuantizedWeight {
    std::optional<PackedWeight> packed;
    std::optional<BlockScaledWeight> block;
};
auto pack_weight(const tensor::Tensor& weight, std::int32_t bits = 4, std::int32_t group_size = 128)
    -> Result<PackedWeight>;
/// Affine INT4 with U8 group scales and MSE clipping that accounts for their rounding. The largest scale of every row
/// is 255, so the row factor can be recovered from FP32 scales.
auto pack_asymmetric_int4(const tensor::Tensor& weight, std::int32_t group_size = 128) -> Result<PackedWeight>;
/// Expands U8 affine scales and zero points to host F32 scales and additive offsets.
auto expand_affine_scales(const tensor::Tensor& scales, const tensor::Tensor& zeros, const tensor::Tensor& global)
    -> Result<std::pair<tensor::Tensor, tensor::Tensor>>;
auto nvfp4_global_scale(const tensor::Tensor& weight) -> Result<float>;
/// E2M1 values (two per U8), E4M3 block scales (group 16), and one F32 global scale per tensor.
auto pack_nvfp4(const tensor::Tensor& weight, std::optional<float> global_scale = {}) -> Result<BlockScaledWeight>;
/// Rewrites NVFP4 row segments as one group-16 INT8 matrix for devices without E2M1 kernels. Twice an E2M1 value is an
/// integer, so no weight is rounded.
auto widen_nvfp4(std::span<const BlockScaledWeight> segments) -> Result<PackedWeight>;
/// Same result as pack_weight(weight, 8, width) for a host matrix, packed in row chunks on the CPU worker pool.
auto pack_rows_int8(const tensor::Tensor& weight) -> Result<PackedWeight>;
/// Requantizes checkpoint experts [experts, rows, width] to row-scaled INT8, without expanding the whole bank.
auto pack_expert_weights(const tensor::Tensor& values, const tensor::Tensor& scales, const tensor::Tensor& global,
                         bool interleaved) -> Result<PackedWeight>;
/// Requantizes NVFP4/MXFP8 checkpoint experts directly to VQ3D or VQ4D, in row chunks on the CPU worker pool.
auto pack_vq_expert_weights(const tensor::Tensor& values, const tensor::Tensor& scales, const tensor::Tensor& global,
                            bool interleaved, BlockScaledFormat format) -> Result<BlockScaledWeight>;
/// Packs a floating host tensor [rows, cols] or [experts, rows, cols] into VQ3D or VQ4D.
auto pack_vq_weight(const tensor::Tensor& weight, BlockScaledFormat format) -> Result<BlockScaledWeight>;
/// Repacks a 3D VQ3D/VQ4D expert bank into 4D 64-row hardware tiles (interleaving Gate_64 and Up_64 blocks when gated).
auto pack_vq_experts_tiled(const BlockScaledWeight& weight, bool gated) -> Result<BlockScaledWeight>;
} // namespace kidi::ops