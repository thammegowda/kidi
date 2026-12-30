#pragma once

#include <optional>
#include <string_view>
#include <utility>

#include "kidi/core/enum.h"
#include "kidi/tensor/dtype.h"

namespace kidi::core {

/// Weight and compute policy. CHECKPOINT runs each layer in its stored format with native kernels; BF16 is the
/// reference. Q8 packs BF16 weights to per-channel INT8 at load (INT8 experts for Inkling-2; CUDA keeps BF16
/// activations), Q4 packs symmetric INT4 in groups of 128, Q4_ASYM packs affine INT4 with MSE clipping, and NVFP4
/// packs E2M1 with E4M3 group-16 scales. QAT_FP32 is a developer oracle for QAT checkpoints that
/// dequantizes to FP32 and keeps trained activation rounding; VQ3D_COMPACT stores Inkling-2 looped-core experts as
/// VQ3D, prelude/tail experts as VQ4D, dense projections/embeddings as Q4-g32-MSE (F16 scales), and routers in BF16.
KIDI_DEFINE_ENUM(InferencePrecision, CHECKPOINT, BF16, Q8, Q4, QAT_FP32, VQ3D_COMPACT, Q4_ASYM, NVFP4);

/// Storage policy for language-model keys and values. AUTO picks the model and device default.
KIDI_DEFINE_ENUM(KVCachePrecision, AUTO, FP32, BF16, INT8, VQ3D, VQ4D);

constexpr auto parse_precision(std::string_view name) noexcept -> std::optional<InferencePrecision> {
    return parse_enum<InferencePrecision>(name);
}

constexpr auto parse_kv_cache_precision(std::string_view name) noexcept -> std::optional<KVCachePrecision> {
    return parse_enum<KVCachePrecision>(name);
}

/// Storage dtype for an explicit cache precision; AUTO lets the model pick from backend capabilities.
constexpr auto cache_dtype(KVCachePrecision precision) noexcept -> std::optional<tensor::DType> {
    switch (precision) {
        case KVCachePrecision::AUTO:
            return std::nullopt;
        case KVCachePrecision::FP32:
            return tensor::DType::F32;
        case KVCachePrecision::BF16:
            return tensor::DType::BF16;
        case KVCachePrecision::INT8:
            return tensor::DType::I8;
        case KVCachePrecision::VQ3D:
        case KVCachePrecision::VQ4D:
            return tensor::DType::U8;
    }
    std::unreachable();
}

} // namespace kidi::core
