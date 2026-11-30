#pragma once

#include <cuda_runtime_api.h>

#include "cuda/launch.h"

namespace kidi::cuda {

/// EXPERT_LINEAR format codes (attributes[3]) for Hadamard-rotated vector-quantized experts; see kidi::ops::BlockScaledFormat.
inline constexpr std::int64_t VQ3D_FORMAT = 3, VQ4D_FORMAT = 4;
inline constexpr bool vq_format(std::int64_t format) { return format == VQ3D_FORMAT || format == VQ4D_FORMAT; }

/// Device codebook layout: 128 VQ3D centroids then 128 VQ4D centroids, four floats each.
inline constexpr std::size_t VQ_CODEBOOK_FLOATS = 2 * 128 * 4;

/// Host copy of the codebooks registered by `set_vq_codebooks`, or null before registration.
const float* vq_codebooks() noexcept;

/// Cached per-device copy of the registered VQ codebooks (uploaded once per device).
const float* vq_device_codebook(int device);

/// Validates a VQ routed expert projection and sets its output geometry.
void infer_vq_experts(Descriptor& descriptor, Type requested_type);

/// Workspace for rotated activations/projections and prefill routing buckets (no expanded expert cache).
auto vq_expert_workspace_bytes(const Descriptor& descriptor) -> std::size_t;

/// Routed VQ expert projection: inputs are activations, codes, group scales, row scales and routes.
auto vq_expert_linear(const Launch& plan, const float* codebook, void* workspace, cudaStream_t stream) -> void;

} // namespace kidi::cuda
