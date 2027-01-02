#pragma once

#include <cuda_runtime_api.h>

#include "cuda/launch.h"

namespace kidi::cuda {

/// Workspace bytes for the chunked gated delta rule, or 0 when the token-by-token kernel runs.
auto delta_rule_workspace_bytes(const Descriptor& descriptor) -> std::size_t;

/// Gated DeltaNet recurrence; `workspace` holds `delta_rule_workspace_bytes` bytes.
auto delta_rule(const Launch& plan, void* workspace, cudaStream_t stream) -> void;

} // namespace kidi::cuda
