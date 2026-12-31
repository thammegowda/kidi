#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace kidi::cuda {

struct FlashView {
    const void* data = nullptr;
    void* const* binding = nullptr;
    std::size_t binding_offset = 0;
    int type = 0;
    int rank = 0;
    std::int64_t shape[4]{};
};

struct FlashAttentionArgs {
    FlashView query;
    FlashView key;
    FlashView value;
    FlashView mask;
    FlashView output;
    FlashView relative;
    FlashView sink;
    FlashView gate;
    /// INT8 key and value caches: F32 scales [rows, width / 32], one per 32 columns.
    /// VQ3D/VQ4D caches: U8 codes + F16/F32 scales [rows, key_heads * 2], with `vq_mode` (2=VQ4D, 3=VQ3D) and `vq_codebook`.
    FlashView key_scales;
    FlashView value_scales;
    const float* vq_codebook = nullptr;
    int vq_mode = 0;
    bool has_mask = false;
    bool has_relative = false;
    std::int64_t batches = 1;
    std::int64_t queries = 1;
    std::int64_t heads = 1;
    std::int64_t key_heads = 1;
    /// Absolute position of logical key 0; also its cache row unless `ring_rows` is set.
    std::int64_t key_offset = 0;
    /// Relative attention: position of query 0 when no explicit positions are supplied.
    std::int64_t query_start = 0;
    std::int64_t mask_window = 0;
    std::int64_t keys = 0;
    /// Nonzero for ring caches: key position `p` lives in row `p % ring_rows`.
    std::int64_t ring_rows = 0;
    std::int64_t extent = 0;
    int head_dim = 0;
    float scale = 0.F;
    float log_alpha = 0.F;
    float log_floor = 0.F;
};

auto flash_attention_bf16(const FlashAttentionArgs& args, cudaStream_t stream) -> bool;
auto flash_attention_f32(const FlashAttentionArgs& args, cudaStream_t stream) -> bool;

} // namespace kidi::cuda
