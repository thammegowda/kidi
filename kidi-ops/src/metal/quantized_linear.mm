#include "metal/quantized_linear.h"
#include "metal/storage.h"
#include "metal/kernels.h"
#include "ynnpack/composites/vq_linear.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>

namespace kidi::metal {
using runtime::TensorInputs;
namespace {
using tensor::Device;
using tensor::DType;
using tensor::Tensor;

constexpr std::size_t VQ_PAIRED_EXPERT_TILE = 4;
constexpr std::size_t VQ_MPP_EXPERT_TILE = 32;

// Codebook 0 is the built-in table; only kernels that decode checkpoint VQ weights pass the checkpoint's codebook.
auto vq_pipeline(std::string_view name, std::uint32_t dim, std::uint32_t codebook = 0)
    -> Result<id<MTLComputePipelineState>> {
    return kernel_pipeline(KernelLibrary::VQ, name, FunctionConstants::vq(dim), codebook);
}
auto mpp_pipeline(std::string_view name, std::uint32_t codebook = 0) -> Result<id<MTLComputePipelineState>> {
    return kernel_pipeline(KernelLibrary::MPP, name, {}, codebook);
}
// Kernels are instantiated per activation dtype: F32 in/out, BF16 in/out, and BF16 in with F32 out.
struct KernelVariants {
    const char* f32;
    const char* bf16;
    const char* bf16_f32;
    constexpr auto pick(bool bf16_input, bool bf16_output) const -> const char* {
        return bf16_input ? (bf16_output ? bf16 : bf16_f32) : f32;
    }
};

auto expert_tiles(std::size_t pairs, std::size_t experts, std::size_t tile) -> std::size_t {
    // Each expert takes one tile for its first pair, then another for every full tile of extra pairs.
    const auto active = std::min(pairs, experts);
    return active + (pairs - active) / tile;
}

auto encode_expert_buckets(CommandBatch& batch, id<MTLComputeCommandEncoder> encoder, const Tensor& routes,
                           Tensor& work, std::uint32_t experts, std::uint32_t tile, bool compact = false)
    -> Result<void> {
    auto error = batch.index_error_buffer();
    if (!error) return std::unexpected(std::move(error.error()));
    const ExpertBucketGeometry geom{static_cast<std::uint32_t>(routes.size(0) * routes.size(1)), experts, tile};
    auto status =
        bind_kernel(encoder, vq_pipeline(compact ? "bucket_expert_routes_compact" : "bucket_expert_routes", 3),
                    {routes, work}, geom);
    if (!status) return status;
    [encoder setBuffer:(__bridge id<MTLBuffer>)*error offset:0 atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return {};
}

auto encode_hadamard_rows_sorted(id<MTLComputeCommandEncoder> encoder, const Tensor& src, const Tensor& sorted_pairs,
                                 Tensor& dst, std::uint32_t rows, std::uint32_t src_cols, std::uint32_t dst_cols,
                                 std::uint32_t block) -> Result<void> {
    const char* name = src.dtype() == DType::BF16 ? "hadamard_rows_bf16_f16_sorted" : "hadamard_rows_f32_f16_sorted";
    const HadamardGeometry geom{rows, src_cols, dst_cols, block};
    auto status = bind_kernel(encoder, vq_pipeline(name, 3), {src, sorted_pairs, dst}, geom);
    const std::uint32_t tile = block ? block : 64u;
    const std::uint32_t groups_x = (dst_cols + tile - 1) / tile;
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake(groups_x, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(block == 32 ? 32 : 64, 1, 1)];
    return status;
}

auto encode_gather_rows_u16(id<MTLComputeCommandEncoder> encoder, const Tensor& src, const Tensor& sorted_pairs,
                            Tensor& dst, std::uint32_t pairs, std::uint32_t k_pad, std::uint32_t top) -> Result<void> {
    const GatherRowsGeometry geom{pairs, k_pad, top};
    auto status = bind_kernel(encoder, vq_pipeline("gather_rows_u16", 3), {src, sorted_pairs, dst}, geom);
    const std::uint32_t vecs = k_pad >> 3;
    if (status)
        [encoder dispatchThreads:MTLSizeMake(vecs, pairs, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min(vecs, 64u), 4, 1)];
    return status;
}

auto encode_hadamard_rows(id<MTLComputeCommandEncoder> encoder, const Tensor& src, Tensor& dst, std::uint32_t rows,
                          std::uint32_t src_cols, std::uint32_t dst_cols, std::uint32_t block) -> Result<void> {
    const bool in_bf16 = src.dtype() == DType::BF16;
    const bool out_f16 = dst.dtype() == DType::F16;
    const char* name = in_bf16 ? (out_f16 ? "hadamard_rows_bf16_f16" : "hadamard_rows_bf16_f32")
                               : (out_f16 ? "hadamard_rows_f32_f16" : "hadamard_rows_f32");
    const HadamardGeometry geom{rows, src_cols, dst_cols, block};
    auto status = bind_kernel(encoder, vq_pipeline(name, 3), {src, dst}, geom);
    const std::uint32_t tile = block ? block : 64u;
    const std::uint32_t groups_x = (dst_cols + tile - 1) / tile;
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake(groups_x, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(block == 32 ? 32 : 64, 1, 1)];
    return status;
}
} // namespace

auto vq_expert_route_words(std::size_t tokens, std::size_t top, std::size_t experts) -> std::int64_t {
    if (tokens < 16 || tokens > 512 || !top || top > 16 || !experts || experts > 256) return 0;
    const auto pairs = tokens * top;
    if (pairs > 4096) return 0;
    return static_cast<std::int64_t>(experts * pairs + 1 + 2 * expert_tiles(pairs, experts, VQ_PAIRED_EXPERT_TILE));
}

auto encode_vq_experts(CommandBatch& batch, const Tensor& input, const Tensor& values, const Tensor& scales,
                       const Tensor& global, const Tensor& routes, Tensor& x_rot_scratch, Tensor& interleaved,
                       Tensor& pair_scratch, Tensor& route_scratch, Tensor& output, std::int32_t dim,
                       std::uint32_t codebook, bool gated, float gate_cap, float up_cap) -> Result<void> {
    const bool tiled = values.dimensions() == 4 && scales.dimensions() == 4;
    const bool in_ok = input.dtype() == DType::F32 || input.dtype() == DType::BF16;
    const bool out_ok = output.dtype() == DType::F32 || output.dtype() == DType::BF16;
    if ((dim != 3 && dim != 4) || !in_ok || !out_ok || (!tiled && output.dtype() != DType::F32) ||
        routes.dtype() != DType::F32 || values.dtype() != DType::U8 || scales.dtype() != DType::U8 ||
        global.dtype() != DType::F32 || (!tiled && (values.dimensions() != 3 || scales.dimensions() != 3)) ||
        routes.dimensions() != 3 || routes.size(2) != 2)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ expert operands"});
    const auto tokens = static_cast<std::uint32_t>(routes.size(0));
    const auto top = static_cast<std::uint32_t>(routes.size(1));
    const auto experts = static_cast<std::uint32_t>(values.size(0));
    const auto rows = static_cast<std::uint32_t>(tiled ? values.size(1) * 64 : values.size(1));
    const auto cols = static_cast<std::uint32_t>(input.size(-1));
    const auto k_pad = static_cast<std::uint32_t>(ynn::vq_padded_cols(dim, cols));
    const auto had_col = static_cast<std::uint32_t>(ynn::vq_col_hadamard_block(cols));
    const auto had_row = static_cast<std::uint32_t>(ynn::vq_row_hadamard_block(rows));
    const auto n_groups = static_cast<std::uint32_t>(scales.size(2));
    const auto row_codes = static_cast<std::uint32_t>(tiled ? n_groups * 16u : values.size(2));
    if (tiled &&
        (!values.size(1) || values.size(2) != n_groups || values.size(3) != 1024 || scales.size(0) != experts ||
         scales.size(1) != values.size(1) || scales.size(3) != 64 || (gated && values.size(1) % 2 != 0)))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ tiled expert geometry"});

    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;

    const bool mpp = tiled && tokens >= 16 && route_scratch.defined() &&
                     (gated ? interleaved.defined() : pair_scratch.defined()) && supports_mpp();
    const bool mpp_f16_x = mpp && x_rot_scratch.dtype() == DType::F16;
    const bool out_bf16 = output.dtype() == DType::BF16;
    const std::uint32_t in_rows = gated ? tokens : (tokens * top);
    const VqGeometry geom{tokens, rows, k_pad, n_groups, row_codes, top, experts, gate_cap, up_cap};

    if (tiled && mpp && mpp_f16_x) {
        auto status = encode_expert_buckets(batch, encoder, routes, route_scratch, experts,
                                            static_cast<std::uint32_t>(VQ_MPP_EXPERT_TILE), true);
        if (!status) return status;
        const auto m_tiles = expert_tiles(static_cast<std::size_t>(tokens) * top, experts, VQ_MPP_EXPERT_TILE);
        if (gated) {
            status = encode_hadamard_rows(encoder, input, x_rot_scratch, in_rows, cols, k_pad, had_col);
            if (!status) return status;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            status =
                encode_gather_rows_u16(encoder, x_rot_scratch, route_scratch, interleaved, tokens * top, k_pad, top);
            if (!status) return status;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const char* kname = dim == 3 ? (out_bf16 ? "vq_mpp_prefill_gated_d3_bf16" : "vq_mpp_prefill_gated_d3")
                                         : (out_bf16 ? "vq_mpp_prefill_gated_d4_bf16" : "vq_mpp_prefill_gated_d4");
            status = bind_kernel(encoder, mpp_pipeline(kname, codebook),
                                 {interleaved, values, scales, global, route_scratch, routes, output}, geom);
            if (!status) return status;
            [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, m_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return {};
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status =
            encode_hadamard_rows_sorted(encoder, input, route_scratch, x_rot_scratch, in_rows, cols, k_pad, had_col);
        if (!status) return status;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status =
            bind_kernel(encoder, mpp_pipeline(dim == 3 ? "vq_mpp_prefill_down_d3" : "vq_mpp_prefill_down_d4", codebook),
                        {x_rot_scratch, values, scales, global, route_scratch, pair_scratch}, geom);
        if (!status) return status;
        const auto blocks = rows / 64u;
        [encoder dispatchThreadgroups:MTLSizeMake((blocks + 1u) / 2u, m_tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status = bind_kernel(
            encoder,
            vq_pipeline(out_bf16 ? "vq_reduce_expert_rows_had64_f16_bf16" : "vq_reduce_expert_rows_had64_f16",
                        static_cast<std::uint32_t>(dim), codebook),
            {pair_scratch, output}, geom);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return {};
    }

    const Tensor* x_buf = &input;
    if (input.dtype() != DType::F32 || had_col != 0 || k_pad != cols) {
        auto st = encode_hadamard_rows(encoder, input, x_rot_scratch, in_rows, cols, k_pad, had_col);
        if (!st) return st;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        x_buf = &x_rot_scratch;
    }

    if (tiled) {
        if (tokens >= 2u && route_scratch.defined() && (gated || pair_scratch.defined())) {
            auto status = encode_expert_buckets(batch, encoder, routes, route_scratch, experts, 4u, true);
            if (!status) return status;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const auto m_tiles = static_cast<NSUInteger>(tokens) * top;
            if (gated) {
                const char* kname = out_bf16 ? "vq_tiled_verify_gated_bf16" : "vq_tiled_verify_gated";
                auto pipe = vq_pipeline(kname, static_cast<std::uint32_t>(dim), codebook);
                if (!pipe) return std::unexpected(std::move(pipe.error()));
                status =
                    bind_kernel(encoder, *pipe, {*x_buf, values, scales, global, route_scratch, routes, output}, geom);
                if (!status) return status;
                const NSUInteger max_tg = (*pipe).maxTotalThreadsPerThreadgroup;
                if (max_tg < 128u)
                    return std::unexpected(
                        Error{ErrorCode::RUNTIME, "Metal vq_tiled_verify_gated requires >= 128 threads/threadgroup"});
                const NSUInteger tg = max_tg >= 512u ? 512u : max_tg >= 256u ? 256u : 128u;
                [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, m_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                return {};
            }
            auto pipe = vq_pipeline("vq_tiled_verify_down", static_cast<std::uint32_t>(dim), codebook);
            if (!pipe) return std::unexpected(std::move(pipe.error()));
            status = bind_kernel(encoder, *pipe, {*x_buf, values, scales, global, route_scratch, pair_scratch}, geom);
            if (!status) return status;
            const NSUInteger max_tg = (*pipe).maxTotalThreadsPerThreadgroup;
            if (max_tg < 64u)
                return std::unexpected(
                    Error{ErrorCode::RUNTIME, "Metal vq_tiled_verify_down requires >= 64 threads/threadgroup"});
            const NSUInteger tg = max_tg >= 256u ? 256u : max_tg >= 128u ? 128u : 64u;
            [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, m_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            status = bind_kernel(
                encoder,
                vq_pipeline(out_bf16 ? "vq_reduce_expert_rows_had64_f32_bf16" : "vq_reduce_expert_rows_had64_f32",
                            static_cast<std::uint32_t>(dim), codebook),
                {pair_scratch, output}, geom);
            if (!status) return status;
            [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return {};
        }
        auto error = batch.index_error_buffer();
        if (!error) return std::unexpected(std::move(error.error()));
        const char* kname = gated ? (out_bf16 ? "vq_tiled_decode_gated_bf16" : "vq_tiled_decode_gated")
                                  : (out_bf16 ? "vq_tiled_decode_down_bf16" : "vq_tiled_decode_down");
        auto status = bind_kernel(encoder, vq_pipeline(kname, static_cast<std::uint32_t>(dim), codebook),
                                  {*x_buf, values, scales, global, routes, output}, geom);
        if (!status) return status;
        [encoder setBuffer:(__bridge id<MTLBuffer>)*error offset:0 atIndex:7];
        if (gated) {
            [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, static_cast<NSUInteger>(tokens) * top, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else {
            [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        return {};
    }

    Result<void> status;
    bool hadamard_done = false;
    if (interleaved.defined()) {
        status = bind_kernel(encoder, vq_pipeline("vq_interleave_groups", static_cast<std::uint32_t>(dim), codebook),
                             {*x_buf, interleaved}, geom);
        if (!status) return status;
        [encoder dispatchThreads:MTLSizeMake(16u * n_groups, in_rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        status = encode_expert_buckets(batch, encoder, routes, route_scratch, experts, VQ_PAIRED_EXPERT_TILE);
        if (!status) return status;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const std::uint32_t gate = gated;
        status = bind_kernel(encoder, vq_pipeline("vq_interleaved_expert", static_cast<std::uint32_t>(dim), codebook),
                             {interleaved, values, scales, global, route_scratch, pair_scratch}, geom, gate);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake((rows + 7) / 8,
                                                  expert_tiles(tokens * top, experts, VQ_PAIRED_EXPERT_TILE), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (!gated) {
            const bool fused_had64 = had_row == 64 && rows % 64 == 0;
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            status = bind_kernel(encoder,
                                 vq_pipeline(fused_had64 ? "vq_reduce_expert_rows_had64" : "vq_reduce_expert_rows",
                                             static_cast<std::uint32_t>(dim), codebook),
                                 {pair_scratch, global, routes, output}, geom);
            if (!status) return status;
            if (fused_had64) {
                [encoder dispatchThreadgroups:MTLSizeMake(rows / 64, tokens, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                hadamard_done = true;
            } else {
                [encoder dispatchThreads:MTLSizeMake(output.numel(), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else {
        status = bind_kernel(
            encoder,
            vq_pipeline(gated ? "vq_expert_gate_rot" : "vq_expert_down_rot", static_cast<std::uint32_t>(dim), codebook),
            {*x_buf, values, scales, global, routes, gated ? pair_scratch : output}, geom);
        if (!status) return status;
        const auto token_pairs = (top + 1) / 2;
        [encoder dispatchThreadgroups:MTLSizeMake((rows + 3) / 4,
                                                  gated ? static_cast<NSUInteger>(tokens) * token_pairs : tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (gated) {
        if (had_row == 64 && (rows / 2) % 64 == 0) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            status =
                bind_kernel(encoder, vq_pipeline("vq_expert_silu_had64", static_cast<std::uint32_t>(dim), codebook),
                            {pair_scratch, routes, output}, geom);
            if (status)
                [encoder dispatchThreadgroups:MTLSizeMake((rows / 2) / 64, static_cast<NSUInteger>(tokens) * top, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            if (had_row != 0) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                status = encode_hadamard_rows(encoder, pair_scratch, pair_scratch, tokens * top, rows, rows, had_row);
                if (!status) return status;
            }
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            status =
                bind_kernel(encoder, vq_pipeline("vq_expert_silu_epilogue", static_cast<std::uint32_t>(dim), codebook),
                            {pair_scratch, routes, output}, geom);
            if (status)
                [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(tokens) * top * (rows / 2), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (had_row != 0 && !hadamard_done) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status = encode_hadamard_rows(encoder, output, output, tokens, rows, rows, had_row);
    }
    return status;
}

auto supports_mpp() -> bool { return kernel_library(KernelLibrary::MPP).has_value(); }

auto encode_attention_i8_mpp(CommandBatch& batch, const AttentionI8Geometry& geometry, TensorInputs inputs,
                             Tensor& output) -> Result<bool> {
    if (!supports_mpp() || geometry.window || geometry.tokens < 16 || geometry.width != 256 ||
        geometry.scale_group != 32)
        return false;
    auto pipeline = mpp_pipeline("attention_i8_mpp");
    if (!pipeline) return false;
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    auto status = bind_kernel(encoder, *pipeline,
                              {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], output}, geometry);
    if (!status) return std::unexpected(std::move(status.error()));
    [encoder dispatchThreadgroups:MTLSizeMake((geometry.tokens + 31) / 32, geometry.heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

auto encode_quantize_cache_vq(CommandBatch& batch, const Tensor& input, const Tensor& positions, Tensor& cache,
                              Tensor& scales, std::span<const std::int64_t> attributes) -> Result<void> {
    if ((input.dtype() != DType::F32 && input.dtype() != DType::BF16) || positions.dtype() != DType::I32 ||
        cache.dtype() != DType::U8 || (scales.dtype() != DType::F16 && scales.dtype() != DType::F32) ||
        cache.dimensions() != 3 || cache.size(0) != 1 || scales.dimensions() != 2 || scales.size(0) != cache.size(1) ||
        scales.size(1) == 0 || scales.size(1) % 2 != 0 || positions.size(0) == 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ KV cache update"});
    const auto tokens = static_cast<std::uint32_t>(positions.size(0));
    const auto key_heads = static_cast<std::uint32_t>(scales.size(1) / 2);
    const auto code_cols = static_cast<std::uint32_t>(cache.size(2));
    if (input.numel() != static_cast<std::size_t>(tokens) * key_heads * 128u ||
        (code_cols != key_heads * 32u && code_cols != key_heads * 44u))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ KV cache geometry"});
    const std::uint32_t norm_mode = attributes.size() == 3 ? static_cast<std::uint32_t>(attributes[0]) : 0u;
    const std::uint32_t head_width = attributes.size() == 3 ? static_cast<std::uint32_t>(attributes[1]) : 128u;
    const float norm_param =
        attributes.size() == 3 ? std::bit_cast<float>(static_cast<std::int32_t>(attributes[2])) : 0.F;
    if (norm_mode != 0u && (norm_mode > 2u || head_width != 128u))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal fused VQ KV cache norm geometry"});
    const std::uint32_t dim = code_cols == key_heads * 44u ? 3u : 4u;
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const std::uint32_t heads_per_tg = tokens <= 4u ? 1u : 4u;
    const VqKvQuantGeometry geom{tokens,
                                 key_heads,
                                 static_cast<std::uint32_t>(cache.size(1)),
                                 scales.dtype() == DType::F16 ? 1u : 0u,
                                 norm_mode,
                                 heads_per_tg,
                                 norm_param};
    Result<void> status = bind_kernel(
        encoder, vq_pipeline(input.dtype() == DType::BF16 ? "quantize_cache_vq_bf16" : "quantize_cache_vq", dim),
        {input, positions, cache, scales}, geom);
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((key_heads + heads_per_tg - 1u) / heads_per_tg, geom.tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(heads_per_tg * 32u, 1, 1)];
    return status;
}

auto encode_relative_attention_vq(CommandBatch& batch, std::span<const std::int64_t> attributes, TensorInputs inputs,
                                  Tensor& output, Tensor* scratch) -> Result<void> {
    if (inputs.size() != 9 || inputs[1].dtype() != DType::U8 || inputs[2].dtype() != DType::U8 ||
        (inputs[7].dtype() != DType::F16 && inputs[7].dtype() != DType::F32) || inputs[7].dtype() != inputs[8].dtype())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ relative attention operands"});
    const auto tokens = static_cast<std::uint32_t>(inputs[0].size(0));
    const auto heads = static_cast<std::uint32_t>(attributes[0]);
    const auto key_heads = static_cast<std::uint32_t>(attributes[1]);
    const auto width = static_cast<std::uint32_t>(inputs[0].size(1) / heads);
    if (width != 128u || key_heads == 0u || heads % key_heads != 0u)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Metal VQ relative attention requires width=128"});
    const auto code_cols = inputs[1].size(1);
    if ((code_cols != static_cast<std::size_t>(key_heads) * 44 &&
         code_cols != static_cast<std::size_t>(key_heads) * 32) ||
        inputs[2].size(1) != code_cols || inputs[7].size(1) != static_cast<std::size_t>(key_heads) * 2 ||
        inputs[8].size(1) != static_cast<std::size_t>(key_heads) * 2)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal VQ relative attention cache layout"});
    const std::uint32_t dim = code_cols == static_cast<std::size_t>(key_heads) * 44 ? 3u : 4u;
    const bool bf16 = inputs[0].dtype() == DType::BF16;
    const auto as_float = [&](std::size_t index) {
        return std::bit_cast<float>(static_cast<std::int32_t>(attributes[index]));
    };
    const VqRelativeAttentionGeometry geom{heads,
                                           key_heads,
                                           static_cast<std::uint32_t>(attributes[2]),
                                           static_cast<std::uint32_t>(attributes[3]),
                                           static_cast<std::uint32_t>(attributes[4]),
                                           static_cast<std::uint32_t>(inputs[1].size(0)),
                                           1u,
                                           attributes.size() >= 8 && attributes[7] != 0 ? 1u : 0u,
                                           inputs[7].dtype() == DType::F16 ? 1u : 0u,
                                           as_float(5),
                                           as_float(6)};
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const bool split_decode = scratch && scratch->defined() && tokens >= 1u && tokens <= 15u && heads / key_heads <= 4u;
    if (split_decode) {
        Result<void> status = bind_kernel(
            encoder,
            vq_pipeline(bf16 ? "relative_attention_vq_d128_split_bf16" : "relative_attention_vq_d128_split", dim),
            {inputs[0], inputs[1], inputs[2], inputs[3], inputs[6], *scratch}, geom);
        if (status) status = bind_buffers(encoder, {inputs[7], inputs[8]}, 7);
        if (!status) return status;
        [encoder dispatchThreadgroups:MTLSizeMake(REL_SPLIT_PARTS, key_heads, tokens)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        status = bind_kernel(
            encoder,
            vq_pipeline(bf16 ? "relative_attention_vq_d128_merge_bf16" : "relative_attention_vq_d128_merge", dim),
            {*scratch, inputs[4], inputs[5], output});
        if (status)
            [encoder dispatchThreadgroups:MTLSizeMake(tokens * heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return status;
    }
    auto status =
        bind_kernel(encoder, vq_pipeline(bf16 ? "relative_attention_vq_d128_bf16" : "relative_attention_vq_d128", dim),
                    {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], output}, geom);
    if (status) status = bind_buffers(encoder, {inputs[7], inputs[8]}, 9);
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake(tokens, heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return status;
}

auto relative_attention_geometry(std::span<const std::int64_t> attributes, TensorInputs inputs)
    -> RelativeAttentionGeometry {
    const auto u32 = [](auto value) { return static_cast<std::uint32_t>(value); };
    const auto as_float = [&](std::size_t index) {
        return std::bit_cast<float>(static_cast<std::int32_t>(attributes[index]));
    };
    const bool has_scales = inputs.size() == 9;
    const bool scaled_dense = has_scales && inputs[1].dtype() != DType::U8;
    return {.tokens = u32(inputs[0].size(0)),
            .heads = u32(attributes[0]),
            .key_heads = u32(attributes[1]),
            .start = u32(attributes[2]),
            .window = u32(attributes[3]),
            .extent = u32(attributes[4]),
            .width = u32(inputs[0].size(1) / attributes[0]),
            .key_stride = u32(inputs[1].size(1)),
            .capacity = u32(inputs[1].size(0)),
            .has_positions = inputs.size() == 7 || inputs.size() == 9,
            .log_alpha = as_float(5),
            .log_floor = as_float(6),
            .kv_dtype = inputs[1].dtype() == DType::BF16 ? 0u : 1u,
            .scale_stride = has_scales ? u32(inputs[7].size(1)) : 1u,
            .scale_group = scaled_dense ? u32(inputs[1].size(1) / inputs[7].size(1)) : 32u,
            .ring_mode = attributes.size() >= 8 && attributes[7] != 0,
            .f16_scales = has_scales && inputs[7].dtype() == DType::F16};
}

auto encode_relative_attention_mpp(CommandBatch& batch, std::span<const std::int64_t> attributes, TensorInputs inputs,
                                   Tensor& output) -> Result<bool> {
    if (!supports_mpp()) return false;
    const auto tokens = static_cast<std::uint32_t>(inputs[0].size(0));
    const auto heads = static_cast<std::uint32_t>(attributes[0]);
    const auto key_heads = static_cast<std::uint32_t>(attributes[1]);
    const auto width = static_cast<std::uint32_t>(inputs[0].size(1) / heads);
    if (tokens < 16 || width != 128) return false;
    const bool bf16 = inputs[0].dtype() == DType::BF16;
    const bool is_vq = inputs[1].dtype() == DType::U8;
    const char* kname = nullptr;
    if (is_vq) {
        const auto code_cols = inputs[1].size(1);
        const bool d3 = code_cols == static_cast<std::size_t>(key_heads) * 44;
        if (!d3 && code_cols != static_cast<std::size_t>(key_heads) * 32) return false;
        kname = d3 ? (bf16 ? "relative_attention_vq_mpp_d3_bf16" : "relative_attention_vq_mpp_d3")
                   : (bf16 ? "relative_attention_vq_mpp_d4_bf16" : "relative_attention_vq_mpp_d4");
    } else {
        kname = bf16 ? "relative_attention_mpp_bf16" : "relative_attention_mpp";
    }
    auto pipeline = mpp_pipeline(kname);
    if (!pipeline) return false;
    auto handle = batch.compute_encoder();
    if (!handle) return std::unexpected(std::move(handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*handle;
    const bool has_positions = inputs.size() == 7 || inputs.size() == 9;
    const bool has_scales = inputs.size() == 9;
    const auto geometry = relative_attention_geometry(attributes, inputs);
    if (!is_vq && has_scales && geometry.scale_group != 32u) return false;
    auto status = bind_kernel(
        encoder, *pipeline,
        {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[has_positions ? 6 : 0], output},
        geometry);
    if (status) status = bind_buffers(encoder, {inputs[has_scales ? 7 : 0], inputs[has_scales ? 8 : 0]}, 9);
    if (!status) return std::unexpected(std::move(status.error()));
    [encoder dispatchThreadgroups:MTLSizeMake((tokens + 31) / 32, heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

auto encode_expand_packed_weight(CommandBatch& batch, const Tensor& weight, const Tensor& scales, Tensor& output,
                                 std::int32_t bits, std::int32_t group_size) -> Result<void> {
    if (output.dtype() != DType::F16 || output.dimensions() != 2 || output.numel() > UINT32_MAX ||
        (bits != 2 && bits != 4 && bits != 8) || group_size <= 0 || output.size(1) % group_size ||
        (weight.dtype() != DType::U8 && !(bits == 8 && weight.dtype() == DType::I8)) || weight.dimensions() != 2 ||
        (scales.dtype() != DType::F32 && scales.dtype() != DType::F16) || scales.dimensions() != 2 ||
        weight.size(0) != output.size(0) || weight.size(1) * (8 / bits) != output.size(1) ||
        scales.size(0) != output.size(0) || scales.size(1) != output.size(1) / group_size)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid streamed packed weight geometry"});
    auto pipeline = kernel_pipeline(KernelLibrary::QUANTIZED, "expand_packed_weight",
                                    FunctionConstants::packed(bits, group_size, false, scales.dtype()));
    if (!pipeline) return std::unexpected(std::move(pipeline.error()));
    const PackedGeometry geometry{1, static_cast<std::uint32_t>(output.size(1)),
                                  static_cast<std::uint32_t>(output.size(0)), 0, 0};
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    auto result = bind_kernel(encoder, *pipeline, {weight, scales, output}, geometry);
    if (result)
        [encoder dispatchThreads:MTLSizeMake(output.numel(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return result;
}

namespace {
// A packed-weight linear kernel family and its launch shape: each threadgroup of 32 x threads_y threads covers
// rows_per_group x columns_per_group outputs.
struct PackedLaunch {
    KernelLibrary library;
    KernelVariants names;
    std::uint32_t columns_per_group, rows_per_group, threads_y;
};
constexpr PackedLaunch PACKED_GEMV{
    KernelLibrary::QUANTIZED, {"packed_gemv", "packed_gemv_bf16", "packed_gemv_bf16_f32"}, 4, 1, 4};
constexpr PackedLaunch PACKED_GEMV_I8_2COL{
    KernelLibrary::QUANTIZED,
    {"packed_gemv_i8_2col", "packed_gemv_i8_2col_bf16", "packed_gemv_i8_2col_bf16_f32"},
    8,
    1,
    4};
constexpr PackedLaunch PACKED_GEMV_Q4_2COL{
    KernelLibrary::QUANTIZED,
    {"packed_gemv_q4_2col", "packed_gemv_q4_2col_bf16", "packed_gemv_q4_2col_bf16_f32"},
    8,
    1,
    4};
constexpr PackedLaunch PACKED_GEMM{
    KernelLibrary::QUANTIZED, {"packed_gemm", "packed_gemm_bf16", "packed_gemm_bf16_f32"}, 32, 32, 4};
constexpr PackedLaunch PACKED_GEMM_I8W8{KernelLibrary::QUANTIZED, {"packed_gemm_i8w8", nullptr, nullptr}, 64, 64, 16};
constexpr PackedLaunch PACKED_MPP{
    KernelLibrary::MPP, {"packed_gemm_mpp", "packed_gemm_mpp_bf16", "packed_gemm_mpp_bf16_f32"}, 64, 64, 4};
constexpr PackedLaunch PACKED_MPP_I8{
    KernelLibrary::MPP, {"packed_gemm_mpp_i8", "packed_gemm_mpp_bf16i8", "packed_gemm_mpp_bf16i8_f32"}, 64, 64, 4};
constexpr PackedLaunch PACKED_MPP_F16_I8{KernelLibrary::MPP, {"packed_gemm_mpp_f16i8", nullptr, nullptr}, 64, 64, 4};

struct PackedSelection {
    const PackedLaunch* preferred;
    const PackedLaunch* fallback; // used when the Metal 4 library is unavailable; null if there is none
};

auto select_packed_launch(const PackedLinearShape& shape) -> PackedSelection {
    const bool quantized_input = shape.input == DType::I8;
    const bool half_input = shape.input == DType::F16;
    // F16 and INT8 activations only have tiled GEMM kernels; float activations use GEMV below 8 rows.
    const bool tiled =
        (shape.rows >= 8 || (shape.rows >= 2 && shape.columns >= 32768) || half_input || quantized_input) &&
        !shape.vector_projection;
    if (quantized_input) return {&PACKED_GEMM_I8W8, nullptr};
    if (half_input) return {shape.scale_f16 ? &PACKED_MPP : &PACKED_MPP_F16_I8, nullptr};
    if (tiled) {
        const bool direct_i8 =
            shape.bits == 8 && static_cast<std::uint32_t>(shape.group_size) == shape.width && !shape.scale_f16;
        return {direct_i8 ? &PACKED_MPP_I8 : &PACKED_MPP, &PACKED_GEMM};
    }
    if (shape.bits == 8 && static_cast<std::uint32_t>(shape.group_size) == shape.width && !shape.scale_f16 &&
        shape.width % 16 == 0 && (shape.width == 64 || (shape.width >= 128 && shape.columns >= 256)))
        return {&PACKED_GEMV_I8_2COL, nullptr};
    if (shape.bits == 4 && shape.group_size % 32 == 0 && shape.width % 32 == 0 && shape.columns >= 256)
        return {&PACKED_GEMV_Q4_2COL, nullptr};
    return {&PACKED_GEMV, nullptr};
}
} // namespace

auto packed_linear_kernel(const PackedLinearShape& shape, bool mpp_available) -> std::string_view {
    const auto [preferred, fallback] = select_packed_launch(shape);
    const auto* launch = preferred->library == KernelLibrary::MPP && !mpp_available ? fallback : preferred;
    if (!launch) return {};
    const char* name = launch->names.pick(shape.input == DType::BF16, shape.output == DType::BF16);
    return name ? name : std::string_view{};
}

auto encode_packed_linear(CommandBatch& batch, const Tensor& input, const Tensor& weight, const Tensor& scales,
                          Tensor& output, std::int32_t bits, std::int32_t group_size, float input_scale,
                          float output_scale, bool vector_projection) -> Result<void> {
    const bool quantized_input = input.dtype() == DType::I8;
    const bool half_input = input.dtype() == DType::F16;
    const bool bf16_input = input.dtype() == DType::BF16;
    const bool bf16_output = output.dtype() == DType::BF16;
    if (!input.defined() || input.dimensions() < 2 || !input.size(-1) ||
        (input.dtype() != DType::F32 && !quantized_input && !half_input && !bf16_input) ||
        (!quantized_input && input_scale != 0) || (bf16_output && !bf16_input) ||
        (half_input &&
         (bits != 8 || group_size != input.size(-1) || vector_projection || input.numel() / input.size(-1) < 4)) ||
        (quantized_input && (bits != 8 || group_size != input.size(-1) || input_scale <= 0 || vector_projection ||
                             input.numel() / input.size(-1) < 4)))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal linear input"});
    if (input.numel() > UINT32_MAX || output.numel() > UINT32_MAX || weight.numel() > UINT32_MAX)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "packed Metal linear exceeds indexing bounds"});
    const PackedGeometry geometry{static_cast<std::uint32_t>(input.numel() / input.size(-1)),
                                  static_cast<std::uint32_t>(input.size(-1)),
                                  static_cast<std::uint32_t>(weight.size(0)), input_scale, output_scale};
    const bool scale_f16 = scales.dtype() == DType::F16;
    const auto [preferred, fallback] = select_packed_launch({.rows = geometry.rows,
                                                             .columns = geometry.columns,
                                                             .width = geometry.width,
                                                             .input = input.dtype(),
                                                             .output = output.dtype(),
                                                             .bits = bits,
                                                             .group_size = group_size,
                                                             .scale_f16 = scale_f16,
                                                             .vector_projection = vector_projection});
    const auto constants = FunctionConstants::packed(bits, group_size, output_scale > 0, scales.dtype());
    const auto load = [&](const PackedLaunch& launch) {
        return kernel_pipeline(launch.library, launch.names.pick(bf16_input, bf16_output), constants);
    };
    const PackedLaunch* launch = preferred;
    auto pipeline = load(*launch);
    if (!pipeline && fallback) pipeline = load(*(launch = fallback));
    if (!pipeline && half_input)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "F16 packed projection requires Metal 4"});
    if (!pipeline) return std::unexpected(std::move(pipeline.error()));
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    auto status = bind_kernel(encoder, *pipeline, {input, weight, scales, output}, geometry);
    if (status)
        [encoder
             dispatchThreadgroups:MTLSizeMake(
                                      (geometry.columns + launch->columns_per_group - 1) / launch->columns_per_group,
                                      (geometry.rows + launch->rows_per_group - 1) / launch->rows_per_group, 1)
            threadsPerThreadgroup:MTLSizeMake(32, launch->threads_y, 1)];
    return status;
}

auto encode_packed_zero_points(CommandBatch& batch, const Tensor& input, const Tensor& zeros, const Tensor& scales,
                               const Tensor& global, Tensor& sums, Tensor& output, std::int32_t group_size)
    -> Result<void> {
    const bool compact = global.defined();
    const bool bf16 = input.dtype() == DType::BF16;
    if ((!bf16 && input.dtype() != DType::F32) || output.dtype() != DType::F32 || sums.dtype() != DType::F32 ||
        (compact ? zeros.dtype() != DType::U8 || scales.dtype() != DType::U8 || global.dtype() != DType::F32 ||
                       global.numel() != output.size(-1)
                 : zeros.dtype() != DType::F32 && zeros.dtype() != DType::F16) ||
        !std::ranges::equal(zeros.shape(), scales.shape()) || zeros.dimensions() != 2 || group_size <= 0 ||
        zeros.size(1) * group_size != input.size(-1) || zeros.size(0) != output.size(-1) ||
        sums.numel() != input.numel() / group_size)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal packed zero points"});
    const PackedGeometry geometry{static_cast<std::uint32_t>(input.numel() / input.size(-1)),
                                  static_cast<std::uint32_t>(input.size(-1)), static_cast<std::uint32_t>(zeros.size(0)),
                                  0, 0};
    const auto constants = FunctionConstants::packed(4, group_size, false, zeros.dtype());
    const auto reduce =
        kernel_pipeline(KernelLibrary::QUANTIZED, bf16 ? "packed_group_sums_bf16" : "packed_group_sums", constants);
    const auto apply = kernel_pipeline(KernelLibrary::QUANTIZED, "packed_zero_points", constants);
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    auto status = bind_kernel(encoder, reduce, {input, sums}, geometry);
    if (!status) return status;
    [encoder dispatchThreads:MTLSizeMake(zeros.size(1), geometry.rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    status = bind_kernel(encoder, apply, {sums, zeros, scales, compact ? global : sums, output}, geometry);
    if (status)
        [encoder dispatchThreads:MTLSizeMake(geometry.columns, geometry.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return status;
}

auto encode_bf16_linear(CommandBatch& batch, const Tensor& input, const Tensor& weight, Tensor& output)
    -> Result<void> {
    if (!input.defined() || !weight.defined() || !output.defined() || input.dtype() != DType::BF16 ||
        weight.dtype() != DType::BF16 || (output.dtype() != DType::BF16 && output.dtype() != DType::F32) ||
        input.dimensions() < 2 || weight.dimensions() != 2 || input.size(-1) != weight.size(1) || !input.size(-1) ||
        !weight.size(0) || input.numel() > UINT32_MAX || weight.numel() > UINT32_MAX || output.numel() > UINT32_MAX)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal BF16 linear operands"});
    const LinearGeometry geom{static_cast<std::uint32_t>(input.numel() / input.size(-1)),
                              static_cast<std::uint32_t>(input.size(-1)), static_cast<std::uint32_t>(weight.size(0))};
    const bool bf16_out = output.dtype() == DType::BF16;
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    if (geom.rows >= 16u) {
        if (auto pipe = mpp_pipeline(bf16_out ? "bf16_gemm_mpp" : "bf16_gemm_mpp_f32")) {
            auto status = bind_kernel(encoder, *pipe, {input, weight, output}, geom);
            if (status)
                [encoder dispatchThreadgroups:MTLSizeMake((geom.columns + 63u) / 64u, (geom.rows + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return status;
        }
    }
    auto gemv = kernel_pipeline(KernelLibrary::QUANTIZED, bf16_out ? "bf16_gemv" : "bf16_gemv_f32");
    if (!gemv) return std::unexpected(std::move(gemv.error()));
    auto status = bind_kernel(encoder, *gemv, {input, weight, output}, geom);
    const std::uint32_t cols_per_group = geom.width == 16u ? 32u : geom.width == 64u ? 8u : 4u;
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((geom.columns + cols_per_group - 1u) / cols_per_group, geom.rows, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    return status;
}

auto encode_packed_gate_up(CommandBatch& batch, const Tensor& input, const Tensor& weight, const Tensor& scales,
                           Tensor& output, float input_scale, float output_scale, float hidden_scale) -> Result<void> {
    if (!input.defined() || input.device() != Device::apple_gpu() || input.dtype() != DType::I8 ||
        input.dimensions() < 2 || !input.size(-1) || !input.numel() || input.numel() > UINT32_MAX ||
        !std::isfinite(input_scale) || input_scale <= 0 || !output.defined() ||
        output.device() != Device::apple_gpu() || output.dtype() != DType::I8 || output.numel() > UINT32_MAX ||
        !std::isfinite(hidden_scale) || hidden_scale <= 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up activation"});
    if (!weight.defined() || weight.dtype() != DType::U8 || weight.dimensions() != 2 || !weight.size(0) ||
        weight.size(0) % 2 || scales.dtype() != DType::F32 || scales.dimensions() != 2 ||
        scales.size(0) != weight.size(0) || scales.size(1) != 1 || !std::isfinite(output_scale) || output_scale <= 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up parameters"});
    const auto rows = input.numel() / input.size(-1);
    const auto width = input.size(-1);
    const auto columns = weight.size(0) / 2;
    auto expected_shape = std::vector<std::int64_t>(input.shape().begin(), input.shape().end());
    expected_shape.back() = columns;
    if (!std::ranges::equal(output.shape(), expected_shape))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up output"});
    if (weight.size(1) != width)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid packed Metal gate/up parameters"});
    auto pipeline = kernel_pipeline(KernelLibrary::QUANTIZED, "packed_gate_up_i8w8");
    if (!pipeline) return std::unexpected(std::move(pipeline.error()));
    const GateUpGeometry geometry{static_cast<std::uint32_t>(rows),
                                  static_cast<std::uint32_t>(width),
                                  static_cast<std::uint32_t>(columns),
                                  input_scale,
                                  output_scale,
                                  hidden_scale};
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    auto status = bind_kernel(encoder, *pipeline, {input, weight, scales, output}, geometry);
    if (status)
        [encoder dispatchThreadgroups:MTLSizeMake((columns + 63) / 64, (rows + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
    return status;
}

struct QuantizedLinear::Impl {
    id<MTLComputePipelineState> quantize, linear_tiled, linear_packed;
    Tensor weights, packed_weights, scales, bias, quantized, activation_scales, zeros;
    std::size_t width, columns, rows = 0;
};
QuantizedLinear::QuantizedLinear(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QuantizedLinear::QuantizedLinear(QuantizedLinear&&) noexcept = default;
auto QuantizedLinear::operator=(QuantizedLinear&&) noexcept -> QuantizedLinear& = default;
QuantizedLinear::~QuantizedLinear() = default;
auto QuantizedLinear::create(const Tensor& weights, const Tensor& scales, const Tensor& bias)
    -> Result<QuantizedLinear> {
    if (!weights.defined() || weights.dtype() != DType::I8 || weights.dimensions() != 2 || weights.size(0) == 0 ||
        weights.size(0) > 65536 || weights.size(1) == 0 || weights.numel() > UINT32_MAX || !weights.is_contiguous() ||
        !scales.defined() || scales.dtype() != DType::F32 || scales.dimensions() != 2 ||
        scales.size(0) != weights.size(1) || scales.size(1) != 1 || !scales.is_contiguous() || !bias.defined() ||
        bias.dtype() != DType::F32 || bias.dimensions() != 1 || bias.size(0) != weights.size(1) ||
        !bias.is_contiguous())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal quantized linear parameters"});
    auto quantize = kernel_pipeline(KernelLibrary::QUANTIZED, "quantize_rows");
    auto linear_tiled = kernel_pipeline(KernelLibrary::QUANTIZED, "linear_a8w8_tiled");
    auto linear_packed = kernel_pipeline(KernelLibrary::QUANTIZED, "linear_a8w8_packed");
    if (!quantize) return std::unexpected(std::move(quantize.error()));
    if (!linear_tiled) return std::unexpected(std::move(linear_tiled.error()));
    if (!linear_packed) return std::unexpected(std::move(linear_packed.error()));
    auto impl = std::make_unique<Impl>();
    impl->quantize = *quantize;
    impl->linear_tiled = *linear_tiled;
    impl->linear_packed = *linear_packed;
    impl->width = weights.size(0);
    impl->columns = weights.size(1);
    auto device_weights = weights.to(Device::apple_gpu());
    auto device_scales = scales.to(Device::apple_gpu());
    auto device_bias = bias.to(Device::apple_gpu());
    if (!device_weights) return std::unexpected(std::move(device_weights.error()));
    if (!device_scales) return std::unexpected(std::move(device_scales.error()));
    if (!device_bias) return std::unexpected(std::move(device_bias.error()));
    impl->weights = std::move(*device_weights);
    impl->scales = std::move(*device_scales);
    impl->bias = std::move(*device_bias);
    return QuantizedLinear(std::move(impl));
}
auto QuantizedLinear::prepare(const Tensor& input) -> Result<void> {
    if (!input.defined() || input.device() != Device::apple_gpu() || input.dtype() != DType::F32 ||
        input.dimensions() < 2 || input.size(-1) != impl_->width || !input.is_contiguous() || input.numel() == 0 ||
        input.numel() > UINT32_MAX)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal quantized linear input"});
    auto rows = input.numel() / impl_->width;
    if (rows > UINT32_MAX / impl_->columns)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Metal quantized linear output too large"});
    if (impl_->rows == rows) return {};
    if (rows < 4 && !impl_->packed_weights.defined()) {
        const auto stride = (impl_->width + 3) & ~std::size_t{3};
        if (impl_->columns > UINT32_MAX / stride)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "packed Metal weights exceed indexing bounds"});
        auto packed = Tensor::zeros({static_cast<std::int64_t>(impl_->columns), static_cast<std::int64_t>(stride)},
                                    DType::I8, Device::apple_gpu());
        if (!packed) return std::unexpected(std::move(packed.error()));
        auto destination = packed->data<std::int8_t>();
        auto source = std::as_const(impl_->weights).data<std::int8_t>();
        if (!source) return std::unexpected(std::move(source.error()));
        if (!destination) return std::unexpected(std::move(destination.error()));
        for (std::size_t column_base = 0; column_base < impl_->columns; column_base += 32)
            for (std::size_t channel_base = 0; channel_base < impl_->width; channel_base += 32)
                for (std::size_t column = column_base; column < std::min(column_base + 32, impl_->columns); ++column)
                    for (std::size_t channel = channel_base; channel < std::min(channel_base + 32, impl_->width);
                         ++channel)
                        (*destination)[column * stride + channel] = (*source)[channel * impl_->columns + column];
        impl_->packed_weights = std::move(*packed);
    }
    auto quantized = Tensor::empty({static_cast<std::int64_t>(rows), static_cast<std::int64_t>(impl_->width)},
                                   DType::I8, Device::apple_gpu());
    auto scales = Tensor::empty({static_cast<std::int64_t>(rows)}, DType::F32, Device::apple_gpu());
    auto zeros = Tensor::empty({static_cast<std::int64_t>(rows)}, DType::I32, Device::apple_gpu());
    if (!quantized) return std::unexpected(std::move(quantized.error()));
    if (!scales) return std::unexpected(std::move(scales.error()));
    if (!zeros) return std::unexpected(std::move(zeros.error()));
    impl_->quantized = std::move(*quantized);
    impl_->activation_scales = std::move(*scales);
    impl_->zeros = std::move(*zeros);
    impl_->rows = rows;
    return {};
}
auto QuantizedLinear::encode(CommandBatch& batch, const Tensor& input, Tensor& output) -> Result<void> {
    auto status = prepare(input);
    if (!status) return status;
    auto expected_shape = std::vector<std::int64_t>(input.shape().begin(), input.shape().end());
    expected_shape.back() = static_cast<std::int64_t>(impl_->columns);
    if (!output.defined() || output.device() != Device::apple_gpu() || output.dtype() != DType::F32 ||
        !output.is_contiguous() || !std::ranges::equal(output.shape(), expected_shape))
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Metal quantized linear output"});
    const LinearGeometry geometry = {static_cast<std::uint32_t>(impl_->rows), static_cast<std::uint32_t>(impl_->width),
                                     static_cast<std::uint32_t>(impl_->columns)};
    auto encoder_handle = batch.compute_encoder();
    if (!encoder_handle) return std::unexpected(std::move(encoder_handle.error()));
    id<MTLComputeCommandEncoder> quantize = (__bridge id<MTLComputeCommandEncoder>)*encoder_handle;
    status = bind_kernel(quantize, impl_->quantize, {input, impl_->quantized, impl_->activation_scales, impl_->zeros},
                         geometry);
    if (status)
        [quantize dispatchThreadgroups:MTLSizeMake(impl_->rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (!status) return status;
    [quantize memoryBarrierWithScope:MTLBarrierScopeBuffers];
    id<MTLComputeCommandEncoder> linear = quantize;
    const bool tiled = impl_->rows >= 4;
    status = bind_kernel(linear, tiled ? impl_->linear_tiled : impl_->linear_packed,
                         {impl_->quantized, tiled ? impl_->weights : impl_->packed_weights, impl_->activation_scales,
                          impl_->zeros, impl_->scales, impl_->bias, output},
                         geometry);
    if (status)
        [linear dispatchThreadgroups:MTLSizeMake(tiled ? (impl_->columns + 31) / 32 : (impl_->columns + 3) / 4,
                                                 tiled ? (impl_->rows + 31) / 32 : impl_->rows, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    return status;
}
auto QuantizedLinear::run(const Tensor& input, Tensor& output) -> Result<void> {
    auto batch = CommandBatch::create();
    if (!batch) return std::unexpected(std::move(batch.error()));
    auto status = encode(*batch, input, output);
    if (!status) return status;
    return batch->finish();
}
} // namespace kidi::metal