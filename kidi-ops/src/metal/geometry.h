// Kernel argument structs shared by the host encoders (C++) and the Metal kernels (MSL). kernels.mm prepends this file
// to every kernel library, so a field added on one side is automatically present on the other.
#ifndef KIDI_METAL_GEOMETRY_H
#define KIDI_METAL_GEOMETRY_H

#ifdef __METAL_VERSION__
#define KIDI_SHARED_CONSTANT constant constexpr
#else
#include <cstdint>
namespace kidi::metal {
using uint = std::uint32_t;
#define KIDI_SHARED_CONSTANT inline constexpr
#endif

// Split-KV relative-attention decode: each (token, head) row is split into REL_SPLIT_PARTS key ranges whose partials
// (128 accumulators + running peak + total) are merged by a second kernel.
KIDI_SHARED_CONSTANT uint REL_SPLIT_PARTS = 16u;
KIDI_SHARED_CONSTANT uint REL_SPLIT_STRIDE = 130u;

// ---- Eager kernels ----
struct PointwiseGeometry {
    uint count, width, other, heads, mode;
    float epsilon, gate_cap, up_cap;
};
struct QuantizeGeometry {
    uint count;
    float scale;
};
struct GreedyGeometry {
    uint width, parts, final;
};
struct SampleGeometry {
    uint width, parts, top_k;
    float temperature, top_p;
};
struct AudioGeometry {
    uint count, input_length, input_channels, output_length, output_channels;
    int kernel_size, stride, padding, dilation;
    uint snake;
};
struct RouteGeometry {
    uint experts, top;
    float scale;
};
struct MixGeometry {
    uint tokens, width, sources, queries;
    float epsilon;
    uint bf16_mask;
};
struct ConvolutionGeometry {
    uint count, channels, width, ring, groups, flags;
    float scale;
};
struct ClipGeometry {
    uint rows, width, scales;
    float threshold;
};
struct SliceGeometry {
    uint count, outer, src_extent, dst_extent, start, inner;
};
struct ConcatGeometry {
    uint count, inputs, inner, out_extent;
    uint extents[4];
    uint offsets[4];
};
struct CastGeometry {
    uint count, mode;
};
struct BlendGeometry {
    uint width;
    float epsilon;
};
struct QuantizeCacheGeometry {
    uint tokens, width, groups, capacity, mode, head_width;
    float param;
};
struct CausalConvolutionGeometry {
    uint count, channels, kernel_size;
};
struct GatedDeltaGeometry {
    uint tokens, key_heads, value_heads, key_width, value_width;
};
struct MarkovDraftGeometry {
    uint step, rank, vocab, padded_vocab, table_rows, parts;
};

// ---- Attention (eager, Metal 4 MPP) ----
struct RelativeAttentionGeometry {
    uint tokens, heads, key_heads, start, window, extent, width, key_stride, capacity, has_positions;
    float log_alpha, log_floor;
    uint kv_dtype, scale_stride, scale_group, ring_mode, f16_scales;
};
struct AttentionI8Geometry {
    uint tokens, heads, key_heads, key_start, extent, width, key_stride, scale_stride, scale_group;
    float scale;
    uint window;
};

// ---- Linear projections ----
struct LinearGeometry {
    uint rows, width, columns;
};
struct PackedGeometry {
    uint rows, width, columns;
    float input_scale, output_scale;
};
struct GateUpGeometry {
    uint rows, width, columns;
    float input_scale, output_scale, hidden_scale;
};

// ---- VQ experts and VQ KV cache ----
struct HadamardGeometry {
    uint rows, src_cols, dst_cols, block;
};
struct GatherRowsGeometry {
    uint pairs, k_pad, top;
};
struct ExpertBucketGeometry {
    uint pairs, experts, tile_size;
};
struct VqGeometry {
    uint tokens, rows, k_pad, n_groups, row_codes, top, experts;
    float gate_cap, up_cap;
};
struct VqKvQuantGeometry {
    uint tokens, key_heads, capacity, f16_scales, norm_mode, heads_per_tg;
    float norm_param;
};
struct VqRelativeAttentionGeometry {
    uint heads, key_heads, start, window, extent, capacity, has_positions, ring_mode, f16_scales;
    float log_alpha, log_floor;
};

#ifndef __METAL_VERSION__
} // namespace kidi::metal
#endif
#endif
