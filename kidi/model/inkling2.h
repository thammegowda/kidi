#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "kidi/model/model.h"
#include "kidi/checkpoint/prepare.h"
#include "kidi/ops/context.h"
#include "kidi/ops/quantization.h"

namespace kidi::model {

/// Caches of one (layer, loop pass) visit: keys/values by absolute position (on Metal and CUDA, sliding-window
/// layers keep key `p` in ring row `p % local_capacity`) and a ring buffer of the last W inputs of each short
/// convolution (key, value, attention output, MoE output).
struct Inkling2Visit {
    tensor::Tensor key, value;
    tensor::Tensor key_conv, value_conv, attention_conv, mlp_conv;
    tensor::Tensor key_scales, value_scales; // INT8 KV: F32 [capacity, key_heads * groups_per_head]
    std::array<tensor::Tensor, 4> rewind_inputs;
    bool record_rewind = false;
    /// Batched CUDA decode: when positive, every tensor above is a U64 [batch] table of per-request device pointers
    /// and each request's KV caches have this many rows.
    std::int64_t table_rows = 0;
    std::int32_t table_kv_mode = 0; // 0 = BF16/INT8, 2 = VQ4D (F16 scales), 3 = VQ3D (F16 scales).
};

struct Inkling2State : LanguageModelState {
    struct StepInputs {
        tensor::Tensor token, positions, local_positions, conv_slot, tail_slots;
    };
    std::vector<Inkling2Visit> visits;
    std::vector<tensor::Tensor> replay_inputs;
    StepInputs decode_step, prefill_step;
    std::size_t position = 0, capacity = 0, local_capacity = 0;
    struct RewindPoint {
        std::size_t position = 0;
        std::vector<tensor::Tensor> convs;
    };
    /// Convolution rings saved at sparse rewind points (prompt boundaries and periodic decode checkpoints).
    std::vector<RewindPoint> rewind_points;
    /// CPU/Metal speculative verification: rings at `verify_position` plus each visit's `rewind_inputs` allow
    /// rewinding to any position in [verify_position, verify_end].
    std::vector<tensor::Tensor> verify_convs;
    std::size_t verify_position = 0, verify_end = 0;
    /// DSpark MTP draft-head caches and most recent target-step Markov context rows.
    std::vector<tensor::Tensor> draft_keys, draft_values;
    tensor::Tensor draft_markov;
    std::size_t draft_markov_start = 0;
    /// Image soft tokens that replace normalized token embeddings at their positions.
    std::vector<EmbeddingSpan> images;

    auto sequence_position() const noexcept -> std::size_t override { return position; }
    auto attach_embeddings(std::vector<EmbeddingSpan> spans) -> Result<void> override;
    auto sequence_capacity() const noexcept -> std::size_t override { return capacity; }
    auto cache_bytes() const noexcept -> std::size_t override;
};

/// Thinking Machines Inkling-2 text model (`inkling2_loop_text`): block attention residuals, relative-position
/// attention with sinks, short convolutions, a sigmoid-routed MoE and a looped core of layers. CPU uses INT8 experts;
/// CUDA keeps native NVFP4/MXFP8 experts. KV caches are group-32 INT8 on CPU and BF16 (or opt-in INT8) on CUDA and
/// Metal; activations are BF16 (F32 on Metal).
/// `tools/reference/inkling2.py` is the executable specification.
KIDI_MODULE(Inkling2);
class Inkling2Impl : public CausalLanguageModel {
public:
    explicit Inkling2Impl(const YAML::Node& config);
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    static auto create(const YAML::Node& config) -> Result<Inkling2>;
    static auto int8_preparation(const YAML::Node& config) -> Result<checkpoint::Preparation>;
    static auto vq_preparation(const YAML::Node& config) -> Result<checkpoint::Preparation>;

    auto set_checkpoint(const checkpoint::Weights& weights) -> Result<void> override;
    auto set_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> override;
    auto hidden_size() const noexcept -> std::int32_t override { return hidden_; }
    auto vocabulary_size() const noexcept -> std::int32_t override { return vocabulary_; }
    auto max_positions() const noexcept -> std::size_t override { return max_positions_; }
    auto validate_precision(core::InferencePrecision) const -> Result<void> override { return {}; }
    auto set_kv_cache_precision(core::KVCachePrecision precision) noexcept -> void override {
        kv_cache_precision_ = precision;
    }
    auto kv_cache_dtype(std::size_t) const -> Result<tensor::DType> override {
        if (kv_cache_precision_ == core::KVCachePrecision::VQ3D || kv_cache_precision_ == core::KVCachePrecision::VQ4D) {
            if ((device().kind != tensor::DeviceKind::CUDA && device().kind != tensor::DeviceKind::A_GPU) ||
                head_width_ != 128)
                return std::unexpected(
                    Error{ErrorCode::UNSUPPORTED, "Inkling-2 VQ KV caches require CUDA or Metal and head_dim=128"});
            return tensor::DType::U8;
        }
        if (device().kind == tensor::DeviceKind::CPU) return tensor::DType::I8;
        if (kv_cache_precision_ == core::KVCachePrecision::INT8) return tensor::DType::I8;
        if (kv_cache_precision_ == core::KVCachePrecision::FP32)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "Inkling-2 GPU KV caches support BF16, INT8, VQ3D, or VQ4D"});
        return tensor::DType::BF16;
    }
    auto preparation_ns() const noexcept -> std::uint64_t override;
    auto release_workspaces() -> void override;
    auto trim_workspaces() -> void override;
    auto accelerator() const -> std::string_view override;
    auto supports_state_recycling() const noexcept -> bool override { return true; }
    auto supports_prompt_lookup() const noexcept -> bool override { return true; }
    auto supports_self_draft() const noexcept -> bool override { return device().kind == tensor::DeviceKind::A_GPU; }
    auto load_draft_head(const std::filesystem::path& directory) -> Result<void> override;
    auto self_draft(LanguageModelState& state, std::int32_t last_token, std::size_t limit,
                    std::vector<std::int32_t>& drafts) -> Result<void> override;
    auto prefill_chunk_size(std::size_t requested) const -> std::size_t override;
    auto supports_device_tokens() const -> bool override;
    auto create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> override;
    auto grow_state(LanguageModelState& state, std::size_t capacity) -> Result<void> override;
    auto rewind(LanguageModelState& state, std::size_t position) -> Result<void> override;
    auto mark_rewind_point(LanguageModelState& state) -> Result<void> override;
    auto rewind_floor(const LanguageModelState& state, std::size_t position) const -> std::size_t override;
    auto supports_sparse_rewind() const noexcept -> bool override { return true; }
    auto prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> override;
    auto forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits = false,
                 tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
    auto select_token(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_tokens = false,
                      tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
    auto select_batch_tokens(std::span<const std::int32_t> tokens, std::span<LanguageModelState* const> states)
        -> Result<tensor::Tensor> override;
    auto forward_device_token(const tensor::Tensor& token, LanguageModelState& state)
        -> Result<tensor::Tensor> override;

private:
    static auto int8_checkpoint(const YAML::Node& config, const checkpoint::Weights& weights) -> Result<StateDict>;
    static auto vq_checkpoint(const YAML::Node& config, const checkpoint::Weights& weights) -> Result<StateDict>;
    auto load_prepared_checkpoint(const checkpoint::Weights& weights) -> Result<void>;
    auto load_prepared_vq_checkpoint(const checkpoint::Weights& weights) -> Result<void>;
    struct LinearBinding {
        tensor::Tensor dense;
        ops::PackedWeight packed{};
        bool is_packed = false;
    };
    struct ControllerWeights {
        LinearBinding down, gain_forget;
    };
    struct LayerWeights {
        bool is_local = false;
        std::array<tensor::Tensor, 3> attn_norms;
        tensor::Tensor attn_query, mlp_query, loop_query;
        tensor::Tensor mlp_norm, attn_sconv, mlp_sconv, k_sconv, v_sconv;
        tensor::Tensor q_l2_clip, rel_l2_clip;
        std::int64_t rel_extent = 0, rel_width = 0;
        LinearBinding rel_proj_t;
        LinearBinding qrg_sink, wq, wr, wgate, wsink;
        LinearBinding wkv_dv, wk_dv, wv_dv;
        LinearBinding wk_taps, wk_only, wtaps_k;
        LinearBinding wv_taps, wv_only, wtaps_v;
        LinearBinding wo_ud, router_gate;
        tensor::Tensor gate_bias_host, gate_bias_device;
        std::array<ControllerWeights, 4> controllers;
    };
    struct ModelWeights {
        tensor::Tensor embed, embed_norm, output_query, final_norm, logit_cap, inverse_logit_cap, ones_head;
        LinearBinding unembed;
    };
    struct BlockList {
        static constexpr std::size_t INLINE_CAP = 16;
        std::array<tensor::Tensor, INLINE_CAP> inline_items{};
        std::vector<tensor::Tensor> overflow;
        std::size_t count = 0;

        auto push_back(tensor::Tensor value) -> void {
            if (count < INLINE_CAP) {
                inline_items[count++] = std::move(value);
                return;
            }
            if (overflow.empty()) {
                overflow.reserve(count * 2);
                for (auto& item : inline_items) overflow.push_back(std::move(item));
            }
            overflow.push_back(std::move(value));
            ++count;
        }
        auto span() noexcept -> std::span<tensor::Tensor> {
            return count <= INLINE_CAP ? std::span(inline_items.data(), count) : std::span(overflow.data(), count);
        }
        auto span() const noexcept -> std::span<const tensor::Tensor> {
            return count <= INLINE_CAP ? std::span(inline_items.data(), count) : std::span(overflow.data(), count);
        }
        auto size() const noexcept -> std::size_t { return count; }
        auto clear() noexcept -> void {
            const auto limit = std::min(count, INLINE_CAP);
            for (std::size_t i = 0; i < limit; ++i) inline_items[i] = {};
            overflow.clear();
            count = 0;
        }
    };
    /// Completed AttnRes blocks and the current partial block (BF16/F32 [tokens, hidden]).
    struct Stream {
        BlockList blocks;
        tensor::Tensor partial;
    };
    static constexpr std::size_t DRAFT_BLOCK = 8;
    struct DraftHead;
    auto weight(const std::string& name) const -> const tensor::Tensor&;
    auto embed(const tensor::Tensor& ids) -> tensor::Tensor;
    auto project_bf16(const tensor::Tensor& input, const LinearBinding& binding) -> tensor::Tensor;
    auto bind_runtime_weights() -> void;
    auto allocate_draft_caches(Inkling2State& state, std::size_t capacity) -> void;
    auto store_draft_context(std::span<const tensor::Tensor> features, const tensor::Tensor& positions,
                             Inkling2State& state) -> void;
    auto visit(std::int32_t layer, Stream stream, Inkling2Visit& cache, const tensor::Tensor& positions,
               const tensor::Tensor& local_positions, const tensor::Tensor& conv_slot, const tensor::Tensor& tail_slots,
               std::span<const tensor::Tensor> bank) -> Stream;
    auto attention(std::int32_t layer, const std::array<tensor::Tensor, 3>& inputs, Inkling2Visit& cache,
                   const tensor::Tensor& positions, const tensor::Tensor& local_positions,
                   const tensor::Tensor& conv_slot, const tensor::Tensor& tail_slots) -> tensor::Tensor;
    auto blend(std::int32_t layer, std::size_t stream_index, const tensor::Tensor& destination,
               const tensor::Tensor& message, const tensor::Tensor& norm) -> tensor::Tensor;
    auto moe(std::int32_t layer, const tensor::Tensor& input) -> tensor::Tensor;
    // Top-k routing computed on the host: per-expert (token, weight) lists, flattened expert-major into tokens/scales.
    struct HostRoutes {
        std::vector<std::vector<std::pair<std::int32_t, float>>> by_expert;
        std::vector<std::int32_t> tokens;
        std::vector<float> scales;
    };
    auto route_on_host(std::int32_t layer, const tensor::Tensor& router_logits) -> HostRoutes;
    // Fused CPU INT8 expert kernels; nullopt when a routed expert is not row-wise INT8.
    auto moe_cpu_fused(std::int32_t layer, const tensor::Tensor& input, const HostRoutes& routes)
        -> std::optional<tensor::Tensor>;
    auto moe_per_expert(std::int32_t layer, const tensor::Tensor& input, const HostRoutes& routes) -> tensor::Tensor;
    auto bind_local_kv_packed(const std::map<std::string, tensor::Tensor, std::less<>>& weights,
                              std::map<std::string, ops::PackedWeight, std::less<>>& packed) const -> void;
    auto convolve(const tensor::Tensor& input, tensor::Tensor& state, const tensor::Tensor& weight,
                  const tensor::Tensor& taps, const tensor::Tensor& conv_slot, const tensor::Tensor& tail_slots,
                  float scale, const tensor::Tensor& residual = {}, std::optional<tensor::DType> output_dtype = {},
                  tensor::Tensor* saved_input = nullptr, bool fuse_single_update = true) -> tensor::Tensor;
    auto save_convolution_input(tensor::Tensor& saved, const tensor::Tensor& input) -> void;
    auto snapshot_verification(Inkling2State& state) -> void;
    auto stage_host_step(std::span<const std::int32_t> tokens, Inkling2State& state, bool all_logits,
                         std::optional<ops::TokenOutput> select, tensor::Tensor* hidden, bool need_logits = true)
        -> Result<tensor::Tensor>;
    auto run_forward(const tensor::Tensor& ids, const tensor::Tensor& positions, const tensor::Tensor& local_positions,
                     const tensor::Tensor& conv_slot, const tensor::Tensor& tail_slots, Inkling2State& state,
                     std::int64_t T, bool all_logits, std::optional<ops::TokenOutput> select, tensor::Tensor* hidden,
                     bool need_logits = true) -> tensor::Tensor;
    auto execute_step(const tensor::Tensor& ids, const tensor::Tensor& positions, const tensor::Tensor& local_positions,
                      const tensor::Tensor& conv_slot, const tensor::Tensor& tail_slots,
                      std::span<Inkling2Visit> visits, std::span<const EmbeddingSpan> images, std::size_t position,
                      std::int64_t T, bool all_logits, std::optional<ops::TokenOutput> select, tensor::Tensor* hidden,
                      bool need_logits = true, Inkling2State* draft_state = nullptr) -> tensor::Tensor;
    auto make_context() const -> std::unique_ptr<ops::Context>;
    auto local(std::int32_t layer) const -> bool;
    auto schedule() const -> std::vector<std::int32_t>;
    auto cache_capacities(std::size_t capacity) const -> std::pair<std::size_t, std::size_t>;

    std::int32_t hidden_, layers_, heads_, key_heads_, head_width_, vocabulary_, padded_vocabulary_;
    std::int32_t experts_, experts_per_token_, intermediate_, block_, window_, relative_extent_;
    std::int32_t core_start_, core_end_, passes_;
    std::size_t max_positions_;
    float route_scale_, gate_cap_, up_cap_, logit_cap_, qk_clip_, relative_clip_, log_alpha_, log_floor_;
    std::vector<std::int32_t> local_layers_;
    std::map<std::string, tensor::Tensor, std::less<>> weights_;
    std::map<std::string, ops::PackedWeight, std::less<>> packed_; // CPU/GPU INT8 or Q4 dense projections
    ops::PackedWeight embed_q4_{}; // Optional resident Q4 embedding table
    struct ExpertWeight {
        tensor::Tensor values, scales, global;
        ops::BlockScaledFormat format = ops::BlockScaledFormat::NVFP4;
        std::int32_t group_size = 0;
        tensor::Tensor codebook;
        auto block_scaled() const -> ops::BlockScaledWeight {
            return {format, values, scales, global, group_size, codebook};
        }
    };
    std::vector<std::vector<std::array<ExpertWeight, 2>>> experts_weights_; // [layer][expert] = {w13, w2}
    // Native checkpoint storage stacked over experts ([layer] = {w13, w2}) for device-routed decode; empty otherwise.
    std::vector<std::array<ExpertWeight, 2>> stacked_experts_;
    ModelWeights runtime_;
    std::vector<LayerWeights> layer_weights_;
    tensor::Tensor embed_staging_;
    core::KVCachePrecision kv_cache_precision_ = core::KVCachePrecision::AUTO;
    std::unique_ptr<ops::Context> context_;
    Inkling2State::StepInputs batch_step_;
    /// Host U64 [visits, batch] pointer tables per cache kind (key, value, four conv rings, INT8 scales).
    std::array<tensor::Tensor, 8> batch_tables_;
    std::shared_ptr<DraftHead> draft_head_;
    std::vector<std::int32_t> draft_taps_;
};

} // namespace kidi::model
