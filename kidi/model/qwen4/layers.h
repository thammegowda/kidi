#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kidi/checkpoint/weights.h"
#include "kidi/model/decoder.h"
#include "kidi/model/qwen3_5/layers.h"

namespace kidi::layers {

/// Qwen4 additions to a Qwen3.5 decoder. `mixer.common.intermediate` is the shared expert's width.
struct Qwen4Shape {
    Qwen3_5Shape mixer;
    std::int32_t streams, mix_rank;
    std::int32_t experts, routed_experts, expert_width;
    std::int32_t index_heads, index_width, index_group, index_budget;
    std::int32_t ngram_size, ngram_width, ngram_kernel, eos;
};

/// RMS normalization of every residual stream row with per-stream weights, times a constant `scale`. Flattens
/// [tokens, streams, hidden] to [tokens, streams * hidden].
KIDI_MODULE(StreamNorm);
class StreamNormImpl : public Module {
public:
    StreamNormImpl(const Qwen4Shape& shape, float scale);
    auto forward(ops::Context& context, const Tensor& streams) const -> Tensor;
    auto after_add(ops::Context& context, const Tensor& streams, const Tensor& update, const Tensor& shares) const
        -> std::array<Tensor, 2>;

private:
    Tensor weight_;
    float epsilon_, scale_;
};

/// Low-rank gated mixing of the residual streams into one block input, plus each stream's share of the block output.
KIDI_MODULE(HyperConnection);
class HyperConnectionImpl : public Module {
public:
    HyperConnectionImpl(const Qwen4Shape& shape, bool inject);
    struct Mixed {
        Tensor input;  // [1, tokens, hidden]
        Tensor shares; // [tokens, mix_rank + streams], ending in the stream_add logits; undefined without injection
    };
    auto forward(ops::Context& context, const Tensor& streams) const -> Mixed;
    auto forward_after_add(ops::Context& context, const Tensor& streams, const Tensor& update,
                           const Tensor& shares) const -> std::pair<Tensor, Mixed>;

private:
    auto mix_normalized(ops::Context& context, const Tensor& normed) const -> Mixed;
    StreamNorm norm_;
    Linear down_, up_;
    std::int64_t streams_, mix_rank_;
    bool inject_;
};

/// Softmax-routed NVFP4 experts plus a sigmoid-gated shared expert. Requires CUDA.
KIDI_MODULE(Qwen4Experts);
class Qwen4ExpertsImpl : public Module {
public:
    explicit Qwen4ExpertsImpl(const Qwen4Shape& shape);
    /// Stacks the checkpoint's separate expert matrices under `prefix` on the module's device.
    auto load_experts(const checkpoint::Weights& weights, const std::string& prefix) -> void;
    auto weight_format() const noexcept -> ops::BlockScaledFormat { return gate_up_.format; }
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor;

private:
    Linear router_, shared_gate_;
    GatedFeedForward shared_;
    ops::BlockScaledWeight gate_up_{}, down_{};
    Tensor one_;
    std::int32_t experts_, routed_, width_, hidden_;
};

/// Limits full attention to the highest-scoring groups of consecutive tokens once the context exceeds a token budget.
KIDI_MODULE(TokenIndexer);
class TokenIndexerImpl : public Module {
public:
    explicit TokenIndexerImpl(const Qwen4Shape& shape);
    /// Stores this step's keys. With `groups`, the rotary tables at every group's first position, also selects groups
    /// and returns the attention mask; without, every token is visible. Selection runs on the host.
    auto select(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state, const Qwen3_5Step& step,
                const model::RotaryTables* groups) const -> Tensor;

private:
    Linear projection_;
    RmsNorm query_norm_, key_norm_;
    Tensor mean_;
    std::int32_t heads_, width_, group_, budget_, rotary_width_;
};

/// Adds hashed n-gram embeddings to the residual streams. Storage follows the routed experts' weight format.
KIDI_MODULE(NgramMemory);
class NgramMemoryImpl : public Module {
public:
    explicit NgramMemoryImpl(const Qwen4Shape& shape);
    auto load_table(const checkpoint::Weights& weights, const std::string& prefix, ops::BlockScaledFormat format,
                    bool host_table) -> void;
    /// Allocates the convolution history and recent tokens of an empty request.
    auto reset(Qwen3_5LayerState& state) const -> void;
    auto forward(ops::Context& context, Tensor& streams, const Tensor& tokens, Qwen3_5LayerState& state) const -> void;

private:
    auto lookup_on_host(ops::Context& context, const Tensor& tokens, Tensor& recent) const -> Tensor;

    Linear key_, value_;
    StreamNorm key_norm_, query_norm_, output_norm_;
    Tensor table_, table_scales_, parameters_; // NVFP4 rows with E4M3 scales; I64 hash parameters
    Tensor convolution_;        // [streams * hidden, (kernel - 1) * dilation + 1], zeros between taps
    std::vector<std::int64_t> host_parameters_;
    std::array<float, 256> decoded_codes_{};
    ops::Context::NgramHash hash_;
    std::int64_t streams_, hidden_, width_, kernel_;
};

KIDI_MODULE(Qwen4Block);
class Qwen4BlockImpl : public Qwen3_5MixerBlock {
public:
    struct PendingStreams {
        Tensor streams, update{}, shares{};
        auto materialize(ops::Context& context) -> Tensor;
    };

    Qwen4BlockImpl(const Qwen4Shape& shape, bool linear, bool sigmoid_gate, bool ngrams);
    auto forward(ops::Context& context, Tensor streams, Qwen3_5LayerState& state, const Qwen3_5Step& step) const
        -> Tensor override;
    /// Leaves the MoE update for the next block's fused add and normalization.
    auto forward_pending(ops::Context& context, PendingStreams pending, Qwen3_5LayerState& state,
                         const Qwen3_5Step& step) const -> PendingStreams;
    /// Rotary tables of the token-indexer groups while the context exceeds its budget, or null.
    auto set_groups(const model::RotaryTables* groups) -> void { groups_ = groups; }
    auto experts() const -> Qwen4ExpertsImpl& { return *experts_; }
    auto ngrams() const -> NgramMemoryImpl* { return ngrams_.ptr().get(); }

private:
    HyperConnection mixer_streams_, expert_streams_;
    Qwen4Experts experts_;
    TokenIndexer indexer_{nullptr};
    NgramMemory ngrams_{nullptr};
    const model::RotaryTables* groups_ = nullptr;
};

} // namespace kidi::layers
