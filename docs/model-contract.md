# Model & Checkpoint Loading Specification

This document describes Kidi's model hierarchy, task interfaces, checkpoint mapping engine, and manifest contract as implemented across [core/](../kidi/core), [checkpoint/](../kidi/checkpoint), [model/](../kidi/model), and [inference/](../kidi/inference).

---

## 1. Layering & Ownership

```
┌──────────────────────────────────────────────────────────────────────────┐
│  kidi::inference   Task runners: tokenization, audio/image extraction,   │
│                    KV-cache scheduling, greedy/beam/MTP/TTS loops        │
│                    (Generator, Translator, Transcriber, Synthesizer)     │
├──────────────────────────────────────────────────────────────────────────┤
│  kidi::model       Model base, task interfaces, config validation,       │
│                    checkpoint state_mapping_specs, typed forward steps   │
├──────────────────────────────────────────────────────────────────────────┤
│  kidi::layers      Reusable Module blocks (Linear, RmsNorm,              │
│                    TokenEmbedding, GatedFeedForward, fused attention)    │
├──────────────────────────────────────────────────────────────────────────┤
│  kidi::checkpoint  Format-agnostic config.json, Hub dir, Safetensors &   │
│                    GGML/GGUF readers, zero-copy StateMappingSpec engine  │
├──────────────────────────────────────────────────────────────────────────┤
│  kidi::ops / graph / runtime / tensor                                    │
│                    Eager ops, replay capture, CPU/CUDA/Metal/Vulkan/WASM │
└──────────────────────────────────────────────────────────────────────────┘
```

### Core Design Rules

1. **Additive task hierarchy + multimodal composition**:
   - Models that predict target-text tokens $P(y_t \mid y_{<t}, \text{state})$ form the `LanguageModel` subtree (`CausalLanguageModel` and `EncoderDecoderModel` $\to$ `{Seq2SeqModel, SpeechRecognitionModel}`).
   - Auxiliary and non-token models (`DraftLanguageModel`, `ModalityEncoder` $\to$ `VisionModel`, and `SpeechSynthesisModel`) derive directly from `Model`.
   - Multimodal inputs feed `CausalLanguageModel` via generic `EmbeddingSpan` soft-token attachments on `LanguageModelState` rather than creating $2^M$ modality subclasses.
2. **Fused projections in `layers/`**:
   - Self-attention uses fused `qkv_proj` (or `q_proj` + `kv_proj` when QAT calibration scales, bit-widths, or KV-sharing differ between Q and KV); cross-attention uses `q_proj` + `kv_proj`; gated MLPs use `gate_up_proj`.
3. **Model-owned rules, general loader**:
   - [checkpoint/](../kidi/checkpoint) has zero dependencies on [model/](../kidi/model). Each model declares its own `state_mapping_specs()`; `Weights::mapped(...)` handles renaming, concatenation, scalar equality checks, and unused-key filtering uniformly for unfused, pre-fused, and pre-bound GPU checkpoints.
4. **Straight-line checkpoint preparation**:
   - `Module::set_state(...)` binds exact, already-mapped `StateDict` tensors to registered parameter slots.
   - `Model::set_checkpoint(...)` calls the non-virtual helper `prepare_checkpoint(weights)` and runs any model-specific quantization or validation in straight top-to-bottom code.

---

## 2. Unified `config.json` & Directory Contract

Every model directory (local or `<hub_cache>/<owner>/<repo>/`) stores `config.json`, weights, and companion assets as regular files:

| Task (`model::Task`) | `model.type` | Implementation | Companion Files in Directory | Fused Projections |
|---|---|---|---|---|
| `TEXT_GENERATION` | `gemma4` (HF `gemma4` or `gemma4_text`) | `Gemma4Impl` (+ optional `Gemma4VisionImpl`, `Gemma4AssistantImpl`) | `config.json`, `model.safetensors`, `tokenizer.json`, optional `lm_head.hnsw` | `kv_proj`, `gate_up_proj` (`q_proj` separate for QAT scales & shared KV) |
| `TEXT_GENERATION` | `qwen3_5` (HF `qwen3_5` or `qwen3_5_text`) | `Qwen3_5Impl` (CPU, CUDA, Metal; hybrid Gated DeltaNet + gated full attention, M-RoPE) + optional `Qwen3_5VisionImpl` (images) | `config.json`, `model.safetensors` or `model.safetensors.index.json` + shards, `tokenizer.json`, `tokenizer_config.json` | `in_proj` (GDN qkv/z/b/a), `qkv_proj`, `gate_up_proj` |
| `TEXT_GENERATION` | `qwen4_moe` (HF `qwen4_moe` or `qwen4_moe_text`) | `Qwen4Impl` (CUDA; extends `Qwen3_5Impl` with hyper-connected residual streams, routed NVFP4 experts, indexed full attention and n-gram embeddings) + optional `Qwen3_5VisionImpl` | `config.json`, `model.safetensors.index.json` + shards, `tokenizer-compat/tokenizer.json`, `tokenizer_config.json` | `in_proj` (GDN qkv/z/b/a), `qkv_proj`, `shared_expert.gate_up_proj` |
| *(Backbone LLM)* | `qwen3` | `Qwen3Impl` | Embedded under `llm_config` or standalone `config.json` + `model.safetensors` | `qkv_proj`, `gate_up_proj` |
| `TRANSLATION` | `rtg_transformer_nmt` | `TransformerImpl` | `config.json`, `model.safetensors`, `tokenizer.src.json`, `tokenizer.tgt.json` | `qkv` (self-attn), `source` (`kv` cross-attn) |
| `SPEECH_RECOGNITION` | `whisper` | `WhisperImpl` | `config.json`, `model.safetensors` (or GGML `.bin`), `tokenizer.json`, `preprocessor_config.json`, `generation_config.json` | `qkv_proj` (self-attn), `kv_proj` (cross-attn) |
| `TTS` | `omnivoice` | `OmniVoiceImpl` (composes `Qwen3Impl` + `HiggsDecoderImpl`) | `config.json`, `model.safetensors`, `tokenizer.json`, `synthesis_template.jinja` | `llm.*.qkv_proj`, `llm.*.gate_up_proj` |
| `TTS` | `kokoro` | `KokoroImpl` | `config.json`, `model.safetensors`, `lexicon-us.tsv` | Conv / LSTM / AdaIN blocks |

`checkpoint::load_config(directory)` reads `config.json`, normalizes Hugging Face `model_type` / `architectures` into `config["model"]["type"]`, and resolves companion file paths (`weights_file`, `tokenizer_file`, etc.).
Hugging Face `_text` names are aliases of their canonical package; `text_config`, a wrapped `model`, and flat model
configs are accepted without duplicating package metadata.
Vision packages also supply `vision.tokenizer` marker metadata (`placeholder`, `prefix`, `suffix`). Tokenizers++
expands those markers and returns exact soft-token spans; Kidi owns image decoding, vision encoding, and cache identity.

`CausalLanguageModel` takes `CausalModelConfig` for hidden size, effective vocabulary size, maximum positions, and
state recycling. Its public `set_checkpoint(weights, RuntimeQuantization)` delegates to `load_checkpoint`; the
default maps and loads registered parameters, and rejects nonzero weight packing unless the model overrides that hook.
The one-argument form selects checkpoint precision. KV-cache precision selection is shared; each model still decides
which storage dtypes it supports.

Qwen3 and Qwen3.5 share dimension parsing/validation, projection mapping rules, and device-targeted rotary
tables through `model/decoder.h`, with common layer dimensions in `layers/decoder.h`. Their attention and
request lifecycles remain separate: Qwen3 is an INT8 backbone with bidirectional/segmented attention;
Qwen3.5 is a causal decoder with KV and recurrent state. Qwen3.5 runs text on CPU, CUDA and Metal and images on
CPU; video input is a follow-up goal, not a permanent restriction. The Qwen3.5-4B
checkpoint has a vision encoder but no native audio encoder. Image soft tokens use interleaved M-RoPE positions
(`mrope_positions`/`mrope_tables`); a request's `image_tokens` (default 280) caps the resized image at
`image_tokens * 32 * 32` pixels, a tighter bound than Transformers' 16.7M-pixel default. The 65,536-pixel minimum
is a target, but the token cap takes priority when the budget is small or rounding prevents satisfying both.
On CUDA, Qwen3.5 and Qwen4 apply partial RoPE in one pass that rotates the head prefix and preserves the tail.

Qwen4 runs NVIDIA's `@nvidia/Qwen4-35B-A3B-NVFP4` checkpoint on CUDA; other devices and unquantized experts are
rejected. Routed experts always use their 4-bit checkpoint weights (E2M1 values, E4M3 scales for groups of 16 and one
FP32 factor per expert) with unquantized activations. `checkpoint` precision keeps the remaining projections in BF16;
`q8` packs the larger ones to INT8. The n-gram table uses the routed experts' NVFP4 format regardless of dense
precision. Kidi converts the FP8 checkpoint shards in bounded chunks at load, storing an E4M3 scale per 16 E2M1
values (about 10.7 GiB total). GPU lookup dequantizes only the chosen rows into the activation dtype. Explicit
contexts above 524,288 store the same packed table in CPU memory and stage the gathered rows; decode then runs
eagerly. CUDA `auto` KV uses dynamic INT8 for `checkpoint` and `q8` (group-32 F32 scales); explicit `-k bf16`
preserves BF16 KV, and `-q bf16` defaults to BF16 KV. The token indexer's separate auxiliary keys remain BF16.
To reserve a 512K INT8 KV cache for one request, use
`--context-size 524288 --cache-tokens 524288 --max-active 1` with `serve` or `generate`. The INT8 reservation was
verified on an RTX A6000 with `-q checkpoint` and a short prompt, not a full 512K prefill.
For `kidi agent`, `--context-size 524288` sets the managed server budget. Full attention sees every token up to
`indexer_budget` (2048); beyond it, each full-attention layer selects token groups on the host, which costs one GPU
synchronization per layer and step. The tokenizer is read
from `tokenizer-compat/` because the root tokenizer is a tiktoken model. The checkpoint's MTP module is ignored.
Qwen4 serving uses 1,024-token CUDA prefill chunks by default instead of Qwen3.5's 512. The larger step reuses
routed expert weights across more tokens at the cost of more temporary GPU memory.
On SM8x CUDA devices, large per-channel W8A16 prefill projections use a two-stage pipeline to fit more blocks
in shared memory. The checkpoint weights, BF16 activations and short decode kernels are unchanged.
Narrow BF16 down-and-inject projections can split the depth across two CUDA blocks when the prefill grid would
otherwise occupy at most one wave of blocks. The partials are summed in FP32 before the BF16 output is written.
Qwen4 fuses each block's hyper-connection down and inject weights at load. The SiLU and residual-add kernels
consume the corresponding columns of the combined projection without copying them out.
In BF16 prefill, the hyper-connection up projection applies sigmoid and mixes the normalized streams in its
CUDA GEMM epilogue, without storing the full gate tensor. Short decode steps keep the vector projection path.
One CUDA kernel applies the pending FP32 residual update and produces RMS-normalized rows, both inside a block and at
the next block's entrance. The n-gram layer materializes the update before changing the streams. Gated DeltaNet fuses
the output cast, RMS normalization, and sigmoid gate for CUDA head widths up to 256, keeping the same rounding.
Grouped gate/up and down projections look up BF16 scale factors prepared per expert at load. This replaces repeated
FP8 scale conversions without expanding the packed NVFP4 weights or changing the single-row kernels.
Aligned routed expert weights and scales are tiled at load without keeping a second copy. Large gate/up prefill steps
reuse a fixed grid of CUDA blocks across the active expert tiles; decode keeps its short-step launch strategy.
On SM8x, long BF16 Gated DeltaNet prefill steps reuse a four-token convolution window in registers before writing FP32
outputs. The recurrence and convolution history are unchanged.

### Quantized export

`kidi export -m MODEL -o DESTINATION --precision FORMAT [--backend cuda:0]` writes a portable, sharded safetensors
package that keeps the source tensor names:

| Format | Stored tensors |
|---|---|
| `q8` | compressed-tensors `pack-quantized`: `weight_packed`, `weight_scale`, `weight_shape` |
| `q4-asym` | affine INT4 with MSE clipping and `--group-size` groups: the same tensors plus a packed `weight_zero_point` |
| `nvfp4` | `nvfp4-pack-quantized`: E2M1 values, E4M3 group-16 scales, F32 `weight_global_scale` |

In memory, `q4-asym` keeps a U8 scale and a U8 zero point per group and one FP32 factor per output row:
`weight = factor * scale * (code - zero)`. The largest scale of each row is 255, so loading recovers this form from the
exported FP32 scales. Packages from other tools, and WebGPU, keep FP32 scales. On CPU, affine INT4 supports multiples
of 32, group 16 for widths up to 32, and group 8 for widths up to 16. Other groups return `UNSUPPORTED` instead of
using a scalar fallback. Use group 32 for large CPU projections. Tiny symmetric projections dequantize once and then
use dense SIMD.

A model can also have a format of its own, returned by its descriptor's `preparation` hook: `vq3d-compact` for
Inkling-2 and `q8` for Whisper. That conversion is cached beside the source checkpoint, and the exported package shares
the file when both are on one filesystem. Formats a model cannot load back are refused.

In the three portable formats, embeddings and vision stay in their source precision, matching vLLM's W8A16 convention. The weights to quantize come
from the model's `state_mapping_specs()`, so a model needs no export code. To load an exported package, a model calls
`Model::exported_format`, `prepare_packed_checkpoint` and `load_packed_linears` from its `load_checkpoint`;
Gemma 4 (except QAT packages, which are already quantized) and Qwen3.5 do so. Pass the
exported directory or Hub ID directly; Kidi does not guess a sibling checkpoint name. Models that override
`supports_weight_format` also accept `--precision q4-asym` and `--precision nvfp4` on a full-precision checkpoint.
Metal has no E2M1 kernels, so it widens `nvfp4` weights to group-16 INT8 at load. No weight is rounded, but they take
about 1.25 bytes each instead of 0.56.

Assistant response parsing uses a fixed streaming core and explicit format registry in `kidi/text/tool/`;
new wire formats register in `formats.cpp` and add their source to CMake without changing `parse_assistant_response`
or `AssistantResponseStream`.

For Qwen3.5 CPU inference, `--precision q8` or `--precision q4` quantizes projections and the output head
in memory at load time, using the configured worker pool. These explicit low-bit modes use packed operators
for both prefill and decode without requiring `--packed-prefill`; embeddings and recurrent state stay floating
point. The source checkpoint is unchanged, and quantization is repeated on each process start. On Metal
(`--backend mps`), the same modes pack projections and the output head from the host checkpoint and bind only
the packed weights on the GPU, so full-precision projection copies never occupy unified memory.

Generation uses each checkpoint's chat template rather than model-specific prompt markup. Stop, padding and BOS
token IDs come from the root/text `config.json`, then the tokenizer's configured special tokens;
`generation_config.json` is not read. The tokenizer EOS and any `stop_tokens` named in the package spec
(Gemma's `<|tool_response>`) are added as stops. EOS may be a single ID or a list; absent padding/BOS IDs use
the first EOS ID. Raw prompts do not require a chat template. Parameter dtype comes from `dtype`/`torch_dtype`;
older exports without either use the largest uncompressed floating tensor. Quantization metadata remains available to the model; only
`quant_method: gemma` selects the native Gemma QAT execution policy. Padded embeddings are supported when the
model exposes tokenizer-sized output logits.

---

## 3. Checkpoint State Mapping (`checkpoint::Weights`)

Declared in [weights.h](../kidi/checkpoint/weights.h):

```cpp
namespace kidi::checkpoint {

enum class StateMappingOp {
    CONCAT,    // 1 source: zero-copy rename; N sources: concatenate along concat_axis
    IDENTICAL, // Verify all sources have identical dtype, shape, and bytes; keep as destination
    IGNORE,    // Drop matching keys (e.g., unused modalities or shared-KV layer tensors)
};

struct StateMappingSpec {
    std::vector<std::string> sources; // Regex anchor + "$1", "$2" templates (or "0:<ref>" zero tensor)
    std::string destination;
    std::int64_t concat_axis = 0;
    StateMappingOp op = StateMappingOp::CONCAT;
};

auto prefix_state_mappings(std::string_view source_prefix, std::string_view destination_prefix,
                           std::span<const StateMappingSpec> mappings) -> std::vector<StateMappingSpec>;

class Weights {
public:
    static auto load(const std::filesystem::path& path,
                     std::span<const StateMappingSpec> mappings = {}) -> Result<Weights>;
    static auto save(const std::filesystem::path& path, const StateDict& state) -> Result<void>;

    auto mapped(std::span<const StateMappingSpec> mappings) const -> Result<Weights>;
    auto add(std::string name, tensor::Tensor value) -> Result<void>;

    auto contains(std::string_view name) const -> bool;
    auto size() const noexcept -> std::size_t;
    auto names() const -> std::vector<std::string>;
    auto tensor(std::string_view name) const -> Result<tensor::Tensor>;
    auto float32_tensor(std::string_view name) const -> Result<tensor::Tensor>;
    auto state_dict() const -> Result<StateDict>;
};

} // namespace kidi::checkpoint
```

Invariants of `Weights::mapped(specs)`:
1. **Idempotent on pre-fused checkpoints**: If `destination` already exists (and is not itself in `sources`), the rule is skipped. The same `state_mapping_specs()` handles raw Hugging Face unfused checkpoints, Kidi pre-fused checkpoints, and WebGPU pre-fused device buffers.
2. **Zero-copy contiguous concatenation**: When `op == CONCAT`, `concat_axis == 0`, and source byte spans are adjacent in memory, `Weights::mapped` creates a single zero-copy view. Non-contiguous sources allocate once and release their source mmap pages.
3. **Partial-bias synthesis**: Prefixing a source template with `"0:"` synthesizes a zero tensor matching the referenced tensor's shape and dtype (used for Whisper `k_proj`, which has no bias alongside `q_proj` and `v_proj` biases).
4. **Composable**: Composite architectures reuse child rules with `prefix_state_mappings("llm.", "llm.", child->state_mapping_specs())`.

---

## 4. Class Hierarchy

```text
core::Module                                  Parameter registration, submodules, tied aliases, set_state
  └── model::Model                            state_mapping_specs, set_checkpoint, prepare_checkpoint,
        │                                     preparation_ns, release_workspaces
        │
        ├── model::LanguageModel              Target-text token predictors P(y_t | y_<t, state)
        │     ├── model::CausalLanguageModel  Decoder-only + multimodal EmbeddingSpans -> Generator
        │     │     └── Gemma4Impl
        │     └── model::EncoderDecoderModel  Cross-attended EncoderMemory + decoder cache
        │           ├── model::Seq2SeqModel           [Text  -> Text]  TransformerImpl -> Translator
        │           └── model::SpeechRecognitionModel [Audio -> Text]  WhisperImpl     -> Transcriber
        │
        ├── model::DraftLanguageModel         Hidden-state speculative MTP drafter (Gemma4AssistantImpl)
        │
        ├── model::ModalityEncoder            Raw media -> [1, N, output_dim] soft tokens
        │     └── model::VisionModel          Gemma4VisionImpl -> Generator
        │
        └── model::SpeechSynthesisModel       Text + voice -> PCM audio sessions -> Synthesizer
              └── OmniVoiceImpl (composes Qwen3Impl + HiggsDecoder), KokoroImpl
```

Internal submodules composed inside a parent model (such as `Qwen3Impl` used as `OmniVoiceImpl`'s backbone without an `lm_head`) contribute their `state_mapping_specs()` to the enclosing `Model` via `prefix_state_mappings`.

---

## 5. Core & Model Contracts

### 5.1 `core::Module`

Declared in [module.h](../kidi/core/module.h). Layers and models register parameters and child modules during construction under a `ModuleScope`, and bind exact `StateDict` tensors afterward:

```cpp
namespace kidi::core {

struct ParameterSpec {
    std::vector<std::int64_t> shape;
    tensor::DType dtype;
    tensor::Device device;
    std::string alias;
};
using ParameterSpecMap = std::map<std::string, ParameterSpec, std::less<>>;

class Module {
public:
    virtual ~Module() = default;

    auto device() const noexcept -> tensor::Device;
    auto state_dict() const -> StateDict;
    auto parameter_specs() const -> ParameterSpecMap;

    /// Binds already-named, already-typed tensors to registered slots (transfers to each slot's Device).
    /// Set `copy = true` to copy into fresh storage instead of sharing same-device host buffers.
    auto set_state(const StateDict& state, bool strict = true, bool copy = false) -> Result<void>;

protected:
    auto register_parameter(std::string name, tensor::Tensor& parameter, std::vector<std::int64_t> shape,
                            tensor::DType dtype = module_dtype, bool allocate = allocate_parameters,
                            std::optional<tensor::Device> storage_device = {}) -> void;
    auto register_module(std::string name, std::shared_ptr<Module> module) -> void;
    auto tie_parameter(std::string alias, std::string target) -> void;
};

} // namespace kidi::core
```

### 5.2 `model::Model`

Declared in [model.h](../kidi/model/model.h):

```cpp
namespace kidi::model {

enum class ModelKind {
    CAUSAL_LM,
    DRAFT_LM,
    SEQ2SEQ_LM,
    SPEECH_RECOGNITION_LM,
    VISION_ENCODER,
    SPEECH_SYNTHESIS,
};

struct RuntimeQuantization {
    std::int32_t weight_bits = 0; // 0 = checkpoint precision; 4 or 8 = load-time packing
    std::int32_t group_size = 128;
    bool packed_prefill = false;
};

class Model : public core::Module {
public:
    ~Model() override = default;

    virtual auto kind() const noexcept -> ModelKind = 0;
    virtual auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> { return {}; }

    auto map_checkpoint(const checkpoint::Weights& weights) const -> Result<checkpoint::Weights>;
    virtual auto set_checkpoint(const checkpoint::Weights& weights) -> Result<void>;

    virtual auto preparation_ns() const noexcept -> std::uint64_t { return 0; }
    virtual auto release_workspaces() -> void {}

protected:
    /// Applies `state_mapping_specs()`, matches against `parameter_specs()` (routing unmatched keys
    /// into `extras` if provided), and normalizes I8->U8 and F16/BF16->F32 for F32 slots.
    auto prepare_checkpoint(const checkpoint::Weights& weights, StateDict* extras = nullptr) const
        -> Result<StateDict>;
};

} // namespace kidi::model
```

How concrete models load checkpoints using `Model`:
- **`TransformerImpl`, `Gemma4VisionImpl`, `Qwen3Impl`**: Override `state_mapping_specs() const` and inherit `Model::set_checkpoint`.
- **`Gemma4AssistantImpl`, `OmniVoiceImpl`**: Call `prepare_checkpoint(weights)`, perform one model-specific check (`token_ordering` permutation or INT8 dtype invariant), and call `set_state(*state)`.
- **`WhisperImpl`**: Calls `prepare_checkpoint(weights)`, packs non-`I8` projections when in `I8` mode, verifies positive `.scale` tensors, and calls `set_state(*state)`.
- **`Gemma4Impl`**: Calls `prepare_checkpoint(weights, &extras)`, extracts `.weight_zero`/`.embedding_zero` from `extras`, applies QAT unsigned-to-signed nibble XOR and tied `lm_head` synthesis, calls `set_state(*state)`, binds zero points, and prepares runtime-packed weights when `RuntimeQuantization::weight_bits != 0`.

---

## 6. Task Interfaces ([model.h](../kidi/model/model.h))

### 6.1 `LanguageModel` & `CausalLanguageModel` (`CAUSAL_LM`)

`LanguageModel` defines single-sequence autoregressive token generation (`hidden_size`, `vocabulary_size`, `max_positions`, `configure_lm_head`, `rewind`, `prefill`, `forward`, `select_token`, `forward_token`), with per-request `LanguageModelState` (`sequence_position`, `sequence_capacity`, `cache_bytes`, `attach_embeddings`).

`CausalLanguageModel` extends `LanguageModel` for decoder-only (and multimodal soft-token) models with `set_checkpoint(weights, RuntimeQuantization)`, `create_state`, `configure_state`, `fork_state`, `select_batch_tokens`, `forward_device_token`, `forward_batch_tokens`, `configure_cache`, `trim_workspaces`, `accelerator`, and prefill policy queries.

### 6.2 `EncoderDecoderModel` $\to$ `Seq2SeqModel` (`SEQ2SEQ_LM`) & `SpeechRecognitionModel` (`SPEECH_RECOGNITION_LM`)

`EncoderDecoderModel` extends `LanguageModel` with `create_decoder_state(memory, batch, capacity)` and `decode_step(memory, tokens, batch, state, stats)`. Its `LanguageModel::forward` override delegates single-sequence (`batch == 1`) calls to `decode_step` and rejects batched states (`batch != 1`, which use `decode_step`).

- **`Seq2SeqModel`**: Adds `source_vocabulary_size()` and `encode_text(sources, stats) -> Result<std::shared_ptr<EncoderMemory>>`.
- **`SpeechRecognitionModel`**: Adds `mel_bins()`, `encode_audio(features, frames, cancelled) -> Result<std::shared_ptr<EncoderMemory>>`, `select_token(logits, mask)`, and `select_language(logits, allowed_ids)`.

### 6.3 `DraftLanguageModel` (`DRAFT_LM`)

`DraftLanguageModel : public Model` provides `draft(target, hidden, last_token, state, max_drafts, is_stop, drafts)` for MTP / hidden-state speculative assistants (`Gemma4AssistantImpl`). Standalone small draft LLMs reuse `CausalLanguageModel`.

### 6.4 `ModalityEncoder` / `VisionModel` (`VISION_ENCODER`)

`ModalityEncoder : public Model` defines `output_dim()` and `set_precision(...)`. `VisionModel` stores the output
width supplied by each implementation and adds `encode_image(encoded bytes, ImageRequest) -> Result<EmbeddingSpan>`.
`CausalLanguageModel` owns the optional vision component. The registry binds a family descriptor when the checkpoint
declares vision; the model loads its weights, counts image tokens without running the tower, and releases its workspaces.
An absent or null vision config is text-only; declared but invalid or incomplete vision is a load error. Gemma 4's
token budget is rounded to whole 48-pixel blocks; token counting returns the actual pooled count.

### 6.5 `SpeechSynthesisModel` (`SPEECH_SYNTHESIS`)

`SpeechSynthesisModel : public Model` defines `sample_rate()`, `supports_voice_prompt()`, `voice_reference_chunk(...)`, `start_synthesis(...)`, and `execution()` for `OmniVoiceImpl` and `KokoroImpl`.

---

## 7. Model Registry ([registry.h](../kidi/model/registry.h))

Each model lives in `kidi/model/<name>/` and its `descriptor.cpp` defines `<name>_descriptors()`. CMake finds those
folders, compiles them and generates the registry table; nothing else lists models.

A `Descriptor` has four required fields: `type`, `tasks`, `kind` and `validate_config`. The optional ones state what
sets a model apart, so runners, the CLI and backends never test for a model by name:

| Field | Purpose |
|---|---|
| `create`, `vision` | Construct the model and its optional vision tower: `create<MyModelImpl, Model>`, `&VISION<MyVisionImpl>` |
| `create_draft`, `load_speech` | Construct a draft model with `create<MyDraftImpl, DraftLanguageModel>`, or load a TTS package with `load_speech<MyModelImpl>` |
| `parameter_dtype` | Dtype to construct with, when the checkpoint decides it |
| `preparation` | Cached checkpoint conversion before loading, also used by `kidi export` |
| `tool_format` | Response markup only this model writes |
| `hnsw_weight` | Tensor `kidi index` builds an output-head graph from |
| `npu_synthesis`, `prefers_cpu` | Device preferences |

`create` in [model.h](../kidi/model/model.h) is the only factory: it calls the class's static `validate_config`, then its
constructor, and returns exceptions as errors. A vision tower also needs a static `image_tokens`.

Never pass a lambda or a file-local function as a template argument here: GCC 14 gives them the same symbol name in every
`descriptor.cpp`, and the linker keeps one.

If a new model needs behavior that none of these cover, add a field here rather than a name check in shared code.

Task runners validate configs, construct models through `create_model_as<TaskInterface>`, and load weights via `model->set_checkpoint(...)`:

```cpp
auto weights = require(checkpoint::Weights::load(config["weights_file"].as<std::string>()));
auto model = require(model::create_model_as<model::Seq2SeqModel>(
    config["model"], {.device = device, .parameter_dtype = dtype}));
require(model->set_checkpoint(weights));
```

---

## 8. Adding or Removing a Model

To remove a model, delete `kidi/model/<name>/`, its tests in `tests/kidi/model/<name>/`, and its line in
[packages.jsonl](../kidi/checkpoint/packages.jsonl). To add one, create both folders and the line:

| File | Contents |
|---|---|
| `descriptor.cpp` | `<name>_descriptors()`; required |
| `model.h`, `model.cpp` | The model class, on the matching base in [model.h](../kidi/model/model.h) |
| `layers.*`, `vision.*`, `image.*`, `tool_format.*` | Only when the model needs its own |
| `tests/kidi/model/<name>/tests.cmake` | `kidi_add_test(...)` lines; fixtures go in `data/` beside it |

1. **Reuse layers first.** Start from [layers/decoder.h](../kidi/layers/decoder.h) (norm, embedding, gated
   feed-forward), [layers/linear.h](../kidi/layers/linear.h) and [model/decoder.h](../kidi/model/decoder.h) (rotary and
   M-RoPE tables, projection fusion). They already reach the fused kernels. Fuse projections: `qkv_proj` (or `q_proj`
   with `kv_proj`) and `gate_up_proj`.
2. **Map the checkpoint** in `state_mapping_specs()`. Loading, `kidi export` and packed loading all derive from it.
3. **Check it is fast before tuning it.** Profile one decode step with `--profile-ops` and look for a fallback kernel, a
   host transfer, a transpose, or a step that is not captured (`--log-graph-captures` on CUDA).
4. **Test** against reference logits: prefill, decode, rewind, and one exported format.

Chat packages can register `reasoning_efforts`: the first label is the default, and the agent and inference server use
the same list. `off`/`on` models map those labels to `enable_thinking`; models with a native `none` or `off` accept
the other spelling as an alias.

Two rules keep this true, checked by the `ModelBoundaries` test: shared code never includes a model's folder, and one
model never includes another's unless an explicit precursor dependency is listed in `cmake/check_models.cmake`.
Qwen4 may include Qwen3.5 to share code; other shared code belongs in `kidi/layers` or `kidi/model`.

Two models are not fully self-contained. `Transcriber` and `kidi/audio/whisper.*` implement Whisper's features and
decoding loop, and the web UI and agent speech settings name OmniVoice.
