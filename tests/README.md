# Native test inventory

`make test-cuda` reports **56 functional entries**, down from **472 case-level
entries** in the inventoried Linux CUDA build. This is report consolidation,
not the deletion of hundreds of correctness checks.

The baseline contained 468 GoogleTest entries across 52 binaries, plus GPU
pool setup, managed-agent integration, and two whole-binary multi-GPU reruns.
After consolidation there are 456 enabled GoogleTest cases and two opt-in
benchmark cases. Counts vary with platform and enabled backends.

## What changed

| Previous coverage | Decision |
|---|---|
| Every GoogleTest case registered separately with CTest | One `Native.<target stem>` entry per functional binary. All enabled cases still execute; failed groups print GoogleTest case names and assertion details. |
| `WeightsTest.DumpsTensorFromEnvironment` | Removed: an optional tensor-printing diagnostic, not an expected-value regression. Import, corruption, dtype, mapping, and round-trip checks remain. |
| CUDA BF16 bias and GELU | Merged into `CudaRuntimeTest.Elementwise`, with a trace for each operation. |
| CUDA integer layout, scalar/empty tensors, and slicing | Merged into `CudaRuntimeTest.LayoutAndBounds`, preserving their assertions and variant traces. |
| CUDA sparse and relocated scatter | Merged into `CudaRuntimeTest.ScatterUpdates`. |
| CUDA W8A16 and W8A8 projection | Merged into `CudaRuntimeTest.QuantizedProjection`; both numerical paths remain. |
| Gemma captured text and image prefill | Merged into `Gemma4RefTest.CapturedPrefill`, retaining both base/QAT fixtures, eager parity, and image rebinding checks. |
| `MultiGpu.cuda` reran all 28 operator cases | Runs only `CudaOpsTest.SelectedDevices`, the case that traverses visible devices. Single-device operator checks remain in `Native.cuda`. |
| `MultiGpu.ops_cuda` reran the runtime binary | Retained: its checks explicitly traverse every visible device, covering per-device kernel configuration, routing, and allocation cleanup. |
| `Inkling2Test.DISABLED_*Benchmark` | No longer forced on by CTest discovery. These are performance workloads, not correctness gates; run explicitly with `--gtest_also_run_disabled_tests`. |
| Inkling prefill/decode, long prompt, and replay/eager tests | Grouped as `Inkling2Test.CudaExecution`, sharing one checkpoint load and releasing execution workspaces between phases. |

Distinct contracts stay separate: replay versus eager execution, numerical
reference parity, cache lifetime/rebinding, malformed inputs, authorization,
path isolation, cancellation, and resource cleanup are not interchangeable.
Low case counts alone are not a reason to delete a regression.

### Inkling runtime

The real-checkpoint group measured **34–36 seconds**, versus **58.5 seconds**
before optimization, on an H100 80 GB GPU with cached model files. It remains in
`make test-cuda`; no correctness test was moved out of the default run.

- Share parsed checkpoint metadata, mapped host weights, and the tokenizer
  between numerical tests; release them at suite teardown. GPU models and
  request states are not shared between independent cases.
- Share one GPU checkpoint across the prefill/decode, ring-cache, and replay
  phases. The eager reference still uses a separately constructed eager model.
- Remove an unasserted 16-token generation/timing demonstration.
- Use a prompt just beyond the ring boundary and eight subsequent decode steps,
  rather than a much longer prompt and 64 decode steps. BF16/INT8 parity,
  ring wrapping, captured replay, cache rebinding, bounded workspace memory,
  capacity scaling, and the expected next token are still checked.
- Bound prefix-comparison/eviction requests to 16 generated tokens with zero
  reasoning effort. Full follow-up answer checks retain 64-token budgets and
  verify `Blue`/`Green` and reused-prefix counts.

The full BF16/quantized reference check still takes about 13 seconds, serving
checks about 9 seconds, and execution parity about 12 seconds on this host.
Verbose CTest output includes execution-phase durations. Cold caches, hardware,
and competing workloads affect these measurements; they are not timing gates.

## Functional groups

The numbers below are **baseline case counts**, not current CTest entries.
Each row now contributes one CTest entry. Source links identify the coverage
and assertions; some binaries contain multiple closely related suites.

| CTest group (`Native.` prefix) | Before | Coverage / source |
|---|---:|---|
| `agent` | 56 | Agent execution, approvals, compaction, workspace, configuration, web and MCP: [agent tests](../kidi-agent/tests/) |
| `agent_command` | 22 | Terminal/session behavior and formatting: [command](../kidi-agent/tests/command_test.cpp) |
| `agent_chat_client` | 18 | Provider requests, streaming and context: [client](../kidi-agent/tests/chat/client_test.cpp) |
| `argparse` | 6 | CLI parsing and validation: [argparse](kidi/cli/argparse_test.cpp) |
| `files` | 3 | File I/O contracts: [files](kidi/core/files_test.cpp) |
| `editor` | 10 | Editing operations: [editor](kidi/app/editor_test.cpp) |
| `prompts` | 4 | Application prompt configuration: [prompts](kidi/app/prompts_test.cpp) |
| `document` | 6 | Document parsing: [document](kidi/app/document_test.cpp) |
| `manifest` | 13 | Model configuration/import and prepared-checkpoint caching: [config](kidi/checkpoint/config_test.cpp) |
| `hub` | 3 | Local model resolution and cache paths: [hub](kidi/checkpoint/hub_test.cpp) |
| `whisper_audio` | 2 | Whisper audio preprocessing: [audio](kidi/audio/whisper_test.cpp) |
| `duration` | 2 | Multilingual duration estimation: [duration](kidi/audio/duration_test.cpp) |
| `wav` | 4 | WAV parsing and validation: [wav](kidi/audio/wav_test.cpp) |
| `gemma4_image` | 6 | Gemma image preprocessing: [image](kidi/model/gemma4/image_test.cpp) |
| `response` | 8 | Assistant-response parsing: [response](kidi/text/response_test.cpp) |
| `tokenizer` | 8 | Tokenizer files and chat templates: [tokenizer](kidi/text/tokenizer_test.cpp) |
| `phonemizer` | 1 | Phonemization: [phonemizer](kidi/text/phonemizer_test.cpp) |
| `sentence` | 2 | Sentence segmentation: [sentence](kidi/text/sentence_test.cpp) |
| `rtg_package` | 4 | RTG package configuration and special IDs: [package](kidi/checkpoint/package_test.cpp) |
| `gemma4` | 36 | Base/QAT reference logits, caches, replay, batched decode, quantization and serving: [Gemma](kidi/model/gemma4/model_test.cpp) |
| `inkling2` | 7 | Real-checkpoint parity, prefix serving, replay and long prompts; includes two disabled benchmarks: [Inkling](kidi/model/inkling2/model_test.cpp) |
| `kokoro` | 1 | Kokoro model behavior: [Kokoro](kidi/model/kokoro/model_test.cpp) |
| `model_registry` | 2 | Model registration: [registry](kidi/model/registry_test.cpp) |
| `whisper` | 7 | Whisper model, attention and packing: [Whisper](kidi/model/whisper/model_test.cpp) |
| `decoder` | 11 | Decoding and batching: [decoder](kidi/inference/decoder_test.cpp) |
| `chat_api` | 3 | Server chat API: [chat API](kidi/server/chat_api_test.cpp) |
| `chat` | 5 | Chat inference and CLI backend selection: [chat](kidi/inference/chat_test.cpp), [backend](kidi/cli/backend_test.cpp) |
| `speculative` | 11 | Speculative decoding contracts: [speculative](kidi/inference/speculative_test.cpp) |
| `gemma4_mtp` | 2 | Multi-token prediction: [MTP](kidi/model/gemma4/mtp_test.cpp) |
| `gemma4_assistant` | 3 | Draft-model behavior: [assistant](kidi/model/gemma4/assistant_test.cpp) |
| `voice` | 4 | Voice inference: [voice](kidi/model/omnivoice/voice_test.cpp) |
| `weights` | 9 | GGML/GGUF import and Safetensors mapping/round-trip: [weights](kidi/checkpoint/weights_test.cpp) |
| `tensor` | 9 | Tensor storage and operations: [tensor](kidi/tensor/tensor_test.cpp) |
| `cuda` | 28 | CUDA operator integration, replay, lifetimes and CPU parity: [operators](../kidi-ops/tests/cuda/operators_test.cpp) |
| `ops_cuda` | 26 | CUDA runtime kernels, dtype/shape variants and device state: [runtime](../kidi-ops/tests/cuda/runtime_test.cpp) |
| `eager` | 23 | Eager layers and CPU operations: [eager](kidi/layers/eager_test.cpp) |
| `fused_cpu` | 20 | Fused operation parity: [fused CPU](kidi/ops/fused_cpu_test.cpp) |
| `audio_layers` | 4 | Audio layers: [audio](kidi/layers/audio_test.cpp) |
| `graph` | 20 | Graph capture, replay and asynchronous lifetime: [graph](kidi/graph/graph_test.cpp) |
| `hnsw` | 10 | HNSW search: [HNSW](kidi/search/hnsw_test.cpp) |
| `index` | 1 | Index CLI: [index](kidi/cli/index_test.cpp) |
| `ynnpack_weights` | 1 | YNNPACK weight packing: [weights](kidi/runtime/ynn/weights_test.cpp) |
| `ynn_runtime` | 4 | YNN runtime graph execution: [runtime](kidi/runtime/ynn/graph_test.cpp) |
| `ynn_numa` | 4 | NUMA execution: [NUMA](kidi/runtime/ynn/numa_test.cpp) |
| `ynn_worker_pool` | 10 | Worker scheduling and synchronization: [worker pool](kidi/runtime/ynn/worker_pool_test.cpp) |
| `qnn_step_compiler` | 1 | QNN replay/eager parity: [compiler](../kidi-ops/tests/qnn/compiler_test.cpp) |
| `rtg_embedding` | 1 | RTG embeddings: [embedding](kidi/layers/embedding_test.cpp) |
| `rtg_transformer_builder` | 8 | Transformer and module composition: [transformer](kidi/layers/transformer_test.cpp) |
| `rtg_attention` | 5 | Attention/SDPA parity: [attention](kidi/layers/attention_test.cpp) |
| `rtg_precision` | 7 | Floating and packed precision: [precision](kidi/layers/precision_test.cpp) |
| `rtg_int8_precision` | 2 | INT8 precision: [INT8](kidi/layers/int8_precision_test.cpp) |
| `qwen3` | 5 | Qwen model behavior: [Qwen](kidi/model/omnivoice/qwen3_test.cpp) |

Tests mirror the source tree: `kidi/x/y` is tested in `tests/kidi/x/y`, and fixtures live in `data/` beside the tests
that own them. Tests of one model are in `tests/kidi/model/<name>/` and are found by CMake, including its package
metadata (`<name>_package`) and response format (`<name>_tool_format`). Shared tests use Gemma 4, with its `data/text`
fixture, as their only sample model. `ModelBoundaries` fails when code outside a model's folder includes it.

The remaining baseline entries are `GpuPool`, `kidi_agent_managed`,
`MultiGpu.cuda`, and `MultiGpu.ops_cuda`. Python, browser, RTG integration,
CPU Inkling, Metal and Vulkan coverage depends on the selected Make target,
platform and build options; it is not removed by this inventory.

## Running and reading tests

```bash
make test-cuda
ctest --preset debug-cuda -N                       # functional inventory
ctest --preset debug-cuda -R '^Native.gemma4$'     # one group
ctest --preset debug-cuda -L cuda                  # GPU groups
ctest --preset debug-cuda -V -R '^Native.inkling2$' # includes successful/skipped case details
build-debug-cuda/tests/kidi_ops_cuda_test --gtest_filter='CudaRuntimeTest.QuantizedProjection'
build-debug-cuda/tests/kidi_gemma4_test --gtest_filter='Gemma4RefTest.CapturedPrefill/qat'
build-debug-cuda/tests/kidi_inkling2_test --gtest_also_run_disabled_tests --gtest_filter='*Quick512Benchmark'
```

CTest's count is the number of functional invocations, not an assertion or
coverage metric. A group can pass while optional GoogleTest cases skip for
missing hardware or fixtures; use `-V` to see those skips. Failure output still
identifies the exact case and variant. GPU labels, resource allocation, model
locks, costs and timeouts apply to the whole functional invocation.
