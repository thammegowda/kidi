# Kidi Developer Guide

For installation and everyday use, start with [README.md](README.md).
This guide covers working on Kidi, building its applications, and preparing releases.

[Native Build](#native-build) | [Python](#python-package) | [Android](#android) |
[Browser](#browser) | [Architecture](#architecture-and-models) |
[Checkpoint Import](#ggml-and-gguf-import) | [Tests](#tests) | [Benchmarks](#benchmarks)

## Checkout and Dependencies

Native builds require **CMake 3.25+, Ninja, a C++23 compiler, and Python 3.10+**
for YNNPACK's source generators. Python packaging requires **CPython 3.12+**.
On macOS, use current Xcode Command Line Tools. Native CPU and Apple Metal have
been tested on Apple Silicon/macOS 26; do not assume Linux or Windows parity
without running their build and numerical checks.

```bash
git clone https://github.com/thammegowda/kidi.git
cd kidi
make setup
```

`make setup` runs `scripts/setup.sh` on Ubuntu 24.04+ and macOS, on x64 or ARM64.
It installs native build tools, initializes submodules recursively, and stages
locked frontend build dependencies, without installing test-only packages or
downloading test models. Ubuntu uses APT (root or sudo is required); macOS requires Homebrew and
Xcode Command Line Tools already installed. Android and Emscripten SDKs remain
separate setup steps.

If Node.js 24+ and npm are missing, setup installs the official Node.js 24 binary
under `.cache/tools/`, verifying its SHA-256 checksum. Make targets use
these local tools. For direct shell commands, run
`export PATH="$PWD/.cache/tools/bin:$PATH"`. `make setup-test` installs the
Python test/build tools and browser test tools without APT or Homebrew.
It also downloads Inkling-2-Mini and Gemma 4 E2B test checkpoints into
`KIDI_HUB` (default: `~/.cache/kidi/model-hub`), using the test environment's `hf`.
Gemma requires Hugging Face access approval and login; download failures stop setup.
`make test-all` and `make test-all-cuda` prepare their test tools automatically.
Repeated setup reuses downloaded files; the RTG regression acquires its own pinned fixture.

C/C++ dependencies are pinned submodules under `kidi-libs/`.
[ynnpack-dev](kidi-libs/ynnpack-dev) owns nested Slinky,
cpuinfo, GoogleTest, and Google Benchmark dependencies. Initialize recursively;
do not edit vendored dependencies as part of unrelated application changes.

Desktop, Android, and browser frontend builds also require **Node.js 24+ and npm**.
Compact libraries and selected icons are vendored. The larger Mermaid and PDF.js
distributions are acquired from `kidi-ui/package-lock.json` and staged as ignored
local assets; see [web dependency policy](kidi-ui/libs/README.md).
CLI-only and Python wheel targets do not acquire web packages or require Node.js.

The [Kidi agent](kidi-agent/README.md), a local shell for chat and workspace tasks, is enabled by
default on Linux and macOS. Run `kidi agent` to start or reuse a background Kidi server. The
native command does not link libcurl. The standalone `kidi-agent` HTTP client is built beside `kidi`.
Both clients use the shared `/v1/chat/context` route for exact token preflight
and compact long conversation history automatically. The handoff prompt is
configured in embedded `kidi-agent/agent.yaml` or an explicit override.

## Native Build

```bash
make release
build-release/kidi --help
```

The standard goals use matching CMake configure/build presets:

| Goal | Build directory | Configuration |
|---|---|---|
| `debug` | `build-debug` | Debug symbols and native tests; CUDA off |
| `test` | `build-debug` | Debug build, Python tests, and supported model regressions |
| `release` | `build-release` | Release, no tests or debug symbols |
| `debug-cuda` | `build-debug-cuda` | Same as `debug`, with CUDA on |
| `test-cuda` | `build-debug-cuda` | Same as `test`, restricted to CUDA-compatible suites |
| `release-cuda` | `build-release-cuda` | Same as `release`, with CUDA on |

Build goals do not run tests. Test goals build their corresponding Debug
artifacts before running CTest. CUDA builds additionally require the CUDA toolkit;
setup does not install GPU drivers or SDKs.

The standalone executable needs no Python or separate inference runtime, but
accepts local model paths only. The Python launcher supplies Hugging Face Hub
resolution. Executable/wheel sizes vary by platform and build; model weights and
runtime memory must be measured separately from artifact size.

### CUDA

The optional NVIDIA backend requires Linux, the CUDA 13+ toolkit, and a
compatible GPU. CMake uses `CUDACXX` or `nvcc` from `PATH`, else
`$KIDI_CUDA_ROOT/bin/nvcc`; `KIDI_CUDA_ROOT` defaults to `/usr/local/cuda`, where NVIDIA's
packages install the toolkit, and Make goals also append its `bin` (nvcc and tools) to
`PATH`. The CUDA presets target Ampere and newer (`80-real;90`); on hosts that also have
older GPUs, hide them with `CUDA_VISIBLE_DEVICES`. From an initialized checkout, build
the standalone portable static CUDA CLI (`build-release-cuda/kidi`):

```bash
make release-cuda
build-release-cuda/kidi agent --model /path/to/gemma-model --backend cuda:0
```

The `release-cuda` preset statically links the CUDA, C++, and libgcc runtimes
and uses Kidi's native CUDA kernels without cuBLAS or cuBLASLt. The CLI needs a
compatible NVIDIA driver and system glibc, with no CUDA toolkit shared-library
dependencies (`VerifyPortableElf.cmake`). Model files remain separate. If a cuVS
SDK (with its C API and DLPack headers) is also present, `KIDI_ENABLE_CUDA=ON`
additionally builds the separate `kidi-index-cuda` GPU HNSW index construction
helper (`-DKIDI_CUVS_ROOT=/path/to/cuvs`, `-DKIDI_DLPACK_INCLUDE_DIR=/path/to/include`).

The preset embeds `sm_80` and `sm_90` GPU code and `compute_90` PTX. Override
`CMAKE_CUDA_ARCHITECTURES` at configure time for other targets. Kidi's native kernels provide BF16, W8A16 and W8A8
Tensor Core GEMMs, tiled FlashAttention-2 prefill and a tiled FP32 CUDA-core GEMM without CUDA toolkit
shared-library dependencies. Native W8A16 (`--precision q8`) runs calibrated INT8 checkpoints and BF16 checkpoints
with INT8 weights. To also build the Hopper (`sm_90a`) WGMMA INT8 GEMM, point the build at a CUTLASS checkout
(tested with `v4.6.0-8-ge64a9136`):

```bash
cmake --preset release-cuda -DKIDI_CUTLASS_ROOT=/path/to/cutlass
cmake --build --preset release-cuda --target kidi_cli
```

See the [CUDA performance plan](docs/cuda-performance-plan.md) for supported paths and current measurements.

The [E4B Q8 comparison](benchmarks/cuda/2026-11-20-e4b-q8-h100-gpu7.md#bf16-cache-optimization-follow-up)
records the matched FP32/BF16-cache follow-up, including remaining performance
gaps. To measure a particular W8A8 projection against its scalar reference:

```bash
cmake --build --preset release-cuda --target kidi_ops_cuda_projection_benchmark
build-release-cuda/kidi-ops/src/cuda/kidi_ops_cuda_projection_benchmark 0 w8a8 2048 2560 10240
```

Arguments after `w8a8` are rows, input width, and output columns.

For the Python launcher, build and install a CUDA-enabled package separately:

```bash
python -m pip install '.[hf]' -Ccmake.define.KIDI_ENABLE_CUDA=ON
python -m kidi agent -m @google/gemma-4-E4B-it-qat-mobile-transformers --backend cuda:0
```

CUDA is disabled in default builds. Installing a CPU-only wheel does not gain
CUDA support just because the toolkit is present. `--backend cuda` selects GPU 0;
`--backend cuda:INDEX` selects another GPU using CUDA's device numbering, which
respects `CUDA_VISIBLE_DEVICES`. `auto` prefers available CUDA, then Metal,
then CPU, subject to workload support. Translation requires a general-purpose
backend, Whisper currently supports CUDA or CPU, Kokoro runs on CPU, and
speculative decoding with `--assistant-model` remains CPU-only.
An explicitly requested CUDA backend fails rather than falling back to CPU when
unavailable. The same backend option is accepted by interactive `chat` and
scripted `generate`.

## Python Package

From an activated Python 3.12+ environment in the checkout:

```bash
python -m pip install '.[hf]'
python -m kidi --version
python -m pip wheel --no-deps . --wheel-dir dist
```

Use `python -m pip install .` for local model files without Hub support. Pip
supplies Python build dependencies. Wheel builds target the current OS and
architecture and use CPython's 3.12 stable ABI (`abi3`). The package exposes the
CLI and model converters, not a Python tensor API. The installed `kidi` command
and `python -m kidi` share the same native implementation.

The [getting-started guide](docs/getting-started.md) covers authentication,
revision selection, offline use, and manual model setup. Gemma setup writes
configuration only; original weights and tokenizers are not rewritten. Legacy RTG and OmniVoice conversion need the `convert` extra. RTG requires a
**trusted** training export:
PyTorch checkpoints can contain executable pickle data.

OmniVoice conversion reads public Safetensors only and writes a decoder-only,
all-parameter INT8 package:

```bash
SOURCE="$(hf download k2-fsa/OmniVoice)"
python tools/converters/omnivoice.py "$SOURCE" .cache/omnivoice-int8
build-release/kidi inspect --model .cache/omnivoice-int8
```

The generated directory is ignored by Git and can be uploaded separately after
reviewing the upstream model's CC-BY-NC terms. Do not commit the generated
Safetensors file to this repository. The generated synthesis settings include
the upstream rule-estimator calibration used by the default `--duration auto`;
numeric seconds remain an explicit override. Voice controls enter the task API
as a generic `key=value` map; model adapters own supported keys, normalization,
and validation rather than adding model-specific CLI flags.

Every generated TTS package declares `license_files` in `model.yaml`. Package
loading and Hub resolution treat those paths as required payload rather than
optional documentation. OmniVoice conversion includes CC BY-NC, Boson Higgs
Audio 2, Meta Llama 3, its Acceptable Use Policy, and the mandated notice.
It also emits `synthesis_template.jinja`; tokenizer++ renders this model-owned
prompt with language, instruction, and text arguments.

Kokoro conversion uses `torch.load(..., weights_only=True)`, fuses the
checkpoint's weight-normalization tensors, packs the Misaki US-English
pronunciation dictionaries, and embeds requested voice tables:

```bash
python tools/converters/kokoro.py /path/to/Kokoro-82M .cache/kokoro-int8 \
  --voices af_heart
```

Kokoro conversion includes separate Kokoro and Misaki Apache-2.0 texts and a
source attribution notice.

## Android

Requirements: Node.js 24+, npm, JDK 17, SDK Platform 36, Build Tools 36.0.0, NDK 28.0.13004108,
and Android CMake 3.31.6. The app ID is `ai.gowda.kidi`, minimum API is 29,
target API is 36, and the current build packages ARM64 only.

The production activity packages `kidi-ui/ui/` with the Android host adapter from
`kidi-ui/hosts/android/`, serves it through `WebViewAssetLoader`, and connects it to
the JNI runtime with LiteApp WebMessage envelopes. Android microphone capture
and TTS playback stay native through `AudioRecord` and `AudioTrack`; binary
WebMessages remain available for bounded image uploads.
`android/assets.txt` is the explicit host-asset mapping; Gradle combines it with
`kidi-ui/ui/assets.txt` and fails on missing or duplicate destinations. The
developer build additionally contains the separate Compose accessory and
benchmark activities.

From the repository root:

```bash
make apk
make apk-release
```

- `make apk`: clean optimized release build and lint, signed with the existing
  Android debug key by default; writes `dist/kidi-release.apk` for local testing.
- `make apk-release`: same optimized build, signed with your private key;
  defaults to `~/.local/share/kidi/keys/upload.keystore`, alias `kidi-upload`,
  and writes `dist/kidi-release-signed.apk`. There is no debug-key fallback.
- Both verify signatures and ZIP alignment; neither installs the app. A signing
  key change prevents ordinary updates over a differently signed installation.
  Uninstalling removes local chats, images and model downloads.

Set `JAVA_HOME` and `ANDROID_HOME` when automatic discovery is unsuitable.
Override signing with `APK_KEYSTORE` and `APK_KEY_ALIAS`. Enter passwords in the
terminal, or provide them securely using the documented environment variables;
never commit keys or passwords. Back up release/upload keys securely.

For an optimized side-by-side developer install:

```bash
./android/gradlew -p android :app:assembleDeveloper
./android/gradlew -p android :app:installDeveloper
```

This variant is signed by the standard debug key, uses `ai.gowda.kidi.dev`, and
otherwise inherits the optimized/minified Release configuration. `assembleDebug` is reserved for Java/Kotlin
debugger sessions and uses the separate `ai.gowda.kidi.debug` package; it is not
a performance build. Use matching developer app and AndroidTest APKs for
instrumentation; do not install test APKs over a minified release.
See [android/README.md](android/README.md) for SDK setup, JNI behavior, device
tests and model storage. Moving only the Android directory is not supported:
the project builds the shared repository C++ core.

### Embedding TTS in Another Android App

Kidi's TTS API is independent of the repository's Android application. An app
can include this repository with `add_subdirectory`, link `kidi::kidi`, and
provide its own JNI or native UI boundary:

```cmake
set(KIDI_BUILD_TESTS OFF CACHE BOOL "")
set(KIDI_BUILD_BENCHMARKS OFF CACHE BOOL "")
set(KIDI_ENABLE_VULKAN ON CACHE BOOL "")
add_subdirectory(path/to/kidi)
target_link_libraries(reader-native PRIVATE kidi::kidi)
```

Keep one synthesizer alive and reuse it for successive paragraphs so prepared
operators, Qwen attention tables, and captured fixed-shape steps remain cached:

```cpp
#include "kidi/inference/synthesizer.h"
#include "kidi/runtime/ynn/graph.h"

kidi::runtime::ynn::set_thread_count(4);
auto synthesizer = kidi::inference::Synthesizer::load(
    model_directory, kidi::tensor::Device::vulkan());
if (!synthesizer && synthesizer.error().code == kidi::ErrorCode::UNSUPPORTED)
    synthesizer = kidi::inference::Synthesizer::load(
        model_directory, kidi::tensor::Device::cpu());
if (!synthesizer)
    throw std::runtime_error(synthesizer.error().message);

kidi::inference::SynthesisOptions options;
options.language = "English";
std::shared_ptr<const kidi::inference::VoicePrompt> narrator;
options.voice_prompt = narrator;
auto speech = synthesizer->synthesize(paragraph, options);
if (!speech)
    throw std::runtime_error(speech.error().message);
narrator = speech->voice_prompt;
// speech->samples contains mono FP32 PCM at speech->sample_rate.
```

Serialize calls through one worker per synthesizer; its execution context and
replay caches are mutable. `Synthesizer::segment` exposes the same linguistic
sentence boundaries used by `synthesize`; long-form synthesis processes those
sentences serially and releases per-sentence workspaces automatically. Wrapped
lines are unwrapped within paragraphs, while blank lines remain hard paragraph
boundaries. Each TTS package supplies `sentence-prefixes.tsv` with
language-specific `always` and `numeric` non-breaking prefix classes. This
design follows the paragraph and prefix-table lessons from Moses' sentence
splitter without invoking Perl or embedding model data in C++. Preserve
`speech->voice_prompt` and pass it in the next request's
`options.voice_prompt` to keep the same generated OmniVoice narrator across
paragraphs or chapters. A multi-sentence request does this automatically.

Android enables the Vulkan backend by default. OmniVoice runs compatible
per-channel INT8 projections on Vulkan and uses CPU fallbacks for the remaining
generator operators; its convolutional Higgs/DAC waveform decoder remains on
CPU for Vulkan. The portable decoder parallelizes large independent ranges over
the configured YNN thread pool. Native Metal and browser WebGPU execute the
decoder on GPU.
Model weights remain host-backed and are uploaded into reusable Vulkan
projection layouts, avoiding a second full checkpoint allocation. The same
package and API work with `Device::cpu()` on systems without suitable Vulkan
1.3 INT8 dot-product support.

This integration does not change the upstream model licenses. In particular,
review OmniVoice's CC-BY-NC and bundled decoder licenses before integrating it
into a distributed reader application.

### Google Play Releases

The APK targets above do **not** produce the Play upload bundle. For a Play beta:

1. Increment `versionCode` for every new uploaded build; keep `ai.gowda.kidi`
  stable. Use the registered upload key, not the Android debug key.
2. Build the bundle and run lint from the repository root with JDK 17 and the
  Android SDK configured:

  ```bash
  ./android/gradlew -p android :app:bundleRelease :app:lintRelease
  ```

3. Sign the AAB with the upload key using `jarsigner`, or use Android Studio's
  **Generate Signed Bundle / APK > Android App Bundle** wizard. The current
  Gradle release configuration does not sign it automatically. Do not use
  `apksigner` on an AAB. Follow Google's [app-signing guide](https://developer.android.com/studio/publish/app-signing)
  for key creation, certificate registration and secure backups.
4. In Play Console, create an **Internal testing** release, enable Play App
  Signing, upload the signed AAB, add tester accounts and share the opt-in link
  when available. Google signs the installed APKs; that app signing key may
  differ from the upload key used by `make apk-release`.
5. Verify a fresh Play install and an update that preserves chats/models. Do not
  uninstall an existing sideloaded build without warning about local data loss.
6. Complete privacy, Data safety, content-rating and AI-content reporting
  requirements, and test native-library/device compatibility. A successful
  local build is not proof of Play policy compliance.

See Google's [testing-track guide](https://support.google.com/googleplay/android-developer/answer/9845334)
and [personal-account testing requirements](https://support.google.com/googleplay/android-developer/answer/14151465).
Newer personal accounts require a closed test with at least 12 continuously
opted-in testers for 14 days before applying for production access; internal
testing does not satisfy that requirement.

#### Privacy and Legal Publication

The Android [Privacy Policy](android/PRIVACY.md) and
[Terms of Use](android/TERMS.md) are the source documents. Before publication:

- Confirm the publisher's identity matches the Play listing and provide a
  monitored privacy contact. The documents currently identify the Kidi project
  maintainers and link to a public GitHub issue tracker; use a private contact
  channel for requests involving personal information.
- Have qualified counsel review the terms and privacy disclosures for the
  publisher's circumstances and intended markets. Disclaimers do not eliminate
  statutory responsibilities or guarantee protection from liability.
- Publish a stable, publicly accessible, read-only HTML privacy-policy page
  without a sign-in requirement, and enter its URL in Play Console. Publish the
  terms alongside it. Repository Markdown alone does not configure hosting.
- Add accessible Privacy Policy and Terms of Use entries inside the Android
  app. The source documents do not themselves add an in-app legal screen.
- Complete Data safety against the actual release, its dependencies, and
  Google's current definitions. Review third-party model-download traffic and
  platform diagnostics separately from local-only chat processing; do not
  infer every form answer from the phrase "we do not collect data".
- Verify the effective dates and repeat this review when data handling,
  dependencies, or model-hosting services change. Check Google's current
  [User Data policy](https://support.google.com/googleplay/android-developer/answer/10144311)
  and the separate AI-content requirements before submitting.

## Browser

Requirements: Emscripten 6.0.9+, CMake, Ninja, Python 3.10+, and Node.js.

```bash
brew install emscripten node
make wasm
make serve
```

Open **http://localhost:8080/**. Override server settings with
`make serve PORT=8081 WEB_DIR=build-pages PYTHON=python3`. Node and Emscripten are
build-time dependencies; the generated app needs only static hosting. No npm
install is required. Deploy generated assets, not build scripts.

The [browser developer guide](kidi-ui/README-dev.md) covers execution modes, caches, browser
requirements, and deployment. Model weights are downloaded by the browser and
are not embedded in the site artifact. Browser caches are separate from native
and Android model storage.

## Architecture and Models

```text
Task API -> Inference -> Models -> Neural Layers -> Eager Tensor Operations -> Runtime Backend
Checkpoint I/O -> Model-owned configuration and preparation hooks
```

Kidi uses C++23 with a shared model implementation across backends. CPU uses
YNNPACK; Apple GPUs use Metal; NVIDIA GPUs can use the optional `kidi-ops` CUDA
backend (`KIDI_ENABLE_CUDA=ON`). Models are ordinary C++ composed from reusable
layers and concrete tensors, not exported model graphs. Backend-specific
operator preparation and fusion remain internal to the runtime.

`kidi::model` owns network definitions, validation, parameter binding and
model-specific checkpoint policy. `kidi::checkpoint` owns generic format/file
I/O and atomic cache preparation. Format readers have their own `ggml/` and
`safetensors/` directories and namespaces. Model hooks supply schema, required
sidecars, compatibility checks, conversion/export rules and cache identity.

Adding an architecture requires its model implementation, weight mappings and
applicable checkpoint hooks. Gemma, Whisper, OmniVoice and RTG are examples, not automatic
support for arbitrary Hugging Face architectures.

The shared CPU/CUDA block-scaled projection API accepts configurable groups (including 32/64/128),
optional global scales, and separate E2M1 FP4, E4M3 FP8, and symmetric signed INT4 encodings.
Native byte-scale formats retain their checkpoint semantics; floating scales are also supported.
CUDA BF16 symmetric INT4 projections with device-resident parameters reuse these kernels.

- [ARCHITECTURE.md](ARCHITECTURE.md): ownership, execution, state and backend contracts.
- [CODING_GUIDELINES.md](CODING_GUIDELINES.md): APIs, naming, formatting and testing rules.
- [Manual model setup](docs/getting-started.md#optional-manual-setup): configuration and converter entry points.
- [Benchmarks](benchmarks/README.md): build options, CPU/CUDA/Metal runners, precision, and validation.

### CPU HNSW indexes

`kidi::search::HnswIndex` wraps YNNPACK's `ynnpack/composites/hnsw.h` engine and
microkernels with versioned `.hnsw` serialization, tensor validation and loading
over an external FP32/BF16 or quantized tensor table. The index stores graph
topology and row labels, not a duplicate vector table, so other Kidi search
features can reuse it.

Build a Gemma output-head index natively:

```bash
build-release/kidi index --model /path/to/gemma-4 \
  --m 32 --ef-construction 200 --candidates 8 --ef-search 800 --threads 4
```

Both the core `save` API and the command refuse to overwrite any existing
path. Each save uses its own staging directory, checks write/flush/close errors,
and atomically publishes a complete graph-only file. The command installs
`MODEL/lm_head.hnsw`. It supports original dense Gemma FP32/BF16 checkpoints;
native QAT and load-time packed weights are intentionally excluded. CPU index
learning inserts nodes in deterministic two-phase prefix-doubling batches
(parallel read-only snapshot search followed by bucketed reverse-link merging
with 20% prune headroom) and scores neighbors four at a time via AVX-512/FMA or
ARM64 NEON/BF16 dot kernels. `--threads` controls parallelism (default: 1);
one- and multi-threaded builds produce byte-identical graphs with a fixed seed
on the same hardware. On Apple M5 (`arm64`), building all 262,144 E2B rows
(`1,536`-wide BF16) completes in **117.6 seconds** (`--threads 4`) or **89.7
seconds** (`--threads 10`), producing a **39,927,380-byte** graph-only file.
Progress includes row counts, percentage, elapsed time, rate and an
interval-based ETA.

With the optional cuVS helper, CUDA-enabled builds can construct the graph on
CUDA and export it for CPU search. See the [CUDA requirements](#cuda).
`--builder auto` selects this backend when the helper and a CUDA device are present;
`--builder cpu` forces the deterministic builder. For example:

```bash
CUDA_VISIBLE_DEVICES=0 build-release-cuda/kidi index --model /path/to/gemma-4 --builder cuda --threads 4
```

The native `kidi-index-cuda` helper runs in a separate process, so a cuVS SDK
built against another CUDA major version cannot interfere with inference's
CUDA libraries. Keep the helper beside `kidi` or on `PATH`. No Python runtime is
used. Only the `kidi-ops` helper links the cuVS SDK; the CLI discovers it at runtime.
GPU construction uses raw FP32 representations of the original weights,
then verifies every exported vector, label and ordered live edge before packing
the graph. cuVS does not expose per-node progress or a seeded construction API;
its stage heartbeats explicitly report progress/ETA as unavailable rather than
inventing a percentage, and GPU builds do not claim seed determinism.

On the RTX A6000 test host, native cuVS construction, export validation and packing
of all 262,144 E4B rows completed in **37.95 seconds**, producing a **53,115,573-byte**
graph-only file. A fresh CPU batch-1 control on four frozen multilingual sentences
produced identical dense/HNSW tokens and chrF **76.13394**. This validates that
specific index and sample; it is not an exact-search guarantee or evidence for
every native CPU-built graph.

CPU generation automatically loads `lm_head.hnsw` and uses its stored candidate
count/search effort. Add `--dense-lm-head` to disable it for a paired control.
CUDA and attached accelerators ignore automatic HNSW discovery and retain their
device-native dense head.

[`Linear`](kidi/layers/linear.h) owns the high-level API: `bind_hnsw` attaches
an index to a transposed, bias-free CPU projection; `select` returns I32 `[rows]`
token IDs for an input shaped `[..., input_size]`. `forward` still returns full
dense logits. Workspaces are reused after warmup. Floating-point candidates are
reprojected using the original weights, gathering directly into the projection
buffer rather than copying through a second staging buffer.

Packed 2/4/8-bit heads search the original signed packed rows and FP16/FP32
scales (plus offsets for asymmetric INT4) without expanding or copying the
vocabulary table. Search scores one visited row at a time with the existing
per-vector SIMD kernels. A single query runs directly on its caller, while
independent batch rows can use the worker pool.

The graph file's payload checksum is always checked. FP32/BF16 bindings also
require an exact vector-table checksum; packed bindings reuse the original
graph topology and validate dimensions/layout, **not** an exact checksum match
to the unquantized vectors. Only reuse a topology for quantized versions of the
same model with the same vocabulary order. This remains approximate selection:
retrieval can miss the dense winner, and packed search scores need not exactly
match the dense backend's activation rounding. Matching one 64-token prompt is
not proof of unchanged generation quality.

Search effort is stored in the index (`kidi index --ef-search`) and must be at least
the candidate count stored in the graph.
Check held-out generation quality, dense agreement and memory as well as speed.
The [CPU harness](benchmarks/cpu/README.md#hnsw-lm-head-comparisons) provides
dense/indexed controls and records the graph hash.

`HnswIndex` exposes typed metadata without exposing its graph buffers or disk
format. It has no dependency on `ops::Context`.

## GGML and GGUF Import

`checkpoint::Weights::load` reads Safetensors, little-endian GGUF v2/v3 and the
legacy Whisper GGML container, detected by magic rather than filename extension.
GGML/GGUF encodings supported by the reader are F32, F16, BF16 (GGUF), Q4_0,
Q4_1, Q5_0, Q5_1 and Q8_0. Unsupported encodings, malformed shapes/offsets,
overlapping GGUF tensors and non-finite decoded values are rejected.
Imported tensors decode individually to F32 on demand; Safetensors keeps its
zero-copy memory mapping.

For Whisper, download `ggml-small-q8_0.bin` from `ggerganov/whisper.cpp` and put
the matching `openai/whisper-small` sidecars beside it: `config.json`,
`tokenizer.json`, `preprocessor_config.json`, and `generation_config.json`.
Pass the binary directly, or name it `ggml-model.bin` in a directory without
`model.safetensors`:

```bash
build-release/kidi transcribe --model ./models/whisper-small/ggml-small-q8_0.bin \
  --in speech.wav --language en
```

The first load validates the GGML header against the HF config and converts one
tensor at a time into Kidi's per-output-channel INT8 layout. Generic preparation
invokes Whisper's hooks and atomically writes `<filename>.kidi-int8-v1/`.
Subsequent loads reuse that cache. The original source is retained.

Small Q8 weights are about 264.5 MB, and the derived checkpoint is 248.7 MB:
roughly 519 MB total with both sidecar copies, not 249 MB total. No 967 MB FP32
checkpoint is needed for this import. Requantization may change outputs; it is
not lossless conversion or a broad ASR quality guarantee. Changes to source
size/mtime invalidate the cache, and stale caches fail explicitly.

GGUF container support does **not** automatically provide Gemma or other model
architecture/tokenizer mappings. GGUF tensor names are retained, with the
existing state-mapping API available to loaders. This importer does not execute
GGML kernels or retain GGML block quantization for inference. Android Small
downloads now combine GGML Q8 weights with matching HF sidecars, with both
repository revisions tracked. The browser does the same for Tiny, Base and Small,
converting in its in-memory file system on first load and then keeping the
converted checkpoint in Cache Storage instead of the GGML file; the Python Hub
path remains unchanged.

The small adapted [reference codec](kidi/checkpoint/ggml/dequantize.h)
contains upstream credits, revision and MIT terms. No GGML runtime, backend,
submodule or build system is linked. Keep packaged license notices intact.
Smaller downloads come from quantization, not from container overhead alone.

## Tests

For the fast C++ loop, run the native GoogleTest cases only:

```bash
make test
```

This builds the `debug` preset with integration tests disabled and runs CTest in
parallel: at most 12 jobs (`TEST_JOBS` can lower this but is clamped to 12).
CTest reports one entry per functional native binary, rather than hundreds of individual
cases. GoogleTest still runs the cases inside each binary and prints their names,
assertions, and scoped variant traces when a group fails. See the
[native test inventory](tests/README.md) for the groups and consolidation decisions.
The CPU preset runs the fixture-based Gemma model checks without requiring CUDA; real-checkpoint Inkling checks
are registered only in CUDA builds and, for the CPU INT8 path, in `make test-all`. In CUDA builds, at most one
`cuda`-labelled GPU test runs per GPU (max 8). Before GPU tests run, the
`GpuPool` setup test (`cmake/gpu-launch.sh --spec`) writes a CTest resource pool with
one id per visible GPU, so the pool adapts to the host: your `CUDA_VISIBLE_DEVICES` list
when set (e.g. `CUDA_VISIBLE_DEVICES=4,5 make test-cuda` uses only GPUs 4 and 5), else
every GPU `nvidia-smi` reports. A single-GPU host gets two slots on that GPU so
`MultiGpu.*` can run; with no GPUs the pool is empty and CTest reports GPU tests as
Not Run. Each GPU test takes one id and `cmake/gpu-launch.sh` pins it via `CUDA_VISIBLE_DEVICES`,
so concurrent tests spread across GPUs. The `MultiGpu.*` entries run the CUDA kernel
binaries with two GPUs visible to cover cross-device behavior. This works with presets
and plain `ctest --test-dir` alike, and needs CMake 3.29+ (older CTest runs GPU tests
unpinned and uncapped). It needs no Python venv, wheel, or
model download. `make native-test` is an alias. To include the Python and model
regression tests:

```bash
make test-all
```

`make test-all` builds and tests `build-debug/kidi`, runs Python tests against an
installed Debug wheel, and runs the 50-sentence RTG regression through one CTest
invocation. It never uses the Release binary. The pinned public model downloads
on the first CPU regression run; no Hub login is required. It also runs the CPU INT8
Inkling-2 regression; test setup caches `@thinkingmachines/Inkling-2-Mini`, and that check builds a
~26 GB INT8 cache and skips on hosts with less than 64 GiB of RAM.
Inkling-2 `vq3d-compact` also executes on CPU using packed VQ experts and CPU routing.
CUDA does not support this VQ format; use CPU for numerical screening and Metal
on the target Mac for speed and peak-memory measurements.
Browser and extension suites remain separate. Individual targets are
`python-test`, `web-test`, and `regression-test`. See
[the RTG regression notes](tests/kidi/model/rtg_transformer/README.md) for its fixtures and numerical contract.

RTG regression defaults to `KIDI_BACKEND=ynnpack`. Override it with
`make test-all KIDI_BACKEND=mps` on a supported Mac; the generic `BACKEND`
variable is ignored.

On Linux with an NVIDIA GPU and the CUDA toolkit, test the CUDA backend with:

```bash
make test-cuda KIDI_CUTLASS_ROOT=/path/to/cutlass
make test-all-cuda KIDI_CUTLASS_ROOT=/path/to/cutlass
```

Both configure the `debug-cuda` preset (`build-debug-cuda/`, Debug with
`KIDI_ENABLE_CUDA=ON`). `make test-cuda` runs native tests only;
`make test-all-cuda` also runs Python tests against a CUDA-enabled Debug wheel.
The Inkling2 model tests (~35 s on an H100 with cached files) and Gemma tokenizer check resolve
`@thinkingmachines/Inkling-2-Mini` and `@google/gemma-4-E2B-it` locally from
the default hub (`KIDI_HUB`, or `~/.cache/kidi/model-hub`) and skip if missing;
tests never download models. This also applies to `make test-cuda`.
To populate the cache before the native CUDA tests, run
`make setup-test TEST_PRESET=debug-cuda`. This installs `hf` in the CUDA test
environment and downloads both checkpoints. For gated Gemma access, first obtain
approval on Hugging Face and run `.cache/test-venv-cuda/bin/hf auth login`, then rerun setup.
Downloads run even when the Python test environment is already prepared.
Set `KIDI_HUB=/path/to/test-cache` for an isolated cache; CLI `--cache` still overrides it.
Production code and tests share the same local-only API, for example
`checkpoint::Hub{}.resolve("@google/gemma-4-E2B-it/tokenizer.json")`.
Both include the `cuda`-labelled kernel tests and CUDA model numerical checks. The RTG translation regression is excluded because
RTG currently has no CUDA backend; browser and extension tests are also excluded.
The Gemma 4 numerical fixture is a regression test on both CPU and CUDA.
Optional Python chat regressions use CUDA when `KIDI_CHAT_MODEL` is set.
CPU and CUDA test environments are isolated under `.cache/test-venv` and
`.cache/test-venv-cuda`; wheel build trees live under the corresponding Debug
build directory's `python/` subdirectory.
`KIDI_CUTLASS_ROOT` is optional and applies to all CUDA Make goals and the test
wheel. Without it, CUTLASS-only kernels are not built or tested.
Run only the GPU tests (kernels plus CUDA model checks) with
`ctest --preset debug-cuda -L cuda`.

Tests labelled `simd` run quantized models or HNSW search, so they fail on CPUs without AVX-512 (x86) or
dot-product (ARM) instructions. Skip them there with `ctest --preset debug -LE simd`, or set `KIDI_TEST_EMULATOR`
to a command prefix such as `sde64 -spr --`. Linux x64 CI runs them this way under
[Intel SDE](https://www.intel.com/content/www/us/en/download/684897/intel-software-development-emulator.html).

Native tests are GoogleTest binaries (GoogleTest comes from the `ynnpack-dev`
submodule). CTest lists functional groups as `Native.<target stem>`. Select a
group with `-R`, or run a binary directly with `--gtest_filter` for one suite or case:

```bash
ctest --test-dir build-debug -R '^Native.chat$' --output-on-failure
./build-debug/tests/kidi_chat_test --gtest_filter='ChatTest.*'
./build-debug-cuda/tests/kidi_gemma4_test --gtest_filter='Gemma4RefTest.ReferenceLogits/qat'
```

To check long-file Whisper processing with a local checkpoint and a short English
mono PCM16 16 kHz WAV (at most 30 seconds):

```bash
KIDI_BIN="$PWD/build-release/kidi" \
KIDI_WHISPER_MODEL=/path/to/whisper-large-v3-turbo \
KIDI_WHISPER_WAV=/path/to/speech.wav \
PYTHONPATH=tests python -m unittest python_cli_test.PythonCliTest.test_whisper_long_file
```

This verifies three windows reuse the transcription path, preserve the complete
sample in each output line, and fail explicitly when the per-window token limit is reached.

Browser unit, loader, generated-glue, and site-packaging tests:

```bash
make setup-test
make web-test
```

For production-like browser startup validation of a built artifact, run
`make web-smoke-test WEB_DIR=build-pages` after installing the browser test tools
and building the site as described in the
[browser guide](kidi-ui/README-dev.md#deployment-regression-tests).
The Pages workflow requires this check before uploading the artifact.

Android model-download contracts run locally without installing over a phone app:

```bash
./android/gradlew -p android :app:testDebugUnitTest --tests ai.gowda.kidi.ModelDownloaderTest
```

These use a local HTTP test server for interrupted/resumed transfers, offsets
beyond 2 GB, timeouts, HTTP failures, checksum validation and cancellation.
Compose download-status/error regressions are in the existing `ChatUiTest`
instrumentation suite. Keep instrumentation and app signing/build variants
matched, and do not uninstall a tester's app merely to run them: that deletes
its chats and downloaded models.

## Benchmarks

Results depend on hardware, precision, memory pressure and workload. They are
not promises for other devices or proof of quality equivalence across quantizers.

- [Gemma 4](benchmarks/README.md#gemma-4): CPU/Metal comparisons with GGML and LiteRT-LM, quality and memory.
- [RTG](benchmarks/rtg/README.md): FP32/BF16/INT8 translation benchmarks.
- [Apple Metal](benchmarks/README.md#metal): projection and kernel measurements.
- [Android](benchmarks/android/README.md): reproducible device benchmark setup.
- [CPU harness](benchmarks/cpu/README.md): repeatable desktop CPU decode measurements and operator profiles.

### Inkling 2 core benchmark

The opt-in [model test](tests/kidi/model/inkling2/model_test.cpp) benchmarks native
checkpoint weights directly, without a server, chat template, or UI:

```bash
cmake -S . -B build-release-cuda -DBUILD_TESTING=ON -DKIDI_BUILD_TESTS=ON
cmake --build build-release-cuda --target kidi_inkling2_test -j 16
CUDA_VISIBLE_DEVICES=7 ./build-release-cuda/tests/kidi_inkling2_test \
  --gtest_filter=Inkling2Test.DISABLED_CoreBenchmark --gtest_also_run_disabled_tests
```

For fast 512-token prefill + 128-token decode iteration:

```bash
CUDA_VISIBLE_DEVICES=7 ./build-release-cuda/tests/kidi_inkling2_test \
  --gtest_filter=Inkling2Test.DISABLED_Quick512Benchmark --gtest_also_run_disabled_tests
```

Use an existing Release CUDA build and a locally available Inkling 2 Mini
checkpoint. The test reports synchronized model-loading time, warm prefill at
32/128/512 tokens, and 128 measured decode steps after 8 warmup steps, starting
from 128- and 512-token prompts. Each inference result reports the median,
minimum, and maximum of three runs. Tokenization, state allocation, and state
reset are outside inference timers.

`decode_forward_only` uses predetermined token IDs and keeps logits on the GPU;
`decode_greedy` includes model token selection and the single-token host readback.
Both run a fixed number of steps even if greedy selection produces EOS.
These are core workloads, not directly comparable to server throughput with
different prompts, context lengths, or stop conditions. The benchmark is disabled
in normal correctness runs and makes no hardware-dependent speed assertions.

On Linux hosts with several NUMA nodes, `kidi` commands that run on the CPU keep
their `-j` threads on one node (`kidi::runtime::ynn::confine_to_numa_node`).
A decoding step reads every weight once, and the weights live on the node of the
thread that first wrote them, so threads spread over two sockets read about half
of them remotely. On a two-socket Xeon at 16 threads this was worth 1.1-1.3x.
It only acts when the process may run on several nodes and the threads fit within
one, so `taskset`, `numactl` and cgroup cpusets choose the CPUs instead.
Applications embedding Kidi should call it before loading a model.

For reusable TTS latency, run repeated synthesis through one loaded model:

```bash
build-release/kidi_tts_bench .cache/omnivoice-int8 cpu 3 4
# On a Vulkan-enabled Android build:
build-release/kidi_tts_bench /data/local/tmp/omnivoice-int8 vulkan 3 4
```

The first record is cold. Later records retain prepared operators, attention
tables, and graph replays, matching an embedding application that keeps one
synthesizer alive.

For the measured Apple CPU lower-latency profile, use eight threads and 25
OmniVoice steps. The default 32-step path is intentionally quality-first:

```bash
build-release/kidi synthesize -m .cache/omnivoice-int8 \
  --text 'Long-form sentence.' --language English --steps 25 -j 8 \
  -o speech.wav
```

For Apple Metal, retain the quality-first 32 steps:

```bash
build-release/kidi synthesize -m .cache/omnivoice-int8 \
  --backend mps --text 'Long-form sentence.' --language English \
  --steps 32 -o speech.wav
```

Metal expands the INT8 Qwen projections to a shared FP16 cache because native
half GEMM substantially outperforms per-tile INT8-to-half conversion on Apple
GPU.

For multi-sentence input, the synthesizer first generates the shortest sentence
estimated at least three seconds and uses its text plus generated codec tokens as the
fixed OmniVoice reference for all remaining sentences. This retains a single
narrator across sentence-sized workspaces. It does not require the external-WAV
voice-cloning encoder, which is intentionally absent from the converted package.

Keep generated model files, local reports and large binary artifacts out of Git.

## Agent

[Kidi Agent](kidi-agent/README.md) (`kidi agent`) is the built-in local shell for chat and workspace tasks.
[tools/sandbox](tools/sandbox/README.md) confines the standalone `kidi-agent` client,
or any command, by Landlock to one workspace (typically a disposable
`git worktree`), with Python venv/uv support and read-only git metadata.

## CI and Deployment

The [Pages workflow](.github/workflows/pages.yml) builds/tests Wasm variants for
relevant changes, reusing SDK/compiler caches; merges to `main` deploy the
browser app. The separate [native workflow](.github/workflows/native.yml) runs
native unit tests and installed Python-wheel smoke tests on macOS 26 ARM64
(Apple Clang) and Ubuntu 24.04 x64 and ARM64 (GCC 14), without downloading models.
On each platform, one Release build serves both: the wheel build configures
`build-ci` with tests enabled, and the test programs reuse its objects. Compiled
objects (ccache) are cached separately by platform and compiler, even when tests
fail. It does not block Pages deployment. Configure branch protection or a
ruleset to require all three native matrix jobs before merging; defining the workflow
alone does not make these checks mandatory.

See [GitHub Pages setup](kidi-ui/README-dev.md#github-pages) for one-time configuration.
The generated browser directory is self-contained for static hosting; model
weights are downloaded at runtime, not committed or shipped in site artifacts.