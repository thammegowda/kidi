# Metal Inkling-2 Performance Journal

Tracking prefill, decode, and energy/thermal optimizations for `Inkling-2-Mini-pi-adapted-vq3dc` on Apple Silicon (Metal 4 / Apple M5), driven by the real `tests/agent/task02-flight-sim` workload.

## Environment & Workload

- **Hardware:** Apple M5 MacBook Air (10-core CPU, Apple GPU with Metal 4 Neural Accelerators, 16 GB unified memory, fanless)
- **Model:** `@thammegowda/Inkling-2-Mini-pi-adapted-vq3dc` (`precision=vq3d-compact`, `kv_cache=vq3d`)
  - 24 layers looped (`core_start=6`, `core_end=18`, `num_passes=3`) → **48 layer visits/token** (40 local `window=1024`, 8 global)
  - `hidden=2304`, `heads=24`, `key_heads=8`, `head_dim=128`, `n_routed_experts=128`, `top_k=8`, `intermediate=1152`
- **Primary benchmark:** Real `task02-flight-sim` implementation prompt reconstructed from the agent transcript (system prompt + 25 Playwright MCP tool schemas + `read_file(prompt.txt)` = **8,748 prompt tokens**, `reasoning_effort=low`, **128 generated tokens** with `--ignore-eos`).
- **Host/decode micro-benchmark:** Short prompt (25 tokens) + **128 generated tokens** with `--profile-ops host` to isolate host encoding overhead and short-context decode latency.

## Stopping / Success Criteria

Stop once all three targets are met on the 8,748-token `task02-flight-sim` benchmark (`precision=vq3d-compact`, `kv_cache=vq3d`, Apple M5):

1. **Prefill:** **≥ 350 tok/s** (≤ 25.0 s, up from 111.3 tok/s / 78.6 s; ≥ 3.1x speedup)
2. **Decode (@ 8.7k ctx):** **≥ 38 tok/s** (≤ 26.3 ms/tok, up from 29.9 tok/s / 33.4 ms/tok) and host CPU encoding **≤ 1.5 ms/tok** (down from 6.08 ms/tok)
3. **Correctness:** All Metal operator and Inkling-2 tests (`kidi_fused_metal_test`) pass with matching numerical tolerances.

## Baseline (2026-12-08)

### End-to-End 8,748-Token Benchmark (`build-release/kidi generate --profile`)

| KV Cache | Prefill Time | Prefill Speed | Decode (127 tok @ 8.7k ctx) | Decode Speed | Notes |
|---|---:|---:|---:|---:|---|
| `vq3d` | 78.58 s | 111.3 tok/s | 4.24 s | 29.9 tok/s | Cool start |
| `int8` | 32.63 s | 268.1 tok/s | 3.76 s | 33.8 tok/s | Ran hot (immediately after `vq3d`) |
| `bf16` | 34.79 s | 251.5 tok/s | 3.80 s | 33.4 tok/s | Ran hot |

### Per-Op Profile Highlights (Baseline, `kv=vq3d`)

- **Prefill (`--profile-ops sync`, Turn-1 6,781 tok, 72.03 s op total):**
  - `relative_attention`: **31.84 s (44.2%)** — `DType::U8` bypasses Metal 4 MPP and runs untiled 1-query/TG `relative_attention_vq_d128_bf16` (~10–12x slower than `int8` MPP).
  - `packed_linear`: **15.35 s (21.3%)** — Q4 F16-scale dense projections bypass Metal 4 MPP (`scales.dtype() == F32` check) and fall back to legacy uncoalesced `packed_gemm_bf16`.
  - `expert_linear`: **13.70 s (19.0%)** — already uses Metal 4 MPP (`vq_mpp_prefill_*`).
  - `linear` (MPSGraph) + `cast`: **4.54 s (6.3%)** — includes 3.6 GB/chunk of `rel_logits` F32→BF16 traffic.
- **Decode (`--profile-ops host`, 25-tok prompt + 128 decode tok, 26.75 ms/tok short ctx):**
  - Host CPU encoding: **6.08 ms/tok** (23% of decode).
  - `linear` (MPSGraph): **288 calls/tok** (`3.69 ms/tok` CPU) — tears down and recreates `MTLComputeCommandEncoder` 288 times/tok for small BF16 matrices (`controllers.*.{down,gain_forget}`, `rel_logits_proj.proj_t`, `mlp.gate.weight`).
  - `cast` (F32→BF16): **290 calls/tok** (`0.61 ms/tok` CPU) — trailing cast after every MPSGraph `linear`.
  - Unfused KV norms on `vq3d`: **96 extra dispatches/tok** (48 `l2_clip` + 48 `rms_norm`).

---

## Optimization Log

| Step | Description | 8.7k Prefill (`vq3d`) | Short Decode (`vq3d`) | 8.7k Decode (`vq3d`) | Host Encoding | Status |
|---|---|---:|---:|---:|---:|---|
| Baseline | Unmodified `build-release/kidi` | 111.3 tok/s (78.58 s cold) | 37.4 tok/s (26.8 ms/tok) | 29.9 tok/s (33.4 ms/tok) | 6.08 ms/tok | Done |
| R1 | Metal 4 MPP tiled prefill attention for VQ3D/VQ4D KV | 230.3 tok/s (37.98 s cold, **2.07x**) | — | 30.6 tok/s (32.7 ms/tok) | — | Done |
| R2 | Metal 4 MPP for BF16 / F16-scale Q4 dense projections | 329.1 tok/s (26.58 s cold, **2.96x**) | — | 30.7 tok/s (32.6 ms/tok) | — | Done |
| R3 | Native Metal BF16 `linear` (GEMV + MPP GEMM), BF16 out | 323–362 tok/s (24.2–27.1 s cold) | — | 29.8 tok/s (33.6 ms/tok) | 1.82 ms/tok (**3.3x**) | Done |
| R4 + Decode | Fused `l2_clip`/`rms_norm` in `quantize_cache_vq`, 128-bit 2-col Q4 GEMV, zero-barrier low-reg `exp2` VQ3D split-KV decode | **417–430 tok/s (20.4–21.0 s warm, 3.86x)** *(28.4 s cold incl. ~6–7 s JIT)* | **38.0 tok/s (26.3 ms/tok)** | **29.8 tok/s (33.5 ms/tok)** *(vs `int8` 32.3 tok/s)* | **1.42 ms/tok (4.3x)** | Done |

### Warm Apples-to-Apples Comparison (`vq3d` vs `int8`, 8,748-Token `task02-flight-sim`)

Excluding one-time Metal 4 shader JIT (~6–8 s on first request):

| KV Cache | Warm 8.7k Prefill | Prefill Speedup vs Baseline | Short Decode (16→143 tok) | 8.7k Decode (post-prefill) |
|---|---:|---:|---:|---:|
| **`vq3d` (optimized)** | **20.37 s (429.5 tok/s)** | **3.86x** (was 78.58 s / 111.3 tok/s) | **38.0 tok/s (26.3 ms/tok)** | **29.8 tok/s (33.5 ms/tok)** |
| **`int8` (optimized)** | **19.30 s (453.2 tok/s)** | **1.69x** (was 32.63 s / 268.1 tok/s) | **39.6 tok/s (25.3 ms/tok)** | **32.3 tok/s (31.0 ms/tok)** |

### Step Notes

- **R1 (`relative_attention_vq_mpp_d3/d4`):** Added `BQ=32, BK=32, D=128` Metal 4 `matmul2d` kernel in `kidi-ops/src/metal/mpp_kernels.metal` with register-level `H_128` on Q/O and direct `threadgroup bfloat` VQ3D/VQ4D tile dequantization (no `vq3_buf`, no inner barriers), wired into `encode_relative_attention_vq` for `tokens >= 16`. Cut 8,748-token cold prefill from **78.58 s → 37.98 s** (2.07x).
- **R2 (`packed_gemm_mpp_bf16`):** Added `BM=64, BN=64, BK=64` Metal 4 `matmul2d` kernel in `kidi-ops/src/metal/mpp_kernels.metal` streaming `device bfloat` activations directly and unpacking Q4/F16-scale weights into 8 KB `threadgroup bfloat` (1 thread per 32-weight group = 1 scale read per K-step), wired into `encode_packed_linear`. Cut cold prefill from **37.98 s → 26.58 s** (**2.96x** vs baseline).
- **R3 (`bf16_gemv` + `bf16_gemm_mpp`):** Added optional `output_dtype` to `Context::linear`, requested direct `BF16` output from `Inkling2Impl::project_bf16`, and added native Metal BF16 GEMV + Metal 4 MPP BF16 GEMM (`encode_bf16_linear`). Eliminated all **288 MPSGraph `linear` calls/tok** (and 288 `MTLComputeCommandEncoder` breaks/tok) and **99.3% of `cast` calls** (37,120 → 256). Host CPU encoding dropped **6.08 ms/tok → 1.82 ms/tok**, `preparation_ns` dropped **58.2 ms → 0.46 ms**.
- **R4 + Decode tuning:**
  - Fused `CacheNorm::L2_CLIP` and `CacheNorm::RMS_NORM` directly into `quantize_cache_vq_impl` (using register-only `simd_sum` before `H_128`) and switched decode dispatch (`tokens <= 4`) to 1 head/TG (8 TGs instead of 2). Eliminated **96 extra kernel launches/tok** (`l2_clip` −33%, `rms_norm` −45%) and brought host CPU encoding down to **1.42 ms/tok** (4.3x vs baseline).
  - Added 128-bit 2-column Q4 GEMV (`packed_gemv_q4_2col`) and coalesced `bf16_gemv`.
  - Replaced `vq3_buf` shared-memory transposes in `relative_attention_vq_d128_split_impl` with parallel shared `q_rot[4][132]` (2 KB), zero inner-loop barriers, `vq3d_lut_h`, and hardware `exp2()` (cut 8.7k decode from 35.3 ms → 33.5 ms/tok). Staging the 2 KB LUT in `threadgroup` memory was tested and reverted (+0.76 ms/tok regression from lower TG occupancy).
- **Roofline note on decode (@ 8.7k ctx):** Each decode token of `Inkling-2-Mini-pi-adapted-vq3dc` (48 layer visits) reads **~2.23 GB** from unified memory (`986 MB` Q4 dense + `1,015 MB` VQ MoE experts + `143 MB` BF16 controllers/router + `85 MB` VQ3D KV). Short-context decode reaches **38.0 tok/s** (`~85 GB/s` sustained); immediately after a 20 s prefill on the fanless M5 Air, thermal clock scaling brings both `vq3d` (**29.8 tok/s**) and `int8` (**32.3 tok/s**) to the sustained thermal bandwidth limit (~70–75 GB/s). Further decode gains beyond single-token bandwidth require speculative decoding (e.g. `--mtp` on a checkpoint with a draft head).
- **Verification:** All 22 tests in `kidi_fused_metal_test` pass, including the new `VqKvMppAndNativeBf16LinearMatchReference` test covering R1–R4.

---

## Follow-Up Optimizations (Sampling & Speculative Decoding)

### R5 — Metal GPU Top-K / Top-P / Temperature Sampling (`Operation::SAMPLE_TOKEN`)

- **Problem:** `kidi agent` defaults to `temperature: 0.6, top_p: 0.95, top_k: 20` (`kidi-agent/agent.yaml`). Previously, every sampled decode token hit CPU `sample_token()`, which constructed/destroyed a fresh `ops::Context` + `MetalBackend`, copied all 201,024 FP32 logits (804 KB) to CPU, and ran a single-threaded 201k scan.
- **Change:** Added a 2-stage Metal GPU sampler (`sample_top_k_part` / `sample_top_k_part_bf16` + `sample_top_k_final` in `kidi-ops/src/metal/eager_kernels.metal`) exposed via `Operation::SAMPLE_TOKEN` / `Context::sample_token()` for `1 <= top_k <= 64`, with a persistent `Generator::sampler_context_` + reusable `F32 [1]` uniform buffer (and zero-copy unified-memory fallback when `top_k == 0 || top_k > 64`).
- **Benchmark (`kidi serve`, 128 decode tokens, `precision=vq3d-compact`, `kv_cache=vq3d`):**

| Mode | Time (128 tok) | Decode Speed | ms/tok |
|---|---:|---:|---:|
| Greedy (`greedy_token` on Metal) | 3.54 s | 36.1 tok/s | 27.66 ms |
| **Sampled on Metal GPU (`k=20, p=0.95, t=0.6`)** | **3.53 s** | **36.2 tok/s** | **27.59 ms** |
| Sampled host unified fallback (`k=0, p=0.95, t=0.6`) | 3.61 s | 35.5 tok/s | 28.17 ms |

GPU top-k/top-p sampling matches greedy speed with zero measurable overhead and passes exact CPU-reference tests across `top_k = 1/20/64`, `top_p = 0.5/0.95/1.0`, multi-row, BF16, and NaN/Inf logits.

### R6 — Metal `--prompt-lookup` Speculative Decoding (Evaluated & Reverted)

- **Experiment:** Tested enabling `--prompt-lookup` on Apple GPU (`kidi/cli/main.cpp`, `kidi/inference/generator.cpp`, `kidi/cli/options.cpp`) and raised the Q4 MPP tiled threshold in `encode_packed_linear` to `rows >= 8` (keeping `rows >= 2` only for `columns >= 32768` like `unembed`) after profiling showed 64×64 MPP tiles at `T = 2..3` added ~35 ms/step over GEMV.
- **Benchmarks (512 decode tokens, `precision=vq3d-compact`, `kv_cache=vq3d`, Apple M5):**

| Workload | Mode | Decode (511 tok) | Speed | Accepted / Drafted | Avg Step |
|---|---|---:|---:|---:|---:|
| **High-repetition edit** (`prompt.txt` verbatim edit) | Baseline | 15.09 s | 33.9 tok/s | — | 29.5 ms |
| **High-repetition edit** | `--prompt-lookup -d 3` | 10.70 s | 47.8 tok/s (1.41x) | 335 / 354 (94.6%) | 60.8 ms |
| **High-repetition edit** | `--prompt-lookup -d 5` | 10.13 s | 50.4 tok/s (1.49x) | 367 / 394 (93.1%) | 70.3 ms |
| **High-repetition edit** | `--prompt-lookup -d 7` | 12.00 s | 42.6 tok/s (1.26x) | 272 / 343 (79.3%) | 50.2 ms |
| **Greenfield code** (`task02-flight-sim` @ 8.7k ctx) | Baseline | 17.07 s | 29.9 tok/s | — | 33.4 ms |
| **Greenfield code** (`task02-flight-sim` @ 8.7k ctx) | `--prompt-lookup -d 3` | 19.63 s | 26.0 tok/s (0.87x) | 37 / 160 (23.1%) | 41.4 ms |

- **Decision:** Reverted the Metal `--prompt-lookup` CLI/generator plumbing (cannot be enabled by default on a 128-expert MoE because low-acceptance greenfield generation slows down by ~13% and `kidi agent` uses `temperature: 0.6`). Kept the `rows >= 8` Q4 MPP threshold fix in `kidi-ops/src/metal/quantized_linear.mm`, which also benefits `--mtp` verification.
- **Follow-up fix:** The `rows >= 8` threshold applies only to F32/BF16 activations. F16 (`packed_gemm_mpp_f16i8`) and INT8 (`packed_gemm_i8w8`) activations have no GEMV kernel, so they always take the tiled path. Otherwise 4–7-row Qwen3.5/Gemma4 packed projections failed.
