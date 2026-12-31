# Muse Glimmer 1.5 30B: CUDA Q8 baseline

This measures the portable `pack-quantized` Q8 checkpoint, not on-the-fly
quantization of the BF16 checkpoint. The primary configuration is W8A16
(INT8 weights, BF16 activations) with INT8 KV; BF16 KV can be measured as a
separate comparison. The benchmark is text-only, batch one, greedy, with
one warm-up and three measured requests for each exact prompt length.

```bash
python3 -m pip install 'tokenizers==0.22.2' 'jinja2>=3.1,<4'
cmake --preset release-cuda
cmake --build --preset release-cuda --target kidi
python3 benchmarks/cuda/muse_q8.py --warmups 1 --repeats 3
python3 benchmarks/cuda/muse_q8.py --kv-cache bf16 --warmups 1 --repeats 3
```

The harness defaults to the local portable checkpoint
`~/.cache/kidi/model-hub/meta-models/Muse-Glimmer-1.5-30B-q8`. Override with
`--model PATH`. It uses the Release CLI, `cuda:0`, four CPU threads, 8,192
context/cache tokens, 128-token prefill chunks, 128 output tokens, and
`--ignore-eos` so every measured request generates exactly 128 tokens. The
serving queue is limited to one request, so TTFT does not include time spent
waiting behind previous requests.
The fixed chat date and low reasoning effort are explicit; the input is a
repeated deterministic English sentence. The fixed system template itself
uses 280 tokens, so the prompt lengths are 512, 1,024 and 4,096.

Each run saves raw JSONL, CLI logs and summarized JSON under
`.cache/benchmarks/muse-q8-a6000/`. Prefill throughput is prompt tokens
divided by the internal prefill time; TTFT is reported separately. Decode
throughput is 127 tokens divided by the internal decode time, excluding the
first generated token. Model loading and warm-ups are excluded from those
rates; model load time is recorded separately. The harness checks exact
prompt/output lengths and deterministic generated token IDs across repeats.

## RTX A6000 baseline (2026-12-30)

Kidi `355b4e8`, Release CUDA, NVIDIA RTX A6000 (49,140 MiB), driver
580.173.02, CUDA 13.0.88. Median of three measured requests per row after one
warm-up; all three produced identical token IDs.

| KV | Prompt tokens | Prefill tok/s | Decode tok/s | TTFT | Model load |
|---|---:|---:|---:|---:|---:|
| INT8 | 512 | 829.7 | 18.36 | 0.634 s | 21.1 s |
| INT8 | 1,024 | 809.0 | 16.71 | 1.295 s | 21.1 s |
| INT8 | 4,096 | 771.9 | 12.89 | 5.417 s | 21.1 s |
| BF16 | 512 | 827.6 | 18.62 | 0.633 s | 15.4 s |
| BF16 | 1,024 | 815.9 | 17.09 | 1.283 s | 15.4 s |
| BF16 | 4,096 | 798.7 | 11.56 | 5.240 s | 15.4 s |

INT8 repeat ranges: prefill 825.7–830.5 / 807.8–810.2 / 771.8–772.0 tok/s;
decode 18.36–18.39 / 16.67–16.71 / 12.87–12.90 tok/s for 512 / 1,024 /
4,096 prompt tokens respectively.

BF16 repeat ranges: prefill 826.8–829.2 / 814.9–818.5 / 798.3–799.0 tok/s;
decode 18.62–18.65 / 17.08–17.13 / 11.55–11.56 tok/s.
At 4,096 prompt tokens, INT8 KV decoded 11.5% faster; it was 1.4% and 2.2%
slower at 512 and 1,024. The generated IDs matched across KV precisions at
512 tokens but differed at 1,024 and 4,096; this is not a quality-parity claim.
The BF16 run followed the INT8 run, so its lower model-load time may include
filesystem cache effects.

## CUDA graph profiling

Muse decode now uses CUDA graph capture/replay and device-side token chaining.
Set `KIDI_REPLAY=0` to compare against the eager path. Graph phase timings and
per-node CUDA events are available separately:

```bash
python3 benchmarks/cuda/muse_q8.py --prompts 512 --warmups 1 --repeats 1 \
  --output-tokens 8 --profile-ops graph --log-graph-captures --label graph
python3 benchmarks/cuda/muse_q8.py --prompts 512 --warmups 1 --repeats 1 \
  --output-tokens 8 --profile-ops events --log-graph-captures --label events
```

At 512 prompt tokens, the original graph had 1,335 nodes and 52 fused projection
groups. GPU replay time was about 51.3 ms: 38.8 ms in packed projections
(19.9 ms gate/up, 10.0 ms down, 4.6 ms QKV, 2.3 ms attention output and
1.9 ms LM head), 7.3 ms in RMS normalization and 6.0 ms in attention.
Input staging was about 17–33 µs per replay. The event profile is diagnostic;
use a separate unprofiled run for throughput.

The 24-item WMT25 translation subset (8 per direction) is available through
`benchmarks/quality/wmt26/eval_wmt25.py`; pass `--kv-cache-precision int8
--profile --max-active 1` to record chrF2 and separate prefill/decode speed.
Use `KIDI_REPLAY=0` for the same checkpoint and prompts without graph replay.

The end-to-end agentic speed probe uses `tests/agent/task01-web-tasks` in an
isolated workspace, not in the repository fixture:

```bash
mkdir -p .cache/benchmarks/muse-q8-a6000/agent-task-32k
cp tests/agent/task01-web-tasks/{prompt.txt,README.md} .cache/benchmarks/muse-q8-a6000/agent-task-32k/
build-release-cuda/kidi agent -m ~/.cache/kidi/model-hub/meta-models/Muse-Glimmer-1.5-30B-q8 \
  --backend cuda:0 --precision q8 --kv-cache-precision int8 --context-size 32768 \
  --threads 4 --workspace "$PWD/.cache/benchmarks/muse-q8-a6000/agent-task-32k" \
  --permissions full-access --max-steps 16 --max-tokens 4096 --reasoning-effort low \
  --temperature 0 --timeout-ms 120000 --color never -p "Read prompt.txt and implement it."
```

The 32K-context run took 430 seconds (including 17.1 seconds of model load)
and reached the 16-model-call limit. It generated the app and all five unit
tests passed when rerun independently. Browser validation failed because the
default headed Chromium requires an X server; the environment has neither
`xvfb-run` nor `Xvfb`. The saved transcript and timing are
`agent-task-32k.log` and `agent-task-32k-timing.txt`.

To compare against vLLM 0.36, install it in an isolated environment and use
the same rendered prompts, token IDs, warm-up, repeats and output length:

```bash
python3 -m venv .cache/vllm-muse-venv
.cache/vllm-muse-venv/bin/python -m pip install 'vllm==0.36.0'
CUDA_VISIBLE_DEVICES=0 .cache/vllm-muse-venv/bin/python benchmarks/cuda/muse_vllm_q8.py \
  --kv-cache bf16 --output .cache/benchmarks/muse-q8-a6000/vllm-bf16.json
CUDA_VISIBLE_DEVICES=0 .cache/vllm-muse-venv/bin/python benchmarks/cuda/muse_vllm_q8.py \
  --kv-cache int8 --output .cache/benchmarks/muse-q8-a6000/vllm-int8.json
```

vLLM's INT8 KV uses per-token, per-head scales (`int8_per_token_head`);
Kidi's dynamic INT8 KV uses per-token, per-head group-32 scales. The vLLM
default BF16 KV and the explicit INT8 KV are therefore reported separately.

| Engine / KV | 512 decode | 1,024 decode | 4,096 decode | 512 / 1,024 / 4,096 prefill |
|---|---:|---:|---:|---:|
| Kidi replay / INT8, original | 19.29 | 17.48 | 13.82 | 830 / 809 / 772 |
| Kidi replay / INT8, optimized | 19.15 | 20.49 | 19.64 | 851 / 829 / 782 |
| Kidi replay / INT8, optimized, 1,024-token chunks | 19.09 | 20.43 | 19.58 | 1,019 / 1,003 / 955 |
| Kidi replay / INT8, final | 24.25 | 23.83 | 22.56 | 865 / 846 / 803 |
| Kidi replay / INT8, final, 1,024-token chunks | 24.23 | 23.81 | 22.52 | 1,028 / 1,022 / 971 |
| vLLM / INT8 | 23.99 | 23.88 | 23.64 | 1,556 / 1,541 / 1,457 |
| vLLM / BF16 | 23.56 | 23.21 | 22.58 | 1,564 / 1,561 / 1,540 |

The optimized Kidi run with 128-token chunks produced identical token IDs to
its previous replay run at all three lengths. The 24-item WMT25 subset also
retained identical token IDs for all 24 requests and chrF2 **41.48** after
optimization. The 1,024-token chunk setting was faster but changed some
synthetic outputs after 29–53 tokens; its translation quality is checked
separately.
For this GPU, `--prefill-chunk-size 1024` is the best observed safe Kidi
setting: 512-token chunks reached 960 tok/s prefill at 4,096 prompt tokens,
1,024 reached 977 in a short probe and 955 in the three-repeat run; 2,048
chunks exhausted GPU memory. vLLM used 2,048-token chunks. On variable-shape
WMT, 1,024-token chunks initially exhausted memory after nine requests; Muse
now trims eager prefill workspaces at the request boundary without clearing
decode graphs. The 24-item run then completed: chrF2 **41.29** versus
**41.48** at 128-token chunks, with five versus four cap hits. Keep 128 as
the quality-preserving default; 1,024 is a speed option, not a parity setting.

## Where Muse missed the existing kernels

- The generic CUDA attention dispatcher sent all single-query INT8 head-128
  calls to FlashAttention. For Muse's 32 query heads / 2 KV heads, that path
  launches only two blocks at decode; it scans a long cache serially.
  The existing partitioned decode kernel was restricted to BF16/F32 width
  256/512. It now also handles INT8 head-128 with group-32 scales and is
  selected for 1,024+ keys. At 4,096 prompt tokens, attention fell from
  **26.66 ms to 4.79 ms** in the diagnostic event profile.
- Muse staged a host position tensor on every decoded token and retained 65
  staging tensors for in-flight device chaining. It now allocates a fixed
  device position and step value once, updates the position on device, and
  directly binds that scalar in captured attention/cache operations. Graph
  keys are also reused between shape changes instead of formatted per token.
- Muse used separate BF16→F32→BF16 casts for QK scaling and separate RMS/add
  kernels for residuals. It now uses the existing mixed-scalar BF16 multiply
  and fused RMS-residual operation in captured decode. The graph dropped from
  1,335 to 1,127 nodes; packed projections remain the largest cost at
  **38.84 ms**.

The model-specific integration was missing performance contracts: it had
correctness tests but no assertion that single-query INT8 selected the
partitioned kernel, and replay/device-token chaining was added only after
the first speed baseline. New models should use the same kernel inventory,
assert the selected path, and benchmark at least 512 and 4,096 prompt tokens
before treating integration as complete.

The final rows add a register kernel for RMS norms wider than 2,560 columns, fused Q/K norm and rotary,
views instead of copies for single-row slices, partitioned INT8 attention at every length, and one output
pool shared by all eager operators. They change some outputs after about 30 tokens through rounding; WMT25
chrF2 on the 24-item subset is 41.33 at 128-token chunks and 41.37 at 1,024, against 41.48 before.

Decode projections were not the gap: they run at about 690 GB/s of the card's 768 GB/s, and took 38.0 ms per
token against 39.4 ms in vLLM. Everything else took 11.5 ms against 2.6 ms, mostly norms and attention.

### Prefill of 4,096 tokens (nsys, before the shared pool), ms

| Stage | Kidi, chunk 128 | Kidi, chunk 1,024 | vLLM, chunk 2,048 |
|---|---:|---:|---:|
| Matrix multiplies | 4,223 | 3,525 | 2,398 |
| Attention | 404 | 305 | 235 |
| Norms, residuals, rotary, gate | 244 | 223 | 110 |
| MLP activation | 65 | 63 | 37 |
| Copies, KV writes, idle | 53 | 140 | 3 |
| Total | 4,989 | 4,256 | 2,785 |

The remaining prefill gap is the W8A16 GEMM: 56-64 TFLOPS against 79-99 for vLLM's Marlin.

Raw outputs are under `.cache/benchmarks/muse-q8-a6000/`: `int8.json` and
`bf16.json` contain the eager baseline; `replay-int8.json` contains replay at
512/1,024 tokens, and `replay-4096-fixed.json` contains corrected replay at
4,096. `optimized-int8.json`, `optimized-events-4096.log`, `vllm-int8.json`
and `vllm-bf16.json` contain the optimized comparison.

With replay enabled, the measured INT8-KV medians were 19.29 tok/s decode at
512 prompt tokens, 17.48 at 1,024, and 13.82 at 4,096 after correcting the
sliding-window cache view. The corresponding eager baseline was 18.36, 16.71
and 12.89 tok/s. The 4,096-token replay output exactly matched the eager
baseline across all three repeats.

On the 24-item WMT25 subset, replay and eager produced identical token IDs
for all 24 requests and identical chrF2: **41.48** macro (60.54 cs-de,
34.41 en-ar, 29.49 en-zh). Internal decode was 19.6 vs 18.8 tok/s; prefill
was 762.9 vs 759.4 tok/s. Total wall time was 259.4 vs 256.0 s, so replay did
not improve end-to-end WMT wall time in this run. The 4,096-token synthetic
decode result is the clearest replay gain: 13.82 vs 12.89 tok/s (+7.2%).
