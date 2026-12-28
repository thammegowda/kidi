# Agent & Coding Evaluation Scripts

Reproducible evaluation scripts for Kidi coding models, quantization policies, and the `kidi agent` harness.
All downloaded datasets, raw logs, diffs, and JSON summaries are stored under `.cache/benchmarks/agent/`.

## 1. Fast Coding Pass@1 (`eval_humaneval.py`)

Runs `openai/openai_humaneval` (default 40 tasks, ~2 min/config; pass `-n 164` for full) through `kidi generate`,
executes the official unit tests, and prints a comparison table. Defaults include `checkpoint:bf16` and
`checkpoint:int8` baselines alongside `vq3d-compact`.

```bash
# Single GPU
python3 benchmarks/agent/eval_humaneval.py --gpus 7 -n 40

# Parallel across GPU 6 and GPU 7
python3 benchmarks/agent/eval_humaneval.py --gpus 6,7 -n 40

# Compare base vs adapted checkpoint on the same tasks
python3 benchmarks/agent/eval_humaneval.py --gpus 6,7 -n 40 \
  -m @thinkingmachines/Inkling-2-Mini -m /path/to/Inkling-2-Mini-pi-adapted \
  --configs checkpoint:bf16,checkpoint:int8,vq3d-compact:vq3d
```

## 2. End-to-End Agentic SWE-bench Verified (`eval_swebench.py`)

Runs `kidi agent` autonomously (`--permissions full-access`) on pure-Python `princeton-nlp/SWE-bench_Verified`
tasks (no Docker required), applies the official `test_patch` over the agent's source diff, grades `FAIL_TO_PASS`
and `PASS_TO_PASS` with `pytest`, and tracks pass rate, tool-call count, and wall time.

```bash
# Single-task smoke check (~3-4 min on H100)
python3 benchmarks/agent/eval_swebench.py --gpu 7 \
  --instances sympy__sympy-24562 \
  --configs vq3d-compact:vq3d

# Multi-task comparison (checkpoint vs vq3d-compact, or base vs pi-adapted)
python3 benchmarks/agent/eval_swebench.py --gpu 7 \
  --instances sympy__sympy-24562,sympy__sympy-24539,sympy__sympy-24213 \
  --configs checkpoint:bf16,vq3d-compact:vq3d
```

## 3. Offline Terminal-Bench 2.1 (`eval_terminal_bench.py`)

Runs all 89 tasks of `harborframework/terminal-bench-2.1` inside their official OCI containers (via `podman` overlay
storage) using Kidi's own `kidi-agent` harness and `kidi serve`, graded by each task's official `/tests/test.sh`
verifier (`/logs/verifier/reward.txt`).

```bash
# 1. Sanity-check container + verifier pipeline with official oracle solutions
python3 benchmarks/agent/eval_terminal_bench.py --oracle --tasks cancel-async-tasks,build-cython-ext

# 2. Reproduce Inkling-2-Mini base (prequantization: checkpoint + bf16, 1h/task, 131K ctx, effort=high, temp=1.0)
python3 benchmarks/agent/eval_terminal_bench.py --gpus 6,7 --max-active 4 \
  -m @thinkingmachines/Inkling-2-Mini -q checkpoint -k bf16 \
  --samples 1 --timeout 3600 --run-name base-checkpoint-bf16 --resume

# 3. Compare pi-adapted vq3d-compact + vq3d KV cache on the same tasks
python3 benchmarks/agent/eval_terminal_bench.py --gpus 6,7 --max-active 4 \
  -m @thammegowda/Inkling-2-Mini-pi-adapted-vq3dc -q vq3d-compact -k vq3d \
  --samples 1 --timeout 3600 --run-name pi-adapted-vq3dc-vq3d --resume
```

## 4. Vision + Reasoning: MMMU-Pro Standard 10 (`eval_mmmu_pro.py`)

Evaluates 10-way multimodal MCQ (`MMMU/MMMU_Pro`, published Inkling-2-Mini: **74.9%**) across GPUs via `kidi serve`,
comparing BF16 vision against Q4-g32-MSE vision.

```bash
python3 benchmarks/agent/eval_mmmu_pro.py -n 100 --gpus 6,7 --max-active 4 \
  --runs "base-checkpoint-bf16-visBF16=@thinkingmachines/Inkling-2-Mini::checkpoint::bf16" \
  --runs "pi-adapted-vq3dc-visQ4=@thammegowda/Inkling-2-Mini-pi-adapted-vq3dc::vq3d-compact::vq3d"
```

## 5. Long-Context Reasoning: LongBench v2 (`eval_longbench_v2.py`)

Evaluates long-context 4-way MCQ (`THUDM/LongBench-v2`, published Inkling-2-Mini: **66.9%**) up to 131K context via
`kidi serve`, comparing BF16 KV cache against `vq3d` KV cache + FlashAttention-2 VQ3D prefill.

```bash
python3 benchmarks/agent/eval_longbench_v2.py -n 60 --gpus 6,7 --max-active 4 \
  -C 131072 --max-chars 320000 --max-tokens 8192 --effort low --temperature 0.6 \
  --runs "base-checkpoint-bf16=@thinkingmachines/Inkling-2-Mini::checkpoint::bf16" \
  --runs "pi-adapted-vq3dc-vq3d=@thammegowda/Inkling-2-Mini-pi-adapted-vq3dc::vq3d-compact::vq3d"
```
