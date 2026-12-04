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
