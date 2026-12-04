#!/usr/bin/env python3
"""Fast HumanEval coding benchmark for Kidi models and quantization configs.

Downloads `openai/openai_humaneval` (164 tasks) once into `.cache/benchmarks/agent/humaneval/`,
runs `kidi generate` across one or more `precision:kv` configurations (optionally in parallel
across multiple GPUs), executes the official unit tests, and prints a comparison table.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache" / "benchmarks" / "agent" / "humaneval"
DATASET_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=openai/openai_humaneval&config=openai_humaneval&split=test&offset={offset}&length=100"
)
DEFAULT_CONFIGS = [
    "checkpoint:bf16",
    "checkpoint:int8",
    "vq3d-compact:bf16",
    "vq3d-compact:int8",
    "vq3d-compact:vq3d",
]


@dataclass
class EvalResult:
    model: str
    precision: str
    kv: str
    passed: int
    total: int
    pass_rate: float
    avg_tokens: float
    truncated: int
    seconds: float
    failed_ids: list[str]


def detect_kidi() -> pathlib.Path:
    for rel in ("build-release-cuda/kidi", "build-release/kidi", "build-debug-cuda/kidi", "build-debug/kidi"):
        candidate = REPO_ROOT / rel
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return REPO_ROOT / "build-release-cuda" / "kidi"


def load_humaneval() -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "humaneval.json"
    if path.exists():
        return json.loads(path.read_text())
    rows: list[dict] = []
    for offset in (0, 100):
        req = urllib.request.Request(DATASET_URL.format(offset=offset), headers={"User-Agent": "kidi-eval"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        rows.extend(r["row"] for r in data["rows"])
    path.write_text(json.dumps(rows))
    return rows


def extract_code(text: str, prompt: str, entry_point: str) -> str:
    if "<|content_text|>" in text:
        text = text.split("<|content_text|>")[-1]
    elif "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("<|end_message|>", "").strip()
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    code = blocks[-1] if blocks else text
    if f"def {entry_point}" in code:
        header = prompt.split(f"def {entry_point}")[0]
        return header + "\n" + code
    return prompt + code


def eval_solution(code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> bool:
    script = f"{code}\n\n{test_code}\ncheck({entry_point})\n"
    try:
        proc = subprocess.run([sys.executable, "-c", script], timeout=timeout_s, capture_output=True)
        return proc.returncode == 0
    except Exception:
        return False


def write_requests(items: list[dict], req_path: pathlib.Path, max_tokens: int, effort: str) -> None:
    with req_path.open("w") as f:
        for item in items:
            msg = (
                "Complete the following Python function. Return ONLY a single ```python code block "
                "containing the complete function implementation, with no explanation.\n\n"
                f"```python\n{item['prompt']}```"
            )
            req: dict = {
                "id": item["task_id"],
                "messages": [{"role": "user", "content": msg}],
                "max_tokens": max_tokens,
            }
            if effort:
                req["template_args"] = {"reasoning_effort": effort}
            f.write(json.dumps(req) + "\n")


def run_config(
    kidi: pathlib.Path,
    model: str,
    precision: str,
    kv: str,
    items: list[dict],
    req_path: pathlib.Path,
    backend: str,
    gpu: str | None,
    context_size: int,
    max_tokens: int,
    max_active: int,
) -> EvalResult:
    # VQ KV decode kernels currently run in single-request mode on CUDA.
    effective_active = 1 if kv in ("vq3d", "vq4d") else max_active
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip("@/"))
    out_path = CACHE_DIR / f"out_{model_slug}_{precision}_{kv}_{len(items)}.jsonl"
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = [
        str(kidi),
        "generate",
        "-m",
        model,
        "-d",
        backend,
        "-q",
        precision,
        "-k",
        kv,
        "-C",
        str(context_size),
        "--cache-tokens",
        str(context_size * effective_active),
        "--max-active",
        str(effective_active),
        "-i",
        str(req_path),
        "-o",
        str(out_path),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"kidi generate failed ({precision}:{kv}):\n{proc.stderr}")

    outputs = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
    passed = 0
    total_steps = 0
    truncated = 0
    failed_ids: list[str] = []
    for item, out in zip(items, outputs):
        steps = int(out.get("decoder_steps", 0))
        total_steps += steps
        if steps >= max_tokens:
            truncated += 1
        code = extract_code(out["message"]["content"], item["prompt"], item["entry_point"])
        if eval_solution(code, item["test"], item["entry_point"]):
            passed += 1
        else:
            failed_ids.append(item["task_id"])

    n = len(items)
    return EvalResult(
        model=model,
        precision=precision,
        kv=kv,
        passed=passed,
        total=n,
        pass_rate=100.0 * passed / n if n else 0.0,
        avg_tokens=total_steps / n if n else 0.0,
        truncated=truncated,
        seconds=elapsed,
        failed_ids=failed_ids,
    )


def parse_config(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"expected precision:kv (got {spec!r})")
    precision, kv = spec.split(":", 1)
    return precision.strip(), kv.strip()


def print_table(results: list[EvalResult]) -> None:
    print("\n| Model | Weights | KV Cache | Pass@1 | Avg tok | Truncated | Time |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| `{r.model}` | `{r.precision}` | `{r.kv}` | "
            f"**{r.passed}/{r.total} ({r.pass_rate:.1f}%)** | {r.avg_tokens:.1f} | {r.truncated} | {r.seconds:.1f}s |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run HumanEval pass@1 across Kidi precision:kv configs.")
    ap.add_argument("--kidi", type=pathlib.Path, default=detect_kidi(), help="path to kidi binary")
    ap.add_argument("-m", "--model", action="append", help="model ID or path (repeatable; default Inkling-2-Mini)")
    ap.add_argument(
        "--configs",
        default=",".join(DEFAULT_CONFIGS),
        help="comma-separated precision:kv pairs (default includes bf16 & int8 references)",
    )
    ap.add_argument("-n", "--n", type=int, default=40, help="number of HumanEval tasks (max 164; default 40)")
    ap.add_argument("-d", "--backend", default="cuda:0", help="kidi backend (default: cuda:0)")
    ap.add_argument("--gpus", default="", help="comma-separated GPU IDs for parallel runs (e.g. 6,7)")
    ap.add_argument("--effort", default="none", help="reasoning_effort template arg (empty to omit)")
    ap.add_argument("--max-tokens", type=int, default=1536, help="max new tokens per task")
    ap.add_argument("--context-size", type=int, default=4096, help="context size per slot")
    ap.add_argument("--max-active", type=int, default=4, help="concurrent requests for bf16/int8 KV")
    ap.add_argument("--out", type=pathlib.Path, help="optional JSON summary output path")
    args = ap.parse_args()

    models = args.model or ["@thinkingmachines/Inkling-2-Mini"]
    configs = [parse_config(c) for c in args.configs.split(",") if c.strip()]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    items = load_humaneval()[: args.n]
    req_path = CACHE_DIR / f"reqs_{len(items)}_{args.effort or 'default'}.jsonl"
    write_requests(items, req_path, args.max_tokens, args.effort)

    jobs = [(m, p, kv) for m in models for (p, kv) in configs]
    results: list[EvalResult | None] = [None] * len(jobs)

    if len(gpus) <= 1:
        gpu = gpus[0] if gpus else None
        for i, (m, p, kv) in enumerate(jobs):
            print(f"[{i + 1}/{len(jobs)}] running {m} {p}:{kv} (gpu={gpu or 'env'})...", flush=True)
            res = run_config(args.kidi, m, p, kv, items, req_path, args.backend, gpu, args.context_size, args.max_tokens, args.max_active)
            results[i] = res
            print(f"  -> {res.passed}/{res.total} ({res.pass_rate:.1f}%) avg_tok={res.avg_tokens:.1f} time={res.seconds:.1f}s", flush=True)
    else:
        # One worker per GPU so each GPU runs one job at a time without VRAM contention.
        from queue import Queue

        gpu_queue: Queue[str] = Queue()
        for g in gpus:
            gpu_queue.put(g)

        def worker(idx: int, m: str, p: str, kv: str) -> tuple[int, EvalResult]:
            g = gpu_queue.get()
            try:
                print(f"[{idx + 1}/{len(jobs)}] GPU {g}: running {m} {p}:{kv}...", flush=True)
                res = run_config(args.kidi, m, p, kv, items, req_path, args.backend, g, args.context_size, args.max_tokens, args.max_active)
                print(f"  -> GPU {g} {m} {p}:{kv}: {res.passed}/{res.total} ({res.pass_rate:.1f}%) time={res.seconds:.1f}s", flush=True)
                return idx, res
            finally:
                gpu_queue.put(g)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futs = [pool.submit(worker, i, m, p, kv) for i, (m, p, kv) in enumerate(jobs)]
            for fut in concurrent.futures.as_completed(futs):
                idx, res = fut.result()
                results[idx] = res

    final = [r for r in results if r is not None]
    print_table(final)
    out_file = args.out or (CACHE_DIR / f"summary_{int(time.time())}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps([asdict(r) for r in final], indent=2) + "\n")
    print(f"\nSaved summary: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
