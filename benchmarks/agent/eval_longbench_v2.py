#!/usr/bin/env python3
"""LongBench v2 evaluator for Kidi (`THUDM/LongBench-v2`, published Inkling-2-Mini: 66.9%).

Uses `kidi serve` across one or more CUDA GPUs (`--gpus 6,7`), applies LongBench v2's standard
middle-truncation to fit within `--context-size`, and scores exact A/B/C/D accuracy overall,
by length (`short`/`medium`/`long`), and by difficulty (`easy`/`hard`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import re
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache" / "benchmarks" / "agent" / "longbench_v2"

PROMPT_TEMPLATE = """Please read the following text and answer the question below.

<text>
{context}
</text>

What is the correct answer to this question: {question}
Choices:
(A) {choice_A}
(B) {choice_B}
(C) {choice_C}
(D) {choice_D}

Format your final answer strictly as "The correct answer is (X)" where X is A, B, C, or D."""


@dataclass
class ItemResult:
    id: str
    domain: str
    difficulty: str
    length: str
    gold: str
    pred: str
    correct: bool
    truncated: bool
    prompt_tokens: int
    output_tokens: int
    seconds: float
    error: str = ""


def detect_kidi() -> Path:
    for rel in ("build-release-cuda/kidi", "build-release/kidi", "build-debug-cuda/kidi", "build-debug/kidi"):
        p = REPO_ROOT / rel
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return REPO_ROOT / "build-release-cuda" / "kidi"


def load_stratified(n: int) -> list[dict]:
    p = hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")
    data = json.loads(Path(p).read_text())
    if n <= 0 or n >= len(data):
        return data
    # Deterministic stratified sampling across (length, difficulty) preserving dataset proportions.
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in data:
        groups[(row["length"], row["difficulty"])].append(row)
    selected: list[dict] = []
    keys = sorted(groups.keys())
    remainders: list[tuple[float, tuple[str, str]]] = []
    for k in keys:
        exact = n * len(groups[k]) / len(data)
        take = int(exact)
        selected.extend(groups[k][:take])
        remainders.append((exact - take, k))
    remainders.sort(reverse=True)
    for _, k in remainders:
        if len(selected) >= n:
            break
        already = sum(1 for r in selected if (r["length"], r["difficulty"]) == k)
        if already < len(groups[k]):
            selected.append(groups[k][already])
    # Order short -> medium -> long so fast items report early and balanced progress is visible.
    order = {"short": 0, "medium": 1, "long": 2}
    selected.sort(key=lambda r: (order.get(r["length"], 3), r["_id"]))
    return selected[:n]


def middle_truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n...[middle truncated]...\n\n" + text[-half:]


def extract_answer(text: str) -> str:
    if not text:
        return ""
    # Official LongBench v2 extraction regexes (most specific to fallback)
    for pat in (
        r"[Tt]he\s+correct\s+answer\s+is\s*\(?([A-D])\)?",
        r"[Aa]nswer\s*(?:is|:)\s*\(?([A-D])\)?",
        r"\*\*([A-D])\*\*",
        r"\(([A-D])\)\s*\.?\s*$",
        r"(?:^|\s)([A-D])\s*\.?\s*$",
    ):
        matches = re.findall(pat, text)
        if matches:
            return matches[-1].upper()
    return ""


class KidiServe:
    def __init__(self, kidi: Path, gpu: str, port: int, model: str, precision: str, kv: str,
                 context_size: int, max_active: int, log_path: Path):
        self.gpu = gpu
        self.port = port
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "w")
        cmd = [
            str(kidi), "--log-level", "info", "serve",
            "-m", model, "-d", "cuda:0", "-q", precision, "-k", kv,
            "-C", str(context_size), "--cache-tokens", str(context_size * max_active),
            "--max-active", str(max_active), "-P", str(port),
        ]
        self.proc = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                     stdout=self._log, stderr=subprocess.STDOUT, text=True)

    def wait_ready(self, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"kidi serve GPU {self.gpu} died:\n{self.log_path.read_text()[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError(f"kidi serve GPU {self.gpu} timed out")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


def query_one(srv: KidiServe, row: dict, max_chars: int, max_tokens: int, effort: str, temperature: float) -> ItemResult:
    prompt = PROMPT_TEMPLATE.format(
        context=middle_truncate(row["context"], max_chars),
        question=row["question"],
        choice_A=row["choice_A"],
        choice_B=row["choice_B"],
        choice_C=row["choice_C"],
        choice_D=row["choice_D"],
    )
    payload = {
        "model": "kidi-local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": effort,
        "stream": False,
    }
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(
            srv.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ch = body["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        pred = extract_answer(content) or extract_answer(reasoning)
        usage = body.get("usage") or {}
        return ItemResult(
            id=row["_id"],
            domain=row["domain"],
            difficulty=row["difficulty"],
            length=row["length"],
            gold=row["answer"].strip().upper(),
            pred=pred,
            correct=(pred == row["answer"].strip().upper()),
            truncated=(ch.get("finish_reason") == "length"),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            seconds=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        return ItemResult(
            id=row["_id"],
            domain=row["domain"],
            difficulty=row["difficulty"],
            length=row["length"],
            gold=row["answer"].strip().upper(),
            pred="",
            correct=False,
            truncated=False,
            prompt_tokens=0,
            output_tokens=0,
            seconds=round(time.monotonic() - t0, 2),
            error=str(exc)[:200],
        )


def run_config(kidi: Path, label: str, model: str, precision: str, kv: str, rows: list[dict],
               gpus: list[str], max_active: int, context_size: int, max_chars: int,
               max_tokens: int, effort: str, temperature: float, base_port: int) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", label)
    out_dir = CACHE_DIR / f"{slug}_{len(rows)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    servers: list[KidiServe] = []
    t0 = time.monotonic()
    try:
        for i, gpu in enumerate(gpus):
            srv = KidiServe(kidi, gpu, base_port + i, model, precision, kv, context_size, max_active,
                            out_dir / f"serve_gpu{gpu}.log")
            servers.append(srv)
        for srv in servers:
            srv.wait_ready()

        slots: queue.Queue[KidiServe] = queue.Queue()
        for _ in range(max_active):
            for srv in servers:
                slots.put(srv)

        def work(row: dict) -> ItemResult:
            srv = slots.get()
            try:
                return query_one(srv, row, max_chars, max_tokens, effort, temperature)
            finally:
                slots.put(srv)

        results: list[ItemResult] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(servers) * max_active) as pool:
            futs = [pool.submit(work, row) for row in rows]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                if idx % 10 == 0 or idx == len(rows):
                    acc = 100.0 * sum(x.correct for x in results) / len(results)
                    trunc = sum(x.truncated for x in results)
                    errs = sum(1 for x in results if x.error)
                    print(f"  [{label}] {idx:3d}/{len(rows)} | acc={acc:5.1f}% | trunc={trunc} errs={errs} | elapsed={time.monotonic()-t0:5.1f}s", flush=True)

        wall = time.monotonic() - t0
        by_len = {}
        for l in ("short", "medium", "long"):
            sub = [r for r in results if r.length == l]
            if sub:
                by_len[l] = round(100.0 * sum(r.correct for r in sub) / len(sub), 1)
        by_diff = {}
        for d in ("easy", "hard"):
            sub = [r for r in results if r.difficulty == d]
            if sub:
                by_diff[d] = round(100.0 * sum(r.correct for r in sub) / len(sub), 1)

        summary = {
            "label": label,
            "model": model,
            "precision": precision,
            "kv": kv,
            "n": len(results),
            "correct": sum(r.correct for r in results),
            "accuracy_pct": round(100.0 * sum(r.correct for r in results) / len(results), 2),
            "by_length": by_len,
            "by_difficulty": by_diff,
            "errors": sum(1 for r in results if r.error),
            "avg_prompt_tokens": round(sum(r.prompt_tokens for r in results) / max(1, len(results)), 0),
            "avg_output_tokens": round(sum(r.output_tokens for r in results) / max(1, len(results)), 0),
            "wall_sec": round(wall, 1),
        }
        (out_dir / "results.jsonl").write_text("\n".join(json.dumps(asdict(r)) for r in results) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        for srv in servers:
            srv.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="LongBench v2 benchmark for Kidi.")
    ap.add_argument("--kidi", type=Path, default=detect_kidi())
    ap.add_argument("-n", type=int, default=100, help="Stratified task count (0 = all 503)")
    ap.add_argument("--gpus", default="6,7")
    ap.add_argument("--max-active", type=int, default=2)
    ap.add_argument("-C", "--context-size", type=int, default=131072)
    ap.add_argument("--max-chars", type=int, default=320000, help="Middle-truncation cap (~85-100K tokens)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument(
        "--runs",
        action="append",
        help="Spec as label=model::precision::kv (repeatable)",
    )
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    rows = load_stratified(args.n)
    print(f"LongBench v2: loaded {len(rows)} stratified tasks (short={sum(r['length']=='short' for r in rows)}, "
          f"medium={sum(r['length']=='medium' for r in rows)}, long={sum(r['length']=='long' for r in rows)})", flush=True)

    run_specs = []
    if args.runs:
        for spec in args.runs:
            label, rest = spec.split("=", 1)
            model, prec, kv = rest.split("::")
            run_specs.append((label, model, prec, kv))
    else:
        run_specs = [
            ("base-checkpoint-bf16", "@thinkingmachines/Inkling-2-Mini", "checkpoint", "bf16"),
            ("base-vq3dc-vq3d", "@thinkingmachines/Inkling-2-Mini", "vq3d-compact", "vq3d"),
        ]

    summaries = []
    for idx, (label, model, prec, kv) in enumerate(run_specs):
        print(f"\n=== [{idx+1}/{len(run_specs)}] {label} ({model} | {prec} + {kv}) ===", flush=True)
        s = run_config(args.kidi, label, model, prec, kv, rows, gpus, args.max_active,
                       args.context_size, args.max_chars, args.max_tokens, args.effort,
                       args.temperature, 18300 + idx * 10)
        summaries.append(s)

    print("\n| Run | Accuracy | Short | Medium | Long | Easy | Hard | Avg Prompt | Avg Out | Time |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        print(
            f"| `{s['label']}` | **{s['correct']}/{s['n']} ({s['accuracy_pct']:.1f}%)** | "
            f"{s['by_length'].get('short', '-')}% | {s['by_length'].get('medium', '-')}% | {s['by_length'].get('long', '-')}% | "
            f"{s['by_difficulty'].get('easy', '-')}% | {s['by_difficulty'].get('hard', '-')}% | "
            f"{s['avg_prompt_tokens']:.0f} | {s['avg_output_tokens']:.0f} | {s['wall_sec']:.1f}s |"
        )
    out_path = CACHE_DIR / f"summary_{int(time.time())}.json"
    out_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
