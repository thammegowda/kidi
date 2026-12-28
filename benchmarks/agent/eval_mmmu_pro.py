#!/usr/bin/env python3
"""MMMU-Pro Standard 10 evaluator for Kidi (`MMMU/MMMU_Pro`, published Inkling-2-Mini: 74.9%).

Evaluates multimodal vision + reasoning accuracy (10-way MCQ A-J) across one or more CUDA GPUs
(`--gpus 6,7`) via `kidi serve`, directly comparing BF16 vision vs Q4-g32-MSE vision checkpoints.
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import json
import os
import queue
import re
import subprocess
import time
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache" / "benchmarks" / "agent" / "mmmu_pro"
LETTERS = "ABCDEFGHIJ"


@dataclass
class ItemResult:
    id: str
    subject: str
    difficulty: str
    num_images: int
    gold: str
    pred: str
    correct: bool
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
    rows: list[dict] = []
    for part in ("standard (10 options)/test-00000-of-00002.parquet",
                 "standard (10 options)/test-00001-of-00002.parquet"):
        p = hf_hub_download("MMMU/MMMU_Pro", part, repo_type="dataset")
        tbl = pq.read_table(p)
        cols = tbl.column_names
        for i in range(tbl.num_rows):
            rows.append({c: tbl[c][i].as_py() for c in cols})
    if n <= 0 or n >= len(rows):
        return rows
    # Deterministic stratified sample across subjects.
    by_subj: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_subj[r["subject"]].append(r)
    selected: list[dict] = []
    subjects = sorted(by_subj.keys())
    idx = 0
    while len(selected) < n:
        added = False
        for s in subjects:
            if idx < len(by_subj[s]):
                selected.append(by_subj[s][idx])
                added = True
                if len(selected) >= n:
                    break
        if not added:
            break
        idx += 1
    return selected


def detect_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"GIF8"):
        return "image/gif"
    return "image/png"


def extract_answer(text: str, num_options: int) -> str:
    if not text:
        return ""
    allowed = LETTERS[:num_options]
    cls = f"[{allowed}]"
    for pat in (
        rf"[Tt]he\s+correct\s+answer\s+is\s*\(?({cls})\)?",
        rf"[Aa]nswer\s*(?:is|:)\s*\(?({cls})\)?",
        rf"\*\*({cls})\*\*",
        rf"\(({cls})\)\s*\.?\s*$",
        rf"(?:^|\s)({cls})\s*\.?\s*$",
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


def query_one(srv: KidiServe, row: dict, max_tokens: int, effort: str, temperature: float) -> ItemResult:
    opts = row["options"]
    if isinstance(opts, str):
        opts = ast.literal_eval(opts)
    choices = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(opts))

    content_parts: list[dict] = []
    num_images = 0
    for idx in range(1, 8):
        img = row.get(f"image_{idx}")
        if isinstance(img, dict) and img.get("bytes"):
            raw = img["bytes"]
            mime = detect_mime(raw)
            b64 = base64.b64encode(raw).decode("ascii")
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            num_images += 1

    prompt = (
        f"{row['question']}\n\n"
        f"Options:\n{choices}\n\n"
        f"Think carefully and conclude with strictly: \"The correct answer is (X)\" "
        f"where X is one of {', '.join(LETTERS[:len(opts)])}."
    )
    content_parts.append({"type": "text", "text": prompt})

    payload = {
        "model": "kidi-local",
        "messages": [{"role": "user", "content": content_parts}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": effort,
        "stream": False,
    }
    gold = str(row["answer"]).strip().upper()
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(
            srv.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        pred = extract_answer(content, len(opts)) or extract_answer(reasoning, len(opts))
        usage = body.get("usage") or {}
        return ItemResult(
            id=str(row["id"]),
            subject=str(row["subject"]),
            difficulty=str(row.get("topic_difficulty", "")),
            num_images=num_images,
            gold=gold,
            pred=pred,
            correct=(pred == gold),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            seconds=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        return ItemResult(
            id=str(row["id"]),
            subject=str(row["subject"]),
            difficulty=str(row.get("topic_difficulty", "")),
            num_images=num_images,
            gold=gold,
            pred="",
            correct=False,
            prompt_tokens=0,
            output_tokens=0,
            seconds=round(time.monotonic() - t0, 2),
            error=str(exc)[:200],
        )


def run_config(kidi: Path, label: str, model: str, precision: str, kv: str, rows: list[dict],
               gpus: list[str], max_active: int, context_size: int, max_tokens: int,
               effort: str, temperature: float, base_port: int) -> dict:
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
                return query_one(srv, row, max_tokens, effort, temperature)
            finally:
                slots.put(srv)

        results: list[ItemResult] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(servers) * max_active) as pool:
            futs = [pool.submit(work, row) for row in rows]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                if idx % 20 == 0 or idx == len(rows):
                    acc = 100.0 * sum(x.correct for x in results) / len(results)
                    errs = sum(1 for x in results if x.error)
                    print(f"  [{label}] {idx:3d}/{len(rows)} | acc={acc:5.1f}% | errs={errs} | elapsed={time.monotonic()-t0:5.1f}s", flush=True)

        wall = time.monotonic() - t0
        summary = {
            "label": label,
            "model": model,
            "precision": precision,
            "kv": kv,
            "n": len(results),
            "correct": sum(r.correct for r in results),
            "accuracy_pct": round(100.0 * sum(r.correct for r in results) / len(results), 2),
            "errors": sum(1 for r in results if r.error),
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
    ap = argparse.ArgumentParser(description="MMMU-Pro Standard 10 vision benchmark for Kidi.")
    ap.add_argument("--kidi", type=Path, default=detect_kidi())
    ap.add_argument("-n", type=int, default=100, help="Stratified task count (0 = all 1730)")
    ap.add_argument("--gpus", default="6,7")
    ap.add_argument("--max-active", type=int, default=2)
    ap.add_argument("-C", "--context-size", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--runs", action="append", help="Spec as label=model::precision::kv (repeatable)")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    rows = load_stratified(args.n)
    print(f"MMMU-Pro Standard 10: loaded {len(rows)} stratified multimodal tasks across {len({r['subject'] for r in rows})} subjects", flush=True)

    run_specs = []
    if args.runs:
        for spec in args.runs:
            label, rest = spec.split("=", 1)
            model, prec, kv = rest.split("::")
            run_specs.append((label, model, prec, kv))
    else:
        run_specs = [
            ("base-checkpoint-bf16-visBF16", "@thinkingmachines/Inkling-2-Mini", "checkpoint", "bf16"),
            ("pi-adapted-vq3dc-visQ4", "@thammegowda/Inkling-2-Mini-pi-adapted-vq3dc", "vq3d-compact", "vq3d"),
        ]

    summaries = []
    for idx, (label, model, prec, kv) in enumerate(run_specs):
        print(f"\n=== [{idx+1}/{len(run_specs)}] {label} ({model} | {prec} + {kv}) ===", flush=True)
        s = run_config(args.kidi, label, model, prec, kv, rows, gpus, args.max_active,
                       args.context_size, args.max_tokens, args.effort, args.temperature, 18400 + idx * 10)
        summaries.append(s)

    print("\n| Run | Accuracy | Errors | Avg Out Tokens | Time |")
    print("|---|---:|---:|---:|---:|")
    for s in summaries:
        print(f"| `{s['label']}` | **{s['correct']}/{s['n']} ({s['accuracy_pct']:.1f}%)** | {s['errors']} | {s['avg_output_tokens']:.0f} | {s['wall_sec']:.1f}s |")
    out_path = CACHE_DIR / f"summary_{int(time.time())}.json"
    out_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
