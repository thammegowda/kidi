#!/usr/bin/env python3
"""End-to-end SWE-bench Verified evaluator for `kidi-agent` + `kidi serve` (no Docker required).

Runs `kidi-agent` autonomously on pure-Python SWE-bench Verified tasks across one or more CUDA GPUs
(`--gpus 6,7`) sharing warm `kidi serve` instances, reverts any agent edits to test files, applies the
official SWE-bench `test_patch`, grades `FAIL_TO_PASS` and `PASS_TO_PASS` with `pytest`, and records
pass rate, tool calls, output tokens, and wall-clock time per task.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache" / "benchmarks" / "agent" / "swebench"
DEFAULT_INSTANCES = [
    "sympy__sympy-24661",
    "sympy__sympy-24562",
    "sympy__sympy-24539",
    "sympy__sympy-24443",
    "sympy__sympy-24213",
    "sympy__sympy-24066",
    "sympy__sympy-23950",
    "sympy__sympy-23824",
    "sympy__sympy-23534",
    "sympy__sympy-23413",
    "sympy__sympy-23262",
    "sympy__sympy-22914",
]


@dataclass
class TaskResult:
    instance_id: str
    label: str
    model: str
    precision: str
    kv: str
    resolved: bool
    f2p_passed: bool
    p2p_passed: bool
    tool_calls: int
    output_tokens: int
    seconds: float
    diff_lines: int
    error: str = ""


def detect_binary(name: str) -> pathlib.Path:
    for rel in (f"build-release-cuda/{name}", f"build-release/{name}", f"build-debug-cuda/{name}", f"build-debug/{name}"):
        candidate = REPO_ROOT / rel
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return REPO_ROOT / "build-release-cuda" / name


def load_instances(instance_ids: list[str]) -> list[dict]:
    p = hf_hub_download("princeton-nlp/SWE-bench_Verified", "data/test-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(p)
    wanted = set(instance_ids)
    found: dict[str, dict] = {}
    cols = tbl.column_names
    for i in range(tbl.num_rows):
        iid = tbl["instance_id"][i].as_py()
        if iid in wanted:
            found[iid] = {c: tbl[c][i].as_py() for c in cols}
    missing = [iid for iid in instance_ids if iid not in found]
    if missing:
        raise ValueError(f"Instances not found in SWE-bench_Verified: {', '.join(missing)}")
    return [found[iid] for iid in instance_ids]


_deps_lock = threading.Lock()


def ensure_pydeps(repo: str) -> pathlib.Path:
    deps_dir = CACHE_DIR / "pydeps"
    with _deps_lock:
        deps_dir.mkdir(parents=True, exist_ok=True)
        if repo == "sympy/sympy" and not (deps_dir / "mpmath").exists():
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--target", str(deps_dir), "mpmath==1.3.0"],
                check=True,
            )
    return deps_dir


def test_files_in_patch(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                files.append(parts[3].removeprefix("b/"))
    return files


class KidiServe:
    def __init__(self, kidi: pathlib.Path, gpu: str, port: int, model: str, precision: str, kv: str,
                 context_size: int, max_active: int, log_path: pathlib.Path):
        self.gpu = gpu
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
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


def parse_transcript_tokens(agent_cache: pathlib.Path) -> tuple[int, int]:
    tool_calls = 0
    output_tokens = 0
    for jsonl in agent_cache.rglob("*.jsonl"):
        try:
            for line in jsonl.read_text(errors="replace").splitlines():
                rec = json.loads(line)
                if rec.get("role") == "assistant":
                    tool_calls += len(rec.get("tool_calls") or [])
                    output_tokens += int((rec.get("usage") or {}).get("completion_tokens", 0))
        except Exception:
            pass
    return tool_calls, output_tokens


def run_task(
    kidi_agent: pathlib.Path,
    srv: KidiServe,
    inst: dict,
    label: str,
    model: str,
    precision: str,
    kv: str,
    max_steps: int,
    max_tokens: int,
    effort: str,
    temperature: float | None,
    timeout_sec: float,
) -> TaskResult:
    instance_id = inst["instance_id"]
    repo = inst["repo"]
    deps_dir = ensure_pydeps(repo)

    work = pathlib.Path(tempfile.mkdtemp(prefix=f"kidi-swe-{instance_id}-"))
    repo_dir = work / "repo"
    agent_cache = work / "agent-cache"
    repo_dir.mkdir()
    agent_cache.mkdir(mode=0o700)

    try:
        subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
        subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=repo_dir, check=True)
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", inst["base_commit"]], cwd=repo_dir, check=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=repo_dir, check=True)

        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(agent_cache)
        env["PYTHONPATH"] = f"{repo_dir}:{deps_dir}"
        env["TERM"] = "dumb"

        prompt = (
            "Fix the following issue in this repository, and run the relevant pytest tests to verify your fix:\n\n"
            + inst["problem_statement"]
        )
        cmd = [
            str(kidi_agent),
            "--base-url", srv.base_url,
            "-w", str(repo_dir),
            "--permissions", "full-access",
            "--color", "never",
            "--max-steps", str(max_steps),
            "--max-tokens", str(max_tokens),
            "--timeout-ms", "300000",
            "-p", prompt,
        ]
        if effort:
            cmd += ["--reasoning-effort", effort]
        if temperature is not None:
            cmd += ["--temperature", str(temperature)]

        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout_sec)
            rc = proc.returncode
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            stderr = (exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
        elapsed = time.monotonic() - t0

        tool_calls, output_tokens = parse_transcript_tokens(agent_cache)
        if tool_calls == 0:
            tool_calls = len(re.findall(r"^\[tool\] ", stderr, flags=re.M))
        diff_proc = subprocess.run(["git", "--no-pager", "diff"], cwd=repo_dir, text=True, capture_output=True)
        diff_lines = len(diff_proc.stdout.splitlines())

        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{instance_id}_{label}")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{slug}.stderr.log").write_text(stderr)
        (CACHE_DIR / f"{slug}.patch").write_text(diff_proc.stdout)

        # Standard SWE-bench grading: revert test files touched by agent, apply official test_patch.
        tfiles = test_files_in_patch(inst["test_patch"])
        if tfiles:
            subprocess.run(["git", "checkout", "--", *tfiles], cwd=repo_dir, check=False)
        test_patch_path = work / "test.patch"
        test_patch_path.write_text(inst["test_patch"])
        subprocess.run(["git", "apply", str(test_patch_path)], cwd=repo_dir, check=True)

        f2p = json.loads(inst["FAIL_TO_PASS"]) if isinstance(inst["FAIL_TO_PASS"], str) else inst["FAIL_TO_PASS"]
        p2p = json.loads(inst["PASS_TO_PASS"]) if isinstance(inst["PASS_TO_PASS"], str) else inst["PASS_TO_PASS"]

        def run_pytest(names: list[str]) -> bool:
            if not names:
                return True
            nodeids = [n if "::" in n else f"{tfiles[0]}::{n}" for n in names]
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", *nodeids], cwd=repo_dir, env=env,
                               capture_output=True, text=True, timeout=180)
            return r.returncode == 0

        f2p_ok = run_pytest(f2p)
        p2p_ok = run_pytest(p2p) if f2p_ok else False
        err = "timeout" if timed_out else (f"agent exit {rc}" if rc != 0 and not (f2p_ok and p2p_ok) else "")
        return TaskResult(instance_id, label, model, precision, kv, f2p_ok and p2p_ok, f2p_ok, p2p_ok,
                          tool_calls, output_tokens, round(elapsed, 1), diff_lines, err)
    except Exception as exc:
        return TaskResult(instance_id, label, model, precision, kv, False, False, False, 0, 0, 0.0, 0, str(exc)[:200])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_config(kidi: pathlib.Path, kidi_agent: pathlib.Path, label: str, model: str, precision: str, kv: str,
               instances: list[dict], gpus: list[str], max_active: int, context_size: int, max_steps: int,
               max_tokens: int, effort: str, temperature: float | None, timeout_sec: float, base_port: int) -> list[TaskResult]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", label)
    servers: list[KidiServe] = []
    t0 = time.monotonic()
    try:
        for i, gpu in enumerate(gpus):
            srv = KidiServe(kidi, gpu, base_port + i, model, precision, kv, context_size, max_active,
                            CACHE_DIR / f"serve_{slug}_gpu{gpu}.log")
            servers.append(srv)
        for srv in servers:
            srv.wait_ready()

        slots: queue.Queue[KidiServe] = queue.Queue()
        for _ in range(max_active):
            for srv in servers:
                slots.put(srv)

        def work(inst: dict) -> TaskResult:
            srv = slots.get()
            try:
                return run_task(kidi_agent, srv, inst, label, model, precision, kv,
                                max_steps, max_tokens, effort, temperature, timeout_sec)
            finally:
                slots.put(srv)

        results: list[TaskResult] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(servers) * max_active) as pool:
            futs = [pool.submit(work, inst) for inst in instances]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results.append(r)
                status = "RESOLVED" if r.resolved else f"FAILED ({r.error or 'tests'})"
                solved = sum(x.resolved for x in results)
                print(f"  [{label}] {len(results):2d}/{len(instances)} | {r.instance_id:22s} | {status:16s} | "
                      f"tools={r.tool_calls:2d} out={r.output_tokens:5d} | {r.seconds:5.1f}s "
                      f"|| {solved}/{len(results)} ({100*solved/len(results):.1f}%)", flush=True)
        print(f"  [{label}] Finished in {time.monotonic()-t0:.1f}s: "
              f"{sum(r.resolved for r in results)}/{len(results)} resolved "
              f"({100*sum(r.resolved for r in results)/len(results):.1f}%)", flush=True)
        return results
    finally:
        for srv in servers:
            srv.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-GPU SWE-bench Verified evaluator for Kidi Agent.")
    ap.add_argument("--kidi", type=pathlib.Path, default=detect_binary("kidi"))
    ap.add_argument("--kidi-agent", type=pathlib.Path, default=detect_binary("kidi-agent"))
    ap.add_argument("--runs", action="append", help="Spec as label=model::precision::kv (repeatable)")
    ap.add_argument("-m", "--model", action="append", help="model ID or path (legacy mode)")
    ap.add_argument("--configs", default="checkpoint:bf16,vq3d-compact:vq3d", help="precision:kv pairs (legacy mode)")
    ap.add_argument("--instances", default=",".join(DEFAULT_INSTANCES), help="comma-separated SWE-bench Verified IDs")
    ap.add_argument("--gpus", default="6,7", help="comma-separated GPU indices")
    ap.add_argument("--gpu", default="", help="alias for single GPU")
    ap.add_argument("--max-active", type=int, default=2, help="concurrent tasks per GPU")
    ap.add_argument("-C", "--context-size", type=int, default=65536)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--timeout", type=float, default=600.0, help="per-task wall timeout in seconds")
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    gpus = [g.strip() for g in (args.gpu or args.gpus).split(",") if g.strip()]
    instance_ids = [i.strip() for i in args.instances.split(",") if i.strip()]
    instances = load_instances(instance_ids)

    run_specs: list[tuple[str, str, str, str]] = []
    if args.runs:
        for spec in args.runs:
            label, rest = spec.split("=", 1)
            model, prec, kv = rest.split("::")
            run_specs.append((label, model, prec, kv))
    else:
        models = args.model or ["@thinkingmachines/Inkling-2-Mini"]
        configs = [tuple(c.strip().split(":", 1)) for c in args.configs.split(",") if c.strip()]
        for model in models:
            for prec, kv in configs:
                run_specs.append((f"{model.split('/')[-1]}-{prec}-{kv}", model, prec, kv))

    all_results: list[TaskResult] = []
    by_label: dict[str, list[TaskResult]] = {}
    for idx, (label, model, prec, kv) in enumerate(run_specs):
        print(f"\n=== [{idx+1}/{len(run_specs)}] {label} ({model} | {prec} + {kv}) on GPUs {gpus} ===", flush=True)
        rs = run_config(args.kidi, args.kidi_agent, label, model, prec, kv, instances, gpus, args.max_active,
                        args.context_size, args.max_steps, args.max_tokens, args.effort, args.temperature,
                        args.timeout, 18500 + idx * 10)
        all_results.extend(rs)
        by_label[label] = rs

    print("\n| Run | Resolved | Avg tool calls | Avg out tokens | Avg time |")
    print("|---|---:|---:|---:|---:|")
    for label, rs in by_label.items():
        solved = sum(r.resolved for r in rs)
        print(
            f"| `{label}` | **{solved}/{len(rs)} ({100*solved/len(rs):.1f}%)** | "
            f"{sum(r.tool_calls for r in rs)/len(rs):.1f} | "
            f"{sum(r.output_tokens for r in rs)/len(rs):.0f} | "
            f"{sum(r.seconds for r in rs)/len(rs):.1f}s |"
        )

    out_file = args.out or (CACHE_DIR / f"summary_{int(time.time())}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps([asdict(r) for r in all_results], indent=2) + "\n")
    print(f"\nSaved summary: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
