#!/usr/bin/env python3
"""End-to-end SWE-bench Verified evaluator for `kidi agent` (no Docker required).

Runs `kidi agent` autonomously on pure-Python SWE-bench Verified tasks (e.g. `sympy/sympy`),
reverts any agent edits to test files, applies the official SWE-bench `test_patch`, grades
`FAIL_TO_PASS` and `PASS_TO_PASS` with `pytest`, and records pass rate, tool calls, and
wall-clock time per task.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache" / "benchmarks" / "agent" / "swebench"
DEFAULT_INSTANCES = [
    "sympy__sympy-24562",
    "sympy__sympy-24539",
    "sympy__sympy-24213",
]


@dataclass
class TaskResult:
    instance_id: str
    model: str
    precision: str
    kv: str
    resolved: bool
    f2p_passed: bool
    p2p_passed: bool
    tool_calls: int
    seconds: float
    diff_lines: int
    error: str = ""


def detect_kidi() -> pathlib.Path:
    for rel in ("build-release-cuda/kidi", "build-release/kidi", "build-debug-cuda/kidi", "build-debug/kidi"):
        candidate = REPO_ROOT / rel
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return REPO_ROOT / "build-release-cuda" / "kidi"


def fetch_instance(instance_id: str) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CACHE_DIR / f"{instance_id}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    for offset in range(0, 500, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=princeton-nlp/SWE-bench_Verified&config=default&split=test&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "kidi-eval"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        for r in data["rows"]:
            if r["row"]["instance_id"] == instance_id:
                cached.write_text(json.dumps(r["row"], indent=2))
                return r["row"]
    raise ValueError(f"instance not found in SWE-bench_Verified: {instance_id}")


def ensure_pydeps(repo: str) -> pathlib.Path:
    deps_dir = CACHE_DIR / "pydeps"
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


def stop_managed_servers(run_dir: pathlib.Path) -> None:
    for sf in run_dir.rglob("server.json"):
        try:
            pid = json.loads(sf.read_text())["pid"]
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass


def run_task(
    kidi: pathlib.Path,
    inst: dict,
    model: str,
    precision: str,
    kv: str,
    backend: str,
    gpu: str | None,
    context_size: int,
    max_steps: int,
    max_tokens: int,
    effort: str,
    temperature: float | None,
) -> TaskResult:
    instance_id = inst["instance_id"]
    repo = inst["repo"]
    deps_dir = ensure_pydeps(repo)

    work = pathlib.Path(tempfile.mkdtemp(prefix=f"kidi-swe-{instance_id}-"))
    repo_dir = work / "repo"
    run_dir = work / "run"
    agent_cache = work / "agent-cache"
    repo_dir.mkdir()
    run_dir.mkdir(mode=0o700)
    agent_cache.mkdir(mode=0o700)

    try:
        subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
        subprocess.run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=repo_dir, check=True)
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", inst["base_commit"]], cwd=repo_dir, check=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=repo_dir, check=True)

        env = os.environ.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        env["XDG_RUNTIME_DIR"] = str(run_dir)
        env["XDG_CACHE_HOME"] = str(agent_cache)
        env["PYTHONPATH"] = f"{repo_dir}:{deps_dir}"

        prompt = (
            "Fix the following issue in this repository, and run the relevant pytest tests to verify your fix:\n\n"
            + inst["problem_statement"]
        )
        cmd = [
            str(kidi),
            "agent",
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
            "-w",
            str(repo_dir),
            "--permissions",
            "full-access",
            "--max-steps",
            str(max_steps),
            "--max-tokens",
            str(max_tokens),
            "-p",
            prompt,
        ]
        if effort:
            cmd += ["--reasoning-effort", effort]
        if temperature is not None:
            cmd += ["--temperature", str(temperature)]

        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        elapsed = time.monotonic() - t0
        stop_managed_servers(run_dir)

        tool_calls = len(re.findall(r"^\[tool\] ", proc.stderr, flags=re.M))
        diff_proc = subprocess.run(["git", "--no-pager", "diff"], cwd=repo_dir, text=True, capture_output=True)
        diff_lines = len(diff_proc.stdout.splitlines())

        # Save per-run log and diff under .cache/benchmarks/agent/swebench/
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{instance_id}_{model.strip('@/')}_{precision}_{kv}")
        (CACHE_DIR / f"{slug}.stderr.log").write_text(proc.stderr)
        (CACHE_DIR / f"{slug}.patch").write_text(diff_proc.stdout)

        if proc.returncode != 0:
            return TaskResult(instance_id, model, precision, kv, False, False, False, tool_calls, elapsed, diff_lines, f"agent exit {proc.returncode}")

        # Standard SWE-bench grading: keep model patch on source files, apply official test_patch.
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
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", *nodeids], cwd=repo_dir, env=env, capture_output=True, text=True)
            return r.returncode == 0

        f2p_ok = run_pytest(f2p)
        p2p_ok = run_pytest(p2p) if f2p_ok else False
        return TaskResult(instance_id, model, precision, kv, f2p_ok and p2p_ok, f2p_ok, p2p_ok, tool_calls, elapsed, diff_lines)
    except Exception as exc:
        stop_managed_servers(run_dir)
        return TaskResult(instance_id, model, precision, kv, False, False, False, 0, 0.0, 0, str(exc))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate `kidi agent` end-to-end on SWE-bench Verified tasks.")
    ap.add_argument("--kidi", type=pathlib.Path, default=detect_kidi(), help="path to kidi binary")
    ap.add_argument("-m", "--model", action="append", help="model ID or path (repeatable; default Inkling-2-Mini)")
    ap.add_argument("--configs", default="checkpoint:bf16,vq3d-compact:vq3d", help="comma-separated precision:kv pairs")
    ap.add_argument("--instances", default=",".join(DEFAULT_INSTANCES), help="comma-separated SWE-bench Verified IDs")
    ap.add_argument("-d", "--backend", default="cuda:0", help="kidi backend")
    ap.add_argument("--gpu", default="", help="CUDA_VISIBLE_DEVICES value (optional)")
    ap.add_argument("--context-size", type=int, default=32768, help="agent context size")
    ap.add_argument("--max-steps", type=int, default=30, help="max model steps per task")
    ap.add_argument("--max-tokens", type=int, default=4096, help="max tokens per reply")
    ap.add_argument("--effort", default="", help="reasoning_effort override (empty uses agent.yaml default)")
    ap.add_argument("--temperature", type=float, default=None, help="sampling temperature override")
    ap.add_argument("--out", type=pathlib.Path, help="optional JSON summary output path")
    args = ap.parse_args()

    models = args.model or ["@thinkingmachines/Inkling-2-Mini"]
    configs = [tuple(c.strip().split(":", 1)) for c in args.configs.split(",") if c.strip()]
    instance_ids = [i.strip() for i in args.instances.split(",") if i.strip()]
    gpu = args.gpu.strip() or None

    instances = [fetch_instance(iid) for iid in instance_ids]
    results: list[TaskResult] = []
    for model in models:
        for precision, kv in configs:
            for inst in instances:
                print(f"Running {inst['instance_id']} | {model} | {precision}:{kv} ...", flush=True)
                res = run_task(
                    args.kidi, inst, model, precision, kv, args.backend, gpu,
                    args.context_size, args.max_steps, args.max_tokens, args.effort, args.temperature,
                )
                results.append(res)
                status = "RESOLVED" if res.resolved else f"FAILED ({res.error or 'tests'})"
                print(f"  -> {status} | tools={res.tool_calls} | time={res.seconds:.1f}s", flush=True)

    print("\n| Instance | Model | Weights | KV | Result | Tool calls | Time |")
    print("|---|---|---|---|---|---:|---:|")
    for r in results:
        verdict = "**PASS**" if r.resolved else "FAIL"
        print(f"| `{r.instance_id}` | `{r.model}` | `{r.precision}` | `{r.kv}` | {verdict} | {r.tool_calls} | {r.seconds:.1f}s |")

    out_file = args.out or (CACHE_DIR / f"summary_{int(time.time())}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    print(f"\nSaved summary: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
