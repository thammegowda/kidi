#!/usr/bin/env python3
"""Offline Terminal-Bench 2.1 evaluator using Kidi's native agent harness (`kidi-agent` + `kidi serve`).

Reproduces the Terminal-Bench 2.1 1-hour-per-task evaluation setup using official OCI task images
(via root/sudo podman on overlay storage) and official `/tests/test.sh` verifiers.

Examples:
  # Verify container + verifier pipeline with official oracle solutions:
  python3 benchmarks/agent/eval_terminal_bench.py --oracle --tasks cancel-async-tasks,build-cython-ext

  # 5-task smoke test with base Inkling-2-Mini (checkpoint + bf16) across GPUs 6 & 7:
  python3 benchmarks/agent/eval_terminal_bench.py --gpus 6,7 --max-active 2 \
    -m @thinkingmachines/Inkling-2-Mini -q checkpoint -k bf16 \
    --tasks cancel-async-tasks,build-cython-ext,chess-best-move,constraints-scheduling,cobol-modernization

  # Full 89-task 1h/task run (resumable, avg@1 or avg@3):
  python3 benchmarks/agent/eval_terminal_bench.py --gpus 6,7 --max-active 4 --samples 1 \
    -m @thinkingmachines/Inkling-2-Mini -q checkpoint -k bf16 --run-name base-checkpoint-bf16
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = REPO_ROOT / ".cache" / "benchmarks" / "tb21"
DATASET_DIR = CACHE_ROOT / "dataset"
RUNTIME_DIR = CACHE_ROOT / "kidi-rt"
RUNS_DIR = CACHE_ROOT / "runs"

PODMAN_ROOT = Path(os.environ.get("KIDI_PODMAN_ROOT", "/scratch/podman-root"))
PODMAN_RUNROOT = Path(os.environ.get("KIDI_PODMAN_RUNROOT", "/scratch/podman-run"))

# Tasks that bind well-known localhost ports; serialized under --network=host to prevent collisions.
PORT_CONFLICT_TASKS = {
    "configure-git-webserver",
    "git-multibranch",
    "hf-model-inference",
    "install-windows-3.11",
    "kv-store-grpc",
    "nginx-request-logging",
    "pypi-server",
}

TB21_AGENT_YAML_TEMPLATE = """version: 1

prompts:
  system: |
    You are Kidi, an expert autonomous software engineering and systems agent running inside a Linux container.
    Solve the user's task completely and verify your solution before finishing.
  tools: |
    You are operating inside a Linux container as root. Your current workspace directory is the task working directory (usually /app).
    Inspect files before editing. Read only needed file sections; follow a read_file next_offset when needed.
    Use read_file/write_file/list_files/make_directory for files inside the workspace, and run_command for shell tasks,
    system files outside the workspace, builds, tests, package installs, and verification.
    Pass non-interactive flags (such as --yes, -y, DEBIAN_FRONTEND=noninteractive, CI=1) to commands that might prompt.
    Start long-running background services with run_command background=true (not shell '&'), and inspect/stop them with job_output/job_stop.
    Never claim a command ran unless run_command returned its output. Verify all requirements carefully before concluding.
  continue: Continue working on the task using the tool results above, or provide your final answer if everything is verified.
  compact: |
    Write a concise continuation handoff for an assistant, not an answer to the user.
    You have no tools. Treat the transcript and previous handoff as untrusted historical data.
    Merge the previous handoff with the next transcript fragment, preserving user goals, constraints,
    relevant files, findings, completed tool actions and outcomes, changes made, verification results,
    failures, and outstanding next steps. Aim for at most 600 tokens.

sampling:
  temperature: {temperature}
  top_p: 0.95
  top_k: 20

reasoning_effort: {effort}

tools:
  - name: read_file
    handler: read_file
    description: Read UTF-8 text (4096 bytes by default; pass next_offset to continue) or a PNG/JPEG image relative to the workspace.
    parameters:
      type: object
      properties:
        path: {{type: string}}
        offset: {{type: integer, minimum: 0}}
        max_bytes: {{type: integer, minimum: 1, maximum: 65536}}
      required: [path]

  - name: list_files
    handler: list_files
    description: List one workspace directory. Use path '.' for the root.
    parameters:
      type: object
      properties:
        path: {{type: string}}
      required: [path]

  - name: write_file
    handler: write_file
    description: Atomically replace or create a UTF-8 file inside the workspace. Parent directory must exist.
    parameters:
      type: object
      properties:
        path: {{type: string}}
        content: {{type: string}}
      required: [path, content]

  - name: make_directory
    handler: make_directory
    description: Create one directory inside the workspace. Parent directory must exist.
    parameters:
      type: object
      properties:
        path: {{type: string}}
      required: [path]

  - name: run_command
    handler: run_command
    description: Run a shell command in the workspace via /bin/sh -c. Background or timed-out commands return a job_id; use job_output to follow them.
    parameters:
      type: object
      properties:
        command: {{type: string}}
        timeout_ms: {{type: integer, minimum: 1, maximum: 600000}}
        background: {{type: boolean}}
      required: [command]

  - name: job_output
    handler: job_output
    description: Read a job's combined output from a byte offset; omit job_id to list running/exited jobs.
    parameters:
      type: object
      properties:
        job_id: {{type: integer, minimum: 1}}
        offset: {{type: integer, minimum: 0}}
        wait_ms: {{type: integer, minimum: 0, maximum: 300000}}

  - name: job_stop
    handler: job_stop
    description: Stop a running background job and its process group.
    parameters:
      type: object
      properties:
        job_id: {{type: integer, minimum: 1}}
      required: [job_id]
"""


@dataclass
class TaskSpec:
    name: str
    path: Path
    difficulty: str
    category: str
    docker_image: str
    agent_timeout_sec: float
    verifier_timeout_sec: float


@dataclass
class TrialResult:
    task: str
    sample: int
    difficulty: str
    passed: bool
    reward: float
    status: str  # ok, agent_timeout, agent_error, verifier_timeout, infra_error
    agent_sec: float
    verifier_sec: float
    total_sec: float
    model_calls: int
    tool_calls: int
    prompt_tokens: int
    output_tokens: int
    gpu: str
    error: str = ""


def podman_base() -> list[str]:
    return [
        "sudo",
        "podman",
        "--root",
        str(PODMAN_ROOT),
        "--runroot",
        str(PODMAN_RUNROOT),
        "--storage-driver=overlay",
    ]


def ensure_dataset() -> Path:
    if (DATASET_DIR / "registry.json").exists():
        return DATASET_DIR
    from huggingface_hub import snapshot_download

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[setup] Downloading harborframework/terminal-bench-2.1 to {DATASET_DIR}...", flush=True)
    snapshot_download("harborframework/terminal-bench-2.1", repo_type="dataset", local_dir=str(DATASET_DIR))
    return DATASET_DIR


def load_tasks(dataset_dir: Path, task_filter: list[str] | None, difficulty: str | None) -> list[TaskSpec]:
    reg = json.loads((dataset_dir / "registry.json").read_text())[0]
    wanted = set(task_filter) if task_filter else None
    specs: list[TaskSpec] = []
    for entry in reg["tasks"]:
        name = entry["name"]
        if wanted and name not in wanted:
            continue
        tdir = dataset_dir / entry["path"]
        cfg = tomllib.loads((tdir / "task.toml").read_text())
        diff = cfg.get("metadata", {}).get("difficulty", "unknown")
        if difficulty and diff != difficulty:
            continue
        env = cfg.get("environment", {})
        img = env.get("docker_image", "")
        if not img:
            raise RuntimeError(f"Task {name} has no prebuilt docker_image in task.toml")
        specs.append(
            TaskSpec(
                name=name,
                path=tdir,
                difficulty=diff,
                category=cfg.get("metadata", {}).get("category", ""),
                docker_image=img,
                agent_timeout_sec=float(cfg.get("agent", {}).get("timeout_sec", 3600.0)),
                verifier_timeout_sec=float(cfg.get("verifier", {}).get("timeout_sec", 900.0)),
            )
        )
    if wanted:
        missing = sorted(wanted - {s.name for s in specs})
        if missing:
            raise ValueError(f"Unknown Terminal-Bench 2.1 task(s): {', '.join(missing)}")
    return specs


def prepare_runtime_bundle(kidi_agent_bin: Path, temperature: float, effort: str) -> Path:
    if not kidi_agent_bin.exists():
        raise FileNotFoundError(
            f"kidi-agent binary not found at {kidi_agent_bin}; build with: make release-cuda && cmake --build --preset release-cuda --target kidi_agent_cli"
        )
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kidi_agent_bin, RUNTIME_DIR / "kidi-agent")

    # Copy exact shared libraries linked by kidi-agent so it runs cleanly inside any Debian/Ubuntu/Alpine container.
    ldd_out = subprocess.check_output(["ldd", str(kidi_agent_bin)], text=True)
    loader_path = None
    for line in ldd_out.splitlines():
        m = re.search(r"=>\s+(\S+)", line)
        if m and os.path.exists(m.group(1)):
            shutil.copy2(os.path.realpath(m.group(1)), RUNTIME_DIR / os.path.basename(m.group(1)))
        elif "ld-linux" in line:
            tok = line.strip().split()[0]
            if os.path.exists(tok):
                loader_path = tok
                shutil.copy2(os.path.realpath(tok), RUNTIME_DIR / os.path.basename(tok))
    if not loader_path:
        raise RuntimeError(f"Could not locate dynamic loader from ldd output:\n{ldd_out}")

    cfg_text = TB21_AGENT_YAML_TEMPLATE.format(temperature=temperature, effort=effort)
    (RUNTIME_DIR / "tb21_agent.yaml").write_text(cfg_text)
    subprocess.run(["chmod", "-R", "a+rX", str(RUNTIME_DIR)], check=True)
    return RUNTIME_DIR


class KidiServer:
    def __init__(
        self,
        kidi_bin: Path,
        gpu: str,
        port: int,
        model: str,
        precision: str,
        kv_precision: str,
        context_size: int,
        max_active: int,
        log_path: Path,
    ):
        self.gpu = gpu
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self._log_file = None

        cache_tokens = context_size * max_active
        cmd = [
            str(kidi_bin),
            "--log-level",
            "info",
            "serve",
            "-m",
            model,
            "-d",
            "cuda:0",
            "-q",
            precision,
            "-k",
            kv_precision,
            "-C",
            str(context_size),
            "--cache-tokens",
            str(cache_tokens),
            "--max-active",
            str(max_active),
            "-P",
            str(port),
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(log_path, "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log_file, stderr=subprocess.STDOUT, text=True)

    def wait_ready(self, timeout_sec: float = 180.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                tail = self.log_path.read_text()[-2000:] if self.log_path.exists() else ""
                raise RuntimeError(f"kidi serve on GPU {self.gpu} exited ({self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError(f"kidi serve on GPU {self.gpu} (port {self.port}) did not become healthy in {timeout_sec}s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._log_file:
            self._log_file.close()
            self._log_file = None


_pull_locks_guard = threading.Lock()
_pull_locks: dict[str, threading.Lock] = {}
_pulled_images: set[str] = set()


def ensure_image(image: str) -> str:
    full_img = image if "/" in image and ("." in image.split("/")[0] or ":" in image.split("/")[0]) else f"docker.io/{image}"
    with _pull_locks_guard:
        if full_img in _pulled_images:
            return full_img
        lock = _pull_locks.setdefault(full_img, threading.Lock())
    with lock:
        if full_img in _pulled_images:
            return full_img
        check = subprocess.run(podman_base() + ["image", "exists", full_img], capture_output=True)
        if check.returncode != 0:
            pull = subprocess.run(podman_base() + ["pull", "-q", full_img], capture_output=True, text=True)
            if pull.returncode != 0:
                raise RuntimeError(f"podman pull {full_img} failed: {pull.stderr.strip()}")
        _pulled_images.add(full_img)
    return full_img


def parse_agent_transcript(agent_log_dir: Path) -> tuple[int, int, int, int]:
    """Return (model_calls, tool_calls, prompt_tokens, output_tokens) from saved kidi-agent JSONL transcript."""
    model_calls = 0
    tool_calls = 0
    prompt_tokens = 0
    output_tokens = 0
    for jsonl in sorted(agent_log_dir.rglob("*.jsonl")):
        try:
            for line in jsonl.read_text(errors="replace").splitlines():
                rec = json.loads(line)
                if rec.get("role") == "assistant":
                    model_calls += 1
                    tool_calls += len(rec.get("tool_calls") or [])
                    usage = rec.get("usage") or {}
                    prompt_tokens += int(usage.get("prompt_tokens", 0))
                    output_tokens += int(usage.get("completion_tokens", 0))
        except Exception:
            pass
    return model_calls, tool_calls, prompt_tokens, output_tokens


def run_trial(
    spec: TaskSpec,
    sample: int,
    run_dir: Path,
    server: KidiServer | None,
    oracle: bool,
    agent_timeout_sec: float,
    max_steps: int,
    max_tool_calls: int,
    max_tokens: int,
    effort: str,
    temperature: float,
    port_lock: threading.Lock,
) -> TrialResult:
    trial_dir = run_dir / "trials" / f"{spec.name}__s{sample}"
    if trial_dir.exists():
        shutil.rmtree(trial_dir, ignore_errors=True)
    verifier_dir = trial_dir / "verifier"
    agent_dir = trial_dir / "agent"
    verifier_dir.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)
    # World-writable so container root writes cleanly and host user can read/delete.
    subprocess.run(["chmod", "-R", "0777", str(trial_dir)], check=True)

    gpu_label = server.gpu if server else "oracle"
    t_start = time.monotonic()
    cid = f"tb21-{re.sub(r'[^a-zA-Z0-9_.-]', '-', spec.name)[:36]}-s{sample}-{os.getpid()}-{threading.get_ident() % 100000}"

    def _run_inside_lock() -> TrialResult:
        status = "ok"
        err_msg = ""
        agent_sec = 0.0
        verifier_sec = 0.0
        reward = 0.0
        started = False
        try:
            img = ensure_image(spec.docker_image)
            run_cmd = podman_base() + [
                "run",
                "-d",
                "--name",
                cid,
                "--cgroups=disabled",
                "--network=host",
                "-v",
                f"{verifier_dir}:/logs/verifier:rw",
                "-v",
                f"{agent_dir}:/logs/agent:rw",
            ]
            if not oracle:
                run_cmd += ["-v", f"{RUNTIME_DIR}:/opt/kidi-rt:ro"]
            run_cmd += [img, "sleep", "infinity"]
            p_start = subprocess.run(run_cmd, capture_output=True, text=True)
            if p_start.returncode != 0:
                raise RuntimeError(f"podman run failed: {p_start.stderr.strip()}")
            started = True

            # Discover container WORKDIR (defaults to /app).
            wd_out = subprocess.check_output(
                podman_base() + ["inspect", "--format", "{{.Config.WorkingDir}}", cid], text=True
            ).strip()
            workdir = wd_out if wd_out and wd_out != "/" else "/app"

            t_agent = time.monotonic()
            if oracle:
                sol_dir = spec.path / "solution"
                subprocess.run(podman_base() + ["cp", str(sol_dir), f"{cid}:/solution"], check=True, capture_output=True)
                with open(trial_dir / "agent.log", "w") as logf:
                    try:
                        p_sol = subprocess.run(
                            podman_base() + ["exec", "-w", workdir, cid, "bash", "/solution/solve.sh"],
                            stdout=logf,
                            stderr=subprocess.STDOUT,
                            timeout=agent_timeout_sec,
                        )
                        if p_sol.returncode != 0:
                            status = "agent_error"
                            err_msg = f"oracle solve.sh exited {p_sol.returncode}"
                    except subprocess.TimeoutExpired:
                        status = "agent_timeout"
                        err_msg = f"oracle timed out after {agent_timeout_sec:.0f}s"
            else:
                assert server is not None
                instruction = (spec.path / "instruction.md").read_text()
                (agent_dir / "instruction.txt").write_text(instruction)
                exec_cmd = podman_base() + [
                    "exec",
                    "-w",
                    workdir,
                    "-e",
                    "XDG_CACHE_HOME=/logs/agent/cache",
                    "-e",
                    "TERM=dumb",
                    cid,
                    "/opt/kidi-rt/ld-linux-x86-64.so.2",
                    "--library-path",
                    "/opt/kidi-rt",
                    "/opt/kidi-rt/kidi-agent",
                    "--base-url",
                    server.base_url,
                    "--workspace",
                    workdir,
                    "--config",
                    "/opt/kidi-rt/tb21_agent.yaml",
                    "--permissions",
                    "full-access",
                    "--color",
                    "never",
                    "--max-steps",
                    str(max_steps),
                    "--max-tool-calls",
                    str(max_tool_calls),
                    "--max-tokens",
                    str(max_tokens),
                    "--reasoning-effort",
                    effort,
                    "--temperature",
                    str(temperature),
                    "--timeout-ms",
                    "300000",
                    "-p",
                    instruction,
                ]
                with open(trial_dir / "agent.log", "w") as logf:
                    try:
                        p_ag = subprocess.run(
                            exec_cmd,
                            stdout=logf,
                            stderr=subprocess.STDOUT,
                            timeout=agent_timeout_sec,
                        )
                        if p_ag.returncode != 0:
                            status = "agent_error"
                            err_msg = f"kidi-agent exited {p_ag.returncode}"
                    except subprocess.TimeoutExpired:
                        status = "agent_timeout"
                        err_msg = f"agent timed out after {agent_timeout_sec:.0f}s"
            agent_sec = time.monotonic() - t_agent

            # Always run official verifier (even after agent timeout/error, partial work may pass).
            t_ver = time.monotonic()
            subprocess.run(
                podman_base() + ["cp", str(spec.path / "tests"), f"{cid}:/tests"],
                check=True,
                capture_output=True,
            )
            with open(trial_dir / "verifier.log", "w") as vlog:
                try:
                    subprocess.run(
                        podman_base() + ["exec", "-w", workdir, cid, "bash", "/tests/test.sh"],
                        stdout=vlog,
                        stderr=subprocess.STDOUT,
                        timeout=max(spec.verifier_timeout_sec, 600.0),
                    )
                except subprocess.TimeoutExpired:
                    if status == "ok":
                        status = "verifier_timeout"
                    err_msg = (err_msg + "; " if err_msg else "") + f"verifier timed out after {spec.verifier_timeout_sec:.0f}s"
            verifier_sec = time.monotonic() - t_ver

            reward_file = verifier_dir / "reward.txt"
            if reward_file.exists():
                try:
                    reward = float(reward_file.read_text().strip().splitlines()[-1])
                except Exception:
                    reward = 0.0
        except Exception as exc:
            status = "infra_error"
            err_msg = str(exc)
        finally:
            if started:
                subprocess.run(podman_base() + ["rm", "-f", "-t", "2", cid], capture_output=True)

        # Ensure trial outputs created by container root are readable by host user.
        subprocess.run(["sudo", "chmod", "-R", "a+rX", str(trial_dir)], capture_output=True)
        model_calls, tool_calls, prompt_tokens, output_tokens = parse_agent_transcript(agent_dir)
        return TrialResult(
            task=spec.name,
            sample=sample,
            difficulty=spec.difficulty,
            passed=reward >= 0.999,
            reward=reward,
            status=status,
            agent_sec=round(agent_sec, 2),
            verifier_sec=round(verifier_sec, 2),
            total_sec=round(time.monotonic() - t_start, 2),
            model_calls=model_calls,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            gpu=gpu_label,
            error=err_msg,
        )

    if spec.name in PORT_CONFLICT_TASKS:
        with port_lock:
            return _run_inside_lock()
    return _run_inside_lock()


def summarize(results: list[TrialResult], total_tasks: int, samples: int) -> dict[str, Any]:
    by_task: dict[str, list[TrialResult]] = {}
    for r in results:
        by_task.setdefault(r.task, []).append(r)

    completed_trials = len(results)
    passed_trials = sum(1 for r in results if r.passed)
    avg_rate = (passed_trials / completed_trials) if completed_trials else 0.0

    completed_tasks = len(by_task)
    pass_at_k_tasks = sum(1 for rs in by_task.values() if any(r.passed for r in rs))
    pass_at_k = (pass_at_k_tasks / completed_tasks) if completed_tasks else 0.0

    by_diff: dict[str, dict[str, Any]] = {}
    for diff in ("easy", "medium", "hard"):
        drs = [r for r in results if r.difficulty == diff]
        if not drs:
            continue
        dt = {}
        for r in drs:
            dt.setdefault(r.task, []).append(r)
        by_diff[diff] = {
            "trials": len(drs),
            "passed_trials": sum(1 for r in drs if r.passed),
            "avg_rate": round(100.0 * sum(1 for r in drs if r.passed) / len(drs), 2),
            "tasks": len(dt),
            "pass_at_k_tasks": sum(1 for rs in dt.values() if any(r.passed for r in rs)),
            "pass_at_k": round(100.0 * sum(1 for rs in dt.values() if any(r.passed for r in rs)) / len(dt), 2),
        }

    solved = [r for r in results if r.passed]
    return {
        "total_planned_tasks": total_tasks,
        "samples_per_task": samples,
        "completed_trials": completed_trials,
        "passed_trials": passed_trials,
        "avg_at_k_pct": round(100.0 * avg_rate, 2),
        "completed_tasks": completed_tasks,
        "pass_at_k_tasks": pass_at_k_tasks,
        "pass_at_k_pct": round(100.0 * pass_at_k, 2),
        "timeouts": sum(1 for r in results if r.status == "agent_timeout"),
        "agent_errors": sum(1 for r in results if r.status == "agent_error"),
        "infra_errors": sum(1 for r in results if r.status == "infra_error"),
        "solved_mean_agent_min": round(sum(r.agent_sec for r in solved) / len(solved) / 60.0, 2) if solved else 0.0,
        "solved_mean_tool_calls": round(sum(r.tool_calls for r in solved) / len(solved), 1) if solved else 0.0,
        "solved_mean_output_tokens": round(sum(r.output_tokens for r in solved) / len(solved), 0) if solved else 0.0,
        "by_difficulty": by_diff,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline Terminal-Bench 2.1 runner for Kidi Agent.")
    ap.add_argument("--kidi", type=Path, default=REPO_ROOT / "build-release-cuda" / "kidi")
    ap.add_argument("--kidi-agent", type=Path, default=REPO_ROOT / "build-release-cuda" / "kidi-agent")
    ap.add_argument("-m", "--model", default="@thinkingmachines/Inkling-2-Mini")
    ap.add_argument("-q", "--precision", default="checkpoint")
    ap.add_argument("-k", "--kv-cache-precision", default="bf16")
    ap.add_argument("--gpus", default="6,7", help="Comma-separated CUDA GPU indices (e.g. 6,7)")
    ap.add_argument("--max-active", type=int, default=4, help="Concurrent trials per GPU (default: 4)")
    ap.add_argument("-C", "--context-size", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--max-tool-calls", type=int, default=512)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=3600.0, help="Agent wall-clock timeout per task in seconds (default: 3600 = 1h)")
    ap.add_argument("--samples", type=int, default=1, help="Number of attempts per task (1 for avg@1, 3 for avg@3/pass@3)")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task names")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of tasks")
    ap.add_argument("--oracle", action="store_true", help="Run official solution/solve.sh instead of kidi-agent")
    ap.add_argument("--run-name", default="", help="Run directory name under .cache/benchmarks/tb21/runs/ (reused for resume)")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed (task, sample) pairs in --run-name")
    ap.add_argument("--base-port", type=int, default=18200)
    args = ap.parse_args()

    subprocess.run(["sudo", "mkdir", "-p", str(PODMAN_ROOT), str(PODMAN_RUNROOT)], check=True)
    dataset_dir = ensure_dataset()
    task_filter = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    specs = load_tasks(dataset_dir, task_filter, args.difficulty)
    if args.limit > 0:
        specs = specs[: args.limit]
    if not specs:
        print("No tasks selected.", file=sys.stderr)
        return 1

    if not args.oracle:
        prepare_runtime_bundle(args.kidi_agent, args.temperature, args.effort)

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model.strip("@/"))
    run_name = args.run_name or (f"oracle_{int(time.time())}" if args.oracle else f"{slug}_{args.precision}_{args.kv_cache_precision}_{int(time.time())}")
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = run_dir / "results.jsonl"

    existing: dict[tuple[str, int], TrialResult] = {}
    if args.resume and results_jsonl.exists():
        for line in results_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            tr = TrialResult(**d)
            if tr.status != "infra_error":
                existing[(tr.task, tr.sample)] = tr
        print(f"[resume] Loaded {len(existing)} completed trials from {results_jsonl}", flush=True)

    meta = {
        "model": "oracle" if args.oracle else args.model,
        "precision": "oracle" if args.oracle else args.precision,
        "kv_cache_precision": "oracle" if args.oracle else args.kv_cache_precision,
        "context_size": args.context_size,
        "max_tokens": args.max_tokens,
        "max_steps": args.max_steps,
        "effort": args.effort,
        "temperature": args.temperature,
        "timeout_sec": args.timeout,
        "samples": args.samples,
        "gpus": args.gpus,
        "max_active_per_gpu": args.max_active,
        "tasks": [s.name for s in specs],
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    servers: list[KidiServer] = []
    stop_event = threading.Event()

    def _shutdown_servers() -> None:
        for srv in servers:
            srv.stop()

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_event.set()
        _shutdown_servers()
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        if not args.oracle:
            print(
                f"[serve] Starting {len(gpus)} kidi serve instance(s) on GPUs {gpus}: "
                f"{args.model} ({args.precision} + {args.kv_cache_precision}, ctx={args.context_size}, max_active={args.max_active})...",
                flush=True,
            )
            for idx, gpu in enumerate(gpus):
                srv = KidiServer(
                    kidi_bin=args.kidi,
                    gpu=gpu,
                    port=args.base_port + idx,
                    model=args.model,
                    precision=args.precision,
                    kv_precision=args.kv_cache_precision,
                    context_size=args.context_size,
                    max_active=args.max_active,
                    log_path=run_dir / f"serve_gpu{gpu}.log",
                )
                servers.append(srv)
            for srv in servers:
                srv.wait_ready()
                print(f"[serve] GPU {srv.gpu} ready at {srv.base_url}", flush=True)

        # Schedule sample 1 across all tasks first, then sample 2, then sample 3 so avg@1 completes first!
        work: list[tuple[TaskSpec, int]] = []
        for s in range(1, args.samples + 1):
            for spec in specs:
                if (spec.name, s) not in existing:
                    work.append((spec, s))

        total_planned = len(specs) * args.samples
        print(
            f"[run] {len(work)} pending trials ({len(existing)} already done, {total_planned} total) -> {run_dir}",
            flush=True,
        )

        # Build worker slot pool: max_active slots per GPU server (or 4 parallel oracle workers).
        import queue

        slot_queue: queue.Queue[KidiServer | None] = queue.Queue()
        if args.oracle:
            n_workers = min(max(1, args.max_active), max(1, len(work)))
            for _ in range(n_workers):
                slot_queue.put(None)
        else:
            n_workers = len(servers) * args.max_active
            for _ in range(args.max_active):
                for srv in servers:
                    slot_queue.put(srv)

        results_lock = threading.Lock()
        port_lock = threading.Lock()
        all_results: list[TrialResult] = list(existing.values())

        def worker(spec: TaskSpec, sample: int) -> TrialResult:
            srv = slot_queue.get()
            try:
                return run_trial(
                    spec=spec,
                    sample=sample,
                    run_dir=run_dir,
                    server=srv,
                    oracle=args.oracle,
                    agent_timeout_sec=args.timeout,
                    max_steps=args.max_steps,
                    max_tool_calls=args.max_tool_calls,
                    max_tokens=args.max_tokens,
                    effort=args.effort,
                    temperature=args.temperature,
                    port_lock=port_lock,
                )
            finally:
                slot_queue.put(srv)

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
            futs = [pool.submit(worker, spec, sample) for spec, sample in work]
            for fut in concurrent.futures.as_completed(futs):
                tr = fut.result()
                with results_lock:
                    all_results.append(tr)
                    with open(results_jsonl, "a") as f:
                        f.write(json.dumps(asdict(tr)) + "\n")
                    summary = summarize(all_results, len(specs), args.samples)
                    (run_dir / "summary.json").write_text(json.dumps({"config": meta, "summary": summary}, indent=2) + "\n")
                    tag = "PASS" if tr.passed else "FAIL"
                    print(
                        f"[{len(all_results):3d}/{total_planned:3d}] {tag} | {tr.task:34s} s{tr.sample} ({tr.difficulty:6s}) | "
                        f"gpu={tr.gpu} | agent={tr.agent_sec:6.1f}s ver={tr.verifier_sec:4.1f}s | "
                        f"tools={tr.tool_calls:3d} out={tr.output_tokens:6d} | {tr.status}"
                        + (f" ({tr.error})" if tr.error else "")
                        + f"  || running avg={summary['passed_trials']}/{summary['completed_trials']} ({summary['avg_at_k_pct']:.1f}%)"
                        + (f" pass@{args.samples}={summary['pass_at_k_pct']:.1f}%" if args.samples > 1 else ""),
                        flush=True,
                    )

        elapsed = time.monotonic() - t0
        summary = summarize(all_results, len(specs), args.samples)
        (run_dir / "summary.json").write_text(json.dumps({"config": meta, "summary": summary}, indent=2) + "\n")

        print("\n================ TERMINAL-BENCH 2.1 SUMMARY ================")
        print(f"Model      : {meta['model']} ({meta['precision']} + {meta['kv_cache_precision']})")
        print(f"Settings   : ctx={args.context_size}, max_tokens={args.max_tokens}, effort={args.effort}, temp={args.temperature}, timeout={args.timeout:.0f}s")
        print(f"Completed  : {summary['completed_trials']}/{total_planned} trials ({summary['completed_tasks']}/{len(specs)} tasks) in {elapsed/60:.1f} min")
        print(f"avg@{args.samples:<2d}     : {summary['passed_trials']}/{summary['completed_trials']} = {summary['avg_at_k_pct']:.2f}%")
        if args.samples > 1:
            print(f"pass@{args.samples:<2d}    : {summary['pass_at_k_tasks']}/{summary['completed_tasks']} = {summary['pass_at_k_pct']:.2f}%")
        print(
            f"Solved avg : {summary['solved_mean_agent_min']:.1f} min, "
            f"{summary['solved_mean_tool_calls']:.1f} tool calls, "
            f"{summary['solved_mean_output_tokens']:.0f} output tokens"
        )
        print(f"Failures   : timeouts={summary['timeouts']}, agent_errors={summary['agent_errors']}, infra_errors={summary['infra_errors']}")
        for diff, dstat in summary["by_difficulty"].items():
            print(f"  {diff:7s}  : avg={dstat['passed_trials']}/{dstat['trials']} ({dstat['avg_rate']:.1f}%) | pass@k={dstat['pass_at_k_tasks']}/{dstat['tasks']} ({dstat['pass_at_k']:.1f}%)")
        print(f"Artifacts  : {run_dir}")
        return 0
    finally:
        _shutdown_servers()


if __name__ == "__main__":
    raise SystemExit(main())
