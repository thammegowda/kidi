#!/usr/bin/env python3
"""End-to-end regression test: build and browser-test a web app with `kidi agent`."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[2]
URL_PATTERN = re.compile(r"https?://(?:127\.0\.0\.1|localhost):\d+/?")


def stop_managed_server(runtime_dir: Path) -> None:
    for state_file in runtime_dir.glob("kidi-agent-*/*/server.json"):
        try:
            state = json.loads(state_file.read_text())
            pid = int(state["pid"])
            port = int(state["port"])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/kidi-agent/ready", timeout=2) as resp:
                if resp.read().decode().strip() != str(pid):
                    continue
            os.kill(pid, signal.SIGTERM)
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                    time.sleep(0.1)
                except ProcessLookupError:
                    break
        except Exception:
            pass


def verify_app(app_dir: Path, results_dir: Path) -> dict:
    report: dict = {
        "playwright_mcp_pollution": (app_dir / ".playwright-mcp").exists(),
        "npm_test_ok": False,
        "browser_verify_ok": False,
    }
    test_proc = subprocess.run(["npm", "test"], cwd=app_dir, capture_output=True, text=True, timeout=60)
    report["npm_test_exit"] = test_proc.returncode
    report["npm_test_ok"] = test_proc.returncode == 0
    report["npm_test_output"] = (test_proc.stdout + test_proc.stderr)[-4000:]

    env = os.environ.copy()
    env["PORT"] = "0"
    server = subprocess.Popen(
        ["npm", "start"],
        cwd=app_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    url = None
    startup_lines: list[str] = []
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and server.poll() is None:
            line = server.stdout.readline()
            if not line:
                break
            startup_lines.append(line)
            match = URL_PATTERN.search(line)
            if match:
                url = match.group(0)
                break
        if not url:
            report["browser_error"] = "npm start did not print a localhost URL: " + "".join(startup_lines)
            return report
        browser_out = results_dir / "browser-results.json"
        verify = subprocess.run(
            ["node", str(TASK_DIR / "verify.mjs"), url, str(browser_out)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        report["browser_verify_exit"] = verify.returncode
        report["browser_verify_ok"] = verify.returncode == 0
        report["browser_verify_output"] = (verify.stdout + verify.stderr)[-4000:]
        if browser_out.exists():
            report["browser_results"] = json.loads(browser_out.read_text())
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=5)
        except Exception:
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except Exception:
                pass
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 01 (Pocket Tasks) end-to-end with kidi agent.")
    parser.add_argument("--kidi", type=Path, default=REPO_ROOT / "build-release" / "kidi")
    parser.add_argument("--model", default="@thammegowda/Inkling-2-Mini-pi-adapted-vq3dc")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--precision", default="vq3d-compact")
    parser.add_argument("--kv-cache", default="vq3d")
    parser.add_argument("--context-size", type=int, default=32768)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--timeout", type=int, default=900, help="wall-clock timeout in seconds")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--keep-server", action="store_true", help="leave managed inference server running after exit")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix="kidi-task01-"))
    app_dir = work_dir / "app"
    runtime_dir = work_dir / "runtime"
    cache_dir = work_dir / "cache"
    app_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (cache_dir / "kidi" / "agent").mkdir(parents=True, exist_ok=True)
    (cache_dir / "kidi" / "agent" / "settings.json").write_text(
        json.dumps({"mcp_enabled": {"playwright": True, "tinyfish": False}}) + "\n"
    )

    env = os.environ.copy()
    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["npm_config_offline"] = "true"
    if args.no_color:
        env["NO_COLOR"] = "1"

    command = [
        str(args.kidi.resolve()),
        "agent",
        "--model", args.model,
        "--backend", args.backend,
        "--precision", args.precision,
        "--kv-cache-precision", args.kv_cache,
        "--context-size", str(args.context_size),
        "--workspace", str(app_dir),
        "--permissions", "full-access",
        "--reasoning-effort", args.effort,
        "--temperature", str(args.temperature),
        "--max-tokens", str(args.max_tokens),
        "--max-steps", str(args.max_steps),
        "--max-tool-calls", "120",
        "--timeout-ms", "180000",
        "--color", "never" if args.no_color else "always",
        "--prompt", (TASK_DIR / "prompt.txt").read_text(),
    ]

    started = time.monotonic()
    peak_ram = 0
    min_ram = None
    timed_out = False
    samples: list[dict] = []
    log_path = work_dir / "agent.log"

    print(f"=== Kidi Agent Task 01: Pocket Tasks ===\nWork dir: {work_dir}\nLog: {log_path}\n", flush=True)
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
        )

        def pump() -> None:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                os.write(1, chunk)
                log.write(chunk)
                log.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()

        next_sample = 0.0
        while proc.poll() is None:
            elapsed = time.monotonic() - started
            if elapsed > args.timeout:
                timed_out = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                break
            if elapsed >= next_sample:
                next_sample = elapsed + 15.0
                for state_file in runtime_dir.glob("kidi-agent-*/*/server.json"):
                    try:
                        st_file = json.loads(state_file.read_text())
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{st_file['port']}/kidi-agent/status", timeout=2
                        ) as resp:
                            st = json.loads(resp.read().decode())
                        ram = int(st["ram_bytes"])
                        peak_ram = max(peak_ram, ram)
                        min_ram = ram if min_ram is None else min(min_ram, ram)
                        samples.append(
                            {"t": round(elapsed, 1), "ram_gib": round(ram / 1024**3, 2), "cpu": round(st["cpu_percent"], 1)}
                        )
                    except Exception:
                        pass
            time.sleep(0.5)
        reader.join(timeout=5)

    if not args.keep_server:
        stop_managed_server(runtime_dir)

    verification = verify_app(app_dir, work_dir)
    passed = (
        proc.returncode == 0
        and not timed_out
        and verification["npm_test_ok"]
        and verification["browser_verify_ok"]
        and not verification["playwright_mcp_pollution"]
    )
    summary = {
        "passed": passed,
        "agent_exit_code": proc.returncode,
        "timed_out": timed_out,
        "wall_seconds": round(time.monotonic() - started, 2),
        "initial_ram_gib": round(min_ram / 1024**3, 2) if min_ram else None,
        "peak_ram_gib": round(peak_ram / 1024**3, 2) if peak_ram else None,
        "work_dir": str(work_dir),
        "app_dir": str(app_dir),
        "log": str(log_path),
        "samples": samples,
        "verification": verification,
    }
    (work_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TASK 01 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
