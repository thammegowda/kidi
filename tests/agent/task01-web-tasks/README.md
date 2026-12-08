# Agent E2E Task 01: Web Tasks ("Pocket Tasks")

End-to-end regression test for `kidi agent` + local multimodal inference + Playwright MCP.
Starts from an empty workspace and verifies that the agent autonomously builds a dependency-free
Node.js + HTML/CSS/JS task-board web app, writes and runs unit tests (`npm test`), verifies it in
a real headless browser via Playwright MCP, and stops its background server cleanly.

## Prerequisites

- Built `kidi` binary (`build-release/kidi` by default)
- Node.js + npm on `PATH`
- Cached Playwright Chromium + `@playwright/mcp` (or `PLAYWRIGHT_PATH` pointing to Playwright's `index.mjs` for independent verification)

## Usage

```bash
# Run with default Inkling-2-Mini pi-adapted VQ3DC on Metal/auto
python3 tests/agent/task01-web-tasks/run.py

# Watch live in tmux
tmux new-session -d -s task01 "python3 tests/agent/task01-web-tasks/run.py"
tmux attach -t task01

# Custom binary, model, backend, or output directory
python3 tests/agent/task01-web-tasks/run.py \
  --kidi ./build-release/kidi \
  --model @thammegowda/Inkling-2-Mini-pi-adapted-vq3dc \
  --backend auto \
  --work-dir /tmp/task01-run
```

## Independent verification

After `kidi agent` exits (and its managed inference server is stopped), `run.py` independently:
1. Confirms the workspace contains no `.playwright-mcp/` scratch artifacts.
2. Runs `npm test` inside the generated app.
3. Starts `PORT=0 npm start`, captures the bound localhost URL, and runs [verify.mjs](./verify.mjs) (14 functional, persistence, XSS, console-error, and 390px mobile layout checks).
4. Writes a full summary (wall time, peak RAM, turn stats, check results) to `<work-dir>/results.json`.
