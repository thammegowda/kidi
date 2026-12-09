The prompt for this task is obtained from https://github.com/psydox/Local-LLM-Coding-Benchmark/blob/main/02_Browser_3D_Flight_Simulation_Game_Test.txt

## Run

From the repository root:

```bash
kidi agent --workspace tests/agent/task02-flight-sim \
  --model @thammegowda/Inkling-2-Mini-pi-adapted-vq3dc \
  --kv-cache-precision vq3d \
  --permissions full-access \
  -p "Read prompt.txt and implement it."
```

Edit `--model` and `--kv-cache-precision` to try other models; see [task01](../task01-web-tasks/README.md#run) for what
each flag does. Drop `-p ...` and `--permissions` to chat interactively and approve each step.
For less upfront planning, add `--reasoning-effort low`. Kidi's default instructions ask it to build a working
skeleton first, then add features in small edits while keeping the result in one HTML file.

No other setup is needed: Playwright browser tools are on by default, so the agent can serve the HTML file
(`python3 -m http.server`), open it, press keys and take screenshots. It needs Node.js and Playwright's Chromium
(`npx playwright install chromium`, once); without them the agent reports that Playwright's tools could not be loaded.

