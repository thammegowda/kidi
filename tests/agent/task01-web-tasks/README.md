# Pocket Tasks

Ask Kidi to build a small task-board web app, write tests, and try it in a real browser.

## Run

From the repository root:

```bash
kidi agent --workspace tests/agent/task01-web-tasks \
  --model @thammegowda/Inkling-2-Mini-pi-adapted-vq3dc \
  --kv-cache-precision vq3d \
  --permissions full-access \
  -p "Read prompt.txt and implement it."
```

- `--model`: any local directory or `@owner/model`; drop it to use the default model.
- `--kv-cache-precision`: KV cache format (e.g. `vq3d` saves memory); drop it for the model's default.
- `--permissions full-access`: one-shot runs (`-p`) cannot ask for approval, so they need it to write files and
  run commands. Only use it on a workspace you are happy to let Kidi change.
- Drop `-p ...` and `--permissions` to chat interactively and approve each step instead.

Kidi creates the app in this directory, runs its tests, checks it with Playwright, and reports what passed.

The example needs Node.js and npm. Browser testing opens a visible Chromium window with an isolated profile; see
[browser setup](../../../kidi-agent/README.md#mcp-servers) for prerequisites. If previously disabled,
enable it with `/set mcp.playwright on`.

To try the generated app yourself:

```bash
cd tests/agent/task01-web-tasks
npm test
npm start
```

Open the localhost URL printed by the server.
