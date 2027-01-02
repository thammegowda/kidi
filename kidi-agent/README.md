# Kidi Agent

A small C++23 local agent: a terminal shell for chat and workspace tasks, plus an embeddable library. Inference uses
Kidi's Chat Completions API over plain HTTP; external model providers are not supported. The web tools and MCP
servers use the `curl` program for HTTPS; there is no Node or TLS library dependency.

## Quick start

```bash
kidi agent                                            # chat and workspace tasks in the current directory
kidi agent --permissions none                         # plain chat without tools
kidi agent --permissions none --system "Answer in French."
kidi agent --workspace /path/to/project -p "Explain this project"
kidi agent --model /path/to/checkpoint --backend cuda:0
```

The first session starts a detached Kidi inference server; matching sessions reuse it. The server handles up to two
concurrent generations and exits 10 minutes after the last session closes. The default model is
`@google/gemma-4-E2B-it-qat-mobile-transformers` (a cached `@google/gemma-4-E2B-it` is the fallback); missing weights
are downloaded through the Kidi model hub on first use.

`--backend auto` prefers CUDA, then Metal, then CPU; `--backend ynnpack` forces CPU and `--backend cuda:INDEX` selects
a GPU. The command is built by default on Linux and macOS (`KIDI_BUILD_AGENT=OFF` disables it).

### Qwen4 on CUDA

```bash
./build-release-cuda/kidi agent -m @nvidia/Qwen4-35B-A3B-NVFP4 -d cuda:0
```

The default `auto` precision resolves to `checkpoint`: NVFP4 routed experts and n-grams, with BF16 dense
projections and BF16 activations. `auto` KV cache resolves to INT8 for `checkpoint` and `q8`; use `-k bf16` to
keep full-precision KV. `-q bf16` defaults to BF16 KV. The token indexer's separate auxiliary keys stay BF16.
The agent uses Qwen4's package default `low`; `--reasoning-effort high` or `xhigh` overrides it. `off` disables
thinking (`none` is also accepted). `-q q8` keeps the same
NVFP4 experts and n-grams while packing larger dense projections to INT8 with BF16 activations. The checkpoint also
supports image input.

### Inkling-2-Mini

```bash
./build-release/kidi agent --model @thinkingmachines/Inkling-2-Mini --backend ynnpack --restart
```

On CPU the server converts the checkpoint's experts and dense projections to row-scaled INT8 at each start (W8A8
matmuls, group-32 INT8 KV cache), which needs more RAM than CUDA's compact checkpoint mode. `-j/--threads` sets its
CPU threads (default: up to 16). See [CPU inference details](../docs/getting-started.md#inkling-2-on-cpu).

For code-copy/edit workloads, `--prompt-lookup` enables speculative decoding without a second model. It copies
continuations of matching 2-8-token sequences from the prompt and history, verifies them in one batch and adapts the
draft budget, capped by `--draft-tokens` (default 3, at most 16). It requires `--temperature 0` and is off by default
because it can be slower on low-repetition tasks:

```bash
taskset -c 16-31 ./build-release/kidi agent -m @thinkingmachines/Inkling-2-Mini \
  --backend ynnpack --threads 16 --prompt-lookup --draft-tokens 8 --temperature 0 --restart
```

### Background server

The server publishes its port and PID in `$XDG_RUNTIME_DIR/kidi-agent-<uid>/<server-key>/server.json` (or under
`/tmp/kidi-agent-<uid>`), with `serve.log` beside it. The key covers the binary, model, model cache, backend, CUDA
visibility, context size, threads and prompt-lookup settings, so a rebuilt binary or a different
`CUDA_VISIBLE_DEVICES` starts a fresh server. `--restart` replaces the matching server, for example after an inference
failure; other sessions using it lose their connection.

The terminal status bar and Web UI show whether inference is running, its RAM footprint and CPU usage
(100% CPU is one core; RAM reports physical footprint including Metal on macOS, or RSS excluding discrete GPU VRAM on Linux). The Web UI status hover shows the PID, URL and log path.
Use `/server-stop` or **Stop server** in the Web UI model menu to stop the shared server without exiting the
client. This disconnects other sessions using it. The next message asks before restarting; declining leaves
the server stopped. `/reload` or **Reload server** explicitly starts it again.

The server sizes its context from free device memory (three quarters of it after weights load, up to the model's
limit; `--context-size` overrides) and keeps the last request's KV state, so each turn prefills only what was
appended. Contexts under 32K tokens print a warning because long tasks compact often. `kidi --log-level debug agent`
also logs the server at debug level.

## Shell

The shell prints the conversation inline, so your terminal's own scrollback, search, selection and copying work as
usual. Replies are rendered as Markdown (headings, emphasis, code, lists, quotes and aligned tables) while they stream;
code blocks keep their exact text for copying. Below the transcript, a small live area shows the streaming reply or
running tool, the input line and a status bar with context usage, token speed and prefill time. The input supports
line editing, task history, multiline paste, and Alt-Enter or Ctrl-J for a new line. Piped input, redirected output
and `TERM=dumb` use plain line input; `-p` runs one task. `--color auto|always|never` controls styling (`auto` respects
`NO_COLOR`; without color, replies are printed as raw Markdown).

During generation, the terminal and Web UI show the current phase and a live generated-byte count, including
while the model is building a tool call such as a large `write_file`. Generating a tool call does not execute it;
the complete call still goes through validation and permissions. The count measures output bytes, not tokens or
percent complete.

| Command | Action |
| --- | --- |
| `/help` | List commands |
| `/settings` | Show active settings and saved overrides (`~/.cache/kidi/agent/settings.json`) |
| `/model [MODEL]` | List/pick a model or switch live |
| `/set KEY VALUE` | Change and save a setting (e.g. `precision`, `kv-cache`, `effort`, `temp`, `mcp.playwright`) |
| `/reload` | Apply pending runtime settings or restart the managed background server |
| `/server-stop` | Stop the shared inference server |
| `/reset-settings [KEY]` | Restore one setting or all settings to defaults |
| `/permissions [MODE\|reset]` | Show mode/approvals, switch permission mode live, or revoke session approvals |
| `/context` | Show exact prompt and context token counts |
| `/compact` | Summarize older history |
| `/jobs`, `/job-stop ID` | List or stop background shell jobs |
| `/reset` | Clear the conversation (keeps session approvals) |
| `/exit` | Quit |

Ctrl-C clears the input or cancels the current turn, including running commands; Ctrl-B backgrounds a running command;
Ctrl-D exits at an empty prompt. Tab completes slash commands.

User setting overrides made via `/model`, `/set`, `/permissions`, or the Web UI are saved atomically as sparse JSON
under `$XDG_CACHE_HOME/kidi/agent/settings.json` (default `~/.cache/kidi/agent/settings.json`); `agent.yaml` is
unchanged, and explicit CLI flags override persisted settings for that invocation only (`--no-save` disables saving).
A streaming repetition circuit breaker monitors reasoning, replies, and tool arguments and aborts runaway loops early
with a single automatic recovery retry.

Sessions are saved as private JSONL transcripts under `$XDG_CACHE_HOME/kidi/agent/chats/<workspace-key>/` (default
`~/.cache`), including tool calls and results. They are local but not encrypted; `--no-save` disables them and also stops the MCP tool-list cache from being written.

Before the conversation fills the context, the agent compacts older messages into a continuation handoff. It keeps
the system prompt, the latest request and the most recent complete tool exchange, using exact token counts from the
server (`POST /v1/chat/context`). Summaries are lossy, so put permanent rules in `prompts.system`.

## Web UI

`kidi agent --web` serves the same agent as a lightweight local studio and prints a one-time link (`--port` picks
the port; over SSH, forward it and open the link yourself):

- **Chat view** centers the conversation; **Code view** adds a file tree, a CodeMirror editor with tabs, diffs of
  the agent's edits (**Changes**), a **Jobs** panel for background commands, and an integrated terminal. Saved
  conversations are searchable and removable under **History**.
- **Topbar popovers** let you switch models from the curated catalog in `agent.yaml` (plus cached local models or any
  `@owner/model` / path), pick per-model weight and KV-cache precisions, reload the managed server, switch permission
  modes live, and revoke session-approved tools.
- **Composer controls & slash palette** provide instant reasoning-effort and temperature pickers plus `/` command
  autocomplete matching the terminal shell.
- **Settings modal (`Ctrl+,`)** edits runtime options, generation parameters, permissions, live MCP server toggles
  (such as Playwright), active tool access inspection, and the system prompt—persisted to `agent/settings.json` while
  leaving `agent.yaml` untouched.
- Approvals appear inline with a diff for file writes (Allow / Always this session / Deny).
- Images can be attached, pasted or dropped into the composer for vision models (such as Gemma 4, Inkling-2 Mini, and
  Qwen 3.5); text-only models refuse them before they enter the conversation.
- The microphone button dictates into the composer (Whisper small), and the speaker button on a reply reads it
  aloud (OmniVoice). Both models download and load on first use, on the device `--backend` selects.
- Dark, light or system theme.

The server listens on 127.0.0.1 only and admits the browser that opened the link (an HTTP-only cookie). For UI work,
`--web-assets kidi-agent/web` serves the UI from a checkout instead of the embedded copy, so edits need only a reload.

The file tree, editor, diffs, terminal, themes and the workspace sandbox behind them (shared with the agent's file
and command tools) come from LiteApp's IDE components (`kidi-libs/liteapp`: `liteapp::workspace` and `web/ide`).
Kidi adds the conversation, approvals, images, speech and settings in [`web/`](web/) and
[`ui/web.cpp`](src/kidi/agent/ui/web.cpp); generic UI building blocks belong in LiteApp.

## Tools and permissions

| Tool | Operation |
| --- | --- |
| `read_file` | Read UTF-8 text in pages (4 KiB by default) or PNG/JPEG images (up to 2 MiB) |
| `list_files` | List one directory; `.` is the workspace root |
| `write_file` | Atomically create, replace, or (`append: true`) append to a UTF-8 file |
| `edit_file` | Replace one exact occurrence of `old_text` with `new_text` in an existing UTF-8 file (up to 4 MiB) |
| `make_directory` | Create one directory |
| `run_command` | Run `/bin/sh -c` in the workspace root; use `background` for servers |
| `job_output`, `job_stop` | List jobs, read output from an offset, and stop a session's jobs |
| `agent_run`, `agent_read`, `agent_stop` | Delegate focused depth-1 subtasks (at most 2 concurrent; `ASK` becomes `DENY`); offered only when the session has other tools |
| `web_search` | Search the web; returns up to 10 results as title, URL and snippet |
| `web_fetch` | Read a web page as compact Markdown, about 1,500 tokens per part, with an offset for the next part |

| `--permissions` | Tools offered | File writes | Commands | Web requests |
| --- | --- | --- | --- | --- |
| `none` | None (plain chat) | - | - | - |
| `read-only` | `read_file`, `list_files`, web tools | Denied | Denied | Ask |
| `ask` (default) | All | Ask | Ask | Ask |
| `workspace-write` | All | Allowed | Ask | Ask |
| `full-access` | All | Allowed | Allowed | Allowed |

Approval prompts show every argument and offer **y** (once), **a** (this tool for the rest of the session) or **n**.
One-shot tasks never read approvals from stdin, so operations that need approval are denied; use `full-access` for
unattended commands only in a trusted, disposable environment.

Commands wait up to 120 seconds by default (`timeout_ms` can be 1–600000). A command still running at the timeout
continues as a job; `background: true` returns immediately. Use `job_output` (omit `job_id` to list jobs, or pass
`job_id` and `next_offset` to read output) and `job_stop` to stop it (SIGTERM with a 2-second grace period before
SIGKILL). The first 32 KiB is returned inline and full output is kept in a private temporary log (capped at 64 MiB;
the newest 16 exited jobs are retained) until the session ends. Destroying a session stops its jobs and removes
their logs; fatal signals kill them too, and jobs left by a crashed or `SIGKILL`ed agent are stopped the next time an
agent starts. In the terminal, `/jobs` lists jobs and `/job-stop ID` stops one; Ctrl-B moves a running foreground
command into the background. Do not use shell `&` for servers: use `background: true`.

**Permissions are not an OS sandbox.** File handlers reject absolute paths, `..`, `.git`, symlinks and special files,
but `run_command` runs with your privileges. Remove it from the registry to disable it, or run the standalone client
under the [Landlock sandbox](../tools/sandbox/README.md).

### Web search and fetch

Search uses [TinyFish](https://docs.tinyfish.ai), which is free within a daily allowance. Nothing needs setting up
in advance: the first time the agent searches, it asks to connect TinyFish. Choose **Connect** (or answer **y** in the
terminal), sign in in the browser tab that opens, and the search continues on its own. Kidi talks to TinyFish through
its [MCP](https://modelcontextprotocol.io) server and signs in with OAuth (PKCE), so no key is copied anywhere; the
sign-in is kept in `~/.config/kidi/credentials.json` (readable only by you) and renewed automatically. **Not now**
leaves web search off for that request. Over SSH, the web UI works through its forwarded port; the terminal prints
the sign-in link and the port to forward.

Queries and page addresses leave your computer, so web requests ask for approval unless `--permissions
full-access`.

- `web_fetch` downloads pages itself with `curl` and converts them to compact Markdown: the main content only, with
  scripts, navigation, footers, forms, images and common clutter (cookie banners, share bars, sidebars) removed, and
  links within a site written as `/paths`. Pages never leave your computer for conversion; pages built by
  JavaScript come back with a note that content may be missing, and PDFs and other documents are refused.
- It opens only addresses that you gave or that earlier web results listed, so text planted in a page cannot make
  the model send data to an address it made up. It reads only the public internet: loopback, private, link-local and
  cloud metadata addresses are refused, and every redirect is checked again.
- Requests time out (15 s for search, 20 s for a page), network failures are retried once, and downloads are capped
  at 5 MiB. A failure tells the model what went wrong and what you can do.
- Any tool can declare a one-time setup like this sign-in (`ToolSetup`); the agent asks you before running it, and
  the model only learns whether the tool is available.
- Remove the tools from `agent.yaml` to disable web access.

## Prompts and registry

[`agent.yaml`](agent.yaml) is embedded in the binary and used by default. `--config PATH` replaces it completely
(workspace configurations are never discovered automatically); `--system TEXT` replaces only `prompts.system`.

```yaml
version: 1
prompts:
  system: You are a helpful assistant.
  tools: Inspect files before editing.
  continue: Continue. Answer using the tool results above.
  compact: Summarize goals, constraints, findings, completed actions and outstanding work. Do not execute tools.
sampling:
  temperature: 0.6   # 0 = greedy; range [0, 2]
  top_p: 0.95
  top_k: 20
# Optional fallback for unregistered models; package models use their first reasoning_efforts label.
# reasoning_effort: medium
tools:
  - name: inspect
    handler: read_file
    description: Read a workspace file.
    parameters:
      type: object
      properties:
        path: {type: string}
      required: [path]
  - name: web_search
    handler: web_search
    description: Search the web.
    config: {server: tinyfish}
    parameters:
      type: object
      properties:
        query: {type: string}
      required: [query]
mcp_servers:
  tinyfish: {name: TinyFish, url: https://agent.tinyfish.ai/mcp}
```

`handler` selects a compiled implementation, so renaming a tool cannot change its capability. A tool's optional
`config` mapping is read by its handler: `web_search` takes `{server}`, naming an `mcp_servers` entry (with an
optional `tool`); other built-in handlers take none.

Arguments outside `parameters` are rejected unless the schema sets `additionalProperties: true`. Remove entries to
disable tools (`tools: []` for none). `prompts.tools` is appended to the system prompt only when tools are offered
(never with `--permissions none`), `prompts.continue` is sent once if the model replies silently after tool results,
and `prompts.compact` enables compaction. Without `sampling:` decoding is greedy; `--temperature` overrides
the configured temperature, and compaction summaries are always greedy. The first `reasoning_efforts` label in
`kidi/checkpoint/packages.jsonl` is the model default, including for model profiles that identify a registered family.
The config's `reasoning_effort` is a fallback for unregistered models. Explicit CLI or settings overrides are validated
for the selected model and saved even when equal to that fallback; resetting the setting restores the model default.
Summaries use `none`, mapped to `off` where needed. Gemma 4 and Qwen3.5 offer `off`/`on`; Inkling-2 defaults to `high` and can
deliberate past the reply limit before acting. `--max-tokens` (default 16384)
limits one reply, including reasoning and tool arguments such as a whole file passed to `write_file`.

The default tools prompt asks for a minimal working skeleton followed by small, testable edits, rather than one
large application-sized write. This is model guidance, not a hard time limit. Use `--reasoning-effort low` to request
less planning; lowering `--max-tokens` does not split work automatically and can truncate an unfinished tool call.

### MCP servers

`mcp_servers` names remote [MCP](https://modelcontextprotocol.io) servers. The agent finds their tools by itself;
`include` decides which ones it may use:

```yaml
mcp_servers:
  tinyfish: {name: TinyFish, url: https://agent.tinyfish.ai/mcp}          # backs web_search and web_fetch only
  github:
    url: https://api.githubcopilot.com/mcp/
    include: [search_code, get_file_contents]                              # exactly these tools; or: all
```

- Included tools appear as `<server>_<tool>` (here `github_search_code`) with the server's own descriptions and
  parameters, so no schemas are written by hand. Without `include`, a server only backs built-in tools.
- `include: [names]` exposes exactly those tools, even if the server adds more later. `include: all` exposes
  whatever the server offers, now and in future; the agent notes it, since one changed server then changes your
  agent.
- Tool lists are cached for 12 hours in `~/.cache/kidi/mcp-tools.json`, so conversations start without asking the
  server; when the cache is stale and the server cannot be reached, the old list is used and you are told.
- MCP tools are network requests: they ask for approval under `--permissions ask`, results are untrusted data, and
  long results are cut at 32 KB. The first use asks you to connect the server (a browser sign-in, renewed
  automatically).

Local servers run as a program instead (`command:` instead of `url:`). Playwright browser testing is declared in
[`agent.yaml`](agent.yaml) and on by default. It opens a visible Chromium window with an isolated profile, separate
from your usual browser. It needs Node.js (`npx`) and Playwright's Chromium (`npx playwright install chromium`).
Turn it off with `/set mcp.playwright off` or the Web UI Settings modal, or configure your own in `--config`:

```yaml
mcp_servers:
  playwright:
    name: Playwright
    enabled: true
    # Add --headless to command to run without a visible window.
    command: [npx, -y, "@playwright/mcp@0.0.86", --isolated, --browser, chromium, --output-dir, "{temp_dir}"]
    include: [browser_navigate, browser_snapshot, browser_take_screenshot, browser_click, browser_type, browser_press_key, browser_resize, browser_console_messages]
```

For a machine without a display, copy [`agent.yaml`](agent.yaml), add `--headless` to the Playwright command, and
pass the copy with `--config PATH`.

Each conversation starts its own server process, which stops when the conversation ends. Any `{temp_dir}` placeholder
in `command` expands to a private temporary directory created for that session and removed when the server stops. Its
tools run local programs, so they ask for approval like `run_command`. Listing the tools when the cache is stale starts
the server briefly.

## Standalone client

`kidi-agent` connects to a running Kidi server; it does not start one. `make release` builds it beside `kidi`:

```bash
kidi serve --model /path/to/checkpoint --port 18097
build-release/kidi-agent --base-url http://127.0.0.1:18097/v1   # the default URL
```

Use only trusted Kidi endpoints: prompts and tool results are sent unencrypted and without API keys.

## Embedding

Link `kidi::agent` for the agent loop, YAML configuration and workspace tools, and `kidi::agent_http` for the HTTP
provider; `KIDI_AGENT_BUILD_CLI=OFF` builds only the libraries. `run_turn` maintains history, executes tools serially
and bounds model calls, tool calls and output; `compact_history` compacts on request. Hosts can register their own
`Tool` values and bind YAML entries with `configure_tools`.

## Testing

```bash
ctest --test-dir .cache/kidi-agent-build --output-on-failure
# In a root build with tests enabled:
ctest --preset debug -R 'Agent|ChatClient|kidi_agent_managed' --output-on-failure
```

Unit tests cover permissions and limits, YAML, workspace operations, HTTP round trips and the terminal. The managed
test ([`managed_agent_test.sh`](../tests/kidi/cli/managed_agent_test.sh)) uses a tiny CPU model to check concurrent
startup, reuse, plain chat, configuration overrides, crash recovery and compaction in seconds.
`KIDI_TEST_REAL_IDLE=1` also checks the full 10-minute idle shutdown, and `KIDI_TEST_AUTO_CUDA=GPU` adds a CUDA smoke
test.

Codex's Apache-licensed registry and safety architecture informed the design. This is original C++; no Codex source
was copied.
