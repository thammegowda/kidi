# Kidi Agent Architecture

This document defines the Kidi Agent harness: resource ownership, managed background jobs, image-bearing tool
outputs, local stdio MCP (for web/browser debugging), and subagents. The goal is a powerful, safe harness with as few
moving parts as possible.

## Principles

- **Explicit RAII ownership, no lifecycle hooks.** `Tool` stays a pure, thread-safe model capability (`spec`,
  `capability`, `invoke`, `check`, `setup`). Tools have no `close` or `background` callbacks; resources die with the
  session that owns them.
- **Small, composable primitives.** The session owns `Jobs` and stdio MCP processes directly. No registries, event
  buses, reaper threads or mailboxes until a shipped feature needs them.
- **Minimal tool surface for small local models.** Every tool costs schema tokens and selection errors on 2B–4B
  models. Prefer one tool with clear arguments over overlapping tools, and avoid mode-switching arguments.
- **Safe by default.** Anything that runs local code or reaches the network needs approval. Work that cannot reach
  the user, such as background subagents, never prompts: for them `ASK` becomes `DENY`.
- **Clean library boundary.**
  - `kidi-libs/liteapp` owns reusable building blocks: `Workspace`, `Jobs` (process groups and private logs),
    `Git`, `Terminals`, `WorkspaceServices` and the web IDE components.
  - `kidi-agent` owns the agent loop, permissions, transcripts, tool schemas, MCP transports and subagents. It wraps
    `Jobs` as tools but does not reimplement process management.
- **Per-tool configuration.** Tool settings live in each tool entry's `config:` mapping in [`agent.yaml`](./agent.yaml),
  never in new top-level sections.
- **Every phase has a stop criterion.** A phase is done when its acceptance test passes with Qwen3.5-4B; no
  open-ended polish.

## Ownership and Lifetimes

```text
Host (CLI agent_command / WebAgent)
  ├─ shared, immutable or mutex-protected
  │    ├─ ProviderFactory      HTTP client factory to local `kidi serve`
  │    ├─ HTTP McpServers      remote Streamable HTTP + OAuth credentials
  │    └─ WorkspaceServices    (web UI) editor files, Git diffs, PTY terminals
  │
  └─ AgentSession (1 in CLI; 1 at a time in the web UI today)
       ├─ history, grants, stop_source
       ├─ SessionTools         built per session by SessionOptions::make_tools
       │    ├─ Jobs            this session's commands and logs
       │    └─ StdioMcp        this session's local MCP processes, started on first call
       └─ children             (Phase 4) child AgentSessions with linked stop tokens
```

| Component | Owner | Lifetime |
| --- | --- | --- |
| `HTTP McpServers` | Host | Process lifetime; OAuth tokens in the credential store |
| `Terminals` (PTY) | `WorkspaceServices` | Web UI process lifetime |
| `AgentSession` | Host or parent session | One conversation |
| `Jobs` | `AgentSession` | Destructor kills and reaps every process group and unlinks logs |
| `StdioMcp` | `AgentSession` | Started on first tool call; process group killed when the session ends |

**Session ownership design.** Tools are built lazily per session in `AgentSession::prepare()` via
`SessionOptions::make_tools` (instead of sharing one `Jobs` instance across web sessions), so each conversation owns
its own `Jobs` and stdio MCP processes:

```cpp
struct SessionTools {
    std::vector<Tool> tools;                        // lambdas capture shared_ptr<Jobs>; no close/background hooks
    std::shared_ptr<liteapp::process::Jobs> jobs; // for host /jobs and Ctrl-B; null when commands are off
};
// Replaces SessionOptions::tools. AgentSession calls it lazily in prepare() (not the constructor, which cannot
// return a Result), alongside start_provider() and tool discovery.
std::function<Result<SessionTools>()> make_tools;
```

Only the session holds long-lived references, so destroying it destroys `Jobs`. Host commands (`/jobs`,
`/job-stop ID`, Ctrl-B) use `session->jobs()` instead of looking tools up by name.

## Managed Jobs

`liteapp::process::Jobs` already implements the platform layer: a base class that reports `unsupported` and a
POSIX implementation selected by `Jobs::open(directory)`. Each command runs in its own process group with stdout and
stderr in a private `0600` log, stdin from `/dev/null`, and at most 64 running jobs.

### Execution model

1. A foreground `run_command` starts a job and waits up to `timeout_ms` (default 120 s, max 600 s).
   - If the job exits in time, it returns `exit_code` and inline output (capped at 32 KiB).
   - If the deadline passes or the user presses Ctrl-B, it **yields** without stopping the process and returns
     `{job_id, running: true, timed_out | backgrounded, output, next_offset, total_bytes}`.
   - If Ctrl-C cancels the turn, the foreground job is stopped.
2. `background: true` returns `job_id` immediately. Use it for dev servers and watchers instead of shell `&`.
3. **Stopping** sends `SIGTERM` to the process group, waits up to 2 s, then sends `SIGKILL` and reaps it. Dev servers
   get a chance to release ports and lock files.
4. **Ctrl-B is re-entrant.** The agent-side wrapper keeps an atomic yield generation. Ctrl-B increments it, and every
   foreground wait that started under an older generation returns. There are no single-slot `running` or
   `background` flags, so parallel subagents cannot race.
5. **Bounded resources.** A job whose log passes 64 MiB is stopped and reported with `log_limit: true`. Truncating
   in place would need a reader thread per job. At most 16 exited jobs are kept; older ones are evicted with their
   logs.
6. **No interactive stdin in v1.** Small models handle prompts poorly. The tools prompt tells them to use
   non-interactive flags (`--yes`, `CI=1`). LiteApp keeps its `input` support for a later tool if needed.
7. **Forced exits.** Job and stdio MCP process groups are registered in a signal-safe table
   (`liteapp/process/child_groups.h`). A second Ctrl-C in `--web`, SIGTERM/SIGHUP/SIGQUIT in the terminal UI, and
   Ctrl-C/SIGTERM in one-shot `-p` mode all `SIGKILL` the registered groups before exiting. If kidi-agent is
   `SIGKILL`ed or crashes, its jobs survive until the next `Jobs::open`. That call sweeps job log directories whose
   recorded owner (PID plus start time) is gone and kills the recorded job groups whose leader still matches. Stdio
   MCP servers usually exit on stdin EOF, but anything they spawned is not swept. `/jobs` shows only this process's
   jobs.

### Model-facing tools (3)

| Tool | Arguments | Capability | Behavior |
| --- | --- | --- | --- |
| `run_command` | `command`, `timeout_ms?`, `background?` | EXECUTE (approval) | Starts a command; waits or yields as above. |
| `job_output` | `job_id?`, `offset?`, `wait_ms?` | EXECUTE (no prompt) | Waits up to `wait_ms` for output from `offset` and returns status and `next_offset`. Without `job_id`, lists this session's jobs. |
| `job_stop` | `job_id` | EXECUTE (no prompt) | Stops one of this session's jobs. |

`job_output` and `job_stop` keep `Capability::EXECUTE` so `--permissions read-only` (where `execute == DENY`) hides
them along with `run_command` instead of wasting schema tokens. When `execute` is `ASK`, they skip the approval
prompt because they act only on jobs this session already got approval to start; prompting again for each output
read would only train users to grant everything. `job_input` and `job_list` are removed, and `job_output` keeps its
current name.

## Image-Bearing Tool Outputs

```cpp
struct ToolOutput {
    std::string text;
    std::vector<std::string> images; // data:image/...;base64 URLs
    ToolOutput(std::string text = {}); // implicit, so tools returning Result<std::string> compile unchanged
};
// Tool::invoke returns Result<ToolOutput>.
```

Rules in `run_turn` (see [`agent.cpp`](./src/kidi/agent/agent.cpp)):

1. **One attachment message per batch.** `kidi serve` accepts `image_url` parts only in user messages
   (`kidi/inference/generator.cpp`). After *all* tool results of one assistant reply, append a single
   `Role::USER` message holding their images, flagged `Message::attachment = true`. Do not insert it between tool
   results: `validate_history` rejects a user message while tool calls are pending.
2. **Compaction and continuation handle attachments.** `compact_history` treats the last non-summary user message as
   the task and checks `history.back().role == Role::TOOL` to keep the latest tool exchange; `run_turn` also checks
   `history.back().role != Role::TOOL` before sending `continue_prompt` after a silent reply. Both must skip
   `attachment` messages when locating the user task and treat a trailing `attachment` message as part of the
   preceding `Role::TOOL` exchange.
3. **Keep only the 2 newest images.** Older attachment images are replaced by text such as
   `[image from call <id> omitted]`. Each image costs hundreds of prompt tokens on a small context.
4. **Models without vision** receive no image parts; the tool text gets
   `[tool returned an image; this model cannot view images]`. Expose `bool vision = false` on `Provider` (populated
   from `/v1/models` `capabilities.vision`) so `run_turn` knows up front without failing the next model call.
5. **Cap each decoded image at 2 MiB.** Transcripts store attachments so that resumed sessions stay valid.
6. **First producer: `read_file` on PNG/JPEG returns an image.** Combined with
   `run_command "npx playwright screenshot <url> shot.png"`, this enables visual debugging before any MCP work and
   adds no new tool.

## Stdio MCP (Browser Debugging)

[`McpServer`](./src/kidi/agent/net/mcp.h) keeps its JSON-RPC layer (`initialize`, `tools/list`, `tools/call`,
`include` filtering). Split only the transport:

- **HTTP (`url:`):** the existing Streamable HTTP + OAuth PKCE transport, shared at host scope.
- **Stdio (`command:`):** a session-owned process group with its own stdin/stdout pipes for newline-delimited
  JSON-RPC and stderr in a per-session log file. It is not routed through `Jobs`, which merges stdout and stderr.
- **Safety:**
  - Tools from stdio servers have **EXECUTE** capability: they are local programs running with the user's privileges
    that can also reach the network. They are approved like `run_command`.
  - **Pin package versions.** `npx -y pkg@latest` runs whatever was published that day.
  - Servers come only from the trusted `--config` or the embedded `agent.yaml`, never from the workspace.
  - **On by default.** The embedded `agent.yaml` ships the Playwright entry enabled, so `kidi agent --workspace DIR`
    can test the web apps it builds with no setup. Configured stdio servers are trusted, so on a tool-list cache miss
    (at most every 12 hours) discovery starts the pinned package without approval just to list its tools; its tools
    still ask for approval like `run_command`. Without Node.js discovery reports that the tools could not be loaded
    and the conversation continues. Users can turn it off via `/set mcp.playwright off` or the Web UI Settings modal;
    terminal tests put a failing `npx` stub first on `PATH` so they never start a browser.
  - Page snapshots and console text are untrusted page data, as with `web_fetch`. Playwright's `--allowed-origins`
    is not a security boundary, so the harness does not present it as one.
- **Browser and isolation:** Chromium is visible by default; add `--headless` for machines without a display.
  `--isolated` gives each session a separate in-memory profile rather than using the user's browser profile.
- **Lazy start:** discovery reuses the 12-hour tool-list cache keyed by the command line. On a cache miss the server
  starts to list its tools; otherwise it starts on the first tool call. The browser opens when a tool needs it.
- **Images:** `call_tool` keeps `type: "image"` blocks as `ToolOutput::images`
  (`data:<mimeType>;base64,<data>`), subject to the image rules above.

```yaml
mcp_servers:
  playwright:
    name: Playwright
    command: [npx, -y, "@playwright/mcp@<pinned-version>", --isolated]
    include: [browser_navigate, browser_snapshot, browser_take_screenshot, browser_click, browser_type,
              browser_console_messages]
```

## Subagents

Subagents exist to keep the parent's context small, not for speed. The managed `kidi serve` runs with
`--max-active=2` (or 1 with prompt lookup), so more than two generating agents only queue. Keep Phase 4 small while
preserving a clean path to inter-agent messaging and workspace visibility:

| Tool | Arguments | Behavior |
| --- | --- | --- |
| `agent_run` | `prompt`, `background?`, `read_only?` | Runs a child `AgentSession` on its own thread and returns its final answer. With `background: true`, returns an `agent_id`. |
| `agent_read` | `agent_id?`, `wait_ms?` | Waits up to `wait_ms` for a child agent's status/reply; without `agent_id`, lists this session's child agents (and later sibling/workspace peers). |
| `agent_stop` | `agent_id` | Cancels a descendant child agent (and through RAII, its jobs). Never stops a parent, sibling, or peer session. |

Subagent tools are offered only when the session has other tools: children inherit the parent's tools, so a plain-chat
session (`tools: []`) has nothing to delegate and its requests stay tool-free.

- **Separate ID space from `Jobs`.** Keeping `agent_id` separate from `liteapp::process::Jobs` avoids multiplexing
  OS processes and C++ agent threads behind one table, and lets `agent_send` and workspace peer visibility drop into
  `agent_read` without breaking `Jobs`.
- **Child sessions** have their own history, `Jobs` and stdio MCP, built by the same `make_tools`.
- **Permissions:** a child gets the parent's mode with `ASK` mapped to `DENY`, so it never prompts. The web UI has
  only one pending-approval slot, and concurrent prompts from hidden agents are confusing anyway. `read_only: true`
  restricts the child further.
- **Limits:** depth 1 (children cannot spawn agents), at most 2 running children, and the parent's model-call and
  tool-call budgets apply to each child.
- **Cancellation:** the child's stop token is linked to the parent's. Cancelling or destroying the parent stops the
  children and, through RAII, their jobs.

**Phase 5 (deferred until multi-session needs it):**
- **Inter-agent messaging:** `AgentRegistry` + per-agent inbox (`agent_send(agent_id, message)` is non-blocking,
  enqueues `[from <id>]` and wakes idle recipients) with a hop/message budget and no privilege escalation.
- **Workspace presence:** live CLI and web sessions publish atomic presence files under
  `$XDG_CACHE_HOME/kidi/agent/agents/<workspace-key>/<id>.json` (pruned when `kill(pid, 0)` fails) so `agent_read`
  and `/agents` can see peer sessions (`child` / `sibling` / `peer`), while `agent_stop` remains descendant-only.
- **Multi-tab web sessions:** a separate [`web.cpp`](./src/kidi/agent/ui/web.cpp) change, since today it holds one
  `session_`, one turn thread and one pending approval.

## Rollout Plan

| Phase | Scope | Done when |
| --- | --- | --- |
| 1. Session-owned jobs | `make_tools` (in `prepare()`) / `SessionTools`; remove `Tool::close`, `Tool::background` and `Tools::Control`; yield generation; 3 job tools (`EXECUTE`, no prompt on `job_output`/`job_stop`); SIGTERM grace; log cap and retention | Tests pass: destroying one session leaves another session's job running; Ctrl-B yields; `job_output` never prompts and is hidden in `read-only`; a noisy job stops at the log cap. |
| 2. Image outputs | `ToolOutput`; `Provider::vision`; attachment message; compaction & continuation handling; 2-image window; `read_file` images | Qwen3.5-4B finds a planted visual bug from a `run_command` screenshot; history never holds more than 2 images; compaction keeps both the real task and latest tool+image batch. |
| 3. Stdio MCP | `command:` transport; per-session processes; MCP image blocks; pinned Playwright | Qwen3.5-4B starts a dev server, opens it with Playwright and reports a console error plus a visual bug; two sessions run browsers without collision; no browser processes remain after the session closes. |
| 4. Subagents | `agent_run`, `agent_read`, `agent_stop` (descendant-only); `ASK`→`DENY`; depth and concurrency limits | A parent runs 2 read-only investigations in parallel and merges the results; Ctrl-C stops both children and their jobs. |
| 5. Multi-session & messaging | `AgentRegistry`, non-blocking `agent_send` with hop cap, workspace presence files, multi-tab web UI | Two sessions see each other in the workspace; sibling/parent messaging works without deadlocks; `agent_stop` rejects non-descendants. |
