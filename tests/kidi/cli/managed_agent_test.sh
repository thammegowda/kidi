#!/usr/bin/env bash
set -Eeuo pipefail

trap 'printf "managed_agent_test.sh:%s: command failed (%s): %s\n" "$LINENO" "$?" "$BASH_COMMAND" >&2' ERR

kidi=$1
fixture=$2
curl=$3
standalone=${4:-}
root=$(mktemp -d)
export XDG_RUNTIME_DIR="$root"
export XDG_CACHE_HOME="$root/cache"
model="$root/model"

read_state() {
    state=$(find "$root" -name server.json -type f)
    test -f "$state" || return 1
    read -r pid port < <(sed -nE 's/^\{"port":([0-9]+),"pid":([0-9]+)\}$/\2 \1/p' "$state")
}

cleanup() {
    while IFS= read -r state; do
        read -r pid port < <(sed -nE 's/^\{"port":([0-9]+),"pid":([0-9]+)\}$/\2 \1/p' "$state")
        if [[ -n ${pid:-} && -n ${port:-} ]] && [[ $("$curl" -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:$port/kidi-agent/ready" 2>/dev/null) == "$pid" ]]; then
            kill "$pid" || true
        fi
    done < <(find "$root" -name server.json -type f)
    find "$root" -depth -delete
}
trap cleanup EXIT
trap 'exit 1' INT TERM

mkdir "$model"
cp "$fixture/model.safetensors" "$model/"
sed 's/"eos_token_id": 1,/"eos_token_id": 4,/' "$fixture/config.json" > "$model/config.json"
cat > "$model/tokenizer.json" <<'JSON'
{
  "version":"1.0", "pre_tokenizer":{"type":"WhitespaceSplit"},
  "decoder":{"type":"WordPiece","prefix":"##","cleanup":false},
  "model":{"type":"WordLevel","unk_token":"<unk>","vocab":{
    "<pad>":0,"<eos>":1,"<bos>":2,"<turn|>":3,"<|turn>":4,"<unk>":5,
    "alpha":6,"beta":7,"gamma":8,"delta":9,"theta":10,"zeta":11,"eta":12,"iota":13,"kappa":14,"lambda":15}}
}
JSON
printf '{}\n' > "$model/tokenizer_config.json"
cat > "$model/chat_template.jinja" <<'JINJA'
{%- if 'You are Kidi' in messages[0].content and 'run_command' in messages[0].content and tools and tools[0].function.name == 'read_file' -%}
theta
{%- elif 'custom prompt' in messages[0].content and 'run_command' in messages[0].content and tools -%}
theta
{%- elif 'You are Kidi' in messages[0].content and 'run_command' not in messages[0].content and not tools -%}
theta
{%- elif messages[0].content == 'custom prompt' and not tools -%}
theta
{%- else -%}
{{ raise_exception('wrong embedded or overridden agent configuration') }}
{%- endif -%}
JINJA
printf 'version: 1\nprompts:\n  system: custom prompt\ntools: []\n' > "$root/agent.yaml"
# The random-weight fixture needs greedy decoding for deterministic text and stopping.
run_agent() {
    "$kidi" agent --model "$model" --backend ynnpack --workspace "$root" --timeout-ms 5000 --max-tokens 8 --temperature 0 -p "$1" "${@:2}"
}

# Concurrent clients have independent configurations and share one cold start.
run_agent first > "$root/first" 2> "$root/first.log" &
first=$!
run_agent second --config "$root/agent.yaml" > "$root/second" 2> "$root/second.log" &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
if (( status )); then
    cat "$root/first.log" "$root/second.log"
    find "$root" -name serve.log -exec cat {} \;
    exit 1
fi

test "$(cat "$root/first")" = lambda
test "$(cat "$root/second")" = lambda
test "$(grep -h -c 'starting background inference' "$root/"{first,second}.log | sort | tr '\n' ' ')" = '0 1 '
read_state
test "$("$curl" -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:$port/health")" = '{}'
test "$("$curl" -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:$port/v1/chat/context" \
    -H 'Content-Type: application/json' -d '{"messages":[{"role":"system","content":"You are Kidi. Use run_command."}],
    "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]}')" \
    = '{"prompt_tokens":1,"context_tokens":16,"prompt_limit_tokens":15}'
grep -q 'inference device: cpu:0 (backend=ynnpack)' "$(dirname "$state")/serve.log"
previous_pid=$pid
test "$(run_agent third)" = lambda
read_state
test "$pid" = "$previous_pid"
# Plain chat: --permissions none sends no tools and no tool guidance; --system replaces only the persona.
test "$(run_agent chat --permissions none)" = lambda
test "$(run_agent chat --permissions none --system "custom prompt")" = lambda
test "$(run_agent custom --system "custom prompt")" = lambda
if [[ -n $standalone ]]; then
    test "$("$standalone" --base-url "http://127.0.0.1:$port/v1" --workspace "$root" \
        --max-tokens 8 --temperature 0 --timeout-ms 5000 -p standalone)" = lambda
fi

# A crashed daemon leaves stale metadata. The next client replaces it.
kill -KILL "$pid"
for ((i = 0; i < 50; ++i)); do
    if ! "$curl" -fsS --noproxy '*' --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    sleep .1
done
test "$(run_agent fourth)" = lambda
read_state
test "$pid" != "$previous_pid"

# --restart replaces a healthy daemon instead of reusing it.
previous_pid=$pid
test "$(run_agent fifth --restart 2> "$root/restart.log")" = lambda
grep -q "stopping background inference (PID $previous_pid)" "$root/restart.log"
read_state
test "$pid" != "$previous_pid"
for ((i = 0; i < 50; ++i)); do kill -0 "$previous_pid" 2>/dev/null || break; sleep .1; done
! kill -0 "$previous_pid" 2>/dev/null

# Status reports actual process resources; stop keeps the client alive and restart asks before spawning.
previous_pid=$pid
"$curl" -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:$port/kidi-agent/status" > "$root/status.json"
grep -q "\"pid\":$pid" "$root/status.json"
grep -q '"ram_bytes":[1-9][0-9]*' "$root/status.json"
grep -q '"cpu_percent":' "$root/status.json"
printf 'hello\n/server-stop\nhello\nn\nhello\ny\n/exit\n' |
    "$kidi" agent --model "$model" --backend ynnpack --workspace "$root" --timeout-ms 5000 \
        --max-tokens 8 --temperature 0 > "$root/server-control.out" 2> "$root/server-control.log"
test "$(grep -c '^lambda$' "$root/server-control.out")" -eq 2
grep -q 'Server stopped. Restart requires confirmation.' "$root/server-control.log"
grep -q 'Restart it? \[y/N\]' "$root/server-control.log"
read_state
test "$pid" != "$previous_pid"
# Optional wall-clock verification of the full production idle timeout.
if [[ ${KIDI_TEST_REAL_IDLE:-0} == 1 ]]; then
    started=$SECONDS
    while [[ -f $state ]] && (( SECONDS - started < 610 )); do sleep 1; done
    test ! -f "$state"
    (( SECONDS - started >= 599 ))
fi

# Different CUDA visibility settings must not reuse the same auto-backend daemon.
# With CUDA hidden, auto selects CPU on Linux and may select Metal on macOS.
auto_root="$root/auto-runtime"
mkdir -m 700 "$auto_root"
for visible in '' '-1'; do
    test "$(XDG_RUNTIME_DIR="$auto_root" CUDA_VISIBLE_DEVICES="$visible" "$kidi" agent --model "$model" \
        --workspace "$root" --timeout-ms 5000 --max-tokens 8 --temperature 0 -p auto)" = lambda
done
# Each setting started its own daemon (two logs); the second stopped the idle first.
test "$(find "$auto_root" -name server.json -type f | wc -l)" -eq 1
auto_device='cpu:0'
if [[ $(uname -s) == Darwin ]]; then auto_device='(cpu:0|a_gpu:0)'; fi
test "$(grep -lE "inference device: $auto_device \(backend=auto\)" "$auto_root"/kidi-agent-*/*/serve.log | wc -l)" -eq 2

# Opt-in tiny-model CUDA smoke test; the caller selects an idle physical GPU.
if [[ -n ${KIDI_TEST_AUTO_CUDA:-} ]]; then
    test "$(XDG_RUNTIME_DIR="$auto_root" CUDA_VISIBLE_DEVICES="$KIDI_TEST_AUTO_CUDA" "$kidi" agent --model "$model" \
        --workspace "$root" --timeout-ms 30000 --max-tokens 8 --temperature 0 -p auto-cuda)" = lambda
    test "$(grep -l 'inference device: cuda:0 (backend=auto)' "$auto_root"/kidi-agent-*/*/serve.log | wc -l)" -eq 1
fi

# Q8 passes through the agent parser to its managed inference server.
lowbit_runtime="$root/lowbit-runtime"
mkdir -m 700 "$lowbit_runtime"
XDG_RUNTIME_DIR="$lowbit_runtime" "$kidi" agent --model "$model" --backend ynnpack \
    --precision q8 --threads 1 --workspace "$root" --timeout-ms 5000 \
    --max-tokens 8 --temperature 0 --permissions none -p lowbit > "$root/q8.out"
test -s "$root/q8.out"
# The tiny Gemma projection width cannot use the default Q4 group size.
if XDG_RUNTIME_DIR="$lowbit_runtime" "$kidi" agent --model "$model" --backend ynnpack \
    --precision q4 --threads 1 --workspace "$root" --timeout-ms 5000 \
    --max-tokens 8 --temperature 0 --permissions none -p lowbit > "$root/q4.out" 2> "$root/q4.log"; then
    exit 1
fi
grep -q 'background inference exited during startup' "$root/q4.log"
grep -q 'quantization group must divide projection width' "$lowbit_runtime"/kidi-agent-*/*/serve.log

# --mtp rejects conflicting speculation or explicit non-greedy temperature before spawning a daemon.
if "$kidi" agent --model "$model" --mtp --prompt-lookup --workspace "$root" -p clash > /dev/null 2> "$root/mtp_clash.log"; then
    exit 1
fi
grep -q 'mutually exclusive' "$root/mtp_clash.log"
if "$kidi" agent --model "$model" --mtp --temperature 0.6 --workspace "$root" -p temp > /dev/null 2> "$root/mtp_temp.log"; then
    exit 1
fi
grep -q 'requires greedy decoding' "$root/mtp_temp.log"

# Real inference with a tiny context: accumulate tasks, compact and continue.
# The template measures long text without requiring the tiny fixture to
# understand summaries; summarization still runs through actual inference.
compact_runtime="$root/compact-runtime"
compact_model="$root/compact-model"
mkdir -m 700 "$compact_runtime" "$compact_model"
cp "$model/"* "$compact_model/"
cat > "$compact_model/chat_template.jinja" <<'JINJA'
{%- if messages[0].content == 'Summarize factual progress' -%}
theta
{%- else -%}
{%- for m in messages -%}
{%- if m.role != 'system' -%}
{%- for unused in range(1 + (m.content | length) // 1024) -%}theta {% endfor -%}
{%- endif -%}
{%- endfor -%}theta
{%- endif -%}
JINJA
printf 'version: 1\nprompts: {system: compacttest, compact: Summarize factual progress}\ntools: []\n' \
    > "$root/compact.yaml"
compact_backend=ynnpack
if [[ -n ${KIDI_TEST_AUTO_CUDA:-} ]]; then compact_backend=auto; fi
{
    for ((i = 0; i < 9; ++i)); do
        printf 'Task %s ' "$i"
        printf 'alpha %.0s' {1..650}
        printf '\n'
    done
    printf '/context\n/compact\n/context\n/exit\n'
} | XDG_RUNTIME_DIR="$compact_runtime" CUDA_VISIBLE_DEVICES="${KIDI_TEST_AUTO_CUDA:-}" \
    "$kidi" agent --model "$compact_model" --backend "$compact_backend" \
    --workspace "$root" --config "$root/compact.yaml" --context-size 16 --max-tokens 8 --temperature 0 --timeout-ms 5000 \
    > "$root/compact.out" 2> "$root/compact.log"
if [[ $(wc -l < "$root/compact.out") -ne 9 ]] || grep -q 'kidi-agent:' "$root/compact.log"; then
    cat "$root/compact.log"
    exit 1
fi
test "$(grep -c 'Compacting conversation' "$root/compact.log")" -ge 2
grep -q 'prompt tokens' "$root/compact.log"
grep -q '/ 16 context tokens' "$root/compact.log"
test "$(grep -c 'warning: 16-token context' "$root/compact.log")" -eq 1
compact_session=$(grep -l '^{"type":"compact"' "$XDG_CACHE_HOME"/kidi/agent/chats/*/*.jsonl)
test -f "$compact_session"
test "$(grep -c '^{"type":"compact"' "$compact_session")" -ge 2
grep -q '"is_summary":true' "$compact_session"
grep -q '^{"type":"message","role":"user","content":"Task 8 ' "$compact_session"

# Context settings belong to server identity, even if the effective default
# happens to equal the explicitly requested setting. The new server stops the
# idle one, so two configurations never hold device memory at once.
XDG_RUNTIME_DIR="$compact_runtime" CUDA_VISIBLE_DEVICES="${KIDI_TEST_AUTO_CUDA:-}" \
    "$kidi" agent --model "$compact_model" --backend "$compact_backend" \
    --workspace "$root" --config "$root/compact.yaml" --max-tokens 8 --temperature 0 --timeout-ms 5000 -p short \
    > "$root/compact-default.out"
test "$(find "$compact_runtime" -name server.json -type f | wc -l)" -eq 1
for state in "$compact_runtime"/kidi-agent-*/*/server.json; do
    read -r pid port < <(sed -nE 's/^\{"port":([0-9]+),"pid":([0-9]+)\}$/\2 \1/p' "$state")
    test "$("$curl" -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:$port/v1/chat/context" \
        -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"short"}]}')" \
        = '{"prompt_tokens":2,"context_tokens":16,"prompt_limit_tokens":15}'
done
# Without --context-size the daemon sizes the context from free memory when the backend can report it.
# TODO: The CPU backend does not report available memory on macOS, so it uses the model's default.
if [[ $(uname -s) != Darwin ]]; then
    test "$(grep -l 'context: [0-9]* tokens (' "$compact_runtime"/kidi-agent-*/*/serve.log | wc -l)" -eq 1
fi
