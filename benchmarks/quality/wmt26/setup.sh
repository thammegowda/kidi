#!/usr/bin/env bash
# Downloads everything the WMT26 quantization-quality benchmark needs into local caches: Python environments,
# pinned WMT25 data, the Gemma-4-E4B and Inkling-2-Mini checkpoints, and the MetricX-24 and CometKiwi-XXL scorers.
# Idempotent: finished steps are skipped. Nothing is read from network mounts.
#
# Usage: benchmarks/quality/wmt26/setup.sh [envs] [data] [models] [metrics]   (default: all)
# Env:   KIDI_HUB (default ~/.cache/kidi/model-hub)    Kidi model checkpoints
#        HF_HOME  (default ~/.cache/huggingface)        metric checkpoints; log in with `hf auth login` or set HF_TOKEN
#        WMT26_CACHE (default <kidi>/.cache/benchmarks/wmt26-quant)  venvs, data, scorer sources
# CometKiwi-XXL is gated: accept its license at https://huggingface.co/Unbabel/wmt23-cometkiwi-da-xxl and log in, or
# the metrics step downloads MetricX only.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
cache="${WMT26_CACHE:-$root/.cache/benchmarks/wmt26-quant}"
hub="${KIDI_HUB:-$HOME/.cache/kidi/model-hub}"
if [[ "$hub" == "~/"* ]]; then hub="$HOME/${hub:2}"; fi
envs="$cache/envs"

DATA_REPO=thammegowda/wmt26-model-compression
DATA_REV=652d2bf7da880bccb30a7753b7649cdcc72ddf17
# file lines sha256
DATA_FILES=(
    "wmt25.cs-de_DE.paragraphs.jsonl 457 c31960fcdeb14d6630cbed65c8b9f95b4d4d5f1a15c94ee4fa17e98732ba5ee6"
    "wmt25.en-zh_CN.paragraphs.jsonl 332 e89c523b8535fe09782fadf24adc53af400f700a04bbed4844bb31a0e499d5c0"
    "wmt25.en-ar_EG.paragraphs.jsonl 332 2b5188a271d432a297cd525802e6cf212a5537aafed9fc7d7ed2a5496a673fa0"
)
METRICX_REPO=https://github.com/google-research/metricx.git
METRICX_REV=fc4978eb064670f7cc33e93ea4f52d38396b8ae6
# repo revision [include patterns...]
KIDI_MODELS=(
    "google/gemma-4-E4B-it 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    "google/gemma-4-E4B-it-qat-mobile-transformers 8e3ac78f1a4a97c19f5f194ab362a2206f71d961"
    "thinkingmachines/Inkling-2-Mini 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
    "thammegowda/Inkling-2-Mini-pi-adapted-vq3dc a5b013b2282f38b8d14cd6cb6886045897b520b3"
)
METRIC_MODELS=(
    "google/metricx-24-hybrid-xxl-v2p6 0ff238ccb517eb0b2998dd6d299528b040c5caec"
    "google/mt5-xxl e07c395916dfbc315d4e5e48b4a54a1e8821b5c0 spiece.model *.json"
)
# Gated; skipped with a warning when not logged in to Hugging Face.
GATED_METRIC_MODELS=(
    "Unbabel/wmt23-cometkiwi-da-xxl 4543e9a92492643c3022ebfb008ea92cb0dd2485"
    "facebook/xlm-roberta-xxl 03e0fb540c3c9afd4bdda0072e7cb82d2eafd060 sentencepiece.bpe.model *.json"
)

log() { printf '[wmt26-setup] %s\n' "$*" >&2; }
die() { log "error: $*"; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 is required"; }

make_env() {
    local name=$1 python=$2 requirements=$3 dir="$envs/$1"
    if [[ -f "$dir/.requirements" ]] && cmp -s "$requirements" "$dir/.requirements"; then
        log "env $name: up to date"
        return
    fi
    log "env $name: installing $(basename "$requirements") with Python $python"
    rm -rf "$dir"
    uv venv --quiet --python "$python" "$dir"
    uv pip install --quiet --python "$dir/bin/python" -r "$requirements"
    cp "$requirements" "$dir/.requirements"
}

setup_envs() {
    need uv
    mkdir -p "$envs"
    make_env tools 3.12 "$here/requirements-tools.txt"
    make_env metricx 3.11 "$here/requirements-metricx.txt"
    make_env comet 3.12 "$here/requirements-comet.txt"
    local src="$cache/src/metricx"
    if [[ "$(git -C "$src" rev-parse HEAD 2>/dev/null)" != "$METRICX_REV" ]]; then
        log "metricx scorer: cloning $METRICX_REV"
        rm -rf "$src"
        git clone --quiet "$METRICX_REPO" "$src"
        git -C "$src" checkout --quiet "$METRICX_REV"
    fi
}

setup_data() {
    need curl
    local dir="$cache/data/wmt25" entry file lines sha
    mkdir -p "$dir"
    for entry in "${DATA_FILES[@]}"; do
        read -r file lines sha <<<"$entry"
        if [[ ! -f "$dir/$file" ]] || ! sha256sum --status -c <<<"$sha  $dir/$file"; then
            log "data: $file"
            curl -fsSL -o "$dir/$file.tmp" \
                "https://raw.githubusercontent.com/$DATA_REPO/$DATA_REV/data/wmt25/$file"
            mv "$dir/$file.tmp" "$dir/$file"
        fi
        sha256sum --status -c <<<"$sha  $dir/$file" || die "$file: sha256 mismatch"
        [[ "$(wc -l <"$dir/$file")" -eq "$lines" ]] || die "$file: expected $lines lines"
    done
    log "data: ${#DATA_FILES[@]} files verified in $dir"
}

hf_download() {
    local repo=$1 rev=$2 dest=$3
    shift 3
    local args=("$repo" --revision "$rev")
    [[ -n "$dest" ]] && args+=(--local-dir "$dest")
    local pattern
    for pattern in "$@"; do args+=(--include "$pattern"); done
    log "download: $repo@${rev:0:12}${*:+ ($*)}"
    "$envs/tools/bin/hf" download "${args[@]}" >/dev/null
}

setup_models() {
    [[ -x "$envs/tools/bin/hf" ]] || die "run '$0 envs' first"
    local entry repo rev
    for entry in "${KIDI_MODELS[@]}"; do
        read -r repo rev <<<"$entry"
        hf_download "$repo" "$rev" "$hub/$repo"
    done
}

setup_metrics() {
    [[ -x "$envs/tools/bin/hf" ]] || die "run '$0 envs' first"
    local entries=("${METRIC_MODELS[@]}")
    if "$envs/tools/bin/hf" auth whoami >/dev/null 2>&1; then
        entries+=("${GATED_METRIC_MODELS[@]}")
    else
        log "warning: not logged in to Hugging Face; skipping gated CometKiwi-XXL ('hf auth login' or HF_TOKEN)"
    fi
    local entry repo rev patterns
    for entry in "${entries[@]}"; do
        read -r repo rev patterns <<<"$entry"
        # shellcheck disable=SC2086 # patterns are space-separated globs
        set -f
        hf_download "$repo" "$rev" "" $patterns
        set +f
    done
}

steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && steps=(envs data models metrics)
for step in "${steps[@]}"; do
    case "$step" in
        envs | data | models | metrics) "setup_$step" ;;
        *) die "unknown step '$step' (expected envs, data, models or metrics)" ;;
    esac
done
log "done: cache=$cache hub=$hub"
