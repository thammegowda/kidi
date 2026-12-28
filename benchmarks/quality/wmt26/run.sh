#!/usr/bin/env bash
# End-to-end WMT25 quantization benchmark runner for Gemma-4-E4B and Inkling-2-Mini.
# Idempotent: skips finished predictions and MetricX-24-XXL scores.
#
# Usage: benchmarks/quality/wmt26/run.sh <gemma4|inkling2>
set -euo pipefail

model="${1:-}"
[[ "$model" == "gemma4" || "$model" == "inkling2" ]] || { echo "Usage: $0 <gemma4|inkling2>" >&2; exit 2; }

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
cache="${WMT26_CACHE:-$root/.cache/benchmarks/wmt26-quant}"
hub="${KIDI_HUB:-$HOME/.cache/kidi/model-hub}"
py_tools="$cache/envs/tools/bin/python"
py_gpu="$cache/envs/comet/bin/python"
py_mx="$cache/envs/metricx/bin/python"

MAX_ACTIVE="${MAX_ACTIVE:-16}"
CACHE_TOKENS="${CACHE_TOKENS:-65536}"

if [[ "$model" == "gemma4" ]]; then
    src_base="$hub/google/gemma-4-E4B-it"
    run_root="$cache/runs/gemma4-e4b"
    quantizer="$here/quantize.py"
    fq_precision="bf16"
    prep_flags=()
    gen_threads=4
else
    src_base="$hub/thinkingmachines/Inkling-2-Mini"
    run_root="$cache/runs/inkling2-mini"
    quantizer="$here/quantize_inkling2.py"
    fq_precision="checkpoint"
    prep_flags=(--inkling2)
    gen_threads=11
fi

prompts="$run_root/prompts.jsonl"
mkdir -p "$run_root"
[[ -f "$prompts" ]] || "$py_tools" "$here/eval_wmt25.py" prepare-prompts --model-dir "$src_base" --out "$prompts" "${prep_flags[@]}"

stage_nothink() {
    local src=$1 dst=$2
    rm -rf "$dst" && mkdir -p "$dst"
    for p in "$src"/*; do
        local bn; bn=$(basename "$p")
        if [[ "$bn" == "chat_template.jinja" ]]; then
            cp "$p" "$dst/$bn"
            printf '\n{%%- if add_generation_prompt -%%}<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>{%%- endif -%%}\n' >> "$dst/$bn"
        else
            ln -s "$(readlink -f "$p")" "$dst/$bn"
        fi
    done
}

# kind formats:
#   native:<precision>[:<hub_repo_override>]   run checkpoint directly (with nothink template for inkling2)
#   policy:<selector=spec,...>                 GPU fake-quantize via $quantizer, then run Kidi
run_variant() {
    local name=$1 kind=$2 gpu=$3
    local out_dir="$run_root/$name"
    local pred="$out_dir/predictions.jsonl"
    if [[ -f "$pred" ]] && [[ "$(wc -l < "$pred")" -eq 1121 ]]; then
        echo "[skip-gen] $name"
        return 0
    fi
    mkdir -p "$out_dir"
    local tmp_ckpt="$cache/tmp_ckpts/${model}-${name}"
    local model_dir prec cleanup=0

    if [[ "$kind" == native:* ]]; then
        local rest="${kind#native:}"
        prec="${rest%%:*}"
        local src="$src_base"
        [[ "$rest" == *:* ]] && src="$hub/${rest#*:}"
        if [[ "$model" == "inkling2" ]]; then
            stage_nothink "$src" "$tmp_ckpt"
            model_dir="$tmp_ckpt"
            cleanup=1
        else
            model_dir="$src"
        fi
    elif [[ "$kind" == policy:* ]]; then
        "$py_gpu" "$quantizer" --policy "${kind#policy:}" --src "$src_base" --dst "$tmp_ckpt" --cache "$cache" --gpu "$gpu"
        cp "$tmp_ckpt/quant_manifest.json" "$out_dir/quant_manifest.json"
        model_dir="$tmp_ckpt"
        prec="$fq_precision"
        cleanup=1
    else
        echo "Unknown kind: $kind" >&2; return 1
    fi

    "$py_tools" "$here/eval_wmt25.py" generate \
        --system "$name" --model-dir "$model_dir" --precision "$prec" \
        --prompts "$prompts" --out-dir "$out_dir" --gpu "$gpu" \
        --threads "$gen_threads" --max-active "$MAX_ACTIVE" --cache-tokens "$CACHE_TOKENS"
    if (( cleanup )); then rm -rf "$tmp_ckpt"; fi
}

score_subset() {
    local gpu=$1; shift
    local pairs=()
    for name in "$@"; do
        local score="$run_root/$name/scores.jsonl"
        if [[ -f "$score" ]] && [[ "$(wc -l < "$score")" -eq 1121 ]]; then
            echo "[skip-mx] $name"
            continue
        fi
        pairs+=(--pair "$run_root/$name/predictions.jsonl:$score")
    done
    (( ${#pairs[@]} == 0 )) && return 0
    CUDA_VISIBLE_DEVICES="$gpu" "$py_mx" "$here/score_metricx.py" --batch-size 8 "${pairs[@]}"
}

run_list() {
    local gpu=$1; shift
    for entry in "$@"; do
        run_variant "${entry%%|*}" "${entry#*|}" "$gpu"
    done
}

names_of() {
    for entry in "$@"; do printf '%s\n' "${entry%%|*}"; done
}

# Waits for every worker PID, then fails if any of them failed (`wait p0 p1` reports only the last status).
wait_all() {
    local stage=$1; shift
    local pid failed=0
    for pid in "$@"; do wait "$pid" || failed=1; done
    if (( failed )); then echo "[wmt26-$model] $stage failed on at least one GPU" >&2; exit 1; fi
}

if [[ "$model" == "gemma4" ]]; then
    GPU0=(
        "bf16|native:bf16"
        "qat-mobile|native:checkpoint:google/gemma-4-E4B-it-qat-mobile-transformers"
        "q4|native:q4"
        "q4-asym|policy:default=q4-asym:128"
        "q4-asym-had|policy:default=q4-asym-had:128"
        "vq3d|policy:default=vq3d:48"
        "q4-asym-tahoma|policy:default=q4-asym-tahoma:128"
        "q4-asym-g64|policy:default=q4-asym:64"
        "q4-asym-had-g64|policy:default=q4-asym-had:64"
        "vq2d-mix|policy:default=vq2d:128,kv=q8,ple=q8"
        "q4-asym-had-mix|policy:default=q4-asym-had:128,kv=q8,ple=q8"
        "vq3d-mix-3p6|policy:default=vq3d:48,down=vq2d:128,qo=vq2d:128,kv=q8,ple=q8"
        "vq4d-mix-3p2|policy:default=vq4d:64,down=vq2d:128,qo=vq2d:128,kv=q8,ple=q8"
    )
    GPU1=(
        "q8|native:q8"
        "q4-sym-fq|policy:default=q4-sym:128"
        "q4-sym-had|policy:default=q4-sym-had:128"
        "vq2d|policy:default=vq2d:128"
        "vq4d|policy:default=vq4d:64"
        "q4-asym-g32|policy:default=q4-asym:32"
        "q4-asym-had-g32|policy:default=q4-asym-had:32"
        "vq2d-g32|policy:default=vq2d:32"
        "q4-asym-had-g32-mix|policy:default=q4-asym-had:32,kv=q8,ple=q8"
        "q4-asym-mix|policy:default=q4-asym:128,kv=q8,ple=q8"
        "vq3d-mix-3p2|policy:default=vq3d:48,attn=vq2d:128,ple=q8"
        "vq4d-mix-2p6|policy:default=vq4d:64,attn=vq2d:128,ple=q8"
    )
else
    GPU0=(
        "checkpoint|native:checkpoint"
        "vq2d-exp|policy:experts=vq2d:128"
        "vq3d-exp|policy:experts=vq3d:48"
        "vq4d-smart|policy:experts=vq4d:64,core=vq3d:48,tail=vq2d:128,attn=q8,embed=q4-asym:32,unembed=q4-asym:32"
        "q8|native:q8"
    )
    GPU1=(
        "vq3d-compact|native:vq3d-compact"
        "pi-adapted-vq3dc|native:vq3d-compact:thammegowda/Inkling-2-Mini-pi-adapted-vq3dc"
        "q4-asym-had-exp|policy:experts=q4-asym-had:128"
        "vq3d-tail2d|policy:experts=vq3d:48,tail=vq2d:128,attn=q8,embed=q4-asym:32,unembed=q4-asym:32"
        "vq4d-exp|policy:experts=vq4d:64"
    )
fi

echo "[wmt26-$model] generation across 2 GPUs at $(date -u +%FT%TZ)"
run_list 0 "${GPU0[@]}" & p0=$!
run_list 1 "${GPU1[@]}" & p1=$!
wait_all generation "$p0" "$p1"

echo "[wmt26-$model] MetricX-24-XXL scoring across 2 GPUs at $(date -u +%FT%TZ)"
mapfile -t N0 < <(names_of "${GPU0[@]}")
mapfile -t N1 < <(names_of "${GPU1[@]}")
score_subset 0 "${N0[@]}" & m0=$!
score_subset 1 "${N1[@]}" & m1=$!
wait_all scoring "$m0" "$m1"

echo "[wmt26-$model] 100k paired bootstrap at $(date -u +%FT%TZ)"
"$py_tools" "$here/eval_wmt25.py" analyze --runs-dir "$run_root"
echo "[wmt26-$model] ALL DONE at $(date -u +%FT%TZ)"
