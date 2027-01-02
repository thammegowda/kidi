#!/usr/bin/env python3
"""WMT25 evaluation harness for Kidi quantization experiments.

Subcommands:
  prepare-prompts  Build deterministic 1,121-item JSONL (or balanced per-direction subset) with per-item max_tokens.
  generate         Run kidi generate, verify alignment, compute chrF2.
  analyze          Run 100k doc-clustered paired bootstrap (PCG64, seed 20261208) and print table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
CACHE = pathlib.Path(os.environ.get("WMT26_CACHE", str(ROOT / ".cache" / "benchmarks" / "wmt26-quant")))
KIDI_BIN = pathlib.Path(os.environ.get("KIDI_BIN", str(ROOT / "build-release-cuda" / "kidi")))

DIRECTIONS = [
    ("cs-de_DE", "wmt25.cs-de_DE.paragraphs.jsonl", "Czech", "German", 457),
    ("en-zh_CN", "wmt25.en-zh_CN.paragraphs.jsonl", "English", "Simplified Chinese", 332),
    ("en-ar_EG", "wmt25.en-ar_EG.paragraphs.jsonl", "English", "Egyptian Arabic", 332),
]

TRANSLATE_PROMPT = (
    "Translate the following text from {src} to {tgt}. "
    "Return only the translation, with no explanation, labels, or quotes.\n\n"
    "{text}\n"
)

INKLING_SYSTEM_PROMPT = (
    "You are a professional translator. Output only the translation with no explanations, labels, or quotes."
)

BOOTSTRAP_SEED = 20261208
BOOTSTRAP_REPS = 100_000


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_wmt25_items() -> list[dict[str, Any]]:
    data_dir = CACHE / "data" / "wmt25"
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for direction, fname, src_lang, tgt_lang, expected in DIRECTIONS:
        path = data_dir / fname
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == expected, f"{path}: expected {expected} lines, got {len(lines)}"
        for line in lines:
            rec = json.loads(line)
            item_id = f"{direction}|{rec['doc_id']}|{rec['paragraph_id']}"
            assert item_id not in seen, f"Duplicate item ID: {item_id}"
            seen.add(item_id)
            ref = rec["refs"]["refA"]
            if isinstance(ref, dict):
                ref = ref["ref"]
            assert isinstance(ref, str) and ref.strip(), f"Missing refA for {item_id}"
            items.append(
                {
                    "id": item_id,
                    "direction": direction,
                    "doc_id": rec["doc_id"],
                    "paragraph_id": rec["paragraph_id"],
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                    "src_text": rec["src_text"],
                    "ref_text": ref,
                }
            )
    assert len(items) == 1121
    return items


def cmd_prepare_prompts(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    if args.limit_per_direction < 0:
        raise ValueError("limit must be nonnegative")
    tok_path = args.tokenizer or args.model_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    items = load_wmt25_items()
    if args.limit_per_direction:
        selected = []
        for direction, *_ in DIRECTIONS:
            group = [item for item in items if item["direction"] == direction]
            count = min(args.limit_per_direction, len(group))
            indices = [i * (len(group) - 1) // (count - 1) if count > 1 else 0 for i in range(count)]
            selected.extend(group[index] for index in indices)
        items = selected
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", encoding="utf-8") as f:
        for it in items:
            src_tokens = len(tok.encode(it["src_text"], add_special_tokens=False).ids)
            max_tokens = min(1024, src_tokens + 64)
            msgs = []
            if args.inkling2:
                msgs.append({"role": "system", "content": INKLING_SYSTEM_PROMPT})
            msgs.append(
                {
                    "role": "user",
                    "content": TRANSLATE_PROMPT.format(
                        src=it["src_lang"], tgt=it["tgt_lang"], text=it["src_text"]
                    ),
                }
            )
            req: dict[str, Any] = {
                "id": it["id"],
                "messages": msgs,
                "max_tokens": max_tokens,
            }
            if args.inkling2:
                req["template_args"] = {"reasoning_effort": "none"}
            if args.no_thinking:
                req["template_args"] = {"enable_thinking": False}
            f.write(json.dumps(req, ensure_ascii=False) + "\n")

    meta_path = args.out.with_suffix(".meta.json")
    meta = {
        "count": len(items),
        "tokenizer": str(tok_path),
        "limit_per_direction": args.limit_per_direction,
        "prompts_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prompts] wrote {len(items)} items to {args.out} (sha256={meta['prompts_sha256'][:12]})")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    if args.raw and args.profile:
        raise ValueError("--profile cannot be combined with --raw")
    import sacrebleu

    if args.profile and args.max_active != 1:
        raise ValueError("--profile requires --max-active 1 for per-request decode timings")
    items = load_wmt25_items()
    by_id = {it["id"]: it for it in items}
    prompts_by_id = {}
    for line in args.prompts.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            assert r["id"] not in prompts_by_id, f"Duplicate prompt ID: {r['id']}"
            prompts_by_id[r["id"]] = r
    assert prompts_by_id and set(prompts_by_id) <= set(by_id), "prompts contain unknown WMT25 IDs"
    items = [it for it in items if it["id"] in prompts_by_id]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / "raw_kidi.jsonl"
    pred_out = out_dir / "predictions.jsonl"

    cmd = [
        str(KIDI_BIN),
        "-l",
        "warning",
        "generate",
        "-m",
        str(args.model_dir),
        "-q",
        args.precision,
        "-d",
        f"cuda:{args.gpu}",
        "-j",
        str(args.threads),
        "--max-active",
        str(args.max_active),
        "--cache-tokens",
        str(args.cache_tokens),
        "-i",
        str(args.prompts),
        "-o",
        str(raw_out),
    ]
    if args.context_size:
        cmd.extend(["--context-size", str(args.context_size)])
    if args.kv_cache_precision:
        cmd.extend(["--kv-cache-precision", args.kv_cache_precision])
    if args.prefill_chunk_size:
        cmd.extend(["--prefill-chunk-size", str(args.prefill_chunk_size)])
    if args.profile:
        cmd.append("--profile")
    print(f"[generate] {args.system}: {'scoring ' + str(args.raw) if args.raw else 'running ' + ' '.join(cmd)}", flush=True)
    t0 = time.time()
    if args.raw:
        raw_out = args.raw
    else:
        subprocess.run(cmd, check=True)
    wall = time.time() - t0

    raw_rows = [json.loads(l) for l in raw_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_rows) == len(items), f"Expected {len(items)} outputs, got {len(raw_rows)}"
    raw_by_id = {}
    for r in raw_rows:
        rid = str(r["id"])
        assert rid in by_id, f"Unexpected ID {rid}"
        assert rid not in raw_by_id, f"Duplicate output ID {rid}"
        raw_by_id[rid] = r

    empty_count = 0
    cap_hits = 0
    total_gen_tokens = 0
    by_dir_hyps: dict[str, list[str]] = defaultdict(list)
    by_dir_refs: dict[str, list[str]] = defaultdict(list)

    with pred_out.open("w", encoding="utf-8") as f:
        for it in items:
            rid = it["id"]
            r = raw_by_id[rid]
            raw_text = r["message"]["content"]
            # Strip Inkling-2 control tags if present, then match modelzip/submission.py line normalization
            cleaned = raw_text
            if "<|content_text|>" in cleaned:
                cleaned = cleaned.split("<|content_text|>")[-1]
            if " to=user<|message|>" in cleaned:
                cleaned = cleaned.split(" to=user<|message|>")[-1]
            for token in ("<|end_message|>", "<|content_model_end_sampling|>", "<|eot|>", "<|eom|>"):
                cleaned = cleaned.replace(token, "")
            hyp_text = cleaned.replace("\n", " ").strip()
            gen_tokens = len(r.get("token_ids", []))
            max_tok = prompts_by_id[rid]["max_tokens"]
            hit_cap = gen_tokens >= max_tok
            if not hyp_text:
                empty_count += 1
            if hit_cap:
                cap_hits += 1
            total_gen_tokens += gen_tokens
            by_dir_hyps[it["direction"]].append(hyp_text)
            by_dir_refs[it["direction"]].append(it["ref_text"])

            rec = {
                "system": args.system,
                "direction": it["direction"],
                "doc_id": it["doc_id"],
                "paragraph_id": it["paragraph_id"],
                "id": rid,
                "src_text": it["src_text"],
                "ref_text": it["ref_text"],
                "raw_text": raw_text,
                "hyp_text": hyp_text,
                "gen_tokens": gen_tokens,
                "max_tokens": max_tok,
                "hit_cap": hit_cap,
                "src_sha256": sha16(it["src_text"]),
                "ref_sha256": sha16(it["ref_text"]),
                "hyp_sha256": sha16(hyp_text),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    chrf_by_dir = {}
    for d in sorted(by_dir_hyps):
        chrf_by_dir[d] = round(sacrebleu.corpus_chrf(by_dir_hyps[d], [by_dir_refs[d]]).score, 2)
    chrf_macro = round(sum(chrf_by_dir.values()) / len(chrf_by_dir), 2)

    manifest = {
        "system": args.system,
        "model_dir": str(args.model_dir),
        "precision": args.precision,
        "gpu": args.gpu,
        "max_active": args.max_active,
        "count": len(items),
        "wall_seconds": None if args.raw else round(wall, 2),
        "total_gen_tokens": total_gen_tokens,
        "tokens_per_sec": None if args.raw else round(total_gen_tokens / max(wall, 1e-6), 1),
        "empty_outputs": empty_count,
        "cap_hits": cap_hits,
        "chrf2_macro": chrf_macro,
        "chrf2_by_direction": chrf_by_dir,
    }
    if args.profile:
        prompt_tokens = sum(r["prompt_tokens"] for r in raw_rows)
        prefill_ns = sum(r["prefill_ns"] for r in raw_rows)
        decode_tokens = sum(r["decode_tokens"] for r in raw_rows)
        decode_ns = sum(r["decode_ns"] for r in raw_rows)
        manifest.update(prompt_tokens=prompt_tokens, prefill_seconds=prefill_ns / 1e9,
                        prefill_tps=round(prompt_tokens * 1e9 / prefill_ns, 1) if prefill_ns else 0,
                        decode_seconds=decode_ns / 1e9,
                        decode_tps=round(decode_tokens * 1e9 / decode_ns, 1) if decode_ns else 0)
    (out_dir / "gen_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[generate] {args.system:14s} | wall={wall:.1f}s | tok/s={manifest['tokens_per_sec']} "
        f"| cap_hits={cap_hits} | empty={empty_count} | chrF2={chrf_macro:.2f} ({chrf_by_dir})",
        flush=True,
    )
    return 0


def load_scores(score_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for line in score_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rid = r["id"]
        assert rid not in rows, f"Duplicate score id {rid} in {score_path}"
        rows[rid] = r
    assert len(rows) == 1121, f"Expected 1121 scores in {score_path}, got {len(rows)}"
    return rows


def doc_clustered_bootstrap(
    systems: dict[str, dict[str, dict[str, Any]]],
    contrasts: list[tuple[str, str]],
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired document-clustered bootstrap (100k reps, PCG64, seed 20261208).

    Positive gain = baseline_metricx - candidate_metricx (since lower MetricX is better).
    """
    ref_sys = next(iter(systems.values()))
    dirs = sorted({r["direction"] for r in ref_sys.values()})

    # Group items by (direction, doc_id) in deterministic sorted order
    dir_doc_items: dict[str, list[list[str]]] = {}
    for d in dirs:
        by_doc: dict[str, list[str]] = defaultdict(list)
        for rid, r in ref_sys.items():
            if r["direction"] == d:
                by_doc[r["doc_id"]].append(rid)
        dir_doc_items[d] = [sorted(by_doc[doc]) for doc in sorted(by_doc)]

    # Precompute per-doc sums and paragraph counts for every system
    sys_names = sorted(systems.keys())
    doc_counts: dict[str, np.ndarray] = {}
    doc_sums: dict[str, dict[str, np.ndarray]] = {s: {} for s in sys_names}
    observed: dict[str, dict[str, float]] = {s: {} for s in sys_names}

    for d in dirs:
        docs = dir_doc_items[d]
        counts = np.array([len(ids) for ids in docs], dtype=np.float64)
        doc_counts[d] = counts
        for s in sys_names:
            sums = np.array([sum(systems[s][rid]["metricx24_ref"] for rid in ids) for ids in docs], dtype=np.float64)
            doc_sums[s][d] = sums
            observed[s][d] = float(sums.sum() / counts.sum())
    for s in sys_names:
        observed[s]["macro"] = float(np.mean([observed[s][d] for d in dirs]))

    # Draw identical document multiplicities across all systems via multinomial / choice
    rng = np.random.Generator(np.random.PCG64(seed))
    chunk = 10_000
    boot_means: dict[str, dict[str, np.ndarray]] = {
        s: {d: np.empty(reps, dtype=np.float64) for d in dirs + ["macro"]} for s in sys_names
    }

    for start in range(0, reps, chunk):
        m = min(chunk, reps - start)
        macro_acc = {s: np.zeros(m, dtype=np.float64) for s in sys_names}
        for d in dirs:
            n_docs = len(dir_doc_items[d])
            # Draw (m, n_docs) doc indices with replacement and bincount into multiplicities
            draws = rng.integers(0, n_docs, size=(m, n_docs))
            # Convert draws to counts matrix (m, n_docs)
            mult = np.zeros((m, n_docs), dtype=np.float64)
            np.add.at(mult, (np.arange(m)[:, None], draws), 1.0)
            denom = mult @ doc_counts[d]  # (m,)
            for s in sys_names:
                mean_d = (mult @ doc_sums[s][d]) / denom
                boot_means[s][d][start : start + m] = mean_d
                macro_acc[s] += mean_d
        for s in sys_names:
            boot_means[s]["macro"][start : start + m] = macro_acc[s] / len(dirs)

    contrast_results = {}
    for cand, base in contrasts:
        if cand not in systems or base not in systems:
            continue
        key = f"{cand}_vs_{base}"
        entry: dict[str, Any] = {}
        for scope in ["macro"] + dirs:
            obs_gain = observed[base][scope] - observed[cand][scope]
            gains = boot_means[base][scope] - boot_means[cand][scope]
            ci95 = np.percentile(gains, [2.5, 97.5]).tolist()
            support = float(np.mean(gains > 0.0))
            entry[scope] = {
                "gain": round(obs_gain, 4),
                "ci95": [round(ci95[0], 4), round(ci95[1], 4)],
                "p_pos": round(support, 4),
            }
        contrast_results[key] = entry

    return {
        "seed": seed,
        "replicates": reps,
        "directions": dirs,
        "observed": {s: {k: round(v, 4) for k, v in d.items()} for s, d in observed.items()},
        "contrasts": contrast_results,
    }


def cmd_analyze(args: argparse.Namespace) -> int:
    run_root = args.runs_dir
    systems: dict[str, dict[str, dict[str, Any]]] = {}
    gen_meta: dict[str, dict[str, Any]] = {}
    quant_meta: dict[str, dict[str, Any]] = {}

    for sys_dir in sorted(run_root.iterdir()):
        if not sys_dir.is_dir():
            continue
        sp = sys_dir / "scores.jsonl"
        if not sp.exists():
            continue
        name = sys_dir.name
        systems[name] = load_scores(sp)
        gm = sys_dir / "gen_manifest.json"
        if gm.exists():
            gen_meta[name] = json.loads(gm.read_text())
        qm = sys_dir / "quant_manifest.json"
        if qm.exists():
            quant_meta[name] = json.loads(qm.read_text())

    assert systems, f"No scored systems found under {run_root}"
    ref_name = "bf16" if "bf16" in systems else ("checkpoint" if "checkpoint" in systems else sorted(systems)[0])
    base_name = "q4" if "q4" in systems else ("vq3d-compact" if "vq3d-compact" in systems else ref_name)
    contrasts = []
    for s in sorted(systems):
        if s != ref_name:
            contrasts.append((s, ref_name))
        if s != base_name and base_name in systems:
            contrasts.append((s, base_name))
        if s != "q4-asym" and "q4-asym" in systems:
            contrasts.append((s, "q4-asym"))

    res = doc_clustered_bootstrap(systems, contrasts)
    res["gen_meta"] = gen_meta
    res["quant_meta"] = quant_meta

    out_json = run_root / "analysis.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n")

    # Print concise Markdown comparison table sorted by observed Macro MX24 (best first)
    print(f"\n| Variant | bpw | GiB | RMSE% | Macro MX24↓ | cs-de | en-zh | en-ar | Δ vs {ref_name} [95% CI] | Δ vs {base_name} [95% CI] | chrF2↑ | Caps |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|")
    ordered = sorted(systems, key=lambda s: res["observed"][s]["macro"])
    for s in ordered:
        obs = res["observed"][s]
        qm = quant_meta.get(s, {})
        gm = gen_meta.get(s, {})
        bpw_val = qm.get("expert_bpw", qm.get("effective_bpw"))
        bpw = f"{bpw_val:.2f}" if bpw_val is not None else ("16.00" if s == "bf16" else ("8.01" if s == "q8" else "-"))
        gib_val = qm.get("llm_gib", qm.get("packed_linear_gib"))
        gib = f"{gib_val:.2f}" if gib_val is not None else "-"
        rmse_val = qm.get("expert_rel_rmse_pct", qm.get("rel_rmse_pct"))
        rmse = f"{rmse_val:.2f}" if rmse_val is not None else "-"
        c_ref = res["contrasts"].get(f"{s}_vs_{ref_name}", {}).get("macro")
        d_ref = f"{c_ref['gain']:+.3f} [{c_ref['ci95'][0]:+.3f}, {c_ref['ci95'][1]:+.3f}]" if c_ref else "ref"
        c_base = res["contrasts"].get(f"{s}_vs_{base_name}", {}).get("macro")
        d_base = f"{c_base['gain']:+.3f} [{c_base['ci95'][0]:+.3f}, {c_base['ci95'][1]:+.3f}]" if c_base else ("base" if s == base_name else "-")
        chrf = f"{gm['chrf2_macro']:.2f}" if "chrf2_macro" in gm else "-"
        caps = str(gm.get("cap_hits", "-"))
        print(
            f"| {s} | {bpw} | {gib} | {rmse} | **{obs['macro']:.3f}** | "
            f"{obs['cs-de_DE']:.3f} | {obs['en-zh_CN']:.3f} | {obs['en-ar_EG']:.3f} | "
            f"{d_ref} | {d_base} | {chrf} | {caps} |"
        )
    print(f"\n[analyze] saved {out_json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-prompts")
    p_prep.add_argument("--model-dir", type=pathlib.Path, required=True)
    p_prep.add_argument("--out", type=pathlib.Path, required=True)
    p_prep.add_argument("--inkling2", action="store_true")
    p_prep.add_argument("--no-thinking", action="store_true", help="ask the chat template to disable reasoning")
    p_prep.add_argument("--tokenizer", type=pathlib.Path, help="tokenizer.json when it is not in the model directory")
    p_prep.add_argument("--limit-per-direction", type=int, default=0)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--system", required=True)
    p_gen.add_argument("--model-dir", type=pathlib.Path, required=True)
    p_gen.add_argument("--precision", default="bf16", choices=["checkpoint", "bf16", "q8", "q4", "vq3d-compact"])
    p_gen.add_argument("--prompts", type=pathlib.Path, required=True)
    p_gen.add_argument("--out-dir", type=pathlib.Path, required=True)
    p_gen.add_argument("--gpu", type=int, default=0)
    p_gen.add_argument("--threads", type=int, default=4)
    p_gen.add_argument("--max-active", type=int, default=16)
    p_gen.add_argument("--cache-tokens", type=int, default=65536)
    p_gen.add_argument("--context-size", type=int, default=0)
    p_gen.add_argument("--kv-cache-precision", choices=["auto", "fp32", "bf16", "int8", "vq3d", "vq4d"])
    p_gen.add_argument("--prefill-chunk-size", type=int, default=0)
    p_gen.add_argument("--profile", action="store_true")
    p_gen.add_argument("--raw", type=pathlib.Path, help="score these existing outputs instead of running Kidi")

    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--runs-dir", type=pathlib.Path, required=True)

    args = parser.parse_args()
    if args.cmd == "prepare-prompts":
        return cmd_prepare_prompts(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "analyze":
        return cmd_analyze(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
