#!/usr/bin/env python3
"""Offline MetricX-24-XXL reference-mode scorer using upstream MT5ForRegression.

Loads the pinned MetricX-24-XXL checkpoint once on GPU (float32, exact upstream
default) and scores one or more prediction JSONL files in a single process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any

import torch
import transformers

ROOT = pathlib.Path(__file__).resolve().parents[3]
CACHE = pathlib.Path(os.environ.get("WMT26_CACHE", str(ROOT / ".cache" / "benchmarks" / "wmt26-quant")))
METRICX_SRC = CACHE / "src" / "metricx"
METRICX_REV = "0ff238ccb517eb0b2998dd6d299528b040c5caec"
MT5_REV = "e07c395916dfbc315d4e5e48b4a54a1e8821b5c0"
METRICX_CODE_REV = "fc4978eb064670f7cc33e93ea4f52d38396b8ae6"


def snapshot_dir(repo_slug: str, rev: str) -> pathlib.Path:
    hf_home = pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache" / "huggingface")))
    p = hf_home / "hub" / f"models--{repo_slug.replace('/', '--')}" / "snapshots" / rev
    if not p.is_dir():
        raise FileNotFoundError(f"Pinned snapshot not found: {p} (run setup.sh metrics first)")
    return p


def score_file(
    model: torch.nn.Module,
    tokenizer: Any,
    in_path: pathlib.Path,
    out_path: pathlib.Path,
    max_input_length: int,
    batch_size: int,
    device: torch.device,
    expected_count: int = 1121,
) -> dict[str, Any]:
    t0 = time.time()
    records = [json.loads(line) for line in in_path.read_text().splitlines() if line.strip()]
    if expected_count > 0:
        assert len(records) == expected_count, f"Expected {expected_count} records in {in_path}, got {len(records)}"

    # Exact upstream metricx24 reference-mode formatting + EOS removal
    encoded = []
    truncated_count = 0
    for idx, rec in enumerate(records):
        text = (
            "source: "
            + rec["src_text"]
            + " candidate: "
            + rec["hyp_text"]
            + " reference: "
            + rec["ref_text"]
        )
        full_ids = tokenizer(text, truncation=False, padding=False)["input_ids"]
        is_trunc = len(full_ids) > max_input_length
        if is_trunc:
            truncated_count += 1
        ids = tokenizer(text, max_length=max_input_length, truncation=True, padding=False)["input_ids"]
        # Remove trailing EOS token, matching metricx24/predict.py::_remove_eos
        ids = ids[:-1]
        encoded.append((idx, ids, len(full_ids), is_trunc))

    # Sort by length descending for minimal padding overhead; restore original order afterwards
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][1]), reverse=True)
    preds = [0.0] * len(records)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            seqs = [encoded[i][1] for i in batch_idx]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            for row, s in enumerate(seqs):
                input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[row, : len(s)] = 1
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            vals = out.predictions.detach().cpu().float().tolist()
            for i, val in zip(batch_idx, vals):
                if not (val == val) or val < 0.0 or val > 25.0:
                    raise RuntimeError(f"Invalid MetricX prediction {val} at row {i}")
                preds[i] = float(val)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            _, ids, raw_len, is_trunc = encoded[i]
            row = {
                "system": rec["system"],
                "direction": rec["direction"],
                "doc_id": rec["doc_id"],
                "paragraph_id": rec["paragraph_id"],
                "id": rec["id"],
                "metricx24_ref": preds[i],
                "mx_raw_tokens": raw_len,
                "mx_used_tokens": len(ids),
                "mx_truncated": is_trunc,
                "metricx_model_rev": METRICX_REV,
                "metricx_code_rev": METRICX_CODE_REV,
                "metricx_dtype": "float32",
                "pred_sha256": hashlib.sha256(rec["hyp_text"].encode("utf-8")).hexdigest()[:16],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)

    elapsed = time.time() - t0
    by_dir: dict[str, list[float]] = {}
    for rec, p in zip(records, preds):
        by_dir.setdefault(rec["direction"], []).append(p)
    dir_means = {d: sum(v) / len(v) for d, v in sorted(by_dir.items())}
    macro = sum(dir_means.values()) / len(dir_means)
    print(
        f"[metricx] {in_path.parent.name:16s} | macro={macro:.4f} | "
        + " ".join(f"{d}={m:.4f}" for d, m in dir_means.items())
        + f" | trunc={truncated_count} | wall={elapsed:.1f}s",
        flush=True,
    )
    return {
        "input": str(in_path),
        "output": str(out_path),
        "macro": macro,
        "by_direction": dir_means,
        "truncated": truncated_count,
        "seconds": round(elapsed, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="Input predictions.jsonl and output scores.jsonl separated by ':' (repeatable)",
    )
    parser.add_argument("--max-input-length", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expected-count", type=int, default=1121)
    args = parser.parse_args()

    sys.path.insert(0, str(METRICX_SRC))
    from metricx24 import models

    mx_dir = snapshot_dir("google/metricx-24-hybrid-xxl-v2p6", METRICX_REV)
    mt5_dir = snapshot_dir("google/mt5-xxl", MT5_REV)

    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.time()
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(mt5_dir), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.MT5ForRegression.from_pretrained(str(mx_dir), torch_dtype="auto", local_files_only=True)
    model.to(device)
    model.eval()
    print(f"[metricx] loaded XXL fp32 on {device} in {time.time() - t0:.1f}s", flush=True)

    for pair in args.pair:
        in_str, out_str = pair.split(":", 1)
        score_file(
            model=model,
            tokenizer=tokenizer,
            in_path=pathlib.Path(in_str),
            out_path=pathlib.Path(out_str),
            max_input_length=args.max_input_length,
            batch_size=args.batch_size,
            device=device,
            expected_count=args.expected_count,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
