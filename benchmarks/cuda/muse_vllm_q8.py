"""Measure vLLM Muse Q8 with the exact prompts used by muse_q8.py."""

import argparse
from datetime import UTC, datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import median
import time

import torch
from tokenizers import Tokenizer
from vllm import LLM, SamplingParams

from muse_q8 import DEFAULT_MODEL, ROOT, TEMPLATE_ARGS, chat_renderer, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/benchmarks/muse-q8-a6000/vllm-q8.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--kv-cache", choices=("bf16", "int8"), default="bf16")
    parser.add_argument("--prompts", nargs="+", type=int, default=[512, 1024, 4096])
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1 or args.output_tokens < 2 or min(args.prompts) < 1:
        parser.error("warmups/repeats must be positive, output tokens >= 2, prompts positive")
    if max(args.prompts) + args.output_tokens > args.context:
        parser.error("prompt plus output exceeds context")

    model = args.model.resolve()
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    render = chat_renderer(model)
    workloads = {}
    for target in args.prompts:
        content, digest = prompt(model, target)
        rendered = render(content)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        if len(ids) != target or hashlib.sha256(rendered.encode()).hexdigest() != digest:
            raise ValueError(f"invalid {target}-token prompt")
        workloads[target] = (ids, digest)

    settings = {"model": str(model), "dtype": "bfloat16", "tensor_parallel_size": 1,
                "max_model_len": args.context, "max_num_batched_tokens": args.chunk, "max_num_seqs": 1,
                "gpu_memory_utilization": 0.9, "enable_prefix_caching": False, "enforce_eager": args.eager,
                "language_model_only": True, "disable_log_stats": False, "seed": 0}
    if args.kv_cache == "int8":
        settings["kv_cache_dtype"] = "int8_per_token_head"
    report = {"started": datetime.now(UTC).isoformat(), "status": "initializing", "settings": settings,
              "versions": {name: importlib.metadata.version(name) for name in ("vllm", "torch", "transformers")},
              "gpu": torch.cuda.get_device_name(args.device), "compute_capability": torch.cuda.get_device_capability(args.device),
              "template_args": TEMPLATE_ARGS, "records": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    try:
        started = time.perf_counter()
        llm = LLM(**settings)
        report["initialization_seconds"] = time.perf_counter() - started
        if llm.get_tokenizer().encode(render(""), add_special_tokens=False) != tokenizer.encode(
                render(""), add_special_tokens=False).ids:
            raise ValueError("vLLM and Kidi tokenizers disagree on the prompt template")
        sampling = SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=True, seed=0)
        for target, (ids, digest) in workloads.items():
            for iteration in range(args.warmups + args.repeats):
                submitted = time.perf_counter()
                result = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)[0]
                wall = time.perf_counter() - submitted
                output = result.outputs[0]
                if len(result.prompt_token_ids) != target or len(output.token_ids) != args.output_tokens:
                    raise ValueError(f"unexpected token counts for {target}: {len(result.prompt_token_ids)}, "
                                     f"{len(output.token_ids)}")
                metrics = result.metrics
                if metrics is None:
                    raise RuntimeError("vLLM did not expose request timing")
                first, last, scheduled = metrics.first_token_ts, metrics.last_token_ts, metrics.scheduled_ts
                if not scheduled < first < last or not submitted < first:
                    raise RuntimeError(f"incompatible request timing: {metrics}")
                record = {"prompt_tokens": target, "iteration": iteration, "warmup": iteration < args.warmups,
                          "prompt_sha256": digest, "output_tokens": len(output.token_ids),
                          "token_ids": list(output.token_ids), "wall_seconds": wall,
                          "prefill_seconds": first - scheduled, "decode_seconds": last - first,
                          "prefill_tps": target / (first - scheduled),
                          "decode_tps": (len(output.token_ids) - 1) / (last - first),
                          "ttft_seconds": first - submitted}
                report["records"].append(record)
                print(json.dumps(record), flush=True)
                save()
        report["summary"] = {}
        for target in workloads:
            rows = [row for row in report["records"] if row["prompt_tokens"] == target and not row["warmup"]]
            summary = {"repeats": len(rows), "prompt_tokens": target, "output_tokens": args.output_tokens,
                       "prompt_sha256": rows[0]["prompt_sha256"],
                       "deterministic": all(row["token_ids"] == rows[0]["token_ids"] for row in rows)}
            for key in ("wall_seconds", "prefill_seconds", "decode_seconds", "prefill_tps", "decode_tps",
                        "ttft_seconds"):
                summary[key] = median(row[key] for row in rows)
            report["summary"][str(target)] = summary
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["completed"] = datetime.now(UTC).isoformat()
        save()
    print(json.dumps({"status": report["status"], "summary": report["summary"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
