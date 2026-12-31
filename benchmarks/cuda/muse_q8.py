"""Measure Muse Glimmer Q8 prefill and decode through the Kidi CLI."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

import jinja2
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path.home() / ".cache/kidi/model-hub/meta-models/Muse-Glimmer-1.5-30B-q8"
PHRASE = "The quick brown fox jumps over the lazy dog."
TEMPLATE_ARGS = {"enable_thinking": False, "reasoning_effort": "low", "current_date": "2026-12-30"}


def chat_renderer(model):
    config = json.loads((model / "tokenizer_config.json").read_text())
    environment = jinja2.Environment()
    source = (model / "chat_template.jinja").read_text()
    # The assistant-only Hugging Face generation markers are irrelevant to our user-only prompts.
    source = re.sub(r"{%-?\s*(?:endgeneration|generation)\s*-?%}", "", source)
    template = environment.from_string(source)

    def render(content):
        return template.render(messages=[{"role": "user", "content": content}], add_generation_prompt=True,
                               bos_token=config["bos_token"], eos_token=config["eos_token"],
                               **TEMPLATE_ARGS)

    return render


def prompt(model, target):
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    render = chat_renderer(model)

    def count(content):
        return len(tokenizer.encode(render(content), add_special_tokens=False).ids)

    base = count("")
    if target < base:
        raise ValueError(f"chat template alone uses {base} tokens; target must be at least {base}")
    repeats = (target - base) // 10
    content = " ".join([PHRASE] * repeats)
    if count(content) > target:
        content = " ".join([PHRASE] * (repeats - 1))
    for _ in range(target):
        if count(content) == target:
            break
        previous = count(content)
        content += " x"
        if count(content) <= previous:
            raise ValueError("filler did not increase the token count")
    if count(content) != target:
        raise ValueError(f"cannot construct a {target}-token prompt: {count(content)}")
    return content, hashlib.sha256(render(content).encode()).hexdigest()


def run(args):
    model = args.model.resolve()
    requests, expected = [], {}
    for target in args.prompts:
        content, digest = prompt(model, target)
        for iteration in range(args.warmups + args.repeats):
            name = f"{target}:{iteration}"
            expected[name] = (target, iteration >= args.warmups, digest)
            requests.append({"id": name, "messages": [{"role": "user", "content": content}],
                             "template_args": TEMPLATE_ARGS, "max_tokens": args.output_tokens})

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    label = output / (args.label or args.kv_cache)
    command = [str(args.binary.resolve()), "generate", "--model", str(model), "--backend", args.device,
               "--precision", "q8", "--kv-cache-precision", args.kv_cache, "--threads", str(args.threads),
               "--context-size", str(args.context), "--cache-tokens", str(args.context),
               "--prefill-chunk-size", str(args.chunk), "--max-active", "1", "--queue-size", "1",
               "--ignore-eos", "--profile"]
    if args.profile_ops:
        command.extend(["--profile-ops", args.profile_ops])
    if args.log_graph_captures:
        command.append("--log-graph-captures")
    print(f"Measuring {args.kv_cache} KV on {args.device}: {args.prompts}; log: {label.with_suffix('.log')}", flush=True)
    with label.with_suffix(".log").open("w") as log:
        result = subprocess.run(command, input="".join(json.dumps(request) + "\n" for request in requests),
                                text=True, stdout=subprocess.PIPE, stderr=log, check=True)
    label.with_suffix(".jsonl").write_text(result.stdout)
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    if [row["id"] for row in rows] != list(expected):
        raise RuntimeError("request outputs missing or out of order")
    summary = {}
    for row in rows:
        target, measured, digest = expected[row["id"]]
        if (row["prompt_tokens"] != target or row["decode_tokens"] != args.output_tokens - 1 or
                len(row["token_ids"]) != args.output_tokens or row["speculative"]):
            raise RuntimeError(f"unexpected counts for {row['id']}: {row}")
        row.update(measured=measured, prompt_sha256=digest,
                   prefill_tps=row["prompt_tokens"] * 1e9 / row["prefill_ns"],
                   decode_tps=row["decode_tokens"] * 1e9 / row["decode_ns"])
        if measured:
            summary.setdefault(str(target), []).append(row)
    for target, values in summary.items():
        tokens = values[0]["token_ids"]
        summary[target] = {"repeats": len(values), "prompt_tokens": int(target), "output_tokens": args.output_tokens,
                           "prompt_sha256": values[0]["prompt_sha256"],
                           "deterministic": all(value["token_ids"] == tokens for value in values)}
        for key in ("prefill_tps", "decode_tps", "ttft_ns", "prefill_ns", "decode_ns", "generation_ns"):
            summary[target][key] = statistics.median(value[key] for value in values)
    log = label.with_suffix(".log").read_text()
    serving = next((line for line in log.splitlines() if line.startswith("kidi_serving|")), "")
    load = re.search(r"\|load_ns=(\d+)", serving)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader", "-i", args.device.split(":")[-1] if ":" in args.device else "0"],
                                  text=True).strip()
    report = {"gpu": gpu, "device": args.device, "model": str(model), "precision": "q8",
              "kv_cache": args.kv_cache, "context": args.context, "chunk": args.chunk, "threads": args.threads,
              "max_active": 1, "queue_size": 1, "warmups": args.warmups, "repeats": args.repeats,
              "template_args": TEMPLATE_ARGS,
              "load_ns": int(load.group(1)) if load else None, "summary": summary, "rows": rows}
    label.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"gpu": gpu, "load_ns": report["load_ns"], "summary": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build-release-cuda/kidi")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kv-cache", choices=("int8", "bf16"), default="int8")
    parser.add_argument("--prompts", nargs="+", type=int, default=[512, 1024, 4096])
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/benchmarks/muse-q8-a6000")
    parser.add_argument("--label")
    parser.add_argument("--profile-ops", choices=("host", "sync", "graph", "events"))
    parser.add_argument("--log-graph-captures", action="store_true")
    options = parser.parse_args()
    if options.warmups < 1 or options.repeats < 1 or options.output_tokens < 2 or min(options.prompts) < 1:
        parser.error("warmups/repeats must be positive, output tokens >= 2, prompts positive")
    if max(options.prompts) + options.output_tokens > options.context:
        parser.error("prompt plus output exceeds context")
    run(options)
