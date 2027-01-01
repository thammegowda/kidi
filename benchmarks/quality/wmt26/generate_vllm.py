#!/usr/bin/env python3
"""Run prepared WMT prompts through vLLM and write `kidi generate` style JSONL for `eval_wmt25.py generate --raw`.

Run with the Python environment that has vLLM installed. Decoding is greedy, and token IDs are recorded so outputs can
be compared token by token."""

import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--engine-args", type=json.loads, default={}, help="JSON object of further LLM() arguments")
    arguments = parser.parse_args()
    if not isinstance(arguments.engine_args, dict):
        parser.error("--engine-args must be a JSON object")

    from vllm import LLM, SamplingParams

    requests = [json.loads(line) for line in arguments.prompts.read_text().splitlines() if line.strip()]
    if not requests:
        parser.error("--prompts must not be empty")
    engine = LLM(model=str(arguments.model_dir), max_model_len=arguments.max_model_len,
                 max_num_seqs=arguments.max_num_seqs, gpu_memory_utilization=arguments.gpu_memory_utilization,
                 limit_mm_per_prompt={"image": 0, "video": 0}, **arguments.engine_args)
    # Template arguments apply to a whole call, and every prepared prompt shares them.
    template = requests[0].get("template_args", {})
    assert all(request.get("template_args", {}) == template for request in requests)
    started = time.time()
    outputs = engine.chat([request["messages"] for request in requests],
                          [SamplingParams(temperature=0, max_tokens=request["max_tokens"]) for request in requests],
                          chat_template_kwargs=template)
    elapsed = time.time() - started
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    with arguments.out.open("w") as file:
        for request, output in zip(requests, outputs, strict=True):
            completion = output.outputs[0]
            file.write(json.dumps({"id": request["id"],
                                   "message": {"role": "assistant", "content": completion.text},
                                   "prompt_token_ids": list(output.prompt_token_ids),
                                   "token_ids": list(completion.token_ids)}, ensure_ascii=False) + "\n")
    tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    print(f"{len(outputs)} outputs, {tokens} tokens in {elapsed:.1f}s ({tokens / elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()
