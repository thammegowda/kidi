#!/usr/bin/env python3
"""Generate tiny Muse Glimmer fixtures or compare checkpoint generation against vLLM."""

import argparse
from datetime import UTC, datetime
import json
import io
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.numpy import save_file


PROMPTS = (
    "What is 2+2? Reply with just the number.",
    "Name the capital of France.",
    "Write a Python function that returns the square of an integer.",
)
PATCH_TOKEN, IMAGE_START, IMAGE_END, EOS_TOKEN = 20, 21, 22, 23


def rms(x, weight=None, epsilon=1e-5):
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon)
    return x if weight is None else x * (1 + weight)


def rotary(x, theta, positions):
    half = x.shape[-1] // 2
    frequencies = theta ** (-np.arange(half, dtype=np.float32) * 2 / x.shape[-1])
    angles = positions[:, None, None] * frequencies
    cosine, sine = np.cos(angles), np.sin(angles)
    rotated = np.concatenate((-x[..., half:], x[..., :half]), axis=-1)
    return x * np.concatenate((cosine, cosine), axis=-1) + rotated * np.concatenate((sine, sine), axis=-1)


def text_logits(state, text, tokens, features=None, image_start=0):
    heads, kv_heads, width = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    x = rms(state["model.language_model.embed_tokens.weight"][tokens])
    if features is not None:
        x[image_start:image_start + len(features)] = features
    positions = np.arange(len(tokens))
    for i in range(text["num_hidden_layers"]):
        p = f"model.language_model.layers.{i}."

        def param(name):
            return state[p + name + ".weight"]

        def project(name, x):
            return x @ param(name).T

        normalized = rms(x, param("input_layernorm"))
        q = project("self_attn.q_proj", normalized).reshape(len(tokens), heads, width)
        k = project("self_attn.k_proj", normalized).reshape(len(tokens), kv_heads, width)
        v = project("self_attn.v_proj", normalized).reshape(len(tokens), kv_heads, width)
        q, k = rms(q) * text["qk_scale_factor"], rms(k)
        if text["layer_rope_theta"][i]:
            q, k = rotary(q, text["layer_rope_theta"][i], positions), rotary(k, text["layer_rope_theta"][i], positions)
        gate = project("self_attn.gate_proj", normalized).reshape(len(tokens), heads, width)
        q = q.transpose(1, 0, 2)
        k = np.repeat(k, heads // kv_heads, axis=1).transpose(1, 0, 2)
        v = np.repeat(v, heads // kv_heads, axis=1).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(width)
        for t in range(len(tokens)):
            for j in range(len(tokens)):
                if j > t or (text["layer_types"][i] == "sliding_attention" and t - j >= text["sliding_window"]):
                    scores[:, t, j] = -np.inf
        scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        scores /= scores.sum(axis=-1, keepdims=True)
        attended = (scores @ v).transpose(1, 0, 2) / (1 + np.exp(-gate))
        x = x + rms(project("self_attn.o_proj", attended.reshape(len(tokens), -1)),
                    param("post_attention_layernorm"), 1e-8)
        normalized = rms(x, param("pre_feedforward_layernorm"))
        gate = project("mlp.gate_proj", normalized)
        up = project("mlp.up_proj", normalized)
        x = x + rms(project("mlp.down_proj", gate / (1 + np.exp(-gate)) * up),
                    param("post_feedforward_layernorm"), 1e-8)
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * state["model.language_model.norm.weight"]
    logits = x @ state["lm_head.weight"].T
    return np.tanh(logits * text["output_multiplier"] / 20) * 20


def generate(directory):
    rng = np.random.default_rng(925)
    hidden, intermediate, heads, kv_heads, width, vocabulary = 16, 24, 2, 1, 8, 24
    layers = 4

    def weight(shape, scale=0.2):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    text = {
        "model_type": "muse_glimmer_text", "hidden_size": hidden, "intermediate_size": intermediate,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": width,
        "hidden_activation": "silu", "max_position_embeddings": 64, "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0, "sliding_window": 3, "vocab_size": vocabulary,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "layer_rope_theta": [10000.0, 0, 10000.0, 0],
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    }
    tokens = np.array([2, 5, 7, 3, 8, 11, 13], dtype=np.int32)
    state = {"model.language_model.embed_tokens.weight": weight((vocabulary, hidden)),
             "model.language_model.norm.weight": 1 + weight((hidden,)),
             "lm_head.weight": weight((vocabulary, hidden))}
    for i in range(layers):
        p = f"model.language_model.layers.{i}."
        for name, shape in {"q_proj": (heads * width, hidden), "k_proj": (kv_heads * width, hidden),
                            "v_proj": (kv_heads * width, hidden), "gate_proj": (heads * width, hidden),
                            "o_proj": (hidden, heads * width)}.items():
            state[p + "self_attn." + name + ".weight"] = weight(shape)
        for name, shape in {"gate_proj": (intermediate, hidden), "up_proj": (intermediate, hidden),
                            "down_proj": (hidden, intermediate)}.items():
            state[p + "mlp." + name + ".weight"] = weight(shape)
        for name in ["input_layernorm", "pre_feedforward_layernorm", "post_attention_layernorm",
                     "post_feedforward_layernorm"]:
            state[p + name + ".weight"] = weight((hidden,))
    logits = text_logits(state, text, tokens)
    text_state = state

    hidden, intermediate, heads, patch, merge, side = 16, 24, 2, 2, 2, 2
    vision = {
        "model_type": "muse_glimmer_vision", "hidden_size": hidden, "intermediate_size": intermediate,
        "num_hidden_layers": 2, "num_attention_heads": heads, "patch_size": patch, "patch_temporal": 2,
        "merge_size": merge, "pos_emb_height": side, "pos_emb_width": side,
        "hidden_act": "gelu", "layer_norm_eps": 1e-5, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 10000.0}, "use_ij_pos_encoding": True,
        "layer_types": ["window_attention", "full_attention"],
    }
    state = {}
    def param(name, shape):
        state["model." + name] = weight(shape)
    param("vision_tower.patch_embedder.patch_embedding.weight", (hidden, 3 * 2 * patch * patch))
    param("vision_tower.patch_embedder.position_embedding_table.weight", (side * side, hidden))
    for i in range(2):
        p = f"vision_tower.layers.{i}."
        for name in ("q", "k", "v"):
            param(p + "attn." + name + "_proj.weight", (hidden, hidden))
            param(p + "attn." + name + "_proj.bias", (hidden,))
        param(p + "attn.proj.weight", (hidden, hidden))
        param(p + "attn.proj.bias", (hidden,))
        for name, shape in (("mlp.fc1.weight", (intermediate, hidden)), ("mlp.fc1.bias", (intermediate,)),
                            ("mlp.fc2.weight", (hidden, intermediate)), ("mlp.fc2.bias", (hidden,))):
            param(p + name, shape)
        for name in ("norm1", "norm2"):
            param(p + name + ".weight", (hidden,))
            param(p + name + ".bias", (hidden,))
            state["model." + p + name + ".weight"] += 1
    for name in ("ln_pre", "ln_post"):
        param("vision_tower." + name + ".weight", (hidden,))
        param("vision_tower." + name + ".bias", (hidden,))
        state["model.vision_tower." + name + ".weight"] += 1
    param("vision_adapter.fc1.weight", (20, hidden * merge * merge))
    param("vision_adapter.fc2.weight", (20, 20))
    param("vision_projection.weight", (16, 20))
    pixels = rng.integers(0, 256, (8, 4, 3), dtype=np.uint8)
    encoded = io.BytesIO()
    Image.fromarray(pixels).save(encoded, format="PNG")
    def get(name):
        return state["model." + name]
    def linear(name, x):
        result = x @ get(name + ".weight").T
        return result + get(name + ".bias") if name + ".bias" in {k.removeprefix("model.") for k in state} else result
    def layernorm(name, x):
        x = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
        return x * get(name + ".weight") + get(name + ".bias")
    def gelu(x):
        from math import erf
        return x * np.array([0.5 * (1 + erf(float(y) / np.sqrt(2))) for y in x.flat]).reshape(x.shape)
    grid_h, grid_w = 4, 2
    patches = []
    for y in range(grid_h):
        for x in range(grid_w):
            block = pixels[y*patch:(y+1)*patch, x*patch:(x+1)*patch]
            patches.append(np.stack([block.transpose(2, 0, 1)] * 2).reshape(-1) / 127.5 - 1)
    x = linear("vision_tower.patch_embedder.patch_embedding", np.array(patches, dtype=np.float32))
    position = get("vision_tower.patch_embedder.position_embedding_table.weight")
    for index in range(grid_h * grid_w):
            taps_y = (index // grid_h + .5) * side / grid_w - .5
            taps_x = (index % grid_h + .5) * side / grid_h - .5
            for iy in range(int(np.floor(taps_y)), int(np.floor(taps_y)) + 2):
                for ix in range(int(np.floor(taps_x)), int(np.floor(taps_x)) + 2):
                    if 0 <= iy < side and 0 <= ix < side:
                        x[index] += position[iy * side + ix] * max(0, 1 - abs(taps_y - iy)) * max(0, 1 - abs(taps_x - ix))
    x = layernorm("vision_tower.ln_pre", x)
    order = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    x = x[order]
    for i in range(2):
        p = f"vision_tower.layers.{i}."
        normed = layernorm(p + "norm1", x)
        q, k, v = [linear(p + "attn." + name + "_proj", normed).reshape(-1, heads, hidden // heads) for name in ("q", "k", "v")]
        for value in (q, k):
            for index, patch_index in enumerate(order):
                y, px = divmod(int(patch_index), grid_w)
                for head in range(heads):
                    for channel in range(hidden // heads // 2):
                        axis = channel // (hidden // heads // 4)
                        coordinate = px + 1 if axis == 0 else y + 1
                        freq = 10000 ** (-2 * (channel % (hidden // heads // 4)) / (hidden // heads // 2))
                        angle = coordinate * freq
                        a, b = value[index, head, channel], value[index, head, channel + hidden // heads // 2]
                        value[index, head, channel] = a * np.cos(angle) - b * np.sin(angle)
                        value[index, head, channel + hidden // heads // 2] = b * np.cos(angle) + a * np.sin(angle)
        result = []
        for start, end in ([(0, 4), (4, 8)] if i == 0 else [(0, 8)]):
            scores = np.einsum("ihd,jhd->hij", q[start:end], k[start:end]) / np.sqrt(hidden // heads)
            scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
            scores /= scores.sum(axis=-1, keepdims=True)
            result.append(np.einsum("hij,jhd->ihd", scores, v[start:end]).reshape(end-start, hidden))
        x = x + linear(p + "attn.proj", np.concatenate(result))
        x = x + linear(p + "mlp.fc2", gelu(linear(p + "mlp.fc1", layernorm(p + "norm2", x))))
    x = layernorm("vision_tower.ln_post", x)
    x = x.reshape(grid_h // merge, merge, grid_w // merge, merge, hidden).transpose(0, 2, 4, 1, 3)
    x = x.reshape(-1, hidden * merge * merge)
    x = gelu(linear("vision_adapter.fc2", gelu(linear("vision_adapter.fc1", x))))
    x = rms(linear("vision_projection", x))
    multimodal_tokens = np.array([2, 5, IMAGE_START, PATCH_TOKEN, PATCH_TOKEN, IMAGE_END, 7, 3, 8], dtype=np.int32)
    multimodal_logits = text_logits(text_state, text, multimodal_tokens, x, 3)
    config = {"model_type": "muse_glimmer", "text_config": text, "vision_config": vision,
              "out_hidden_size": hidden * merge * merge, "projector_hidden_size": 20,
              "projector_hidden_act": "gelu", "image_token_id": PATCH_TOKEN, "image_start_token_id": IMAGE_START,
              "image_end_token_id": IMAGE_END, "eos_token_id": EOS_TOKEN}
    tokenizer = {"model": {"type": "WordLevel", "unk_token": "t0",
                           "vocab": {f"t{i}": i for i in range(PATCH_TOKEN)}},
                 "pre_tokenizer": {"type": "WhitespaceSplit"},
                 "added_tokens": [{"id": PATCH_TOKEN, "content": "<|patch|>", "special": True},
                                  {"id": IMAGE_START, "content": "<|image_start|>", "special": True},
                                  {"id": IMAGE_END, "content": "<|image_end|>", "special": True},
                                  {"id": EOS_TOKEN, "content": "<|eot|>", "special": True}]}
    tokenizer_config = {"eos_token": "<|eot|>",
                        "chat_template": "{% for m in messages %}{% for p in m.content %}"
                                         "{% if p.type == 'image' %}<|patch|>{% else %}{{ p.text }}{% endif %}"
                                         "{% endfor %}{% endfor %}"}
    directory.mkdir(parents=True, exist_ok=True)
    save_file({**text_state, **state}, str(directory / "model.safetensors"))
    save_file({"tokens": tokens, "logits": logits.astype(np.float32),
               "image": np.frombuffer(encoded.getvalue(), dtype=np.uint8), "features": x.astype(np.float32),
               "multimodal_tokens": multimodal_tokens, "multimodal_logits": multimodal_logits.astype(np.float32)},
              str(directory / "reference.safetensors"))
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer, indent=2) + "\n")
    (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n")


def checkpoint_comparison(arguments):
    from transformers import AutoTokenizer

    model = str(arguments.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    requests, rendered = [], []
    current_date = datetime.now(UTC).date().isoformat()
    for index, prompt in enumerate(PROMPTS):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             reasoning_effort="low", current_date=current_date)
        ids = tokenizer.encode(text, add_special_tokens=False)
        requests.append({"id": str(index), "messages": messages, "max_tokens": arguments.tokens,
                         "template_args": {"reasoning_effort": "low", "current_date": current_date}})
        rendered.append({"id": str(index), "prompt": text, "input_token_ids": ids})
    if arguments.kidi_input:
        arguments.kidi_input.parent.mkdir(parents=True, exist_ok=True)
        arguments.kidi_input.write_text("".join(json.dumps(request) + "\n" for request in requests))
    if arguments.kidi_output and not arguments.vllm:
        reference = json.loads(arguments.output.read_text())
        compare(reference, arguments.kidi_output)
        return
    if not arguments.vllm:
        return

    from vllm import LLM, SamplingParams
    import vllm

    llm = LLM(model=model, dtype="auto", quantization="compressed-tensors", tensor_parallel_size=1,
              max_model_len=arguments.context,
              max_num_batched_tokens=arguments.context, max_num_seqs=1,
              gpu_memory_utilization=arguments.gpu_memory_utilization,
              cpu_offload_gb=arguments.cpu_offload, enable_prefix_caching=False, enforce_eager=True,
              language_model_only=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0,
              **({"kv_cache_memory_bytes": arguments.kv_cache_mib * 1024**2} if arguments.kv_cache_mib else {}))
    sampling = SamplingParams(temperature=0, max_tokens=arguments.tokens, ignore_eos=True, seed=0)
    result = {"model": model, "vllm": vllm.__version__, "precision": "w8a16", "records": []}
    for item in rendered:
        generation = llm.generate([{"prompt_token_ids": item["input_token_ids"]}], sampling, use_tqdm=False)[0]
        output = generation.outputs[0]
        result["records"].append({**item, "token_ids": list(output.token_ids), "text": output.text})
        print(json.dumps(result["records"][-1]), flush=True)
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    if arguments.kidi_output:
        compare(result, arguments.kidi_output)


def compare(reference, path):
    rows = {str(row["id"]): row for row in map(json.loads, path.read_text().splitlines())}
    mismatches = []
    for item in reference["records"]:
        actual = rows[item["id"]]
        if actual.get("prompt_tokens") is not None and actual["prompt_tokens"] != len(item["input_token_ids"]):
            mismatches.append(f'{item["id"]}: prompt token count differs: {actual["prompt_tokens"]} vs '
                              f'{len(item["input_token_ids"])}')
        expected = item["token_ids"]
        observed = actual["token_ids"]
        matching = next((index for index, (a, b) in enumerate(zip(expected, observed)) if a != b),
                        min(len(expected), len(observed)))
        print(json.dumps({"id": item["id"], "matching": matching, "expected": expected, "kidi": observed}), flush=True)
        if matching != len(expected) or matching != len(observed):
            mismatches.append(f'{item["id"]}: Kidi Q8 and vLLM W8A16 differ at token {matching}')
    if mismatches:
        raise RuntimeError("\n".join(mismatches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--kidi-input", type=Path)
    parser.add_argument("--kidi-output", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--vllm", action="store_true")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--cpu-offload", type=int, default=0)
    parser.add_argument("--kv-cache-mib", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    args = parser.parse_args()
    if args.checkpoint:
        if not args.output:
            parser.error("--checkpoint requires --output")
        checkpoint_comparison(args)
    else:
        generate(Path(__file__).parent / "data" / "muse_glimmer")
