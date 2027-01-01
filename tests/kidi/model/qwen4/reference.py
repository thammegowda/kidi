#!/usr/bin/env python3
"""Regenerate the Qwen4 fixture with NVFP4 experts, FP8 source shards and FP4 n-gram lookup reference logits."""

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe

UNPADDED_VOCABULARY = 60
EOS = 3
SHARDS = 4
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def text_config() -> Qwen4MoeTextConfig:
    return Qwen4MoeTextConfig(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=128,
        layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=6,
        num_experts_per_tok=2, hc_count=4, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32, ple_conv_kernel_size=4,
        ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=SHARDS, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8,
        indexer_compress_ratio=4, output_gate_type="sigmoid", vocab_size=64, max_position_embeddings=128,
        eos_token_id=EOS, bos_token_id=EOS, pad_token_id=None, tie_word_embeddings=False, mtp=None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.0625,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )


def pack_nvfp4(weight: torch.Tensor, scale_2: float):
    """Returns packed values, E4M3 group scales and the exactly represented weight."""
    groups = weight.reshape(weight.shape[0], -1, 16)
    scales = (groups.abs().amax(-1) / 6 / scale_2).clamp_min(2**-6).to(torch.float8_e4m3fn)
    steps = scales.float()[..., None] * scale_2
    codes = ((groups / steps).abs()[..., None] - E2M1).abs().argmin(-1)
    represented = E2M1[codes] * groups.sign() * steps
    nibbles = (codes + 8 * (groups < 0)).reshape(weight.shape).to(torch.uint8)
    return nibbles[:, ::2] | nibbles[:, 1::2] << 4, scales, represented.reshape(weight.shape)


def nvfp4_ngram_reference(codes: torch.Tensor, checkpoint_scale: torch.Tensor) -> torch.Tensor:
    """Emulate the resident NVFP4 lookup from the checkpoint's FP8 codes."""
    width = codes.shape[-1]
    groups = torch.nn.functional.pad(codes.float(), (0, (-width) % 16)).reshape(codes.shape[0], -1, 16)
    # With global = 1/6 in FP8 units, the block scale is the maximum FP8 magnitude exactly.
    scale = groups.abs().amax(-1, keepdim=True)
    global_scale = torch.tensor(1 / 6, dtype=torch.float32)
    steps = scale * global_scale
    magnitudes = groups.abs() / torch.where(steps > 0, steps, 1.0)
    # Sort even codes ahead of odd codes to break nearest-value ties toward even.
    levels = E2M1[torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])]
    nearest = levels[(magnitudes[..., None] - levels).abs().argmin(-1)]
    represented = torch.copysign(nearest, groups) * (scale * (checkpoint_scale * global_scale))
    return represented.reshape(codes.shape[0], -1)[:, :width]


MARGIN = 0.002


def require_margin(ranked: torch.Tensor, keep: int, what: str):
    """Top-k choices this close would make the reference logits arbitrary."""
    if len(ranked) > keep and ranked[keep - 1] - ranked[keep] < MARGIN:
        raise ValueError(f"{what} nearly tie; choose another seed")


def checked_groups(scores, mask, budget, group_size, **options):
    for token, row in enumerate(scores[0]):
        require_margin(row[:(token + 1) // group_size].sort(descending=True).values, budget // group_size,
                       f"index groups at token {token}")
    return select_groups(scores, mask, budget, group_size, **options)


def check_routes(router, inputs, outputs):
    for token, row in enumerate(outputs[0]):
        require_margin(row.sort(descending=True).values, router.top_k, f"experts at token {token}")


select_groups = modeling_qwen4_moe.select_compression_indices
modeling_qwen4_moe.select_compression_indices = checked_groups


def generate(destination: Path, seed: int):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    config = text_config()
    config._attn_implementation = "eager"
    model = modeling_qwen4_moe.Qwen4MoeForCausalLM(config).float().eval()
    weights = {}
    with torch.no_grad():
        for value in model.parameters():
            value.add_(torch.randn_like(value) * 0.2)
        for name, value in model.state_dict().items():
            name = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
            if name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
                base, projection = name.rsplit(".", 1)
                for expert in range(config.num_experts):
                    scale_2 = 0.01 * (expert + 1)
                    packed, scales, represented = pack_nvfp4(value[expert], scale_2)
                    value[expert] = represented
                    names = ["gate_proj", "up_proj"] if projection == "gate_up_proj" else ["down_proj"]
                    for part, rows in zip(names, torch.arange(packed.shape[0]).chunk(len(names))):
                        stem = f"{base}.{expert}.{part}.weight"
                        weights[stem] = packed[rows].contiguous()
                        weights[stem + "_scale"] = scales[rows].contiguous()
                        weights[stem + "_scale_2"] = torch.tensor(scale_2)
            elif name.endswith("ngram_embedding.weight"):
                scale = torch.tensor([value.abs().max().item() / 100])
                codes = (value / scale).to(torch.float8_e4m3fn)
                value.copy_(nvfp4_ngram_reference(codes, scale))
                for index, shard in enumerate(codes.chunk(SHARDS)):
                    weights[name.replace(".weight", f".shard_{index}.weight")] = shard.contiguous()
                weights[name + "_scale"] = scale
            else:
                weights[name] = value.contiguous()
        # Repeated tokens and an inner EOS exercise the n-gram hash; 23 tokens exceed the indexer's budget of 8.
        tokens = torch.tensor([[5, 9, 5, 9, 17, EOS, 21, 40, 41, 42, 7, 7, 7, 30, 2, 55, 59, 11, EOS, EOS, 13, 8, 1]])
        for layer in model.model.layers:
            layer.mlp.gate.register_forward_hook(check_routes)
        logits = model(tokens, use_cache=False).logits[..., :UNPADDED_VOCABULARY].contiguous()
    destination.mkdir(parents=True, exist_ok=True)
    save_file(weights, destination / "model.safetensors")
    save_file({"tokens": tokens.to(torch.int32), "logits": logits}, destination / "reference.safetensors")
    document = config.to_dict()
    document["type"] = "qwen4_moe"
    document["unpadded_vocab_size"] = UNPADDED_VOCABULARY
    (destination / "config.json").write_text(json.dumps(document, indent=2) + "\n")
    print(f"Saved {len(weights)} tensors and logits of {tokens.shape[1]} tokens in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path(__file__).parent / "data" / "text")
    parser.add_argument("--seed", type=int, default=343)
    arguments = parser.parse_args()
    generate(arguments.destination, arguments.seed)
