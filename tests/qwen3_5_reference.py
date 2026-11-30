#!/usr/bin/env python3
"""Regenerate the small Qwen3.5 FP32 numerical fixtures, or dump FP32 logits of a real Qwen3.5 checkpoint."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from safetensors.torch import save_file
import torch
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

UNPADDED_VOCABULARY = 30
# Multimodal fixture: special tokens live inside the tiny vocabulary; 2 merged tokens cap the image at 32x64.
IMAGE_TOKEN, VIDEO_TOKEN, VISION_START, VISION_END = 26, 27, 28, 29
IMAGE_SOFT_TOKENS = 2


def text_config(max_positions: int = 64) -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        hidden_size=16, intermediate_size=24, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4,
        linear_value_head_dim=4, linear_conv_kernel_dim=4, vocab_size=32, max_position_embeddings=max_positions,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    )


def perturb(model: torch.nn.Module):
    # Default initialization leaves norms at zero and the recurrence parameters fixed; perturb every tensor.
    with torch.no_grad():
        for value in model.state_dict().values():
            value.add_(torch.randn_like(value) * 0.2)


def generate(destination: Path):
    torch.manual_seed(353)
    torch.set_num_threads(1)
    config = text_config()
    model = Qwen3_5ForCausalLM(config).float().eval()
    perturb(model)
    with torch.no_grad():
        tokens = torch.tensor([[2, 5, 7, 3, 8, 11, 29]])
        logits = model(tokens, use_cache=False).logits[..., :UNPADDED_VOCABULARY].contiguous()
    weights = {
        "model.language_model." + name.removeprefix("model."): value.contiguous()
        for name, value in model.state_dict().items() if name.startswith("model.")
    }
    destination.mkdir(parents=True, exist_ok=True)
    save_file(weights, destination / "model.safetensors")
    save_file({"tokens": tokens.to(torch.int32), "logits": logits}, destination / "reference.safetensors")
    document = config.to_dict()
    document["type"] = "qwen3_5"
    document["unpadded_vocab_size"] = UNPADDED_VOCABULARY
    (destination / "config.json").write_text(json.dumps(document, indent=2) + "\n")
    print(f"Saved {len(weights)} parameters and {logits.numel()} reference logits in {destination}")


def fixture_image() -> bytes:
    rng = np.random.default_rng(353)
    pixels = (rng.random((32, 64, 3)) * 255).astype(np.uint8)
    pixels[:16] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :, None]
    encoded = io.BytesIO()
    Image.fromarray(pixels).save(encoded, format="PNG")
    return encoded.getvalue()


def generate_vision(destination: Path):
    torch.manual_seed(359)
    torch.set_num_threads(1)
    config = Qwen3_5Config(
        text_config=text_config(max_positions=128).to_dict(),
        vision_config={"depth": 2, "hidden_size": 16, "intermediate_size": 24, "num_heads": 2, "patch_size": 16,
                       "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": 16,
                       "num_position_embeddings": 16},
        image_token_id=IMAGE_TOKEN, video_token_id=VIDEO_TOKEN, vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
    )
    model = Qwen3_5ForConditionalGeneration(config).float().eval()
    perturb(model)
    encoded = fixture_image()
    pixel_limit = IMAGE_SOFT_TOKENS * 32 * 32
    options = {"size": {"shortest_edge": pixel_limit, "longest_edge": pixel_limit}, "patch_size": 16,
               "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    rgb = Image.open(io.BytesIO(encoded)).convert("RGB")
    # The PIL processor's resize is what the kidi preprocessor reproduces; report the default torchvision gap.
    image = Qwen2VLImageProcessorPil(**options)(images=rgb, return_tensors="pt")
    pixel_values, grid = image["pixel_values"], image["image_grid_thw"]
    torchvision = Qwen2VLImageProcessor(**options)(images=rgb, return_tensors="pt")["pixel_values"]
    print(f"PIL vs torchvision preprocessing max difference: {(pixel_values - torchvision).abs().max():.4f}")
    soft_tokens = int(grid.prod()) // 4
    tokens = torch.tensor([[2, 5, VISION_START] + [IMAGE_TOKEN] * soft_tokens + [VISION_END, 7, 3, 8, 11]])
    token_types = (tokens == IMAGE_TOKEN).to(torch.int32)
    with torch.no_grad():
        features = model.model.get_image_features(pixel_values, grid).pooler_output[0].unsqueeze(0).contiguous()
        logits = model(tokens, pixel_values=pixel_values, image_grid_thw=grid, mm_token_type_ids=token_types,
                       use_cache=False).logits[..., :UNPADDED_VOCABULARY].contiguous()
    destination.mkdir(parents=True, exist_ok=True)
    save_file({name: value.contiguous() for name, value in model.state_dict().items()},
              destination / "model.safetensors")
    save_file({"image": torch.frombuffer(bytearray(encoded), dtype=torch.uint8), "patches": pixel_values,
               "grid": grid.to(torch.int32), "features": features, "tokens": tokens.to(torch.int32),
               "logits": logits}, destination / "reference.safetensors")
    document = config.to_dict()
    document["text_config"]["unpadded_vocab_size"] = UNPADDED_VOCABULARY
    (destination / "config.json").write_text(json.dumps(document, indent=2) + "\n")
    print(f"Saved grid {grid.tolist()}, {tokens.shape[1]} tokens of reference logits in {destination}")


def checkpoint_reference(directory: Path, destination: Path, prompt: str, threads: int, image: Path | None,
                         image_tokens: int):
    from transformers import AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    content = [{"type": "image"}, {"type": "text", "text": prompt}] if image else prompt
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)
    if not image:
        tokens = torch.tensor([tokenizer(text)["input_ids"]])
        model = Qwen3_5ForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
        with torch.no_grad():
            logits = model(tokens, use_cache=False).logits[..., :len(tokenizer)].contiguous()
        save_file({"tokens": tokens.to(torch.int32), "logits": logits}, destination)
        print(f"Saved {tokens.shape[1]} tokens of reference logits in {destination}")
        return
    # Same pixel budget as kidi's `image_tokens` request option; the PIL processor matches kidi's resize.
    encoded = image.read_bytes()
    limit = image_tokens * 32 * 32
    processor = Qwen2VLImageProcessorPil(size={"shortest_edge": min(65536, limit), "longest_edge": limit},
                                         patch_size=16, temporal_patch_size=2, merge_size=2,
                                         image_mean=[0.5] * 3, image_std=[0.5] * 3)
    pixels = processor(images=Image.open(io.BytesIO(encoded)).convert("RGB"), return_tensors="pt")
    grid = pixels["image_grid_thw"]
    text = text.replace("<|image_pad|>", "<|image_pad|>" * (int(grid.prod()) // 4), 1)
    tokens = torch.tensor([tokenizer(text)["input_ids"]])
    image_token = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(directory, dtype=torch.float32).eval()
    with torch.no_grad():
        logits = model(tokens, pixel_values=pixels["pixel_values"], image_grid_thw=grid,
                       mm_token_type_ids=(tokens == image_token).to(torch.int32),
                       use_cache=False).logits[..., :len(tokenizer)].contiguous()
    save_file({"tokens": tokens.to(torch.int32), "logits": logits,
               "image": torch.frombuffer(bytearray(encoded), dtype=torch.uint8)}, destination)
    print(f"Saved {tokens.shape[1]} tokens (image grid {grid.tolist()}) of reference logits in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path(__file__).parent / "data" / "qwen3_5")
    parser.add_argument("--checkpoint", type=Path, help="dump logits of this local checkpoint instead")
    parser.add_argument("--prompt", default="Explain the Gated DeltaNet recurrence in one sentence.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--image", type=Path, help="with --checkpoint: prepend this image to the prompt")
    parser.add_argument("--image-tokens", type=int, default=280, help="merged soft-token budget for --image")
    arguments = parser.parse_args()
    if arguments.checkpoint:
        checkpoint_reference(arguments.checkpoint, arguments.destination, arguments.prompt, arguments.threads,
                             arguments.image, arguments.image_tokens)
    else:
        generate(arguments.destination)
        generate_vision(arguments.destination.parent / "qwen3_5_vision")


if __name__ == "__main__":
    main()
