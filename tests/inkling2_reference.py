#!/usr/bin/env python3
"""Regenerate the small Inkling-2 FP32 vision fixture, or dump vision features of a real Inkling-2 checkpoint."""

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

# HF module names -> original checkpoint names (the inverse of transformers' inkling2 conversion mapping).
RENAMES = [
    (r"^embeddings\.position_embedding\.weight$", "backbone.embeddings.position_embedding"),
    (r"^embeddings\.", "backbone.embeddings."),
    (r"^pre_layernorm\.", "backbone.ln_pre."),
    (r"^layers\.(\d+)\.layernorm_before\.", r"backbone.layers.\1.ln_1."),
    (r"^layers\.(\d+)\.layernorm_after\.", r"backbone.layers.\1.ln_2."),
    (r"^layers\.(\d+)\.mlp\.fc1\.", r"backbone.layers.\1.mlp.c_fc."),
    (r"^layers\.(\d+)\.mlp\.fc2\.", r"backbone.layers.\1.mlp.c_proj."),
    (r"^layers\.(\d+)\.lambda_([12])$", r"backbone.layers.\1.ls_\2.gamma"),
    (r"^layers\.", "backbone.layers."),
    (r"^merger\.linear_1\.", "proj_in."),
    (r"^merger\.linear_2\.", "proj_out."),
]


def checkpoint_name(name: str) -> str:
    for pattern, replacement in RENAMES:
        renamed, count = re.subn(pattern, replacement, name)
        if count:
            return "model.visual." + renamed
    return "model.visual." + name


def hf_name(name: str) -> str:
    name = name.removeprefix("model.visual.")
    for pattern, replacement in [
        (r"^backbone\.embeddings\.position_embedding$", "embeddings.position_embedding.weight"),
        (r"^backbone\.embeddings\.", "embeddings."), (r"^backbone\.ln_pre\.", "pre_layernorm."),
        (r"\.ln_1\.", ".layernorm_before."), (r"\.ln_2\.", ".layernorm_after."), (r"\.mlp\.c_fc\.", ".mlp.fc1."),
        (r"\.mlp\.c_proj\.", ".mlp.fc2."), (r"\.ls_([12])\.gamma$", r".lambda_\1"), (r"^backbone\.", ""),
        (r"^proj_in\.", "merger.linear_1."), (r"^proj_out\.", "merger.linear_2.")]:
        name = re.sub(pattern, replacement, name)
    return name


def fixture_image() -> bytes:
    # RGBA with an alpha ramp over the checkerboard; 50x71 pads both axes to whole 8-pixel blocks.
    rng = np.random.default_rng(367)
    pixels = (rng.random((50, 71, 4)) * 255).astype(np.uint8)
    pixels[:, :, 3] = np.linspace(0, 255, 71, dtype=np.uint8)[None, :]
    pixels[:20, :, 3] = 255
    encoded = io.BytesIO()
    Image.fromarray(pixels, mode="RGBA").save(encoded, format="PNG")
    return encoded.getvalue()


def features(model: Inkling2VisionModel, encoded: bytes, size: int):
    processor = Inkling2ImageProcessor(size={"height": size, "width": size})
    image = processor(images=Image.open(io.BytesIO(encoded)), return_tensors="pt")
    with torch.no_grad():
        output = model(image["pixel_values"], image["image_grid_thw"]).pooler_output
    return image["pixel_values"], image["image_grid_thw"], output


def generate(destination: Path):
    torch.manual_seed(367)
    torch.set_num_threads(1)
    config = Inkling2VisionConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, patch_size=4,
                                  spatial_merge_size=2, posemb_grid_size=4, projection_hidden_dim=24,
                                  text_hidden_size=16, mlp_ratio=1.5)
    model = Inkling2VisionModel(config).float().eval()
    with torch.no_grad():
        for value in model.state_dict().values():
            value.add_(torch.randn_like(value) * 0.2)
    encoded = fixture_image()
    pixel_values, grid, output = features(model, encoded, config.patch_size * config.spatial_merge_size)
    destination.mkdir(parents=True, exist_ok=True)
    save_file({checkpoint_name(name): value.contiguous() for name, value in model.state_dict().items()},
              destination / "model.safetensors")
    save_file({"image": torch.frombuffer(bytearray(encoded), dtype=torch.uint8), "patches": pixel_values,
               "grid": grid.to(torch.int32), "features": output.unsqueeze(0).contiguous()},
              destination / "reference.safetensors")
    document = {key: value for key, value in config.to_dict().items()
                if key in {"hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                           "posemb_grid_size", "projection_hidden_dim", "projector_bias", "text_hidden_size",
                           "layer_norm_eps", "mlp_ratio"}}
    document |= {"model_type": "inkling2_vision", "native_patch_size": config.patch_size,
                 "adapter_merge_size": config.spatial_merge_size}
    (destination / "config.json").write_text(json.dumps({"vision_config": document}, indent=2) + "\n")
    print(f"Saved grid {grid.tolist()} and features {tuple(output.shape)} in {destination}")


def checkpoint_reference(directory: Path, image: Path, destination: Path):
    vision = json.loads((directory / "config.json").read_text())["vision_config"]
    config = Inkling2VisionConfig(**{key: value for key, value in vision.items()
                                     if key not in {"model_type", "native_patch_size", "adapter_merge_size",
                                                    "temporal_patch_size"}},
                                  patch_size=vision["native_patch_size"],
                                  spatial_merge_size=vision["adapter_merge_size"])
    model = Inkling2VisionModel(config).float().eval()
    state = {}
    for path in directory.glob("model-*.safetensors"):
        with safe_open(path, "pt") as weights:
            for name in weights.keys():
                if name.startswith("model.visual."):
                    state[hf_name(name)] = weights.get_tensor(name).float()
    model.load_state_dict(state, strict=True)
    _, grid, output = features(model, image.read_bytes(), config.patch_size * config.spatial_merge_size)
    save_file({"grid": grid.to(torch.int32), "features": output.unsqueeze(0).contiguous()}, destination)
    print(f"Saved grid {grid.tolist()} and features {tuple(output.shape)} in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent / "data" / "inkling2_vision")
    parser.add_argument("--checkpoint", type=Path, help="real checkpoint directory; requires --image")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    arguments = parser.parse_args()
    if arguments.checkpoint:
        torch.set_num_threads(arguments.threads)
        checkpoint_reference(arguments.checkpoint, arguments.image, arguments.destination)
    else:
        generate(arguments.destination)


if __name__ == "__main__":
    main()
