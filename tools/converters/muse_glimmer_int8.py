#!/usr/bin/env python3
"""Stream Muse Glimmer BF16 shards through CUDA into a compressed-tensors W8A16 checkpoint."""

import argparse
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def quantized(name, shape):
    return (len(shape) == 2 and name.endswith(".weight") and not name.endswith("position_embedding_table.weight") and
            not name.endswith("embed_tokens.weight"))


def convert(source, destination, device, rows, shard_bytes):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Muse Glimmer conversion requires CUDA")
    destination.mkdir(parents=True, exist_ok=True)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    pending, weight_map = {}, {}
    shard_index, pending_bytes = 0, 0

    def flush():
        nonlocal shard_index, pending_bytes
        if not pending:
            return
        shard_index += 1
        filename = f"model-{shard_index:05d}.safetensors"
        save_file(pending, str(destination / filename))
        for name in pending:
            weight_map[name] = filename
        print(f"saved {filename}: {pending_bytes / 1024**2:.1f} MiB", flush=True)
        pending.clear()
        pending_bytes = 0

    def add(name, value):
        nonlocal pending_bytes
        size = value.numel() * value.element_size()
        if pending and pending_bytes + size > shard_bytes:
            flush()
        pending[name] = value
        pending_bytes += size

    for shard in shards:
        print(f"reading {shard}", flush=True)
        with safe_open(str(source / shard), framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                view = checkpoint.get_slice(name)
                shape = view.get_shape()
                if not quantized(name, shape):
                    add(name, checkpoint.get_tensor(name))
                    continue
                height, width = shape
                if height <= 0 or width <= 0 or width % 4:
                    raise ValueError(f"unsupported INT8 projection geometry: {name} {shape}")
                base = name.removesuffix(".weight")
                packed = torch.empty((height, width // 4), dtype=torch.int32)
                scales = torch.empty((height, 1), dtype=torch.float32)
                for start in range(0, height, rows):
                    stop = min(start + rows, height)
                    values = view[start:stop].to(device=device, dtype=torch.float32)
                    scale = values.abs().amax(dim=1, keepdim=True) / 127
                    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
                    rounded = values / scale
                    codes = (rounded.sign() * (rounded.abs() + 0.5).floor()).clamp(-127, 127).to(torch.int32) + 128
                    codes = (codes[:, 0::4] | (codes[:, 1::4] << 8) | (codes[:, 2::4] << 16) |
                             (codes[:, 3::4] << 24))
                    packed[start:stop].copy_(codes.cpu())
                    scales[start:stop].copy_(scale.cpu())
                add(base + ".weight_packed", packed)
                add(base + ".weight_scale", scales)
                add(base + ".weight_shape", torch.tensor(shape, dtype=torch.int64))
        flush()
    (destination / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum((destination / name).stat().st_size for name in set(weight_map.values()))},
        "weight_map": weight_map,
    }, indent=2) + "\n")
    config = json.loads((source / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {"group_0": {
            "targets": ["Linear", "ParallelLMHead"],
            "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": False},
            "input_activations": None,
            "output_activations": None,
        }},
        "ignore": [],
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy2(source / name, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--shard-mib", type=int, default=1024)
    args = parser.parse_args()
    if args.rows <= 0 or args.shard_mib <= 0:
        parser.error("rows and shard-mib must be positive")
    convert(args.source, args.destination, torch.device(args.device), args.rows, args.shard_mib * 1024**2)
