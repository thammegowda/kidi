#!/usr/bin/env python3
"""GPU fake-quantizer for Inkling-2-Mini (NVFP4/MXFP8 MoE experts + BF16 dense/embed).

Decodes native NVFP4 (L00..19) and MXFP8 (L20..23) expert banks on GPU, applies
re-quantization policies (VQ2D, VQ3D, VQ4D, Q4-asym, Q4-asym-had, Q8, or keep),
and encodes modified experts into MXFP8 (F8_E4M3 + UE8M0 block-32 scale) so Kidi
executes them through its fused CUDA expert_linear kernel at full speed.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import quantize as Q

ROOT = Q.ROOT
E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
DENSE_ATTN_SUFFIXES = (
    ".attn.wq_du.weight",
    ".attn.wk_dv.weight",
    ".attn.wv_dv.weight",
    ".attn.wo_ud.weight",
    ".attn.gate_attn.weight",
    ".attn.wk_taps.weight",
    ".attn.wv_taps.weight",
)


def decode_nvfp4(
    values_u8: torch.Tensor,
    scales_f8: torch.Tensor,
    amax: torch.Tensor,
    denom: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Decode [E, R, C/2] U8 + [E, R, C/16] E4M3 + [E] amax / denom -> [E, R, C] F32."""
    lut = E2M1_LUT.to(device)
    v = values_u8.to(device=device)
    e, r, c2 = v.shape
    c = c2 * 2
    lo = lut[(v & 0x0F).long()]
    hi = lut[((v >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(e, r, c)
    sc = scales_f8.to(device=device, dtype=torch.float32).repeat_interleave(16, dim=-1)
    glob = (amax.to(device=device, dtype=torch.float32) / denom.to(device=device, dtype=torch.float32)).view(e, 1, 1)
    return vals * sc * glob


def decode_mxfp8(values_f8: torch.Tensor, scales_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Decode [E, R, C] F8_E4M3 + [E, R, C/32] UE8M0 -> [E, R, C] F32."""
    vals = values_f8.to(device=device, dtype=torch.float32)
    exp = scales_u8.to(device=device, dtype=torch.int32) - 127
    sc = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp).repeat_interleave(32, dim=-1)
    return vals * sc


def encode_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode [E, R, C] F32 -> ([E, R, C] float8_e4m3fn, [E, R, C/32] uint8 UE8M0)."""
    e, r, c = w.shape
    assert c % 32 == 0
    blk = w.view(e, r, c // 32, 32)
    amax = blk.abs().amax(dim=-1)  # (E, R, C/32)
    # Pick smallest power-of-two scale s = 2^(exp-127) such that amax / s <= 448.0
    # s >= amax / 448 -> log2(s) = ceil(log2(amax / 448))
    safe = torch.clamp(amax / 448.0, min=2.0 ** (-126))
    exp = torch.ceil(torch.log2(safe)).to(torch.int32)
    exp = torch.clamp(exp, -126, 127)
    u8_scale = torch.where(amax == 0.0, torch.full_like(exp, 127), exp + 127).to(torch.uint8)
    inv_scale = torch.ldexp(torch.ones_like(amax), -(u8_scale.to(torch.int32) - 127)).unsqueeze(-1)
    scaled = torch.clamp(blk * inv_scale, -448.0, 448.0).to(torch.float8_e4m3fn).view(e, r, c)
    return scaled, u8_scale


def match_inkling_selector(target: str, selector: str) -> bool:
    """Selectors: default, experts, prelude (L0..5), core (L6..17), pretail (L18..19), tail (L20..23),
    L<a>..<b>, w13, w2, attn, embed, unembed, dense (attn+embed+unembed)."""
    if selector == "default":
        return True
    if target.startswith("expert:"):
        # format: expert:L{layer}:{w13|w2}
        _, lstr, proj = target.split(":")
        layer = int(lstr[1:])
        if selector == "experts":
            return True
        if selector == "prelude":
            return 0 <= layer <= 5
        if selector == "core":
            return 6 <= layer <= 17
        if selector == "pretail":
            return 18 <= layer <= 19
        if selector == "tail":
            return 20 <= layer <= 23
        if selector in ("w13", "w2"):
            return proj == selector
        if selector.startswith("L"):
            lo, hi, sub = Q.parse_layer_selector(selector)
            return lo <= layer <= hi and (sub is None or proj == sub)
        return False
    # Dense targets: attn, embed, unembed
    if selector == "dense":
        return target in ("attn", "embed", "unembed")
    return target == selector


def resolve_inkling_spec(target: str, rules: list[tuple[str, str]]) -> str:
    chosen = "keep"
    for sel, spec in rules:
        if match_inkling_selector(target, sel):
            chosen = spec
    return chosen


def quantize_expert_bank(
    w: torch.Tensor,
    interleaved: bool,
    spec: str,
    h64: torch.Tensor,
    codebooks: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, int]:
    """Quantize [E, R, C] expert tensor per-expert (de-interleaving w13 gate/up rows like kidi).
    Returns (reconstructed F32 [E, R, C], hypothetical packed bytes).
    """
    e, r, c = w.shape
    if spec == "mxfp8":
        return w, e * r * c + e * r * (c // 32)

    out = torch.empty_like(w)
    packed_bytes = 0
    if interleaved:
        # w13 rows are interleaved (gate_0, up_0, gate_1, up_1, ...)
        # Process experts in chunks of 16 so (16*1152, 2304) stays well inside GPU VRAM
        half_r = r // 2
        chunk = 16
        for e0 in range(0, e, chunk):
            e1 = min(e, e0 + chunk)
            sub = w[e0:e1]  # (B, 2*H, C)
            gate = sub[:, 0::2, :].reshape(-1, c)
            up = sub[:, 1::2, :].reshape(-1, c)
            rg, nbg = Q.apply_spec(gate, spec, h64, codebooks)
            ru, nbu = Q.apply_spec(up, spec, h64, codebooks)
            packed_bytes += nbg + nbu
            out[e0:e1, 0::2, :] = rg.view(e1 - e0, half_r, c)
            out[e0:e1, 1::2, :] = ru.view(e1 - e0, half_r, c)
    else:
        chunk = 16
        for e0 in range(0, e, chunk):
            e1 = min(e, e0 + chunk)
            sub = w[e0:e1].reshape(-1, c)
            rr, nb = Q.apply_spec(sub, spec, h64, codebooks)
            packed_bytes += nb
            out[e0:e1] = rr.view(e1 - e0, r, c)
    return out, packed_bytes


INKLING_NOTHINK_SUFFIX = (
    "\n{%- if add_generation_prompt -%}"
    "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
    "{%- endif -%}\n"
)


def quantize_inkling2(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    policy_str: str,
    cache_dir: pathlib.Path,
    device: torch.device,
    nothink_template: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    rules = Q.parse_policy(policy_str)
    Q.stage_checkpoint_dir(src_dir, dst_dir, append_chat_template=INKLING_NOTHINK_SUFFIX if nothink_template else "")

    h64 = Q.hadamard_matrix(64, device)
    codebooks, _, codebook_bytes = Q.load_codebooks(rules, cache_dir, device)

    src_sf = src_dir / "model-00001-of-00001.safetensors"
    out_tensors: dict[str, torch.Tensor] = {}

    expert_params = 0
    expert_packed_bytes = codebook_bytes
    dense_params = 0
    dense_packed_bytes = 0
    other_llm_bytes = 0
    expert_err_sq = 0.0
    expert_ref_sq = 0.0
    spec_counts: dict[str, int] = {}

    with safe_open(str(src_sf), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        all_keys = list(f.keys())
        consumed: set[str] = set()

        # 1. Process all 24 layers x {w13, w2} expert banks
        for layer in range(24):
            for proj in ("w13", "w2"):
                base = f"model.llm.layers.{layer}.mlp.experts.{proj}"
                k_val = f"{base}_weight"
                k_sc = f"{base}_weight_scale"
                k_amax = f"{base}_weight_amax"
                k_den = f"{base}_weight_outer_scale_denominator"
                consumed.update([k_val, k_sc, k_amax, k_den])

                target = f"expert:L{layer}:{proj}"
                spec = resolve_inkling_spec(target, rules)

                t_val = f.get_tensor(k_val)
                t_sc = f.get_tensor(k_sc)
                is_nvfp4 = t_val.dtype == torch.uint8
                e, r, c_raw = t_val.shape
                c = c_raw * 2 if is_nvfp4 else c_raw
                n_params = e * r * c
                expert_params += n_params
                spec_counts[spec] = spec_counts.get(spec, 0) + n_params

                if spec == "keep":
                    out_tensors[k_val] = t_val
                    out_tensors[k_sc] = t_sc
                    nb = t_val.nbytes + t_sc.nbytes
                    if is_nvfp4:
                        t_amax = f.get_tensor(k_amax)
                        t_den = f.get_tensor(k_den)
                        out_tensors[k_amax] = t_amax
                        out_tensors[k_den] = t_den
                        nb += t_amax.nbytes + t_den.nbytes
                    expert_packed_bytes += nb
                    continue

                if is_nvfp4:
                    w = decode_nvfp4(t_val, t_sc, f.get_tensor(k_amax), f.get_tensor(k_den), device)
                else:
                    w = decode_mxfp8(t_val, t_sc, device)

                recon, nb = quantize_expert_bank(w, proj == "w13", spec, h64, codebooks)
                expert_packed_bytes += nb

                # Encode into MXFP8 for Kidi's fused CUDA kernel
                q_f8, q_sc = encode_mxfp8(recon)
                out_tensors[k_val] = q_f8.cpu()
                out_tensors[k_sc] = q_sc.cpu()

                # Measure total error vs original decoded checkpoint weight (including MXFP8 carrier)
                carried = decode_mxfp8(q_f8, q_sc, device)
                expert_err_sq += ((w - carried).double() ** 2).sum().item()
                expert_ref_sq += (w.double() ** 2).sum().item()
                del w, recon, q_f8, q_sc, carried

        # 2. Process all remaining tensors (dense attention, embed, unembed, norms, vision, etc.)
        for k in all_keys:
            if k in consumed:
                continue
            t = f.get_tensor(k)
            target = None
            if k == "model.llm.embed.weight":
                target = "embed"
            elif k == "model.llm.unembed.weight":
                target = "unembed"
            elif k.startswith("model.llm.layers.") and k.endswith(DENSE_ATTN_SUFFIXES):
                target = "attn"

            if target is None:
                out_tensors[k] = t
                if k.startswith("model.llm."):
                    other_llm_bytes += t.nbytes
                continue

            dense_params += t.numel()
            spec = resolve_inkling_spec(target, rules)
            if spec in ("keep", "bf16"):
                out_tensors[k] = t
                dense_packed_bytes += t.nbytes
                continue

            w = t.to(device=device, dtype=torch.float32)
            recon, nb = Q.apply_spec(w, spec, h64, codebooks)
            dense_packed_bytes += nb
            out_tensors[k] = recon.to(torch.bfloat16).cpu()
            del w, recon

    dst_sf = dst_dir / "model-00001-of-00001.safetensors"
    save_file(out_tensors, str(dst_sf), metadata=metadata)
    elapsed = time.time() - t0

    exp_rmse = math.sqrt(expert_err_sq / max(expert_ref_sq, 1e-30)) if expert_ref_sq > 0 else 0.0
    exp_bpw = 8.0 * expert_packed_bytes / expert_params
    llm_bytes = expert_packed_bytes + dense_packed_bytes + other_llm_bytes
    total_llm_params = expert_params + dense_params
    llm_bpw = 8.0 * llm_bytes / total_llm_params

    manifest = {
        "policy": policy_str,
        "expert_params": expert_params,
        "dense_params": dense_params,
        "expert_bpw": round(exp_bpw, 4),
        "expert_gib": round(expert_packed_bytes / (1024**3), 4),
        "dense_gib": round(dense_packed_bytes / (1024**3), 4),
        "llm_gib": round(llm_bytes / (1024**3), 4),
        "effective_bpw": round(llm_bpw, 4),
        "expert_rel_rmse_pct": round(100.0 * exp_rmse, 4),
        "expert_spec_pct": {k: round(100.0 * v / expert_params, 2) for k, v in sorted(spec_counts.items())},
        "quantize_seconds": round(elapsed, 2),
    }
    (dst_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[quantize-ink2] policy={policy_str} | exp_bpw={exp_bpw:.3f} llm_bpw={llm_bpw:.3f} "
        f"| llm={llm_bytes/(1024**3):.2f} GiB | exp_rmse={100*exp_rmse:.2f}% | wall={elapsed:.1f}s",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--src", type=pathlib.Path, required=True)
    parser.add_argument("--dst", type=pathlib.Path, required=True)
    parser.add_argument("--cache", type=pathlib.Path, default=ROOT / ".cache" / "benchmarks" / "wmt26-quant")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--keep-template", action="store_true", help="Do not modify chat_template.jinja")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    quantize_inkling2(args.src, args.dst, args.policy, args.cache, device, nothink_template=not args.keep_template)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
