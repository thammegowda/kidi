#!/usr/bin/env python3
"""GPU fake-quantizer for controlled WMT26 quantization quality evaluation.

Supports scalar Q4 variants (symmetric, asymmetric, with/without 64x64 2D Hadamard)
and antipodal Gaussian vector quantization (VQ2D, VQ3D, VQ4D).
Writes a BF16 fake-quantized safetensors checkpoint plus exact packed-size and
reconstruction-error accounting so all methods run through the identical Kidi BF16 path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parents[3]
VQ_LINEAR_CC = ROOT / "kidi-libs" / "ynnpack-dev" / "ynnpack" / "composites" / "vq_linear.cc"
VQ_CODEBOOK_PY = ROOT / "kidi-libs" / "ynnpack-dev" / "ynnpack" / "composites" / "vq_codebook.py"

Q4_MSE_FRACS = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68)
TAHOMA_MSE_FRACS = (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50)
VQ2D_SEED = 20261208
VQ2D_SAMPLES = 2_000_000
VQ2D_ITERATIONS = 200
VQ2D_TOL = 1e-6

METHODS = (
    "q4-sym",
    "q4-asym",
    "q4-asym-tahoma",
    "q4-sym-had",
    "q4-asym-had",
    "vq2d",
    "vq3d",
    "vq4d",
)


def hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard matrix H_n (matches fwht_inplace in vq_linear.cc)."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def hadamard_2d(w: torch.Tensor, h64: torch.Tensor) -> torch.Tensor:
    """Apply 64x64 block Hadamard on both axes (self-inverse: H_64 is symmetric orthogonal and axes commute)."""
    rows, cols = w.shape
    out = w
    if cols % 64 == 0:
        out = (out.view(rows, cols // 64, 64) @ h64).view(rows, cols)
    if rows % 64 == 0:
        out = torch.matmul(h64, out.view(rows // 64, 64, cols)).view(rows, cols)
    return out


def round_half_away_from_zero(x: torch.Tensor) -> torch.Tensor:
    t = torch.trunc(x)
    rem = torch.abs(x - t)
    return t + torch.where(rem >= 0.5, torch.copysign(torch.ones_like(x), x), torch.zeros_like(x))


def read_ynnpack_codebook(dim: int) -> np.ndarray:
    name = {3: "kVq3dCodebook", 4: "kVq4dCodebook"}[dim]
    text = VQ_LINEAR_CC.read_text()
    start = text.index(name)
    body = text[text.index("{", start) + 1 : text.index("};", start)]
    values = [float(v) for v in re.findall(r"-?\d+\.\d+(?=F)", body)]
    return np.array(values, dtype=np.float32).reshape(128, dim)


def get_or_fit_vq2d_codebook(cache_dir: pathlib.Path) -> tuple[np.ndarray, dict[str, Any]]:
    cb_dir = cache_dir / "codebooks"
    cb_dir.mkdir(parents=True, exist_ok=True)
    cb_path = cb_dir / f"vq2d_seed{VQ2D_SEED}.json"
    if cb_path.exists():
        meta = json.loads(cb_path.read_text())
        half = np.array(meta["centroids"], dtype=np.float32)
        return half, meta

    sys.path.insert(0, str(VQ_CODEBOOK_PY.parent))
    import vq_codebook

    t0 = time.time()
    half64 = vq_codebook.fit(
        dim=2,
        seed=VQ2D_SEED,
        samples=VQ2D_SAMPLES,
        iterations=VQ2D_ITERATIONS,
        tolerance=VQ2D_TOL,
    )
    elapsed = time.time() - t0
    half32 = half64.astype(np.float32)
    stats = vq_codebook.measure(half32.astype(np.float64), dim=2, samples=VQ2D_SAMPLES, seed=VQ2D_SEED + 1)
    # Match fp16 table storage accounting from protocol (128 * 2 * 2 = 512 bytes),
    # while keeping fp32 centroids (matching vq3d/vq4d) and also recording fp16 hash.
    raw_bytes = half32.tobytes()
    meta = {
        "dim": 2,
        "centroids_count": 128,
        "seed": VQ2D_SEED,
        "samples": VQ2D_SAMPLES,
        "max_iterations": VQ2D_ITERATIONS,
        "tolerance": VQ2D_TOL,
        "fit_seconds": round(elapsed, 2),
        "val_relative_error_pct": round(100.0 * stats.relative_error(), 4),
        "sha256_f32": hashlib.sha256(raw_bytes).hexdigest(),
        "centroids": [[round(float(x), 7) for x in row] for row in half32],
    }
    cb_path.write_text(json.dumps(meta, indent=2) + "\n")
    return np.array(meta["centroids"], dtype=np.float32), meta


def quantize_q8(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Per-row symmetric INT8 (-127..127) with F32 row scale (mirrors Kidi pack_rows_int8)."""
    rows, cols = w.shape
    amax = w.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax == 0.0, torch.ones_like(amax), amax / 127.0)
    q = torch.clamp(round_half_away_from_zero(w / scale), -127.0, 127.0)
    recon = q * scale
    packed_bytes = rows * cols + rows * 4
    return recon, packed_bytes


def quantize_q4_sym(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, int]:
    """Exact mirror of Kidi pack_weight (bits=4, g=128, symmetric -7..7, 9-pt MSE, f32 scales)."""
    rows, cols = w.shape
    assert cols % group_size == 0
    g = w.view(rows, cols // group_size, group_size)
    amax = g.abs().amax(dim=-1, keepdim=True)
    best_err = torch.full_like(amax, float("inf"))
    best_scale = torch.where(amax == 0.0, torch.ones_like(amax), amax / 7.0)

    for frac in Q4_MSE_FRACS:
        cand = (amax * frac) / 7.0
        safe = torch.where(cand > 0.0, cand, torch.ones_like(cand))
        q = torch.clamp(round_half_away_from_zero(g / safe), -7.0, 7.0)
        recon = q * cand
        err = ((g - recon) ** 2).sum(dim=-1, keepdim=True)
        better = (cand > 0.0) & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand, best_scale)

    safe_scale = torch.where(best_scale > 0.0, best_scale, torch.ones_like(best_scale))
    q = torch.clamp(round_half_away_from_zero(g / safe_scale), -7.0, 7.0)
    recon = (q * best_scale).view(rows, cols)
    # 4-bit codes + f32 scale per group
    packed_bytes = rows * (cols // 2) + rows * (cols // group_size) * 4
    return recon, packed_bytes


def quantize_q4_asym(w: torch.Tensor, group_size: int = 128, *, integer_zp: bool = False) -> tuple[torch.Tensor, int]:
    """Asymmetric INT4 (0..15) with MSE clipping and BF16 scale + BF16 zero-point (4.25 bpw at g128).

    integer_zp=False: continuous BF16 zero-point with 9-pt grid {1.00..0.68}.
    integer_zp=True:  exact Tahoma quantize_int4_asym (11-pt grid {1.00..0.50}, integer zp in 0..15).
    """
    rows, cols = w.shape
    assert cols % group_size == 0
    g = w.view(rows, cols // group_size, group_size)
    lo = g.amin(dim=-1, keepdim=True)
    hi = g.amax(dim=-1, keepdim=True)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    nonzero = half > 0.0

    best_err = torch.full_like(half, float("inf"))
    best_scale = torch.ones_like(half)
    best_zero = torch.zeros_like(half)

    fracs = TAHOMA_MSE_FRACS if integer_zp else Q4_MSE_FRACS
    for frac in fracs:
        raw_lo = mid - half * frac
        if integer_zp:
            c_scale = ((2.0 * half * frac) / 15.0).clamp_min(1e-8)
            zp = (-raw_lo / c_scale).round().clamp(0.0, 15.0)
            q = (g / c_scale + zp).round().clamp(0.0, 15.0)
            recon = (q - zp) * c_scale
            c_zero = zp
            valid = torch.ones_like(nonzero)
        else:
            c_zero = raw_lo.to(torch.bfloat16).to(torch.float32)
            c_scale = ((2.0 * half * frac) / 15.0).to(torch.bfloat16).to(torch.float32)
            safe = torch.where(c_scale > 0.0, c_scale, torch.ones_like(c_scale))
            q = torch.clamp(torch.round((g - c_zero) / safe), 0.0, 15.0)
            recon = c_zero + q * c_scale
            valid = nonzero & (c_scale > 0.0)
        err = ((g - recon) ** 2).sum(dim=-1, keepdim=True)
        better = valid & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, c_scale, best_scale)
        best_zero = torch.where(better, c_zero, best_zero)

    if integer_zp:
        q = (g / best_scale + best_zero).round().clamp(0.0, 15.0)
        sc_s = best_scale.to(torch.bfloat16).to(torch.float32)
        zero_s = ((8.0 - best_zero) * best_scale).to(torch.bfloat16).to(torch.float32)
        recon = (q - 8.0) * sc_s + zero_s
        recon = torch.where((half == 0.0) & (mid == 0.0), torch.zeros_like(g), recon)
    else:
        final_zero = torch.where(nonzero, best_zero, mid.to(torch.bfloat16).to(torch.float32))
        final_scale = torch.where(nonzero, best_scale, torch.zeros_like(best_scale))
        safe = torch.where(final_scale > 0.0, final_scale, torch.ones_like(final_scale))
        q = torch.clamp(torch.round((g - final_zero) / safe), 0.0, 15.0)
        recon = final_zero + q * final_scale

    packed_bytes = rows * (cols // 2) + rows * (cols // group_size) * 4
    return recon.view(rows, cols), packed_bytes


def quantize_vq(
    w: torch.Tensor,
    dim: int,
    group_size: int,
    codebook: torch.Tensor,
    h64: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """2D 64x64 Hadamard + antipodal VQ matching ynnpack/composites/vq_linear.cc."""
    rows, cols = w.shape
    w_rot = hadamard_2d(w, h64)

    k_pad = ((cols + group_size - 1) // group_size) * group_size
    if k_pad > cols:
        w_pad = torch.zeros((rows, k_pad), dtype=torch.float32, device=w.device)
        w_pad[:, :cols] = w_rot
    else:
        w_pad = w_rot

    n_groups = k_pad // group_size
    codes_per_group = group_size // dim

    # Process in row chunks to keep peak GPU memory low even on (10752, 2560) / (10240, 2560)
    half_norm2 = 0.5 * (codebook * codebook).sum(dim=1)  # (128,)
    cb_norm2 = (codebook * codebook).sum(dim=1)  # (128,)

    out_pad = torch.empty_like(w_pad)
    row_chunk = 2048
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        blk = w_pad[r0:r1].view(r1 - r0, n_groups, group_size)  # (B, G, group)
        ww = (blk.double() ** 2).sum(dim=-1)  # (B, G)
        rms = torch.sqrt(torch.clamp(ww / float(group_size), min=1e-12)).float()  # (B, G)
        inv_rms = 1.0 / rms
        x = (blk * inv_rms.unsqueeze(-1)).view(-1, dim)  # (B*G*C, dim)

        dots = x @ codebook.T  # (N, 128)
        scores = half_norm2.unsqueeze(0) - dots.abs()  # minimize half_norm2 - |dot|
        idx = torch.argmin(scores, dim=1)  # (N,)
        best_dot = dots.gather(1, idx.unsqueeze(1)).squeeze(1)
        sign = torch.where(best_dot < 0.0, -1.0, 1.0)

        qq = cb_norm2[idx].view(r1 - r0, n_groups, codes_per_group).double().sum(dim=-1)  # (B, G)
        s_vp = torch.where(
            (ww > 1e-24) & (qq > 1e-12),
            torch.sqrt(ww / torch.clamp(qq, min=1e-30)),
            torch.zeros_like(ww),
        ).float()  # (B, G)

        max_scale = s_vp.amax(dim=-1, keepdim=True)  # (B, 1)
        g_step = torch.where(max_scale > 1e-12, max_scale / 255.0, torch.zeros_like(max_scale))
        inv_step = torch.where(g_step > 0.0, 1.0 / torch.clamp(g_step, min=1e-30), torch.zeros_like(g_step))
        # Match std::lround (half away from zero)
        q_scale = torch.clamp(round_half_away_from_zero(s_vp * inv_step), 0.0, 255.0)
        eff_scale = g_step * q_scale  # (B, G)

        q_vecs = (codebook[idx] * sign.unsqueeze(1)).view(r1 - r0, n_groups, group_size)
        out_pad[r0:r1] = (q_vecs * eff_scale.unsqueeze(-1)).view(r1 - r0, k_pad)

    recon_rot = out_pad[:, :cols]
    recon = hadamard_2d(recon_rot, h64)

    # Packed bytes: u8 codes + u8 group scales + f32 row globals (shared codebook counted once per model)
    packed_bytes = rows * (k_pad // dim) + rows * n_groups + rows * 4
    return recon, packed_bytes


def stage_checkpoint_dir(src_dir: pathlib.Path, dst_dir: pathlib.Path, *, append_chat_template: str = "") -> None:
    """Create dst_dir with symlinks to non-safetensors files from src_dir (optionally appending to chat_template)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.suffix == ".safetensors":
            continue
        dst = dst_dir / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        if p.name == "chat_template.jinja" and append_chat_template:
            dst.write_text(p.read_text(encoding="utf-8") + append_chat_template, encoding="utf-8")
        else:
            dst.symlink_to(p.resolve())


def load_codebooks(
    rules: list[tuple[str, str]], cache_dir: pathlib.Path, device: torch.device
) -> tuple[dict[int, torch.Tensor], dict[str, Any] | None, int]:
    """Load only the VQ codebooks referenced by `rules`, returning (codebooks, vq2d_meta, fp16_bytes)."""
    needed = {spec.split(":", 1)[0] for _, spec in rules}
    codebooks: dict[int, torch.Tensor] = {}
    cb2_meta = None
    codebook_bytes = 0
    if "vq2d" in needed:
        cb_np, cb2_meta = get_or_fit_vq2d_codebook(cache_dir)
        codebooks[2] = torch.from_numpy(cb_np).to(device)
        codebook_bytes += 128 * 2 * 2
    for dim in (3, 4):
        if f"vq{dim}d" in needed:
            codebooks[dim] = torch.from_numpy(read_ynnpack_codebook(dim)).to(device)
            codebook_bytes += 128 * dim * 2
    return codebooks, cb2_meta, codebook_bytes


def parse_layer_selector(selector: str) -> tuple[int, int, str | None]:
    """Parse 'L<a>', 'L<a>..<b>', or 'L<a>..<b>.<sub_selector>'."""
    m = re.fullmatch(r"L(\d+)(?:\.\.(\d+))?(?:\.(.+))?", selector)
    if not m:
        raise ValueError(f"Invalid layer selector: {selector!r}")
    lo = int(m.group(1))
    hi = int(m.group(2)) if m.group(2) is not None else lo
    return lo, hi, m.group(3)


def is_target_linear(name: str, shape: tuple[int, ...]) -> bool:
    """Controlled Gemma-4 text-only linear policy: all 2D language_model weights except embeddings."""
    return (
        len(shape) == 2
        and name.startswith("model.language_model.")
        and "embed_tokens" not in name
    )


def run_self_test(cache_dir: pathlib.Path, device: torch.device) -> None:
    print(f"[self-test] device={device}")
    h64 = hadamard_matrix(64, device)
    eye_err = (h64 @ h64.T - torch.eye(64, device=device)).abs().max().item()
    assert eye_err < 1e-6, f"H64 orthogonality failed: {eye_err}"

    gen = torch.Generator(device=device).manual_seed(42)
    fixtures = {
        "zero": torch.zeros((128, 256), device=device),
        "const": torch.full((128, 256), 0.375, device=device),
        "outlier": torch.randn((128, 256), generator=gen, device=device) * 0.02,
        "random": torch.randn((256, 512), generator=gen, device=device),
    }
    fixtures["outlier"][5, 17] = 12.5
    for name, mat in fixtures.items():
        err = (mat - hadamard_2d(hadamard_2d(mat, h64), h64)).abs().max().item()
        assert err < 2e-5, f"Hadamard round-trip failed on {name}: {err}"

    # Verify H64 matches scalar fwht_inplace
    x = np.random.default_rng(7).standard_normal(64).astype(np.float32)
    fw = x.copy()
    step_len = 1
    while step_len < 64:
        for i in range(0, 64, step_len * 2):
            for j in range(step_len):
                fw[i + j], fw[i + j + step_len] = fw[i + j] + fw[i + j + step_len], fw[i + j] - fw[i + j + step_len]
        step_len <<= 1
    fw *= 0.125
    assert np.max(np.abs(fw - (torch.from_numpy(x).to(device) @ h64).cpu().numpy())) < 1e-6

    codebooks, cb2_meta, _ = load_codebooks([("default", m) for m in ("vq2d", "vq3d", "vq4d")], cache_dir, device)
    for label, w in [("gaussian", fixtures["random"]), ("heavy-tail", torch.distributions.StudentT(3.0).sample((256, 512)).to(device))]:
        w_norm = torch.linalg.norm(w).item()
        results = {}
        for m in METHODS:
            r, nb = apply_spec(w, m, h64, codebooks)
            assert torch.isfinite(r).all(), f"Non-finite output in {m}"
            results[m] = (torch.linalg.norm(w - r).item() / w_norm, 8.0 * nb / w.numel())
        print(f"[self-test] {label}:")
        for m, (rel, bpw) in results.items():
            print(f"  {m:14s}: rel_rmse={100*rel:6.2f}%  bpw={bpw:.3f}")
        assert results["vq2d"][0] < results["q4-asym-had"][0] < results["q4-sym-had"][0]
        if label == "heavy-tail":
            assert results["q4-sym-had"][0] < results["q4-sym"][0]

    for m in METHODS:
        zr, _ = apply_spec(fixtures["zero"], m, h64, codebooks)
        assert zr.abs().max().item() == 0.0, f"Zero fixture non-zero in {m}"

    assert cb2_meta is not None
    print(f"[self-test] VQ2D codebook val_rel_err={cb2_meta['val_relative_error_pct']}% sha256={cb2_meta['sha256_f32'][:12]}")
    print("[self-test] ALL PASSED")


GLOBAL_LAYERS_GEMMA4_E4B = frozenset({5, 11, 17, 23, 29, 35, 41})


def match_selector(name: str, selector: str) -> bool:
    """Match a Gemma-4 language_model linear tensor name against a short policy selector."""
    if selector == "default":
        return True
    parts = name.split(".")
    layer_idx = int(parts[3]) if len(parts) > 4 and parts[2] == "layers" and parts[3].isdigit() else None

    if selector.startswith("L"):
        lo, hi, sub = parse_layer_selector(selector)
        if layer_idx is None or not (lo <= layer_idx <= hi):
            return False
        return True if not sub else match_selector(name, sub)

    if selector == "ple":
        return "per_layer" in name
    if selector == "attn":
        return ".self_attn." in name
    if selector == "kv":
        return ".self_attn.k_proj." in name or ".self_attn.v_proj." in name
    if selector == "qo":
        return ".self_attn.q_proj." in name or ".self_attn.o_proj." in name
    if selector == "mlp":
        return ".mlp." in name
    if selector == "down":
        return ".mlp.down_proj." in name
    if selector == "gate":
        return ".mlp.gate_proj." in name
    if selector == "up":
        return ".mlp.up_proj." in name
    if selector == "global":
        return layer_idx in GLOBAL_LAYERS_GEMMA4_E4B
    if selector == "global_attn":
        return layer_idx in GLOBAL_LAYERS_GEMMA4_E4B and ".self_attn." in name
    if selector == "kv_producers":
        return layer_idx is not None and layer_idx < 24 and (".self_attn.k_proj." in name or ".self_attn.v_proj." in name)
    raise ValueError(f"Unknown policy selector: {selector!r}")


def parse_policy(policy_str: str) -> list[tuple[str, str]]:
    rules = []
    for item in policy_str.split(","):
        item = item.strip()
        if not item:
            continue
        sel, spec = item.split("=", 1)
        rules.append((sel.strip(), spec.strip()))
    assert rules, f"Empty policy: {policy_str!r}"
    return rules


def resolve_spec(name: str, rules: list[tuple[str, str]]) -> str:
    chosen = "bf16"
    for sel, spec in rules:
        if match_selector(name, sel):
            chosen = spec
    return chosen


def apply_spec(
    w: torch.Tensor,
    spec: str,
    h64: torch.Tensor,
    codebooks: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, int]:
    if spec == "bf16":
        return w, w.numel() * 2
    if spec == "q8":
        return quantize_q8(w)
    if ":" in spec:
        method, gs_s = spec.split(":", 1)
        gs = int(gs_s)
    else:
        method = spec
        gs = {"vq3d": 48, "vq4d": 64}.get(method, 128)

    if method == "q4-sym":
        return quantize_q4_sym(w, gs)
    if method == "q4-asym":
        return quantize_q4_asym(w, gs)
    if method == "q4-asym-tahoma":
        return quantize_q4_asym(w, gs, integer_zp=True)
    if method == "q4-sym-had":
        r, nb = quantize_q4_sym(hadamard_2d(w, h64), gs)
        return hadamard_2d(r, h64), nb
    if method == "q4-asym-had":
        r, nb = quantize_q4_asym(hadamard_2d(w, h64), gs)
        return hadamard_2d(r, h64), nb
    if method == "vq2d":
        return quantize_vq(w, 2, gs, codebooks[2], h64)
    if method == "vq3d":
        return quantize_vq(w, 3, gs, codebooks[3], h64)
    if method == "vq4d":
        return quantize_vq(w, 4, gs, codebooks[4], h64)
    raise ValueError(f"Unknown spec: {spec!r}")


def quantize_checkpoint(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    policy: str,
    cache_dir: pathlib.Path,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    rules = parse_policy(policy)
    stage_checkpoint_dir(src_dir, dst_dir)

    h64 = hadamard_matrix(64, device)
    codebooks, cb_meta, codebook_bytes = load_codebooks(rules, cache_dir, device)

    sf_files = sorted(src_dir.glob("*.safetensors"))
    assert len(sf_files) == 1, f"Expected 1 safetensors file in {src_dir}, found {len(sf_files)}"
    src_sf = sf_files[0]

    out_tensors: dict[str, torch.Tensor] = {}
    total_params = 0
    quant_params = 0
    quant_tensors = 0
    packed_bytes = codebook_bytes
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    spec_params: dict[str, int] = {}

    with safe_open(str(src_sf), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        keys = list(f.keys())
        for name in keys:
            t = f.get_tensor(name)
            total_params += t.numel()
            if not is_target_linear(name, tuple(t.shape)):
                out_tensors[name] = t
                continue

            quant_tensors += 1
            quant_params += t.numel()
            spec = resolve_spec(name, rules)
            spec_params[spec] = spec_params.get(spec, 0) + t.numel()

            if spec == "bf16":
                packed_bytes += t.numel() * 2
                w = t.to(device=device, dtype=torch.float32)
                sum_sq_ref += (w.double() ** 2).sum().item()
                out_tensors[name] = t
                continue

            w = t.to(device=device, dtype=torch.float32)
            recon, nb = apply_spec(w, spec, h64, codebooks)
            packed_bytes += nb
            recon_bf16 = recon.to(torch.bfloat16)
            diff = w - recon_bf16.to(torch.float32)
            sum_sq_err += (diff.double() ** 2).sum().item()
            sum_sq_ref += (w.double() ** 2).sum().item()
            out_tensors[name] = recon_bf16.cpu()

    dst_sf = dst_dir / src_sf.name
    save_file(out_tensors, str(dst_sf), metadata=metadata)
    elapsed = time.time() - t0

    rel_rmse = math.sqrt(sum_sq_err / max(sum_sq_ref, 1e-30))
    eff_bpw = 8.0 * packed_bytes / quant_params
    unquant_bytes = (total_params - quant_params) * 2  # bf16
    manifest = {
        "policy": policy,
        "source_dir": str(src_dir),
        "quantized_tensors": quant_tensors,
        "quantized_params": quant_params,
        "total_params": total_params,
        "coverage_pct": round(100.0 * quant_params / total_params, 2),
        "spec_breakdown_pct": {k: round(100.0 * v / quant_params, 2) for k, v in sorted(spec_params.items())},
        "packed_linear_bytes": packed_bytes,
        "packed_linear_gib": round(packed_bytes / (1024**3), 4),
        "effective_bpw": round(eff_bpw, 4),
        "codebook_bytes": codebook_bytes,
        "hypothetical_total_gib": round((packed_bytes + unquant_bytes) / (1024**3), 4),
        "rel_rmse_pct": round(100.0 * rel_rmse, 4),
        "quantize_seconds": round(elapsed, 2),
    }
    if cb_meta is not None:
        manifest["codebook_sha256"] = cb_meta["sha256_f32"]
        manifest["codebook_seed"] = cb_meta["seed"]

    (dst_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[quantize] policy={policy} | bpw={eff_bpw:.3f} | linear={packed_bytes/(1024**3):.3f} GiB "
        f"| rel_rmse={100*rel_rmse:.3f}% | breakdown={manifest['spec_breakdown_pct']} | wall={elapsed:.1f}s"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--fit-vq2d", action="store_true")
    parser.add_argument("--method", choices=METHODS, help="Shorthand for --policy default=<method>[:<group_size>]")
    parser.add_argument("--policy", type=str, default=None, help="Comma-separated selector=spec rules")
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--src", type=pathlib.Path)
    parser.add_argument("--dst", type=pathlib.Path)
    parser.add_argument("--cache", type=pathlib.Path, default=ROOT / ".cache" / "benchmarks" / "wmt26-quant")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if args.fit_vq2d:
        _, meta = get_or_fit_vq2d_codebook(args.cache)
        print(json.dumps({k: v for k, v in meta.items() if k != "centroids"}, indent=2))
        return 0
    if args.self_test:
        run_self_test(args.cache, device)
        return 0
    if not ((args.method or args.policy) and args.src and args.dst):
        parser.error("(--method or --policy), --src, and --dst are required")
    policy = args.policy or f"default={args.method}" + (f":{args.group_size}" if args.group_size else "")
    quantize_checkpoint(args.src, args.dst, policy, args.cache, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
