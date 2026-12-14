# WMT26 Quantization Quality Journal (Kidi)

Short empirical log comparing weight quantization on WMT25 paragraphs (1,121 total: `cs-de` 457, `en-zh` 332, `en-ar` 332).

## Protocol
- **Generation:** `kidi generate`, greedy, `max_tokens = min(1024, src_tokens + 64)`, public `TRANSLATE_PROMPT` (`--max-active 1` for initial 12 runs; `--max-active 16 --cache-tokens 65536` for the final 4 `g64`/`g32` runs, verified within 0.04 chrF2 of b=1).
- **Metric:** MetricX-24-XXL reference mode (`google/metricx-24-hybrid-xxl-v2p6@0ff238cc`, fp32, `max_len=1536`, **lower is better**). Macro = equal mean of 3 directions. Diagnostic: corpus chrF2 (**higher is better**).
- **Uncertainty:** 100k doc-clustered paired bootstrap (`PCG64`, seed `20261208`). `Δ = base − cand` (**positive = better**).
- **Fake-quant (`fq`):** dequantize quantized weights to BF16 and run Kidi `-q bf16` (identical kernels for prefill + decode).
- **`q4-asym` vs `q4-asym-tahoma`:** `q4-asym-tahoma` mirrors Tahoma's `quant.cpp` exactly (11-pt clip `{1.00..0.50}`, integer `zp ∈ [0,15]`, BF16 scale + BF16 `(8-zp)*scale`). `q4-asym` keeps the same 4.25 bpw storage (`(q-8)*scale_bf16 + zero_bf16`) but uses continuous BF16 `zero` and a 9-pt grid `{1.00..0.68}` (99.99% of Gemma-4 blocks pick `f ∈ [0.80, 1.00]`).

---

## Gemma-4-E4B-it (`4ecc2ba63bca`)
- **Quantized set:** 379 text linear 2D weights (`model.language_model.*` excl. `embed_tokens*`) = **4.028B / 7.996B params (50.4%)**. Embeddings, tied `lm_head`, norms, and audio/vision stay BF16.
  - *Native exceptions:* Kidi `q8` also packs `lm_head` (INT8); Kidi `q4` defaults to `--packed-prefill=off` (BF16 prefill, Q4 decode).
- **Sensitivity finding (`kidi_eval_kl` on independent multilingual prompts):**
  - `ple` (`per_layer_*`, **2.05%** of linear params) is **75× more sensitive per param** than `mlp.gate_proj` (`KL@10 = 1.004` alone under VQ3D; `q8` is lossless vs `bf16`).
  - `kv` (`k_proj+v_proj`, **3.18%**) is 2nd (`KL@10 = 0.261`), followed by `qo` (`12.76%`), `mlp.down_proj` (`27.33%`), then `gate`/`up` (`54.67%`).
  - Depth hotspot: `L18..29` (`KL@10 = 1.386`, right across Gemma-4's KV-sharing boundary at `L23`).
- **VQ2D codebook:** 128 antipodal centroids (256 codes), Lloyd on 2M `N(0, I_2)` samples, seed `20261208`, val rel-err `8.81%`, `sha256=6b2c37ce729e`. VQ3D/VQ4D use shipped YNNPACK tables (`vq_linear.cc`).

### Key Systems (11 of 25, sorted by Macro MX24↓)

| Variant | Role / Policy | bpw | Linear GiB | Macro MX24↓ | cs-de | en-zh | en-ar | Δ vs BF16 [95% CI] | chrF2↑ |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`qat-mobile`** | QAT ceiling (`i4+act, ple=i8/bf16, emb=i2`) | 4.15 | 1.94 *(3.28 tot)* | **5.772** | 5.694 | 4.713 | 6.908 | +0.003 [−0.084, +0.088] | 44.26 |
| `bf16` | Reference (native) | 16.00 | 7.50 | **5.775** | 5.564 | 4.910 | 6.850 | ref | 44.05 |
| **`q4-asym-had-g32-mix`** | Best PTQ (`g32 + ple/kv=q8`, matches Q8) | 5.16 | 2.42 | **5.834** | 5.723 | 4.964 | 6.815 | −0.059 [−0.120, +0.001] | 43.78 |
| `q8` | 8-bit control (native) | 8.01 | 3.76 | **5.840** | 5.624 | 4.959 | 6.937 | −0.065 [−0.103, −0.029] | 44.04 |
| **`q4-asym-had-mix`** | Best ~4.4 bpw scalar (`g128 + ple/kv=q8`) | 4.45 | 2.09 | **5.945** | 5.763 | 4.994 | 7.078 | −0.170 [−0.235, −0.108] | 43.67 |
| **`vq2d-mix`** | Best ~4.3 bpw VQ (`g128 + ple/kv=q8`) | 4.28 | 2.01 | **5.949** | 5.778 | 5.036 | 7.034 | −0.175 [−0.251, −0.104] | 43.72 |
| `vq2d` | Best uniform ~4 bpw (`g128`) | 4.07 | 1.91 | **6.089** | 5.950 | 5.174 | 7.145 | −0.315 [−0.391, −0.238] | 43.44 |
| **`vq3d-mix-3p6`** | Best sub-4-bit (`gate/up=vq3d, down/qo=vq2d, ple/kv=q8`) | 3.63 | 1.70 | **6.240** | 6.234 | 5.252 | 7.235 | −0.466 [−0.550, −0.387] | 42.90 |
| `q4` | Current Kidi native (`g128`, bf16 prefill) | 4.25 | 1.99 | **6.389** | 6.189 | 5.226 | 7.751 | −0.614 [−0.702, −0.527] | 42.52 |
| `vq3d-mix-3p2` | 3.2 bpw (`mlp=vq3d, attn=vq2d, ple=q8`) | 3.17 | 1.49 | **6.484** | 6.731 | 5.440 | 7.280 | −0.709 [−0.825, −0.599] | 41.65 |
| `q4-sym-fq` | Current Kidi Q4 everywhere (baseline) | 4.25 | 1.99 | **6.708** | 6.729 | 5.550 | 7.847 | −0.934 [−1.037, −0.834] | 42.17 |

<details>
<summary>All 14 additional ablations (group sizes, integer vs float zero-point, uniform VQ3D/VQ4D)</summary>

| Variant | Policy / Group | bpw | Linear GiB | RMSE% | Macro MX24↓ | cs-de | en-zh | en-ar | Δ vs BF16 [95% CI] | chrF2↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `q4-asym-had-g32` | uniform `g32` | 5.00 | 2.34 | 7.56 | 5.948 | 5.862 | 5.009 | 6.972 | −0.173 [−0.242, −0.102] | 43.60 |
| `q4-asym-mix` | `g128 + ple/kv=q8` (no Hadamard) | 4.45 | 2.09 | 9.55 | 5.978 | 5.829 | 5.059 | 7.045 | −0.203 [−0.271, −0.138] | 43.71 |
| `q4-asym-g32` | uniform `g32` (no Hadamard) | 5.00 | 2.34 | 7.81 | 5.984 | 5.924 | 4.926 | 7.100 | −0.209 [−0.286, −0.138] | 43.63 |
| `vq2d-g32` | uniform `g32` | 4.26 | 2.00 | 8.41 | 6.122 | 6.082 | 5.099 | 7.187 | −0.348 [−0.435, −0.266] | 43.12 |
| `q4-asym-had` | uniform `g128` | 4.25 | 1.99 | 9.42 | 6.145 | 6.025 | 4.958 | 7.452 | −0.370 [−0.460, −0.284] | 43.15 |
| `q4-asym-g64` | uniform `g64` | 4.50 | 2.11 | 9.00 | 6.181 | 6.304 | 5.198 | 7.042 | −0.407 [−0.507, −0.298] | 42.89 |
| `q4-asym-had-g64` | uniform `g64` | 4.50 | 2.11 | 8.59 | 6.201 | 6.027 | 5.139 | 7.436 | −0.426 [−0.507, −0.346] | 43.32 |
| `q4-sym-had` | uniform `g128` | 4.25 | 1.99 | 10.60 | 6.280 | 6.200 | 5.238 | 7.402 | −0.505 [−0.593, −0.423] | 42.89 |
| `q4-asym` | uniform `g128` (BF16 zero) | 4.25 | 1.99 | 10.04 | 6.320 | 6.188 | 5.214 | 7.557 | −0.545 [−0.652, −0.444] | 42.74 |
| `q4-asym-tahoma` | uniform `g128` (int zp) | 4.25 | 1.99 | 10.17 | 6.536 | 6.328 | 5.591 | 7.688 | −0.761 [−0.851, −0.665] | 42.75 |
| `vq4d-mix-3p2` | `gate/up=vq4d, down/qo=vq2d, ple/kv=q8` | 3.22 | 1.51 | 24.69 | 7.188 | 7.586 | 5.760 | 8.218 | −1.413 [−1.536, −1.289] | 40.73 |
| `vq4d-mix-2p6` | `mlp=vq4d, attn=vq2d, ple=q8` | 2.57 | 1.20 | 27.42 | 9.823 | 11.144 | 7.602 | 10.723 | −4.048 [−4.275, −3.820] | 35.94 |
| `vq3d` | uniform `g48` | 2.87 | 1.35 | 20.19 | 18.018 | 19.371 | 14.944 | 19.740 | −12.244 [−12.596, −11.856] | 17.40 |
| `vq4d` | uniform `g64` | 2.14 | 1.00 | 30.97 | 24.932 | 24.905 | 24.912 | 24.979 | −19.157 [−19.379, −18.867] | 3.95 |

</details>

### Summary & Decisions
1. **Use `qat-mobile` whenever available:** matches `bf16` (`5.772` vs `5.775`, CI `[−0.084, +0.088]`) at **3.28 GiB total** (4.15 bpw linear, INT2 embeddings).
2. **If doing data-free PTQ in Kidi, protect `ple + kv` in Q8 (only 5.2% of linear params, +0.20 bpw):** single biggest lever (+0.11 to +0.34 MX24 across every 4-bit method).
3. **Three PTQ operating points to carry forward:**
   - **Q8-equivalent (5.16 bpw):** `q4-asym-had-g32-mix` (`5.834` vs `q8` `5.840`).
   - **4-bit sweet spot (~4.3 bpw):** `vq2d-mix` (`5.949`, 4.28 bpw) or scalar `q4-asym-had-mix` (`5.945`, 4.45 bpw) — both recover >80% of Kidi's current Q4 loss (`6.708 → 5.95`).
   - **Sub-4-bit (3.63 bpw):** `vq3d-mix-3p6` (`6.240`, beats current native `q4` `6.389` at −15% bits).
4. **Drop uniform VQ3D/VQ4D and VQ4D on dense 4B MLPs:** VQ4D lags VQ3D by −0.70 MX24 at the same 3.2 bpw (save VQ4D for MoE experts).
5. **Scalar Q4 detail:** use continuous BF16 zero-point (beats integer `zp` by +0.216 MX24 at the same 4.25 bpw).

---

## Inkling-2-Mini (`5703cc202c34`, 26B looped MoE)
- **Native checkpoint (`17.64 GiB` LLM / `18.18 GiB` total):** 24 MoE layers × 128 experts (`24.46B` expert params): `L0..19` NVFP4 (`4.5 bpw`), `L20..23` MXFP8 (`8.25 bpw`); dense attention (`0.62B`) + `embed`/`unembed` (`0.93B`) in BF16. Looped core `L6..17` runs 3×.
- **Decoding:** system prompt ("Output only the translation...") + `reasoning_effort="none"` + empty-thinking prefill (`--max-active 16`, `max_tokens = min(1024, src_tokens + 64)`).
- **Fake-quant carrier (`fq-mxfp8`):** re-quantized experts encoded to MXFP8 (`KL@10 = 0.030` vs native `checkpoint`, matching `q8`'s `0.021`) so all variants run through Kidi's fused CUDA kernel.
- **Sensitivity finding (`kidi_eval_kl`):** `L20..23` (`tail`, natively MXFP8) accounts for `0.193` KL alone under VQ4D; dense Q4-sym-g32 adds `0.128`.

### Results (10 variants, sorted by Macro MX24↓)

| Variant | Policy (Experts / Dense) | Exp bpw | LLM GiB | Macro MX24↓ | cs-de | en-zh | en-ar | Δ vs `checkpoint` [95% CI] | Δ vs `vq3d-compact` [95% CI] | chrF2↑ |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `q8` | native INT8 experts / BF16 dense | 8.01 | 25.67 | **6.244** | 5.281 | 5.120 | 8.331 | +0.034 [−0.049, +0.120] | +0.954 [+0.715, +1.159] | 42.61 |
| `checkpoint` | native (`L0..19` NVFP4, `L20..23` MXFP8) / BF16 | 5.12 | 17.64 | **6.278** | 5.394 | 5.092 | 8.348 | ref | +0.920 [+0.677, +1.131] | 42.54 |
| **`q4-asym-had-exp`** ★ | all experts `q4-asym-had:128` / BF16 | 4.25 | 15.10 | **6.378** | 5.416 | 5.298 | 8.419 | **−0.100 [−0.217, +0.021]** | +0.821 [+0.608, +0.999] | 42.35 |
| **`vq2d-exp`** ★ | all experts `vq2d:128` / BF16 | 4.08 | 14.62 | **6.407** | 5.452 | 5.292 | 8.476 | −0.129 [−0.226, −0.025] | +0.791 [+0.563, +0.994] | 41.91 |
| **`vq3d-tail2d`** ★ | `L0..19=vq3d, L20..23=vq2d` / `attn=q8, emb=q4a32` | **3.06** | **9.94** | **6.579** | 5.828 | 5.490 | 8.417 | −0.301 [−0.463, −0.148] | **+0.620 [+0.365, +0.848]** | 40.48 |
| `vq3d-exp` | all experts `vq3d:48` / BF16 | 2.85 | 11.12 | **6.655** | 5.745 | 5.526 | 8.694 | −0.377 [−0.519, −0.231] | +0.543 [+0.322, +0.729] | 40.25 |
| **`vq4d-smart`** ★ | `core=vq3d, pre/pretail=vq4d, tail=vq2d` / `attn=q8, emb=q4a32` | **2.82** | **9.26** | **6.681** | 5.628 | 5.606 | 8.809 | −0.404 [−0.552, −0.257] | **+0.517 [+0.280, +0.719]** | 41.00 |
| `vq3d-compact` | native Kidi (`core=vq3d, pre/tail=vq4d` / `dense=q4s32`) | 2.50 | 8.17 | **7.198** | 6.344 | 5.778 | 9.472 | −0.920 [−1.131, −0.677] | base | 38.87 |
| `pi-adapted-vq3dc` | HF `a5b013b2` (same recipe + `pi-adapted` LoRA) | 2.50 | 8.18 | **7.269** | 6.328 | 5.874 | 9.605 | −0.991 [−1.186, −0.759] | −0.071 [−0.185, +0.048] | 38.65 |
| `vq4d-exp` | all experts `vq4d:64` / BF16 | 2.14 | 9.10 | **8.515** | 8.164 | 6.290 | 11.092 | −2.238 [−2.529, −1.964] | −1.317 [−1.654, −1.039] | 34.24 |

### Summary & Decisions (Inkling-2-Mini)
1. **Upgrade `vq3d-compact` (`8.17 GiB`, `7.198`) → `vq4d-smart` (`9.26 GiB`, `6.681`) or `vq3d-tail2d` (`9.94 GiB`, `6.579`):**
   - Simply protecting **`L20..23` (`tail`) in VQ2D** + **`attn` in Q8** + **`embed`/`unembed` in Q4-asym-g32** recovers **56–67%** of `vq3d-compact`'s entire MetricX loss (**+0.517** to **+0.620 MX24**, `p>0 = 1.000`) for +1.1–1.8 GiB.
   - `vq3d-tail2d` (`9.94 GiB`) beats uniform `vq3d-exp` (`11.12 GiB`, `6.655`) while **1.18 GiB smaller**.
   - `vq4d-smart` (`9.26 GiB`) beats uniform `vq4d-exp` (`9.10 GiB`) by **+1.834 [+1.574, +2.109]** at virtually the same footprint.
2. **Near-lossless ~4 bpw re-quantization (`14.6–15.1 GiB`, −2.5 to −3.0 GiB vs native):**
   - `q4-asym-had-exp` (`6.378`, CI vs `checkpoint` spans zero `[−0.217, +0.021]`) and `vq2d-exp` (`6.407`) are statistically tied (`Δ = +0.029 [−0.092, +0.146]`).
3. **MoE vs Dense takeaway:** MoE experts tolerate VQ3D (`6.655`) and even VQ4D (`8.515`) without collapsing, unlike dense 4B Gemma-4 (`18.02` / `24.93`) — *provided* sensitive layers (`L20..23` + dense attention on Inkling-2; `ple + kv` on Gemma-4) stay at higher precision.
