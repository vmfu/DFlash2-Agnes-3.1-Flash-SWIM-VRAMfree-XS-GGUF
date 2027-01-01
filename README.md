---
license: apache-2.0
base_model: Agnes-AI/Agnes-3.1-Flash
base_model_relation: drafter
pipeline_tag: text-generation
library_name: gguf
tags: [speculative-decoding, dflash2, drafter, draft-model, agnes-3.1-flash, qwen4, llama.cpp, swim, vramfree, gguf]
---

# DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF — −60.2 % drafter VRAM at parity (SWIM-XS), ×2.2 on code
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://huggingface.co/ARRANCORE/DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF/blob/main/LICENSE)
[![llama.cpp](https://img.shields.io/badge/runtime-llama.cpp%20%2B%20forks-green)](https://github.com/ggml-org/llama.cpp)
[![GGUF](https://img.shields.io/badge/format-GGUF-lightgrey)](https://huggingface.co/docs/hub/gguf)
[![Target](https://img.shields.io/badge/target-Agnes%203.1%20Flash-orange)](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash)
[![Code](https://img.shields.io/badge/build%20code-GitHub-black)](https://github.com/vmfu/DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF)
[![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FARRANCORE%2FDFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF&query=%24.downloads&label=downloads&color=yellow)](https://huggingface.co/ARRANCORE/DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF?tab=downloads)

<img src="cover.png" alt="Cover slide: −60.2 % drafter VRAM at parity (SWIM-XS), x2.21 on code, Agnes = Qwen4-35B-A3B with layers 16–19 repeated, quick-start command" width="100%">

The Qwen4-35B-A3B DFlash2 drafter ("Agent-Merge") for `Agnes-AI/Agnes-3.1-Flash`, measured on this target by the FreeVRAM SWIM method: **154 MiB instead of 387 (−60.2 %)** at strict parity with the reference layout (12 paired materials: Δτ −2.1 %, 3+/8−; agent tool-call trajectories +1.31 %; lossless identical to the reference) — ≈ 10k f16 context tokens on this target. And it is the **first drafter that works on Agnes at all**: Agnes 3.1 Flash **is Qwen4-35B-A3B with layers 16–19 repeated three times** (every copied router and SSM tensor identical, cos 1.0000; the n-gram table is byte-identical), so the Qwen4-35B-A3B drafter transfers — **once its five tap indices point at the original layers**: `[20, 24, 28, 32, 36]` → `[20, 32, 36, 40, 44]`. Stock indices leave it blind (τ 1.60 on code); remapped, **×2.21 en-code / ×1.55 ml-code, prose at parity** (greedy, 2 restarts × 4 materials, RTX 4070 Ti SUPER, MicroPlus trunk).

## Quick start

llama.cpp with `qwen4exp` + `--ple` (b12973+; we used a build with the `attn_mix` tap). Trunk = any Agnes-3.1-Flash GGUF (shard 1) + the n-gram table (the Qwen4-35B-A3B table, `--ple`):

```bash
llama-server -m Agnes-3.1-Flash-...-00001-of-00002.gguf --ple Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf \
  --override-tensor per_layer_token_embd=CPU -ngl 99 -fa on -c 32768 -ub 256 \
  --model-draft DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF.gguf --spec-type draft-dflash2 --spec-draft-n-max 5 --spec-draft-p-min 0 --n-gpu-layers-draft 99 \
  --spec-draft-feature-source attn_mix --temp 1.0 --min-p 0.1 --alias agnes
```

Have another Qwen4-35B-A3B drafter? Remap it in one line: `python remap_taps.py <draft>.gguf` (sets `dflash.target_layers = [20, 32, 36, 40, 44]`, tensors untouched).

*If the card saves you VRAM or speeds up your Agnes, tap ♥ on the Hub.*

## Pick a card

| Card | Draft VRAM, MiB | saved vs reference | τ, 12 materials (greedy) |
|---|---:|---:|---:|
| ★ DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF.gguf — Q2_KX layout | 154.1 | −60.2 % | 3.44 (−2.1 % vs reference, parity) |
| reference — IQ4_NL layout (the published Agent-Merge recommendation) | 387.3 | — | 3.50 |
| same drafter, stock Qwen4 taps (control, not released) | — | — | 1.42 |
| candidate — FFN IQ2_XXS (imatrix), selectors Q2_K, attention/fc/conv IQ3_XXS (imatrix) | 115.7 | −70.1 % | 3.37 (−3.9 % vs reference, 0+/11− — **not at parity**; −1.8 % vs XS) |

Both files are the published Agent-Merge cards with `dflash.target_layers` remapped; every tensor byte is the original. τ = accepted tokens per verification round incl. the bonus token; greedy, n_max 5, thinking off, 12 materials × 1 restart (greedy τ is deterministic).

![Speed-up vs trunk](diagrams/speed.svg)

## Why it works

![Layer map: Qwen4-35B-A3B → Agnes 3.1 Flash](diagrams/taps.svg)

- **Agnes 3.1 Flash = Qwen4-35B-A3B, layers 16–19 looped ×3.** Same architecture key-for-key (`qwen4_moe_text`), same tokenizer (248 320), the same n-gram table byte for byte, and layer weights that match the original to cos 1.0000 — Agnes L20–27 are copies of Qwen L16–19, Agnes L28–47 are Qwen L20–39.
- **A drafter reads five layers by index.** The Qwen4-35B-A3B drafters tap layers `[20, 24, 28, 32, 36]`; on a 48-layer trunk those indices land two copies too early and the draft sees states it was not trained on. Mapping each tap to the layer it was trained on — `[20, 32, 36, 40, 44]` — restores it. No retraining.
- **MiB = context.** The Q2_KX layout returns 233 MiB of drafter VRAM at parity (10k f16 tokens here); the layouts themselves come from the Agent-Merge release and were measured, not re-derived, on this target.
- **Profile.** The trunk runs 98 t/s; a verification round costs about 2.0 trunk steps, so the draft pays above τ ≈ 2.0 — code clears it, prose does not.

## What we measured (and what we did not)

Materials: `ml-code` / `ml-prose` are multilingual (non-English) prompts, languages not named; `en-code` / `en-prose` are English prompts; `-2` = the second prompt of that kind.

| mode | en-code | ml-code | en-prose | ml-prose |
|---|---:|---:|---:|---:|
| greedy, ×trunk | ×2.21 (215/98 t/s, τ 4.69) | ×1.55 (151/98 t/s, τ 3.24) | ×1.08 (106/97 t/s, τ 2.07) | ×0.85 (83/97 t/s, τ 1.54) |
| T 1.0 contract, ×trunk | ×2.12 (207/98 t/s, τ 4.65) | ×1.49 (144/97 t/s, τ 2.90) | ×1.08 (105/97 t/s, τ 2.02) | ×0.86 (84/97 t/s, τ 1.55) |

- Reference card (IQ4_NL) on the same cells, greedy: 221 t/s on en-code (×2.26), τ 4.87.
- Tap variants (IQ4_NL, greedy, 4 materials, τ en-code / ml-code / prose): stock `[20, 24, 28, 32, 36]` → 1.60 / 1.34 / 1.18; proportional `[24, 29, 34, 38, 43]` → 3.56 / 2.58 / 1.56; **exact `[20, 32, 36, 40, 44]` → 4.69 / 3.24 / 1.81**; exact with the first tap on the third copy → 4.64 / 3.26 / 1.81.
- **SWIM map on this target** (base = XS Q2_KX, one group lowered at a time, 12 materials, Δτ vs XS): FFN IQ2_XXS (imatrix) −1.8 % (2+/10−); FFN IQ2_XS (imatrix) −1.2 % (4+/7−); selectors Q2_K −1.4 % (2+/7−); attention IQ3_XXS (imatrix) −0.2 % (7+/5−); fc IQ3_XXS (imatrix) 0.3 % (7+/4−); conv IQ3_XXS (imatrix) −0.1 % (5+/6−) — parity each.
- **Combination** (all of the above: 115.7 MiB = −24.9 % vs XS, −70.1 % vs the reference): −1.8 % vs XS (3+/7−) but **−3.9 % vs the reference (0+/11−) — outside the 3 % band with a one-sign trend**, so it is published as a measured candidate, not recommended; XS stays Q2_KX.
- **SWIM stop-rule on this target:** XS vs reference over 12 materials: Δτ −2.1 % (3+/8−), decode −0.5 % (6+/6−) — parity; agents (tool calls, greedy, once): τ 4.282 vs 4.227 (+1.31 %); lossless (greedy, draft + target vs target alone): 5 near-ties, 1 early divergence for both cards, with identical prefix lengths — the engine's on a quantized target, not the card's. Level: 60.2 % ≥ 40 % → **XS**.
- Fine print: the XS layout runs 2.1 % below the reference on these materials with a 3+/8− split — inside the 3 % band with signs on both sides; take the reference if you want that margin back (+233 MiB).
- Not measured: a non-abliterated trunk tier (we used IsValorum MicroPlus V3 Abliterated), thinking-on long sessions, other GPUs; the sensitivity-map and imatrix steps of SWIM were not re-run on Agnes — the two layouts are inherited from the Agent-Merge release and only their parity was measured here.

<details><summary>Methodology and evidence</summary>

**Layer fingerprints** (F32 tensors, IsValorum MicroPlus vs our Qwen4-35B-A3B IQ2_S trunk): routers `ffn_gate_inp` — Agnes L0–19 ↔ Qwen L0–19 cos ≥ 0.9968; Agnes L16 = L20 = L24, L17 = L21 = L25 (cos 1.00000); L28 → Qwen L20 1.0000. SSM tensors (`ssm_a`, `dt_bias`, `conv1d`, shexp router) agree: cos 1.0000 on every checked pair. Routers differ from Qwen by ≤ 0.3 % (abliteration/tuning); the copies are exact.

**Loop copies are interchangeable for the drafter:** the first tap read from the 1st, 2nd or 3rd copy of Qwen layer 19 (Agnes L19 / L23 / L27) gives τ 4.69 / 4.69 / 4.64 on the en-code cell (noise); shifting all taps by one loop (+8) is impossible — index 48 = n_layer has no layer-input tensor.
**Importance matrix (SWIM):** `U.dat` — 48 tensors, 317969 accumulations, sha `c7cfea1c3073807b…`; published as `DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-imatrix-onpolicy.dat`; collected on-policy by the XS card on this lane (24 profile requests + two 12.8k-token contexts, thinking off), engine b13005-imatrix2 with `LLAMA_Q4EXP_TAP=mixed` (autosave `LLAMA_IMATRIX_SAVE_EVERY`); cards quantized with `llama-quantize --pure --tensor-type` from the BF16 source with the remapped taps.
**Lane:** trunk `…MicroPlus-V3-Abliterated-00001-of-00002.gguf` (sha `97edee7201119afa…`), n-gram table `Qwen4-35B-A3B-UD-IQ4_NL` (sha `419b93856e79a6f2…`, byte-identical to IsValorum's `ngram/…-IQ4_NL`), engine `patched` (b13724 line, attn_mix tap), `-ub 256`, ctx 32k, q4_0 KV, min_p 0.1, thinking off, 400 tokens per cell; speed 4 materials × 2 restarts, τ 12 materials × 1 restart (greedy τ is deterministic).

</details>

## Files and SHA-256

| file | bytes | SHA-256 |
|---|---:|---|
| DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF.gguf | 172,541,984 | `767d3e36707a2cc989414e0499d8ae4ed8dde1cf45194f3516d0d64f630de58e` |
| DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-reference-GGUF.gguf | 417,116,192 | `48811be4f0e9fb665d5bde748afc39346e18656791d94e91eb7210b981a85bbb` |
| DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-candidate-combo-GGUF.gguf | 132,228,704 | `f5e5c88c4cd56b06823647e3c7cd735722275e0a8117088eaea8bd1ad3c77e54` |

Source: the published Agent-Merge cards (`ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge`, Q2_KX sha `18db7074ff30abf8…`, IQ4_NL sha `96ba1d58a15300b1…`) with `dflash.target_layers` changed by `remap_taps.py` (reproduces both files byte for byte). Code, measurements: [github.com/vmfu/DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF](https://github.com/vmfu/DFlash2-Agnes-3.1-Flash-SWIM-VRAMfree-XS-GGUF).

## License

Apache-2.0 (LICENSE). The drafter is a training-free TIES merge of three Apache-2.0 DFlash2 drafts for Qwen4-35B-A3B (RadixArk, incoai, ISTA — see NOTICE.txt); target: Agnes-AI (Apache-2.0). Tap remap, measurements, text: ARRANCORE.
