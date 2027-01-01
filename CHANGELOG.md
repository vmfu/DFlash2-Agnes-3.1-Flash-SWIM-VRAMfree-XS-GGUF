# Changelog

## 1.1.0 (2027-01-01)

- Full SWIM procedure on Agnes (imatrix U, sensitivity map, combination): the combination (FFN IQ2_XXS, selectors Q2_K, attention/fc/conv IQ3_XXS; 115.7 MiB = −70.1 % vs the reference) runs −3.9 % vs the reference (0+/11−) — published as a measured candidate, not recommended; XS stays Q2_KX. Importance matrix published.

## 1.0.0 (2027-01-01)

- First drafter release for Agnes-3.1-Flash: the published Qwen4-35B-A3B Agent-Merge layouts (Q2_KX = SWIM-XS, IQ4_NL = reference) with the five tap indices remapped to the looped trunk; tensors untouched.
- Evidence that Agnes 3.1 Flash is Qwen4-35B-A3B with layers 16–19 repeated three times (F32 fingerprints cos 1.0000; n-gram table byte-identical).
- SWIM stop-rule on this target: XS vs reference, 12 materials, agents, lossless; tap variants; speed vs trunk by mode; `remap_taps.py` for any other Qwen4-35B-A3B drafter.
