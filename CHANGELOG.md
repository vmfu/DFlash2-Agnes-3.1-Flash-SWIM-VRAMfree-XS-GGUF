# Changelog

## 1.0.0 (2027-01-01)

- First drafter release for Agnes-3.1-Flash: the published Qwen4-35B-A3B Agent-Merge layouts (Q2_KX = SWIM-XS, IQ4_NL = reference) with the five tap indices remapped to the looped trunk; tensors untouched.
- Evidence that Agnes 3.1 Flash is Qwen4-35B-A3B with layers 16–19 repeated three times (F32 fingerprints cos 1.0000; n-gram table byte-identical).
- SWIM stop-rule on this target: XS vs reference, 12 materials, agents, lossless; tap variants; speed vs trunk by mode; `remap_taps.py` for any other Qwen4-35B-A3B drafter.
