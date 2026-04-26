# Data Card — Face Anti-Spoofing & Liveness

## Dataset composition

| Layer | Source | Volume | Purpose |
|-------|--------|--------|---------|
| Synthetic (this repo) | `src/liveness_detect/data.py::generate_synthetic_dataset` | ≥ 10,000 PNGs (96×96) + manifest CSV | Reproducible Dataiku-friendly notebook track |
| Public benchmark (production validation) | CASIA-FASD, Replay-Attack, OULU-NPU, CelebA-Spoof | varies | Cross-dataset generalisation (production track only) |

## Synthetic generator — label rules

| Label | Rule |
|-------|------|
| `is_live=1, spoofing_type="none"` | Warm-tone gradient base + Perlin-like high-freq texture + slight asymmetric shading |
| `is_live=0, spoofing_type="print"` | Same base, then quantised to 6-bit per channel + light Gaussian blur (paper diffusion) |
| `is_live=0, spoofing_type="screen"` | Base + horizontal moiré stripes + cool cyan tint (LED panel cast) |
| `is_live=0, spoofing_type="mask"` | Uniformly-tinted base (no micro-texture) + global colour-cast shift |

Approximate class mix: 50% live, 50% spoof — within the spoof slice the three attack types are equally-weighted (~16.7% each of the full set).

## Manifest schema

| Column | Type | Description |
|--------|------|-------------|
| `image_path` | string | relative path under `data/processed/images/<class>/` |
| `is_live` | int (0/1) | binary liveness label |
| `spoofing_type` | string | one of `none, print, screen, mask` |
| `tone_bucket` | int (0–4) | base-tone HSV bucket — proxy for skin-tone fairness audit |
| `noise_level` | float | injected noise σ ∈ {0.0, 0.02, 0.05, 0.10} |
| `seed` | int | per-image RNG seed for full reproducibility |

## Known biases / limitations
- The synthetic generator is **not photographic** — it is a controlled abstraction with a known label rule. It is excellent for didactic demonstration of the HOG+LBP+LR pipeline; it is **not** a substitute for benchmarking on a real PAD corpus.
- The `tone_bucket` field is an HSV-value bucket and is a **proxy** for skin-tone fairness analysis; treat the resulting subgroup metrics as illustrative, not as a real demographic audit.
- No PII. No actual face images.

## PII
**None.** Every image is procedurally generated. There are no identifiable persons.

## Splits
- Train 60% · val 20% · test 20%
- Stratified on `spoofing_type` × `tone_bucket` to keep subgroups balanced across folds.

## Reproducing
```bash
python -m liveness_detect.data
```
Deterministic at `seed=42`. Output: `data/processed/images/<class>/*.png` plus `data/processed/manifest.csv`.

## Licensing
- Synthetic data — MIT (this repo).
- Public datasets cited above are subject to their respective EULAs and are NOT shipped in this repo.
