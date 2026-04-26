# Feasibility Study — Face Anti-Spoofing & Liveness

## 1. Data feasibility

### Public benchmarks (production-track validation)
- **CASIA-FASD** — 600 video clips, 50 subjects, three attack types (warped photo, cut-photo, video). https://csis.gmu.edu/yhchen/casia-fasd/
- **Replay-Attack (Idiap)** — 1,200 videos, 50 subjects, print/mobile/HD attacks. https://www.idiap.ch/dataset/replayattack
- **OULU-NPU** — 4,950 videos across 6 phones and 4 protocols. https://sites.google.com/site/oulunpudatabase/
- **CelebA-Spoof** — 625k images with rich attribute annotations. https://github.com/Davidzhangyuanhan/CelebA-Spoof
- **MSU-MFSD / SiW-M** — multi-spoof generalization benchmarks.

### Synthetic fallback (this repo, notebook track)
- `src/liveness_detect/data.py::generate_synthetic_dataset` produces ≥ 10,000 96×96 PNGs of "face-region" abstractions with controlled label rules:
  - **Live** = warm-tone gradient base + Perlin-like high-frequency micro-texture (mimicking skin pores / specular noise) + slight asymmetric shading.
  - **Print** = same base, then quantized to 6-bit per channel + low-pass blur (mimicking ink dot-gain + paper diffusion).
  - **Screen** = base + horizontal moiré stripes (mimicking display sub-pixel aliasing) + slight cyan tint (cool LED panel cast).
  - **Mask** = uniformly tinted base (no micro-texture) + slight global colour-cast shift.
- Manifest CSV: `image_path, is_live, spoofing_type ∈ {none, print, screen, mask}`.
- Reproducible via `seed=42`.

This synthetic protocol is openly documented in `data/data_card.md` and `docs/03_methodology.md` so that **anyone running the notebook in Dataiku DSS can reproduce the metrics in `docs/04_evaluation.md`** without needing GPU access or signing the public-dataset EULAs.

## 2. Technical feasibility
- **Algorithmic shortlist (notebook fallback)**
  - HOG (Histogram of Oriented Gradients) global descriptor (skimage.feature.hog).
  - Texture statistics: scipy-based LBP-style local binary patterns + Gray-Level Co-occurrence Matrix (GLCM) contrast / homogeneity.
  - Colour-channel summaries (mean / std per HSV channel; ratio R/B for tint detection).
  - Classifier: scikit-learn `LogisticRegression` (calibrated) for the binary `is_live` head, multinomial LR for the 4-class spoofing-type head.
- **Algorithmic shortlist (production)**
  - Monocular depth estimation (MiDaS small, ONNX Runtime CPU) → if depth variance is below threshold the input is likely flat (print / screen).
  - Remote-PPG (rPPG) on a short capture window (~3 s) → live faces show a periodic green-channel modulation in the 0.7–4 Hz band; flat surfaces do not.
  - Late-fusion classifier on the two heads.
- **Compute:** training the fallback < 2 minutes single CPU; inference 25 ms per image. The production stack remains CPU-friendly via ONNX Runtime + small models.
- **Serving:** FastAPI + base64 image upload + joblib model.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container | ~$8 |
| Storage (model artifacts) | ~$1 |
| **Total** | **~$9 / mo** |

**Value:** a single avoided fraudulent KYC pass-through can amount to thousands of dirhams in chargebacks; a single avoided wrong-person check-in at a smart-pass kiosk is a real safety win.

## 4. Operational feasibility
- **Retraining:** quarterly; trigger if APCER drift > 30% relative on the production drift-monitor.
- **Monitoring:** per-attack-type confidence distributions; OOD detection via confidence margin.
- **Human-in-the-loop:** any below-threshold confidence falls back to a one-time-passcode flow.

## 5. Ethical / legal feasibility
- **Privacy:** input images are processed in-memory only and never persisted. UAE PDPL + EU GDPR compatible.
- **Bias:** subgroup BPCER reported across skin-tone proxy bins (synthetic palette buckets in the notebook track; documented carefully as a *proxy* — see `docs/04_evaluation.md` §4).
- **Transparency:** model card publishes per-attack-type metrics and known failure modes (e.g. very dim lighting; eyeglass glare).
- **Standards:** metrics reported in **ISO/IEC 30107-3** taxonomy (BPCER, APCER, ACER).

## 6. Recommendation
**Go.** The notebook fallback is reproducible without GPU, the production stack is documented honestly with named open-source components, the privacy posture is conservative (no image retention), and bias is evaluated explicitly rather than hand-waved.
