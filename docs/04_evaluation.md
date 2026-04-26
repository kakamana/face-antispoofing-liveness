# Evaluation Plan — Face Anti-Spoofing & Liveness

## 1. Held-out test set
Final evaluation on a 20% stratified test split (stratified on `spoofing_type` to keep all four classes balanced). The split is fixed via `random_state=42`.

## 2. Primary scorecard
| Model | ROC-AUC | EER | BPCER@APCER=1% | ACER | Latency p95 |
|-------|---------|-----|----------------|------|-------------|
| Raw-RGB + LR (baseline) | – | – | – | – | – |
| HOG + LBP + LR (notebook fallback) | – | – | – | – | – |
| Depth + rPPG fusion (production target) | – | – | – | – | – |

(Filled in by `04_eval.ipynb`.)

## 3. Calibration
- Reliability diagram on the binary `is_live` head.
- Brier score and Expected Calibration Error (ECE).
- Threshold sweep: APCER and BPCER vs τ — with the operating point marked.

## 4. Subgroup audit (proxy for skin-tone fairness)
The synthetic generator buckets faces into 5 base-tone bands by HSV value. We report **BPCER per tone band** as a proxy for demographic-fairness analysis. This is **explicitly a proxy**, not a substitute for a real demographic audit — to be redone on CelebA-Spoof's protected attributes for the production release. The fairness gate:

> **max BPCER gap across tone bands ≤ 5 percentage points** before release.

## 5. Slice analysis
- By `spoofing_type` (per-class recall, per-class confusion).
- By image-noise level (synthetic noise injection at 0.0 / 0.05 / 0.10).
- By low-light vs normal-light tone bucket.

## 6. Error analysis
- Confusion matrix at the operating threshold (APCER=1%).
- Five worst false-accepts (attacks scored as live) — what feature was dominant?
- Five worst false-rejects (live scored as attack) — usually low-light or extreme tone.

## 7. Robustness
- Inject Gaussian noise σ ∈ {0.02, 0.05, 0.10} → ROC-AUC decay curve.
- JPEG re-encode at quality 50 → ROC-AUC decay.
- Mild geometric perturbation (±5° rotation) → ROC-AUC decay.

## 8. ISO/IEC 30107-3 reporting
- BPCER, APCER per attack type.
- ACER = (APCER + BPCER) / 2 at the operating threshold.
- A short table mapping each PAI (Presentation Attack Instrument) class — print, screen, mask — to a one-line risk description.

## 9. Deployment readiness checklist
- [ ] ROC-AUC ≥ 0.88 on held-out test (notebook fallback)
- [ ] APCER ≤ 1% at chosen operating point
- [ ] BPCER ≤ 27% at that point (notebook fallback) / ≤ 9% (production target)
- [ ] Per-tone BPCER gap ≤ 5 pts
- [ ] /check API returns is_live + confidence + spoofing_type + decision-aid disclaimer
- [ ] Model card published with ISO/IEC 30107-3 metrics
- [ ] No image persistence in API (verified by integration test)
