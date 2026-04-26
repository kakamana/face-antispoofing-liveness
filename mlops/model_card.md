# Model Card — Face Anti-Spoofing & Liveness

## Intended use
Score a single cropped-face image and return `{is_live, confidence, spoofing_type}` for use in KYC re-verification, smart-pass kiosks, and HR self-service portals. **Decision-aid only** — never a sole basis for granting or denying access.

## Training data
- **Notebook fallback (this repo):** ≥ 10,000 procedurally-generated 96×96 PNGs from `src/liveness_detect/data.py`. Four-class label: `none, print, screen, mask`. See `data/data_card.md`.
- **Production (documented, not shipped):** CASIA-FASD + Replay-Attack + OULU-NPU + CelebA-Spoof per their respective EULAs.

## Model family
- Notebook: HOG + LBP-style texture stats + GLCM + colour summaries → calibrated logistic regression (binary `is_live` head + multinomial `spoofing_type` head).
- Production: monocular depth (MiDaS small, ONNX) + remote-PPG (rPPG) on a short capture window + late fusion.

## Metrics (held-out test, to be filled)
| Metric | Target (notebook) | Target (production) |
|--------|-------------------|---------------------|
| ROC-AUC | ≥ 0.88 | ≥ 0.96 |
| EER | ≤ 0.18 | ≤ 0.07 |
| BPCER@APCER=1% | ≤ 0.27 | ≤ 0.09 |
| ACER (operating point) | ≤ 0.14 | ≤ 0.05 |
| Per-tone BPCER gap | ≤ 5 pts | ≤ 5 pts |
| Latency p95 (CPU) | ≤ 50 ms | ≤ 100 ms |

## Limitations
- Notebook fallback is trained on a synthetic abstraction; cross-dataset generalisation requires the production track on a real PAD corpus.
- No video / multi-frame fusion in the API today (the rPPG production track requires a 3-second capture window).
- Adversarial robustness is not tested — assume a non-adaptive attacker.
- `tone_bucket` is a proxy, not a demographic ground-truth label.

## Ethical considerations
- API never persists input images (stateless `/check`).
- Confidence and disclaimer returned with every response.
- Per-attack-type and per-tone BPCER published in the model card; release blocked if subgroup BPCER gap > 5 pts.
- ISO/IEC 30107-3 metric vocabulary used throughout.

## Retraining
- Quarterly cadence; trigger if APCER drift > 30% relative on the production drift-monitor.

## Ownership
- On-call DS: Asad
- Runbook: `mlops/runbook.md`
