# Business Requirements — Face Anti-Spoofing & Liveness

## 1. Problem Statement
Identity verification flows that rely solely on a face matcher are vulnerable to **presentation attacks**: a printed photo, a phone screen replay, or a 3D silicone mask can each defeat naive recognition. For Dubai HR self-service (smart-pass kiosks, leave-approval portals) and fintech KYC, the cost of a false-acceptance is high — yet the cost of a false-rejection is also high (frustrated employees, abandoned KYC sessions). We need a calibrated **Presentation Attack Detection (PAD)** model that scores each captured face crop in under 100 ms on commodity CPU and returns `{is_live, confidence, spoofing_type}`.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Security / IAM team | Block spoof attempts | APCER ≤ 1% at chosen operating point |
| HR Service-Desk lead | Smooth employee experience | BPCER (false reject) ≤ 8% at the same point |
| Compliance / Risk | ISO/IEC 30107-3 alignment | Per-attack-type metrics reported |
| Privacy / DPO | UAE PDPL adherence | No raw face images persisted; on-device or in-memory only |
| Engineering | Cheap deploy | CPU-only, < 100 ms p95 latency, < 50 MB model |

## 3. Business Objectives
1. Detect **printed-photo / screen-replay / silicone-mask** attacks on a typical office-camera capture.
2. Hold **APCER ≤ 1%** while keeping **BPCER ≤ 8%** at the operating threshold.
3. Return **per-attack-type confidence** (so a downstream system can route screen-replay differently from a 3D-mask attempt).
4. **Per-image latency p95 < 100 ms** on a single commodity CPU core.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| ROC-AUC | Live vs spoof | ≥ 0.88 (notebook), 0.96 (production) | 0.71 |
| EER | Equal Error Rate | ≤ 0.18 (notebook), 0.07 (production) | 0.32 |
| BPCER @ APCER=1% | False reject at 1% false accept | ≤ 0.27 (notebook), 0.09 (production) | 0.55 |
| Per-attack recall | recall of `print` / `screen` / `mask` | ≥ 0.85 each (production) | – |
| Latency p95 (CPU) | per-image scoring | ≤ 100 ms | – |

## 5. Scope
**In scope:** still-image PAD on cropped face regions ≥ 96×96 pixels; the four-class spoof taxonomy `none|print|screen|mask`; calibrated probability output.
**Out of scope:** face matching itself (handled by a downstream face-recognition module); deep-fake video detection; on-camera live-stream multi-frame fusion (covered in a separate project).

## 6. Constraints & Assumptions
- **Privacy:** the API never stores the input image. The `/check` endpoint is stateless.
- **Compute:** CPU-only, single container, no GPU.
- **Compliance:** report metrics per **ISO/IEC 30107-3** taxonomy (BPCER, APCER, ACER).
- **Threshold setting:** tuned on a held-out validation set; documented in the model card.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Domain shift (new phone screens / new mask vendors) | High | High | Quarterly retrain trigger; per-attack-type drift monitor |
| Demographic bias (skin-tone, age) | Medium | High | Subgroup BPCER audit; documented in `docs/04_evaluation.md` |
| Adversarial perturbation | Medium | Medium | Confidence-margin check; rate-limiting; out-of-distribution flag |
| Mis-cropping (face not centered) | High | Medium | Pre-processing landmark check before scoring |

## 8. Timeline
- **Week 1** — synthetic generator + manifest + EDA
- **Week 2** — HOG + LBP + sklearn fallback baseline
- **Week 3** — calibration + threshold tuning + per-attack metrics
- **Week 4** — API + UI + model card; production-track methodology written
