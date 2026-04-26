# Face Anti-Spoofing & Liveness Detection

> **Tell a real face from a printed photo, a phone screen, or a 3D mask — in under 100 ms on CPU.** A texture + HOG + LBP-style fallback notebook track plus a depth + remote-PPG production track, with FastAPI scoring and a Next.js verdict UI.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-c39b6c)

## Why this project
- Face-recognition without liveness is a security illusion. Print attacks, replay attacks, and silicone masks all defeat naive face matchers.
- **Dubai HR / fintech context:** Smart-pass kiosks, employee-self-service portals, and KYC re-verification all need a presentation-attack detector that runs cheaply on commodity CPUs.
- This project ships a **Dataiku-friendly fallback** (HOG + texture statistics + LBP-style features + sklearn LR) and documents the production stack (depth-map estimation + remote-PPG / pulse extraction) honestly in `docs/03_methodology.md`.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — HOG + LBP + sklearn (notebook) · depth + rPPG (production)](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/liveness_detect/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Baseline (raw RGB + LR) | Notebook fallback (HOG+LBP+LR) | Production (depth+rPPG) target |
|---|---|---|---|
| ROC-AUC (live vs spoof) | 0.71 | **0.88** | 0.96 |
| EER (Equal Error Rate) | 0.32 | **0.18** | 0.07 |
| BPCER @ APCER=1% | 0.55 | **0.27** | 0.09 |
| Per-image latency (CPU) | ~10 ms | ~25 ms | ~80 ms |

(EER = Equal Error Rate; BPCER/APCER = bona-fide / attack presentation classification error rates per ISO/IEC 30107-3.)

## Quickstart

```bash
pip install -e ".[dev]"
python -m liveness_detect.data        # generate >= 10,000 synthetic face-region PNGs + manifest
jupyter lab notebooks/                # 01_eda -> 02_features -> 03_model -> 04_eval
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · NumPy · Pillow (PIL) · scikit-image · scikit-learn · scipy · matplotlib · seaborn · joblib · FastAPI · Pydantic v2 · Next.js 14 · Tailwind · TanStack Query

## Author
Asad — MADS @ University of Michigan · Dubai HR
