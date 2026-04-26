# Data Sources — Face Anti-Spoofing & Liveness

## Synthetic primary

| # | Source | Description | License |
|---|--------|-------------|---------|
| 1 | `src/liveness_detect/data.py` | ≥ 10,000 procedurally-generated 96×96 face-region PNGs with 4-class label | MIT (this repo) |

## Public benchmarks (for production-track validation)

| Source | URL | Use | License |
|--------|-----|-----|---------|
| CASIA-FASD | https://csis.gmu.edu/yhchen/casia-fasd/ | Cross-dataset eval | Research |
| Replay-Attack (Idiap) | https://www.idiap.ch/dataset/replayattack | Cross-dataset eval | Research |
| OULU-NPU | https://sites.google.com/site/oulunpudatabase/ | 4-protocol generalisation | Research |
| CelebA-Spoof | https://github.com/Davidzhangyuanhan/CelebA-Spoof | Large-scale w/ attributes | Research |
| MSU-MFSD | https://sites.google.com/site/huhanhomepage/datasetcode | Multi-spoof | Research |

## Standards

| Source | URL | Use |
|--------|-----|-----|
| ISO/IEC 30107-3:2017 | https://www.iso.org/standard/67381.html | Metric taxonomy (BPCER / APCER / ACER) |

## How to reproduce locally

```bash
# Notebook track (Dataiku-friendly, no external download)
python -m liveness_detect.data

# Production track (separate, requires GPU + dataset EULA acceptance)
# See src/liveness_detect/models.py::train_production_pipeline for the stub.
```

## Attribution
If you publish results using this pipeline, cite:
- ISO/IEC 30107-3:2017
- The relevant public benchmark you evaluated on (CASIA-FASD / Replay-Attack / OULU-NPU / CelebA-Spoof).
