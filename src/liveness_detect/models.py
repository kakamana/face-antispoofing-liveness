"""Train + save the HOG+LBP+GLCM+colour -> sklearn LR liveness model.

Two heads:
    - binary `is_live` head: calibrated logistic regression
    - 4-class `spoofing_type` head: multinomial logistic regression

Run as:
    python -m liveness_detect.models
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import generate_synthetic_dataset, load_image, load_manifest
from .features import build_feature_matrix, build_feature_matrix_multiclass

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_binary_head(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Pipeline:
    """Calibrated logistic regression on the binary `is_live` target."""
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("lr", CalibratedClassifierCV(
                estimator=LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                ),
                method="isotonic",
                cv=3,
            )),
        ]
    )
    pipe.fit(X, y)
    return pipe


def train_multiclass_head(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Pipeline:
    """Multinomial LR on the 4-class spoofing-type target."""
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("lr", LogisticRegression(
                C=1.0,
                max_iter=2000,
                solver="lbfgs",
                multi_class="multinomial",
                random_state=seed,
            )),
        ]
    )
    pipe.fit(X, y)
    return pipe


def evaluate_binary(model: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return dict(
        roc_auc=float(roc_auc_score(y_test, proba)),
        accuracy=float((pred == y_test).mean()),
        n=int(len(y_test)),
    )


def equal_error_rate(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Sweep thresholds to find APCER = BPCER (EER). Returns (eer, threshold)."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best = (1.0, 0.5)
    for t in thresholds:
        pred = (y_score >= t).astype(int)
        # APCER = fraction of attacks (y=0) classified as live (pred=1)
        attacks = y_true == 0
        bona = y_true == 1
        if attacks.sum() == 0 or bona.sum() == 0:
            continue
        apcer = float(((pred == 1) & attacks).sum() / attacks.sum())
        # BPCER = fraction of bona-fide (y=1) classified as attack (pred=0)
        bpcer = float(((pred == 0) & bona).sum() / bona.sum())
        diff = abs(apcer - bpcer)
        if diff < best[0]:
            best = (diff, float(t))
    # Recompute APCER + BPCER at best threshold and average
    t = best[1]
    pred = (y_score >= t).astype(int)
    attacks = y_true == 0
    bona = y_true == 1
    apcer = float(((pred == 1) & attacks).sum() / max(attacks.sum(), 1))
    bpcer = float(((pred == 0) & bona).sum() / max(bona.sum(), 1))
    return (apcer + bpcer) / 2, t


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def train_full_pipeline(seed: int = 42) -> dict:
    """End-to-end: ensure data exists, build features, train both heads, save."""
    try:
        manifest = load_manifest()
    except FileNotFoundError:
        manifest = generate_synthetic_dataset()

    X, y_bin = build_feature_matrix(manifest, load_image)
    _, y_multi = build_feature_matrix_multiclass(manifest, load_image)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y_bin, test_size=0.2, stratify=y_bin, random_state=seed
    )
    binary = train_binary_head(Xtr, ytr, seed=seed)
    metrics_bin = evaluate_binary(binary, Xte, yte)

    multi = train_multiclass_head(X, y_multi, seed=seed)

    save(binary, "liveness_lr.pkl")
    save(multi, "spoofing_type_lr.pkl")
    return dict(binary_test=metrics_bin, model_dir=str(MODEL_DIR))


def train_production_pipeline():
    """Stub for the production track (depth + rPPG) — see docs/03_methodology.md.

    Intentionally left as a stub: the production stack requires GPU + a real PAD corpus
    (CASIA / Replay-Attack / OULU-NPU / CelebA-Spoof) under their respective EULAs.
    """
    raise NotImplementedError(
        "Production track (depth + rPPG) is documented in docs/03_methodology.md "
        "but not implemented in this repo. Use train_full_pipeline() for the "
        "Dataiku-friendly notebook fallback."
    )


if __name__ == "__main__":
    out = train_full_pipeline()
    print("trained binary head + multi-class spoofing-type head")
    for k, v in out.items():
        print(f"  {k}: {v}")
