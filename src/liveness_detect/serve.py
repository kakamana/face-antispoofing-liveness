"""Inference wrapper for the liveness model.

Exposes:
    check_image(image_b64) -> {is_live, confidence, spoofing_type}
    decode_b64(image_b64)  -> np.ndarray RGB float[0,1]
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache

import numpy as np
from PIL import Image

from . import models
from .features import extract_features

SPOOF_LABELS = ("none", "print", "screen", "mask")


@lru_cache(maxsize=1)
def _load_artifacts():
    return dict(
        binary=models.load("liveness_lr.pkl"),
        multi=models.load("spoofing_type_lr.pkl"),
    )


def decode_b64(image_b64: str, size: int = 96) -> np.ndarray:
    """Decode a base64 string (with or without data-URL prefix) into RGB float[0,1]."""
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def check_image(image_b64: str) -> dict:
    """Score a single image. Returns is_live, confidence, spoofing_type."""
    art = _load_artifacts()
    img = decode_b64(image_b64)
    feat = extract_features(img).reshape(1, -1)

    p_live = float(art["binary"].predict_proba(feat)[0, 1])
    is_live = bool(p_live >= 0.5)
    confidence = float(p_live if is_live else 1.0 - p_live)

    type_idx = int(art["multi"].predict(feat)[0])
    type_proba = art["multi"].predict_proba(feat)[0]
    spoofing_type = SPOOF_LABELS[type_idx]
    # If the binary head says live, force spoofing_type to "none" for consistency.
    if is_live:
        spoofing_type = "none"

    return dict(
        is_live=is_live,
        confidence=confidence,
        spoofing_type=spoofing_type,
        type_probabilities={lbl: float(type_proba[i]) for i, lbl in enumerate(SPOOF_LABELS)},
    )
