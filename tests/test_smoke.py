"""Smoke tests for the liveness API + synthetic generator."""
from __future__ import annotations

import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def _dummy_image_b64(size: int = 96) -> str:
    arr = (np.random.RandomState(0).rand(size, size, 3) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_check_stub():
    r = client.post("/check", json={"image_b64": _dummy_image_b64()})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["is_live"], bool)
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["spoofing_type"] in {"none", "print", "screen", "mask"}
    assert "decision_aid_disclaimer" in body


def test_synthetic_generator_deterministic():
    from liveness_detect.data import GenConfig, gen_live, gen_print, gen_screen, gen_mask

    cfg = GenConfig(n_per_class=2, img_size=32, seed=7)
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    a = gen_live(rng_a, cfg.img_size, tone_bucket=2)
    b = gen_live(rng_b, cfg.img_size, tone_bucket=2)
    assert np.allclose(a, b), "generator must be deterministic given the seed"
    # All four generators return [0,1] arrays of the right shape
    for fn in (gen_live, gen_print, gen_screen, gen_mask):
        out = fn(np.random.default_rng(0), 32, 2)
        assert out.shape == (32, 32, 3)
        assert out.min() >= 0.0 and out.max() <= 1.0
