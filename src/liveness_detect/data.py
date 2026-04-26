"""Synthetic data generator for the liveness project.

Produces >= 10,000 96x96 RGB PNGs in four classes via PIL + numpy with
controlled label rules:

    is_live=1, spoofing_type='none'   - warm-tone gradient + Perlin-like micro-texture
    is_live=0, spoofing_type='print'  - quantized + low-pass blur
    is_live=0, spoofing_type='screen' - moire stripes + cyan tint
    is_live=0, spoofing_type='mask'   - uniformly-tinted, no micro-texture

Outputs:
    data/processed/images/<class>/<id>.png
    data/processed/manifest.csv     - image_path, is_live, spoofing_type, tone_bucket, noise_level, seed

Run as:
    python -m liveness_detect.data
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"
IMG_DIR = PROCESSED / "images"

IMG_SIZE = 96
N_PER_CLASS = 2600  # 4 classes -> 10,400 images total
TONE_BUCKETS = 5
SPOOF_TYPES = ("none", "print", "screen", "mask")
NOISE_LEVELS = (0.0, 0.02, 0.05, 0.10)


@dataclass
class GenConfig:
    n_per_class: int = N_PER_CLASS
    img_size: int = IMG_SIZE
    seed: int = 42


# ---------- Low-level texture helpers ----------

def _value_noise(rng: np.random.Generator, h: int, w: int, scale: int = 4) -> np.ndarray:
    """Cheap Perlin-like value noise via lattice + bilinear up-sample.

    Returns a [0, 1] float array of shape (h, w).
    """
    lh, lw = max(2, h // scale), max(2, w // scale)
    lattice = rng.random((lh, lw))
    img = Image.fromarray((lattice * 255).astype(np.uint8))
    big = img.resize((w, h), Image.BILINEAR)
    return np.asarray(big, dtype=np.float32) / 255.0


def _base_warm_gradient(rng: np.random.Generator, size: int, tone_bucket: int) -> np.ndarray:
    """Warm-tone gradient base in [0, 1] RGB. tone_bucket selects the value range."""
    val_lo = 0.30 + 0.10 * tone_bucket
    val_hi = 0.55 + 0.08 * tone_bucket
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    gradient = val_lo + (val_hi - val_lo) * (0.6 * yy + 0.4 * xx)
    # warm cast: pull blue down a touch, push red a touch
    r = np.clip(gradient * (1.05 + 0.05 * rng.random()), 0, 1)
    g = np.clip(gradient * (0.95 + 0.05 * rng.random()), 0, 1)
    b = np.clip(gradient * (0.80 + 0.05 * rng.random()), 0, 1)
    return np.stack([r, g, b], axis=-1)


def _add_asymmetric_shading(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    cx = rng.uniform(0.3, 0.7) * w
    cy = rng.uniform(0.3, 0.7) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    d = d / d.max()
    shading = 1.0 - 0.25 * d
    return np.clip(img * shading[..., None], 0, 1)


def _add_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0:
        return img
    return np.clip(img + rng.normal(0, sigma, img.shape).astype(np.float32), 0, 1)


# ---------- Class-specific generators ----------

def gen_live(rng: np.random.Generator, size: int, tone_bucket: int) -> np.ndarray:
    base = _base_warm_gradient(rng, size, tone_bucket)
    base = _add_asymmetric_shading(rng, base)
    micro = _value_noise(rng, size, size, scale=2) * 0.18 - 0.09
    img = np.clip(base + micro[..., None], 0, 1)
    return img


def gen_print(rng: np.random.Generator, size: int, tone_bucket: int) -> np.ndarray:
    img = gen_live(rng, size, tone_bucket)
    # 6-bit per channel quantization
    img = np.round(img * 63) / 63.0
    # paper diffusion (PIL Gaussian blur)
    pil = Image.fromarray((img * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.2))
    return np.asarray(pil, dtype=np.float32) / 255.0


def gen_screen(rng: np.random.Generator, size: int, tone_bucket: int) -> np.ndarray:
    img = gen_live(rng, size, tone_bucket)
    # horizontal moire stripes
    yy = np.arange(size, dtype=np.float32)
    stripe = 0.06 * np.sin(2 * np.pi * yy / 3.5 + rng.uniform(0, 2 * np.pi))
    img = img + stripe[:, None, None]
    # cyan tint
    img[..., 0] *= 0.92
    img[..., 2] *= 1.08
    return np.clip(img, 0, 1)


def gen_mask(rng: np.random.Generator, size: int, tone_bucket: int) -> np.ndarray:
    base = _base_warm_gradient(rng, size, tone_bucket)
    # remove micro-texture entirely; uniform-ish
    flat = base.mean(axis=(0, 1))
    img = np.full_like(base, fill_value=0.0)
    img[..., 0] = flat[0] + 0.04 * rng.random()
    img[..., 1] = flat[1] + 0.04 * rng.random()
    img[..., 2] = flat[2] + 0.04 * rng.random()
    # global colour-cast
    cast = rng.uniform(-0.05, 0.05, size=3)
    img = np.clip(img + cast, 0, 1)
    # very light shading so it's not literally a single colour
    img = _add_asymmetric_shading(rng, img)
    return img


GEN_FUNCS = {
    "none": gen_live,
    "print": gen_print,
    "screen": gen_screen,
    "mask": gen_mask,
}


# ---------- Top-level ----------

def generate_synthetic_dataset(cfg: GenConfig | None = None) -> pd.DataFrame:
    """Generate the full synthetic dataset and write PNGs + manifest.

    Returns the manifest DataFrame.
    """
    cfg = cfg or GenConfig()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for cls in SPOOF_TYPES:
        (IMG_DIR / cls).mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(cfg.seed)
    rows = []

    for cls_idx, spoofing_type in enumerate(SPOOF_TYPES):
        is_live = 1 if spoofing_type == "none" else 0
        gen = GEN_FUNCS[spoofing_type]
        for i in range(cfg.n_per_class):
            seed_i = int(master_rng.integers(0, 2**31 - 1))
            rng = np.random.default_rng(seed_i)
            tone_bucket = int(rng.integers(0, TONE_BUCKETS))
            noise_sigma = float(NOISE_LEVELS[int(rng.integers(0, len(NOISE_LEVELS)))])
            img = gen(rng, cfg.img_size, tone_bucket)
            img = _add_noise(img, noise_sigma, rng)
            arr = (img * 255).astype(np.uint8)
            fname = f"{spoofing_type}_{i:05d}.png"
            rel = f"images/{spoofing_type}/{fname}"
            Image.fromarray(arr).save(PROCESSED / rel, format="PNG", optimize=False)
            rows.append(
                dict(
                    image_path=rel,
                    is_live=is_live,
                    spoofing_type=spoofing_type,
                    tone_bucket=tone_bucket,
                    noise_level=noise_sigma,
                    seed=seed_i,
                )
            )

    manifest = pd.DataFrame(rows)
    out_csv = PROCESSED / "manifest.csv"
    manifest.to_csv(out_csv, index=False)
    return manifest


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "manifest.csv")


def load_image(rel_path: str) -> np.ndarray:
    """Load an image referenced by manifest.image_path. Returns float [0,1] RGB."""
    arr = np.asarray(Image.open(PROCESSED / rel_path).convert("RGB"), dtype=np.float32) / 255.0
    return arr


if __name__ == "__main__":
    manifest = generate_synthetic_dataset()
    print(f"wrote {len(manifest):,} synthetic face PNGs -> {PROCESSED}/images/")
    print(f"manifest -> {PROCESSED}/manifest.csv")
    print(manifest.groupby('spoofing_type').size().to_string())
