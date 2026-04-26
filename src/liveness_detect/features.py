"""Feature extraction for the liveness fallback model.

Pure-CPU features built on numpy / scipy / scikit-image:
    - HOG vector (skimage.feature.hog)
    - LBP-style histogram (8-direction binary pattern via convolutions)
    - GLCM stats (skimage.feature.graycomatrix / graycoprops)
    - Colour summaries (HSV mean+std, R/B ratio, green-channel mean)

Exposed:
    extract_features(img_rgb_float01) -> 1D np.ndarray
    build_feature_matrix(manifest_df, loader) -> np.ndarray, np.ndarray
    HOG_PARAMS dict
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import convolve2d
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, hog

HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)


# ---------- Individual feature blocks ----------

def hog_features(img_rgb: np.ndarray) -> np.ndarray:
    gray = rgb2gray(img_rgb)
    return hog(gray, **HOG_PARAMS).astype(np.float32)


_NEIGHBOUR_KERNELS = [
    np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.float32),
]


def lbp_histogram(img_rgb: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """LBP-style 8-bit pattern via 8 directional convolutions, summarised by histogram."""
    gray = rgb2gray(img_rgb).astype(np.float32)
    code = np.zeros_like(gray, dtype=np.int32)
    for k, kernel in enumerate(_NEIGHBOUR_KERNELS):
        neighbour = convolve2d(gray, kernel, mode="same", boundary="symm")
        code += ((neighbour >= gray).astype(np.int32) << k)
    hist, _ = np.histogram(code, bins=n_bins, range=(0, 256), density=True)
    return hist.astype(np.float32)


def glcm_features(img_rgb: np.ndarray) -> np.ndarray:
    gray = (rgb2gray(img_rgb) * 255).astype(np.uint8)
    glcm = graycomatrix(
        gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True
    )
    contrast = float(graycoprops(glcm, "contrast")[0, 0])
    dissimilarity = float(graycoprops(glcm, "dissimilarity")[0, 0])
    homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    energy = float(graycoprops(glcm, "energy")[0, 0])
    return np.array([contrast, dissimilarity, homogeneity, energy], dtype=np.float32)


def colour_summary(img_rgb: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(img_rgb).astype(np.float32)
    means = hsv.reshape(-1, 3).mean(axis=0)
    stds = hsv.reshape(-1, 3).std(axis=0)
    rgb_means = img_rgb.reshape(-1, 3).mean(axis=0)
    rgb_stds = img_rgb.reshape(-1, 3).std(axis=0)
    rb_ratio = float(rgb_means[0] / max(rgb_means[2], 1e-6))
    g_mean = float(rgb_means[1])
    return np.concatenate([means, stds, rgb_means, [rb_ratio, g_mean]]).astype(np.float32)


# ---------- Public API ----------

def extract_features(img_rgb: np.ndarray) -> np.ndarray:
    """Concatenate HOG + LBP + GLCM + colour features into a 1D vector."""
    return np.concatenate(
        [
            hog_features(img_rgb),
            lbp_histogram(img_rgb),
            glcm_features(img_rgb),
            colour_summary(img_rgb),
        ]
    ).astype(np.float32)


def feature_dim(img_size: int = 96) -> int:
    """Compute the feature-vector length for a given image size (cheap probe)."""
    probe = np.zeros((img_size, img_size, 3), dtype=np.float32)
    return int(extract_features(probe).shape[0])


def build_feature_matrix(
    manifest: pd.DataFrame,
    loader: Callable[[str], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply `extract_features` to every row in `manifest`. Returns (X, y_is_live)."""
    feats = []
    labels = []
    for _, row in manifest.iterrows():
        img = loader(row["image_path"])
        feats.append(extract_features(img))
        labels.append(int(row["is_live"]))
    return np.stack(feats), np.array(labels, dtype=np.int32)


def build_feature_matrix_multiclass(
    manifest: pd.DataFrame,
    loader: Callable[[str], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Same as `build_feature_matrix` but returns the 4-class spoofing-type label."""
    feats = []
    labels = []
    type_to_idx = {"none": 0, "print": 1, "screen": 2, "mask": 3}
    for _, row in manifest.iterrows():
        img = loader(row["image_path"])
        feats.append(extract_features(img))
        labels.append(type_to_idx[row["spoofing_type"]])
    return np.stack(feats), np.array(labels, dtype=np.int32)
