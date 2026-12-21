"""Quantitative visual-quality metrics for generated artifacts.

Used by the showcase pipeline, the regression tests, and before/after comparisons.
Every metric is deterministic and dependency-light (numpy + OpenCV + Pillow).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def image_metrics_from_array(rgb: np.ndarray) -> dict[str, float]:
    """Compute a compact quality fingerprint for an RGB uint8 array."""
    rgb_f = rgb.astype(np.float32)
    luma = _luma(rgb_f)

    # 1) Sharpness: variance of the Laplacian (higher = crisper detail)
    lap = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)
    sharpness = float(lap.var())

    # 2) Global contrast
    rms_contrast = float(luma.std())

    # 3) Colourfulness (Hasler & Suesstrunk)
    rg = rgb_f[..., 0] - rgb_f[..., 1]
    yb = 0.5 * (rgb_f[..., 0] + rgb_f[..., 1]) - rgb_f[..., 2]
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    # 4) Information entropy of the luminance histogram (bits, max 8)
    hist = np.bincount(np.clip(luma, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / max(1.0, hist.sum())
    entropy = float(-(p * np.log2(p)).sum())

    # 5) Edge density: share of strong-gradient pixels
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_density = float((grad > 24.0).mean())

    return {
        "width": float(rgb.shape[1]),
        "height": float(rgb.shape[0]),
        "sharpness": round(sharpness, 3),
        "rms_contrast": round(rms_contrast, 3),
        "colorfulness": round(colorfulness, 3),
        "entropy": round(entropy, 4),
        "edge_density": round(edge_density, 5),
        "mean_luma": round(float(luma.mean()), 3),
    }


def image_metrics(path: str | Path) -> dict[str, float]:
    """Compute metrics for an image file."""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return image_metrics_from_array(rgb)


def landscape_horizon_band_score(rgb: np.ndarray) -> float:
    """Detect a suspicious full-width horizontal band in the middle third.

    Returns the max row-to-row luminance jump averaged across the full width,
    normalized by the global contrast. High values flag banding artifacts.
    """
    luma = _luma(rgb.astype(np.float32))
    h = luma.shape[0]
    row_profile = luma.mean(axis=1)
    jumps = np.abs(np.diff(row_profile))
    band = jumps[int(h * 0.30):int(h * 0.72)]
    if band.size == 0 or luma.std() < 1e-3:
        return 0.0
    return round(float(band.max() / (luma.std() + 1e-6)), 4)
