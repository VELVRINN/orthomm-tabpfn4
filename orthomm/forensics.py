"""Lightweight 4-layer multimodal forensic helpers (image quality, placeholder & cross-modal mismatch audit)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from orthomm.rofe import _l2_normalize_rows


def extract_image_quality_stats(image_path: str | Path) -> dict[str, float]:
    """Compute lightweight pixel-level image forensics (aspect ratio, brightness, contrast, Laplacian sharpness, border uniformity)."""
    p = Path(image_path)
    if not p.exists():
        return {
            "exists": 0.0,
            "width": 0.0,
            "height": 0.0,
            "aspect_ratio": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "sharpness": 0.0,
            "border_std": 0.0,
        }
    with Image.open(p) as img:
        w, h = img.size
        gray = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float64)

    brightness = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 255.0)
    # 4-neighbor discrete Laplacian variance for sharpness/blur detection
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap) / (255.0 * 255.0))
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_std = float(border.std() / 255.0)

    return {
        "exists": 1.0,
        "width": float(w),
        "height": float(h),
        "aspect_ratio": float(w / max(h, 1)),
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "border_std": border_std,
    }


def rank_cross_modal_mismatches(
    E_img: np.ndarray,
    E_txt: np.ndarray,
    top_k: int = 10,
) -> dict[str, Any]:
    """Rank lowest and highest SigLIP/CLIP cross-modal alignment rows for held-out forensic cards."""
    ui = _l2_normalize_rows(E_img)
    ut = _l2_normalize_rows(E_txt)
    cos = np.sum(ui * ut, axis=1)
    z = (cos - cos.mean()) / (cos.std() + 1e-8)
    order = np.argsort(z)
    k = min(int(top_k), len(z))
    return {
        "cos_mean": float(cos.mean()),
        "cos_std": float(cos.std()),
        "lowest_indices": [int(i) for i in order[:k]],
        "lowest_z": [round(float(z[i]), 3) for i in order[:k]],
        "highest_indices": [int(i) for i in order[-k:][::-1]],
        "highest_z": [round(float(z[i]), 3) for i in order[-k:][::-1]],
    }
