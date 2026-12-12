"""Noise-residual extraction (median-filter residual).

residual = image - median_filter(image)

The median filter removes fine-grained sensor noise and keeps edges, so the
difference highlights noise / high-frequency traces. Regions that came from a
different camera or processing pipeline tend to have a different residual.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def noise_residual_np(img_rgb: np.ndarray, ksize: int = 3) -> np.ndarray:
    """uint8 HxWx3 -> int16 residual HxWx3 (OpenCV median, replicate border)."""
    if img_rgb.dtype != np.uint8:
        raise ValueError("expected uint8 image")
    med = cv2.medianBlur(img_rgb, ksize)
    return img_rgb.astype(np.int16) - med.astype(np.int16)


def residual_to_uint8(res: np.ndarray, gain: float = 8.0) -> np.ndarray:
    """Make a residual visible: centre at 128 and amplify."""
    return np.clip(res.astype(np.float32) * gain + 128, 0, 255).astype(np.uint8)


def median_filter_torch(x: torch.Tensor, ksize: int = 3) -> torch.Tensor:
    """Median filter for a (B,C,H,W) tensor, replicate padding (matches OpenCV)."""
    pad = ksize // 2
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    patches = xp.unfold(2, ksize, 1).unfold(3, ksize, 1)  # B,C,H,W,k,k
    patches = patches.reshape(*patches.shape[:4], -1)
    return patches.median(dim=-1).values


def noise_residual_torch(x01: torch.Tensor, ksize: int = 3) -> torch.Tensor:
    """x01: (B,3,H,W) in [0,1]. Returns residual in [-1,1]."""
    return x01 - median_filter_torch(x01, ksize)
