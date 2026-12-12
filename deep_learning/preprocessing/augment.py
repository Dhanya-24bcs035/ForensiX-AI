"""Albumentations pipelines. Geometric transforms are applied to image AND mask."""
from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

from deep_learning.architectures.forensix_net import IMAGENET_MEAN, IMAGENET_STD


def _tail(size):
    return [A.Resize(size, size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]


def train_transform(size=256):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.3),
        A.RandomScale(scale_limit=(-0.25, 0.25), p=0.3),          # resizing simulation
        A.ImageCompression(quality_range=(40, 95), p=0.4),        # JPEG simulation
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        *_tail(size),
    ])


def eval_transform(size=256):
    return A.Compose(_tail(size))


# ---- deterministic perturbations for robustness testing (RGB uint8 in/out) ----
def jpeg_perturb(quality):
    def f(img):
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    f.__name__ = f"jpeg_q{quality}"
    return f


def resize_perturb(scale):
    def f(img):
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    f.__name__ = f"resize_x{scale}"
    return f


def blur_perturb(sigma):
    def f(img):
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma))
    f.__name__ = f"blur_s{sigma}"
    return f


DEFAULT_PERTURBATIONS = {
    "jpeg_q90": jpeg_perturb(90), "jpeg_q70": jpeg_perturb(70), "jpeg_q50": jpeg_perturb(50),
    "resize_x0.75": resize_perturb(0.75), "resize_x0.5": resize_perturb(0.5),
    "blur_s1": blur_perturb(1.0), "blur_s2": blur_perturb(2.0),
}
