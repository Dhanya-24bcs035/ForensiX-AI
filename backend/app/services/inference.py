"""Loads the trained checkpoint ONCE and serves predictions.

There is no fallback / fake prediction path: if no checkpoint is available the
service reports `ready = False` and the API answers 503.
"""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from deep_learning.architectures.forensix_net import IMAGENET_MEAN, IMAGENET_STD, load_checkpoint
from deep_learning.explainability.gradcam import grad_cam
from deep_learning.preprocessing.noise import noise_residual_np, residual_to_uint8

MAX_OUT = 1024  # longest side of stored result images


def _png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr)
    return buf.tobytes()


def _colormap(x01: np.ndarray) -> np.ndarray:
    c = cv2.applyColorMap((np.clip(x01, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


class InferenceService:
    def __init__(self, checkpoint: Path, device: str | None = None):
        self.checkpoint = Path(checkpoint)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.meta: dict = {}
        self.error: str | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self):
        if not self.checkpoint.exists():
            self.error = f"No trained checkpoint found at {self.checkpoint}. Train the model first."
            return
        try:
            self.model, ck = load_checkpoint(self.checkpoint, self.device)
            self.meta = dict(mode=ck["mode"], img_size=ck["img_size"], class_names=ck["class_names"],
                             epoch=ck.get("epoch"), pretrained_init=ck.get("pretrained_init"))
            self.error = None
        except Exception as e:  # corrupted / incompatible checkpoint
            self.model, self.error = None, f"Could not load checkpoint: {e}"

    # ------------------------------------------------------------------
    def analyze(self, data: bytes, threshold: float = 0.5) -> dict:
        if not self.ready:
            raise RuntimeError(self.error or "model not loaded")
        t0 = time.perf_counter()
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        orig = np.array(im)
        h, w = orig.shape[:2]
        s = self.meta["img_size"]
        small = cv2.resize(orig, (s, s), interpolation=cv2.INTER_AREA if max(h, w) > s else cv2.INTER_LINEAR)
        x = (small.astype(np.float32) / 255 - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with self._lock:
            with torch.no_grad():
                out = self.model(x)
            probs = torch.softmax(out["cls_logits"], 1)[0].cpu().numpy()
            mask_p = torch.sigmoid(out["mask_logits"])[0, 0].cpu().numpy()
            cam = grad_cam(self.model, x, "forged")[0]

        names = self.meta["class_names"]
        p_forged = float(1 - probs[0])
        forged = p_forged >= threshold
        cat_probs = {n: float(p) for n, p in zip(names, probs)}
        category = None
        if forged:
            category = names[1 + int(np.argmax(probs[1:]))]

        # output images at (possibly reduced) original resolution
        scale = min(1.0, MAX_OUT / max(h, w))
        ow, oh = int(w * scale), int(h * scale)
        base = cv2.resize(orig, (ow, oh), interpolation=cv2.INTER_AREA) if scale < 1 else orig
        mask_full = cv2.resize(mask_p, (ow, oh), interpolation=cv2.INTER_LINEAR)
        cam_full = cv2.resize(cam, (ow, oh), interpolation=cv2.INTER_LINEAR)
        binary = (mask_full > 0.5).astype(np.uint8)
        overlay = base.copy()
        overlay[binary == 1] = (0.45 * overlay[binary == 1] + 0.55 * np.array([255, 40, 90])).astype(np.uint8)
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (255, 255, 255), max(1, ow // 400))
        heat = cv2.addWeighted(base, 0.55, _colormap(mask_full), 0.45, 0)
        gradcam_img = cv2.addWeighted(base, 0.55, _colormap(cam_full), 0.45, 0)
        residual = residual_to_uint8(noise_residual_np(base))

        return dict(
            result="forged" if forged else "authentic",
            forged_probability=p_forged,
            confidence=float(max(p_forged, 1 - p_forged)),
            category=category, category_probs=cat_probs,
            forged_area_pct=float(binary.mean() * 100),
            processing_ms=(time.perf_counter() - t0) * 1000,
            images={"mask": _png(binary * 255), "overlay": _png(overlay), "heatmap": _png(heat),
                    "gradcam": _png(gradcam_img), "residual": _png(residual)},
            model={"mode": self.meta["mode"], "epoch": self.meta["epoch"], "img_size": s},
        )
