from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ForgeryDataset(Dataset):
    """Returns dict: image (3,H,W), mask (1,H,W), label, has_mask, path.

    has_mask = 1 for authentic images (all-zero mask is known) and for forged
    images with a ground-truth mask; 0 for forged images without a mask, so the
    segmentation loss ignores them instead of learning from a fake all-zero mask.
    """

    def __init__(self, manifest, split, transform, perturb=None, limit=None):
        df = pd.read_csv(manifest) if not isinstance(manifest, pd.DataFrame) else manifest
        df = df[df["split"] == split].reset_index(drop=True).fillna({"mask": ""})
        if limit:
            df = df.groupby("label", group_keys=False).apply(lambda d: d.head(max(1, limit // df["label"].nunique())))
            df = df.reset_index(drop=True)
        self.df, self.transform, self.perturb = df, transform, perturb

    def __len__(self):
        return len(self.df)

    @staticmethod
    def read_rgb(path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"cannot read image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = self.read_rgb(r["image"])
        h, w = img.shape[:2]
        if r["mask"]:
            m = cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise IOError(f"cannot read mask: {r['mask']}")
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            m = (m > 127).astype(np.uint8)
            has_mask = 1
        else:
            m = np.zeros((h, w), np.uint8)
            has_mask = 1 if int(r["label"]) == 0 else 0
        if self.perturb is not None:
            img = self.perturb(img)
        t = self.transform(image=img, mask=m)
        return {
            "image": t["image"].float(),
            "mask": t["mask"].float().unsqueeze(0),
            "label": int(r["label"]),
            "has_mask": has_mask,
            "path": str(r["image"]),
        }
