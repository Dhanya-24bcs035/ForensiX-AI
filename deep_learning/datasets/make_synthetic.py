"""SYNTHETIC data generator for SMOKE-TESTING THE PIPELINE ONLY.

These images are procedurally generated. They are not real forgeries and any
numbers obtained from them mean nothing about real-world performance. Never
report results from this data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from deep_learning.datasets.manifest import assign_groups, group_split


def _scene(rng, size, noise_sigma):
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = np.stack([np.sin(xx * rng.uniform(3, 9) + rng.uniform(0, 6)) * .5 + .5,
                    np.cos(yy * rng.uniform(3, 9) + rng.uniform(0, 6)) * .5 + .5,
                    (xx + yy) / 2], -1) * 200 + 20
    for _ in range(6):
        c = tuple(int(v) for v in rng.integers(30, 230, 3))
        cv2.circle(img, tuple(int(v) for v in rng.integers(0, size, 2)), int(rng.integers(8, 30)), c, -1)
    img = np.clip(img + rng.normal(0, noise_sigma, img.shape), 0, 255)
    return img.astype(np.uint8)


def make(out: Path, n_per_class=24, size=128, seed=0):
    rng = np.random.default_rng(seed)
    for d in ("Au", "Tp", "GT"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(n_per_class):
        a = _scene(rng, size, 2.0)
        p = out / "Au" / f"Au_ani_{k:05d}.png"
        cv2.imwrite(str(p), a[:, :, ::-1])
        rows.append(dict(image=str(p), mask="", label=0))
    for k in range(n_per_class):  # "splicing": patch from a scene with different noise
        a, b = _scene(rng, size, 2.0), _scene(rng, size, 7.0)
        s = int(rng.integers(size // 5, size // 3)); y, x = rng.integers(0, size - s, 2)
        m = np.zeros((size, size), np.uint8); m[y:y + s, x:x + s] = 255
        a[y:y + s, x:x + s] = b[y:y + s, x:x + s]
        name = f"Tp_D_SYN_{k:05d}"
        cv2.imwrite(str(out / "Tp" / f"{name}.png"), a[:, :, ::-1]); cv2.imwrite(str(out / "GT" / f"{name}_gt.png"), m)
        rows.append(dict(image=str(out / "Tp" / f"{name}.png"), mask=str(out / "GT" / f"{name}_gt.png"), label=1))
    for k in range(n_per_class):  # "copy-move"
        a = _scene(rng, size, 2.0)
        s = int(rng.integers(size // 5, size // 3))
        y, x, y2, x2 = rng.integers(0, size - s, 4)
        m = np.zeros((size, size), np.uint8); m[y2:y2 + s, x2:x2 + s] = 255
        a[y2:y2 + s, x2:x2 + s] = a[y:y + s, x:x + s]
        name = f"Tp_S_SYN_{k:05d}"
        cv2.imwrite(str(out / "Tp" / f"{name}.png"), a[:, :, ::-1]); cv2.imwrite(str(out / "GT" / f"{name}_gt.png"), m)
        rows.append(dict(image=str(out / "Tp" / f"{name}.png"), mask=str(out / "GT" / f"{name}_gt.png"), label=2))
    df = group_split(assign_groups(pd.DataFrame(rows)), 0.2, 0.2, seed)
    df.to_csv(out / "manifest.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    df = make(Path(a.out), a.n, a.size)
    print(df.groupby(["split", "label"]).size())
