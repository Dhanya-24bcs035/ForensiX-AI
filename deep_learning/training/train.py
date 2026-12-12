"""Train ForensiXNet.

Example (PowerShell):
  python -m deep_learning.training.train --manifest deep_learning/datasets/processed/casia2.csv `
      --mode rgb_noise_attn --epochs 30 --img-size 256 --batch-size 8 --out deep_learning/checkpoints/main
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from deep_learning.architectures.forensix_net import CLASS_NAMES, MODES, ForensiXNet
from deep_learning.datasets.forgery_dataset import ForgeryDataset
from deep_learning.preprocessing.augment import eval_transform, train_transform


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dice_loss(logits, target, valid, eps=1.0):
    if valid.sum() == 0:
        return logits.sum() * 0
    p = torch.sigmoid(logits[valid]).flatten(1)
    t = target[valid].flatten(1)
    return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def seg_loss(logits, target, has_mask):
    valid = has_mask.bool()
    if valid.sum() == 0:
        return logits.sum() * 0
    bce = F.binary_cross_entropy_with_logits(logits[valid], target[valid])
    return bce + dice_loss(logits, target, valid)


def run_epoch(model, loader, device, cls_crit, seg_w, opt=None, desc=""):
    train = opt is not None
    model.train(train)
    tot = dict(loss=0., n=0, cls_ok=0, bin_ok=0, dice=0., dice_n=0)
    with torch.set_grad_enabled(train):
        for b in tqdm(loader, desc=desc, leave=False):
            x, m = b["image"].to(device), b["mask"].to(device)
            y, hm = b["label"].to(device), b["has_mask"].to(device)
            out = model(x)
            loss = cls_crit(out["cls_logits"], y) + seg_w * seg_loss(out["mask_logits"], m, hm)
            if train:
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            n = len(y)
            pred = out["cls_logits"].argmax(1)
            tot["loss"] += loss.item() * n; tot["n"] += n
            tot["cls_ok"] += (pred == y).sum().item()
            tot["bin_ok"] += ((pred > 0) == (y > 0)).sum().item()
            fm = (y > 0) & hm.bool()
            if fm.any():
                p = (torch.sigmoid(out["mask_logits"][fm]) > .5).float().flatten(1); t = m[fm].flatten(1)
                tot["dice"] += ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).sum().item(); tot["dice_n"] += int(fm.sum())
    n = max(tot["n"], 1)
    return dict(loss=tot["loss"] / n, acc3=tot["cls_ok"] / n, acc_bin=tot["bin_ok"] / n,
                dice=tot["dice"] / tot["dice_n"] if tot["dice_n"] else float("nan"))


def plot_history(h, out: Path):
    ep = range(1, len(h["train"]) + 1)
    for key, title, fn in (("loss", "Loss", "loss_curve.png"), ("acc_bin", "Accuracy (authentic vs forged)", "accuracy_curve.png")):
        plt.figure(figsize=(5, 3.4))
        plt.plot(ep, [r[key] for r in h["train"]], label="train")
        plt.plot(ep, [r[key] for r in h["val"]], label="validation")
        plt.xlabel("epoch"); plt.title(title); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(out / fn, dpi=130); plt.close()


def fit(manifest, out, mode="rgb_noise_attn", epochs=30, batch_size=8, img_size=256, lr=1e-4,
        weight_decay=1e-2, seg_weight=1.0, patience=6, pretrained=True, device=None, seed=42,
        num_workers=0, limit=None):
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest)
    tr = ForgeryDataset(df, "train", train_transform(img_size), limit=limit)
    va = ForgeryDataset(df, "val", eval_transform(img_size), limit=limit)
    if len(tr) == 0 or len(va) == 0:
        raise SystemExit("train/val split is empty - check the manifest")
    counts = np.bincount(tr.df["label"], minlength=len(CLASS_NAMES)).astype(float)
    w = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(counts), dtype=torch.float32, device=device)
    cls_crit = nn.CrossEntropyLoss(weight=w)
    tl = DataLoader(tr, batch_size, shuffle=True, num_workers=num_workers, drop_last=len(tr) > batch_size)
    vl = DataLoader(va, batch_size, shuffle=False, num_workers=num_workers)

    model = ForensiXNet(mode, pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    hist = dict(train=[], val=[]); best, bad = float("inf"), 0
    print(f"mode={mode} device={device} train={len(tr)} val={len(va)} class_weights={w.tolist()}")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        r_tr = run_epoch(model, tl, device, cls_crit, seg_weight, opt, f"train {ep}")
        r_va = run_epoch(model, vl, device, cls_crit, seg_weight, None, f"val {ep}")
        sched.step(); hist["train"].append(r_tr); hist["val"].append(r_va)
        print(f"ep {ep:02d} {time.time()-t0:5.0f}s | train loss {r_tr['loss']:.4f} acc {r_tr['acc_bin']:.3f} | "
              f"val loss {r_va['loss']:.4f} acc {r_va['acc_bin']:.3f} dice {r_va['dice']:.3f}")
        if r_va["loss"] < best:
            best, bad = r_va["loss"], 0
            torch.save(dict(state_dict=model.state_dict(), mode=mode, img_size=img_size, class_names=CLASS_NAMES,
                            epoch=ep, val=r_va, pretrained_init=pretrained), out / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"early stopping at epoch {ep}"); break
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist, out)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="rgb_noise_attn", choices=MODES)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seg-weight", type=float, default=1.0)
    ap.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet ResNet-50")
    ap.add_argument("--device", default=None)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="max images per split (CPU debugging)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    fit(a.manifest, a.out, a.mode, a.epochs, a.batch_size, a.img_size, a.lr, 1e-2, a.seg_weight, a.patience,
        not a.no_pretrained, a.device, a.seed, a.num_workers, a.limit)


if __name__ == "__main__":
    main()
