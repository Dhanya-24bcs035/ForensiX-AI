"""Evaluate a checkpoint on the test split and write measured metrics + plots.

Everything written to metrics.json is computed here from real predictions.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from deep_learning.architectures.forensix_net import load_checkpoint
from deep_learning.datasets.forgery_dataset import ForgeryDataset
from deep_learning.preprocessing.augment import DEFAULT_PERTURBATIONS, eval_transform


@torch.no_grad()
def predict(model, loader, device):
    P, Y, HM, M, PM, X, times = [], [], [], [], [], [], []
    for b in loader:
        x = b["image"].to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / len(x))
        P.append(torch.softmax(out["cls_logits"], 1).cpu()); PM.append(torch.sigmoid(out["mask_logits"]).cpu())
        Y.append(b["label"]); HM.append(b["has_mask"]); M.append(b["mask"]); X.append(b["image"])
    return (torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(HM).numpy(), torch.cat(M).numpy(),
            torch.cat(PM).numpy(), torch.cat(X), float(np.mean(times) * 1000))


def compute_metrics(P, Y, HM, M, PM, ms):
    yb, pf = (Y > 0).astype(int), 1 - P[:, 0]
    pb = (pf >= 0.5).astype(int)
    res = dict(n_test=int(len(Y)), n_authentic=int((Y == 0).sum()), n_forged=int((Y > 0).sum()),
               accuracy=accuracy_score(yb, pb), precision=precision_score(yb, pb, zero_division=0),
               recall=recall_score(yb, pb, zero_division=0), f1=f1_score(yb, pb, zero_division=0),
               roc_auc=float(roc_auc_score(yb, pf)) if len(set(yb)) == 2 else None,
               accuracy_3class=accuracy_score(Y, P.argmax(1)),
               confusion_matrix_binary=confusion_matrix(yb, pb, labels=[0, 1]).tolist(),
               confusion_matrix_3class=confusion_matrix(Y, P.argmax(1), labels=[0, 1, 2]).tolist(),
               inference_ms_per_image=ms)
    sel = (Y > 0) & (HM == 1)
    if sel.any():
        p, t = (PM[sel] > .5).reshape(sel.sum(), -1), (M[sel] > .5).reshape(sel.sum(), -1)
        inter = (p & t).sum(1); union = (p | t).sum(1)
        res["iou"] = float(np.mean(inter / np.maximum(union, 1)))
        res["dice"] = float(np.mean(2 * inter / np.maximum(p.sum(1) + t.sum(1), 1)))
        res["n_localization_samples"] = int(sel.sum())
    else:
        res["iou"] = res["dice"] = None; res["n_localization_samples"] = 0
    return res


def plots(P, Y, X, M, PM, HM, out: Path):
    yb, pf = (Y > 0).astype(int), 1 - P[:, 0]
    cm = confusion_matrix(yb, (pf >= .5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.8, 3.4)); ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["authentic", "forged"]); ax.set_yticks([0, 1], ["authentic", "forged"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=130); plt.close()
    if len(set(yb)) == 2:
        fpr, tpr, _ = roc_curve(yb, pf)
        plt.figure(figsize=(4, 3.6)); plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--", c="gray")
        plt.xlabel("false positive rate"); plt.ylabel("true positive rate"); plt.title("ROC"); plt.tight_layout()
        plt.savefig(out / "roc_curve.png", dpi=130); plt.close()
    idx = np.where((Y > 0) & (HM == 1))[0][:6]
    if len(idx):
        mean = np.array([.485, .456, .406])[:, None, None]; std = np.array([.229, .224, .225])[:, None, None]
        fig, axs = plt.subplots(3, len(idx), figsize=(2.2 * len(idx), 6.4), squeeze=False)
        for c, i in enumerate(idx):
            img = np.clip(X[i].numpy() * std + mean, 0, 1).transpose(1, 2, 0)
            for r, (arr, ttl) in enumerate(((img, "image"), (M[i, 0], "ground truth"), (PM[i, 0], "prediction"))):
                axs[r, c].imshow(arr, cmap=None if r == 0 else "gray", vmin=0, vmax=1); axs[r, c].axis("off")
                if c == 0:
                    axs[r, c].set_title(ttl, fontsize=8, loc="left")
        plt.tight_layout(); plt.savefig(out / "localization_comparison.png", dpi=120); plt.close()


def evaluate(checkpoint, manifest, split="test", out=None, device=None, batch_size=8, perturb=None, limit=None,
             make_plots=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(checkpoint, device)
    ds = ForgeryDataset(manifest, split, eval_transform(ck["img_size"]), perturb=perturb, limit=limit)
    if len(ds) == 0:
        raise SystemExit(f"split '{split}' is empty")
    P, Y, HM, M, PM, X, ms = predict(model, DataLoader(ds, batch_size), device)
    res = compute_metrics(P, Y, HM, M, PM, ms)
    res.update(mode=ck["mode"], split=split, img_size=ck["img_size"], checkpoint_epoch=ck.get("epoch"),
               pretrained_init=ck.get("pretrained_init"))
    if out:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        if make_plots:
            plots(P, Y, X, M, PM, HM, out)
    return res


def robustness(checkpoint, manifest, out, perturbations=None, **kw):
    base = evaluate(checkpoint, manifest, make_plots=False, **kw)
    table = {"clean": {k: base[k] for k in ("accuracy", "f1", "roc_auc", "iou", "dice")}}
    for name, fn in (perturbations or DEFAULT_PERTURBATIONS).items():
        r = evaluate(checkpoint, manifest, perturb=fn, make_plots=False, **kw)
        table[name] = {k: r[k] for k in ("accuracy", "f1", "roc_auc", "iou", "dice")}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(table, indent=2))
    names = list(table)
    plt.figure(figsize=(7, 3.4)); plt.bar(names, [table[n]["accuracy"] for n in names])
    plt.xticks(rotation=45, ha="right"); plt.ylabel("accuracy"); plt.ylim(0, 1); plt.title("Robustness (measured)")
    plt.tight_layout(); plt.savefig(out / "robustness.png", dpi=130); plt.close()
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    r = evaluate(a.checkpoint, a.manifest, a.split, a.out, a.device, a.batch_size, limit=a.limit)
    Path(a.out, "metrics.json").write_text(json.dumps(r, indent=2))
    print(json.dumps({k: v for k, v in r.items() if "confusion" not in k}, indent=2))
    if a.robustness:
        print(json.dumps(robustness(a.checkpoint, a.manifest, a.out, batch_size=a.batch_size, device=a.device, limit=a.limit), indent=2))


if __name__ == "__main__":
    main()
