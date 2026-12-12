"""Train + evaluate the 4 ablation variants under one identical protocol.

Same manifest, split, seed, epochs, image size and optimiser for every variant.
Writes <out>/ablation.json and <out>/ablation.md (measured values only).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deep_learning.architectures.forensix_net import MODES
from deep_learning.evaluation.evaluate import evaluate, robustness
from deep_learning.training.train import fit

LABELS = {"rgb": "RGB only", "noise": "Noise only", "rgb_noise": "RGB + Noise", "rgb_noise_attn": "RGB + Noise + Self-attention"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="deep_learning/checkpoints/ablation")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--robustness", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in MODES:
        d = out / mode
        fit(a.manifest, d, mode, a.epochs, a.batch_size, a.img_size, pretrained=not a.no_pretrained,
            device=a.device, limit=a.limit)
        r = evaluate(d / "best.pt", a.manifest, "test", d, a.device, a.batch_size, limit=a.limit)
        (d / "metrics.json").write_text(json.dumps(r, indent=2))
        if a.robustness:
            r["robustness"] = robustness(d / "best.pt", a.manifest, d, batch_size=a.batch_size, device=a.device, limit=a.limit)
        results[mode] = r
    (out / "ablation.json").write_text(json.dumps(results, indent=2))
    f = lambda v: "n/a" if v is None else f"{v:.4f}"
    rows = ["| Variant | Acc | Precision | Recall | F1 | ROC-AUC | IoU | Dice | ms/img |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        rows.append(f"| {LABELS[m]} | {f(r['accuracy'])} | {f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} | "
                    f"{f(r['roc_auc'])} | {f(r['iou'])} | {f(r['dice'])} | {r['inference_ms_per_image']:.1f} |")
    (out / "ablation.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
