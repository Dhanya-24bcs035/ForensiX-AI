"""Build a dataset manifest (CSV) and create leakage-safe train/val/test splits.

Manifest columns: image, mask, label, group
  label : 0 authentic | 1 splicing | 2 copy_move
  mask  : path to ground-truth mask ("" if unavailable)
  group : id of the connected component of images sharing source material

Splits are done over GROUPS, never over single images, so images derived from
the same source photo (or byte-identical duplicates) never straddle splits.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from pathlib import Path

import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
# CASIA v2 source ids, e.g. ani00018 (in Tp names) or Au_ani_00018 (in Au names)
SRC_RE = re.compile(r"(ani|arc|art|cha|ind|nat|pla|sec|txt)_?(\d{5})", re.IGNORECASE)


def _files(d: Path):
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT) if d.exists() else []


def _find_mask(gt_dir: Path, stem: str) -> str:
    if not gt_dir.exists():
        return ""
    for cand in (f"{stem}_gt", stem, f"{stem}_mask"):
        for ext in (".png", ".bmp", ".jpg", ".tif"):
            p = gt_dir / f"{cand}{ext}"
            if p.exists():
                return str(p)
    return ""


def build_casia_manifest(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for p in _files(root / "Au"):
        rows.append(dict(image=str(p), mask="", label=0))
    for p in _files(root / "Tp"):
        n = p.name
        if n.startswith("Tp_D"):
            label = 1
        elif n.startswith("Tp_S"):
            label = 2
        else:
            continue  # unknown type: skip rather than guess
        rows.append(dict(image=str(p), mask=_find_mask(root / "GT", p.stem), label=label))
    return pd.DataFrame(rows)


def build_columbia_manifest(root: str | Path) -> pd.DataFrame:
    """Columbia Uncompressed: authentic/ and tampered/ (all splicing). Masks optional in masks/."""
    root = Path(root)
    rows = [dict(image=str(p), mask="", label=0) for p in _files(root / "authentic")]
    for p in _files(root / "tampered"):
        rows.append(dict(image=str(p), mask=_find_mask(root / "masks", p.stem), label=1))
    return pd.DataFrame(rows)


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def assign_groups(df: pd.DataFrame, hash_duplicates: bool = False) -> pd.DataFrame:
    uf = _UF()
    for i, path in enumerate(df["image"]):
        node = f"img:{i}"
        uf.find(node)
        for cat, num in SRC_RE.findall(Path(path).stem):
            uf.union(node, f"src:{cat.lower()}{num}")
        if hash_duplicates:
            uf.union(node, "md5:" + hashlib.md5(Path(path).read_bytes()).hexdigest())
    roots = [uf.find(f"img:{i}") for i in range(len(df))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    out = df.copy()
    out["group"] = [ids[r] for r in roots]
    return out


def group_split(df: pd.DataFrame, val=0.15, test=0.15, seed=42) -> pd.DataFrame:
    """Greedy stratified-by-label assignment of whole groups to splits."""
    rng = random.Random(seed)
    targets = {"train": 1 - val - test, "val": val, "test": test}
    labels = sorted(df["label"].unique())
    totals = {l: int((df["label"] == l).sum()) for l in labels}
    got = {s: {l: 0 for l in labels} for s in targets}
    groups = []
    for g, sub in df.groupby("group"):
        groups.append((g, sub["label"].value_counts().to_dict()))
    rng.shuffle(groups)
    groups.sort(key=lambda t: -sum(t[1].values()))  # place big groups first
    assign = {}
    for g, cnt in groups:
        def deficit(s):
            return sum((targets[s] * totals[l] - got[s][l]) * c for l, c in cnt.items())
        best = max(targets, key=deficit)
        assign[g] = best
        for l, c in cnt.items():
            got[best][l] += c
    out = df.copy()
    out["split"] = out["group"].map(assign)
    verify_no_leakage(out)
    return out


def verify_no_leakage(df: pd.DataFrame):
    g = df.groupby("group")["split"].nunique()
    bad = g[g > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} groups appear in more than one split")
    if df["image"].duplicated().any():
        raise AssertionError("same image path listed twice")


def summarize(df: pd.DataFrame) -> str:
    lines = [f"images: {len(df)}  groups: {df['group'].nunique()}  largest group: {df.groupby('group').size().max()}"]
    lines.append(str(pd.crosstab(df["split"], df["label"].map({0: 'authentic', 1: 'splicing', 2: 'copy_move'}))))
    lines.append(f"forged with mask: {int(((df['label'] > 0) & (df['mask'] != '')).sum())} / {int((df['label'] > 0).sum())}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Build manifest + leakage-safe splits")
    ap.add_argument("--dataset", choices=["casia2", "columbia"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hash-duplicates", action="store_true")
    a = ap.parse_args()
    df = build_casia_manifest(a.root) if a.dataset == "casia2" else build_columbia_manifest(a.root)
    if df.empty:
        raise SystemExit(f"No images found under {a.root}. Check the folder layout.")
    df = group_split(assign_groups(df, a.hash_duplicates), a.val, a.test, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(summarize(df))
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
