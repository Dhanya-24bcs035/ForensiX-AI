# Datasets

Place data under `deep_learning/datasets/raw/` (git-ignored).

```
raw/CASIA2/{Au,Tp,GT}      # GT = ground-truth masks named <tampered_stem>_gt.png (obtain separately; verify provenance)
raw/Columbia/{authentic,tampered,masks}
```

NIST 2016 requires registration with NIST. Build a manifest CSV with the columns
`image,mask,label,group,split` (label 0/1/2) and the rest of the pipeline works unchanged.

Build manifests:

```
python -m deep_learning.datasets.manifest --dataset casia2 --root deep_learning/datasets/raw/CASIA2 --out deep_learning/datasets/processed/casia2.csv
```

Without masks the model still trains: the segmentation loss is skipped for forged images lacking masks, and IoU/Dice are reported only where masks exist.
