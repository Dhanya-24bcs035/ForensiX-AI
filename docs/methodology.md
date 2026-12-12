# Methodology

See the in-app "Research and methodology" page and the module docstrings in `deep_learning/`.

* Noise residual: `x - median3x3(x)` (`preprocessing/noise.py`), computed inside the network so training, evaluation and serving use identical code.
* Classes: authentic / splicing / copy-move. CASIA v2 filenames (`Tp_D_*`, `Tp_S_*`) give the type. Object removal has no reliable labels in the listed datasets and is deliberately unsupported.
* Leakage control: images are grouped by shared CASIA source-image ids (and optionally MD5 duplicates); whole groups are assigned to a split; `verify_no_leakage` asserts it.
* Segmentation loss is applied only where a ground-truth mask exists (authentic images count as all-zero masks).
* Evaluation: `evaluation/evaluate.py` (metrics, confusion matrix, ROC, localization grid, robustness) and `evaluation/run_ablation.py` (4 variants, identical protocol).
* Grad-CAM (`explainability/gradcam.py`) explains the forged-vs-authentic log-odds on the fused feature map: model attention, not forensic proof.
* Known caveats: fixed-size resizing discards fine noise; CASIA has acquisition biases; JPEG/resizing/blur reduce performance (measure it with `--robustness`).
