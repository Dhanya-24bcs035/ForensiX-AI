"""Grad-CAM on the fused feature map.

The score explained is the "forged" log-odds:
    logsumexp(logits[forged classes]) - logits[authentic]
The map shows where the network's decision was sensitive. It is a *model
attention* visualisation, NOT verified forensic evidence.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x: torch.Tensor, target: int | str = "forged") -> np.ndarray:
    """x: (B,3,H,W) normalised. Returns (B,H,W) float32 in [0,1]."""
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = model(x)
        feats = out["features"]
        feats.retain_grad()
        logits = out["cls_logits"]
        if target == "forged":
            score = torch.logsumexp(logits[:, 1:], 1) - logits[:, 0]
        else:
            score = logits[:, int(target)]
        score.sum().backward()
    weights = feats.grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam.detach().cpu().numpy()
    mn = cam.reshape(len(cam), -1).min(1)[:, None, None]
    mx = cam.reshape(len(cam), -1).max(1)[:, None, None]
    cam = (cam - mn) / np.maximum(mx - mn, 1e-8)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return cam.astype(np.float32)
