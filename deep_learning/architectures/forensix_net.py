"""ForensiX dual-branch network.

Branch A  : ResNet-50 (layers up to layer3, stride 16) on the RGB image.
Branch B  : custom CNN on the median-filter noise residual (stride 16).
Fusion    : channel concatenation -> 1x1 conv -> optional spatial self-attention.
Heads     : image-level classifier + pixel-level segmentation decoder.

`mode` selects the variant used in the ablation study:
    rgb | noise | rgb_noise | rgb_noise_attn
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from deep_learning.preprocessing.noise import noise_residual_torch

MODES = ("rgb", "noise", "rgb_noise", "rgb_noise_attn")
CLASS_NAMES = ["authentic", "splicing", "copy_move"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_bn_relu(cin, cout, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class RGBBranch(nn.Module):
    def __init__(self, out_ch=256, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        r = torchvision.models.resnet50(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.proj = conv_bn_relu(1024, out_ch, k=1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.proj(x)


class NoiseBranch(nn.Module):
    """Custom CNN. First conv keeps full resolution so fine noise is not discarded."""

    def __init__(self, out_ch=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(3),
            conv_bn_relu(3, 32, 3, 1),
            conv_bn_relu(32, 64, 3, 2), conv_bn_relu(64, 64, 3, 1),
            conv_bn_relu(64, 128, 3, 2), conv_bn_relu(128, 128, 3, 1),
            conv_bn_relu(128, 128, 3, 2),
            conv_bn_relu(128, out_ch, 3, 2),
        )

    def forward(self, residual):
        return self.net(residual)


class SpatialSelfAttention(nn.Module):
    """Transformer-style block over the H*W positions of a feature map."""

    def __init__(self, dim=256, heads=4):
        super().__init__()
        self.pos = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)  # conditional positional info
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x):
        b, c, h, w = x.shape
        x = x + self.pos(x)
        t = x.flatten(2).transpose(1, 2)
        n = self.n1(t)
        a, _ = self.attn(n, n, n, need_weights=False)
        t = t + a
        t = t + self.mlp(self.n2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


class Decoder(nn.Module):
    def __init__(self, cin=256):
        super().__init__()
        chans = [cin, 128, 64, 32, 16]
        self.blocks = nn.ModuleList(conv_bn_relu(chans[i], chans[i + 1]) for i in range(4))
        self.out = nn.Conv2d(chans[-1], 1, 1)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return self.out(x)


class ForensiXNet(nn.Module):
    def __init__(self, mode="rgb_noise_attn", num_classes=3, pretrained=True, feat_ch=256,
                 median_ksize=3):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.num_classes, self.median_ksize = mode, num_classes, median_ksize
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        self.use_rgb = mode in ("rgb", "rgb_noise", "rgb_noise_attn")
        self.use_noise = mode in ("noise", "rgb_noise", "rgb_noise_attn")
        self.rgb = RGBBranch(feat_ch, pretrained) if self.use_rgb else None
        self.noise = NoiseBranch(feat_ch) if self.use_noise else None
        self.fuse = conv_bn_relu(2 * feat_ch, feat_ch, k=1) if (self.use_rgb and self.use_noise) else nn.Identity()
        self.attn = SpatialSelfAttention(feat_ch) if mode == "rgb_noise_attn" else nn.Identity()
        self.cls_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * feat_ch, num_classes))
        self.decoder = Decoder(feat_ch)

    def forward(self, x):
        """x: ImageNet-normalised (B,3,H,W), H and W multiples of 16."""
        feats = []
        if self.use_rgb:
            feats.append(self.rgb(x))
        if self.use_noise:
            x01 = (x * self.std + self.mean).clamp(0, 1)
            feats.append(self.noise(noise_residual_torch(x01, self.median_ksize)))
        f = self.fuse(torch.cat(feats, 1)) if len(feats) == 2 else feats[0]
        f = self.attn(f)
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        mask = self.decoder(f)
        if mask.shape[-2:] != x.shape[-2:]:
            mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"cls_logits": self.cls_head(pooled), "mask_logits": mask, "features": f}


def build_model(mode="rgb_noise_attn", pretrained=True, num_classes=3):
    return ForensiXNet(mode=mode, pretrained=pretrained, num_classes=num_classes)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ForensiXNet(mode=ck["mode"], pretrained=False, num_classes=len(ck["class_names"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck
