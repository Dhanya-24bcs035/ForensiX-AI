import numpy as np
import torch

from deep_learning.preprocessing.noise import median_filter_torch, noise_residual_np, noise_residual_torch


def test_torch_median_matches_opencv():
    import cv2
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)
    ref = cv2.medianBlur(img, 3)
    x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32))
    out = median_filter_torch(x, 3)[0].numpy().transpose(1, 2, 0)
    assert np.array_equal(out.astype(np.uint8), ref)


def test_residual_zero_on_flat_image():
    img = np.full((32, 32, 3), 100, np.uint8)
    assert np.abs(noise_residual_np(img)).max() == 0


def test_residual_detects_noisy_patch():
    rng = np.random.default_rng(1)
    img = np.full((64, 64, 3), 120, np.uint8)
    img[16:48, 16:48] = np.clip(120 + rng.normal(0, 12, (32, 32, 3)), 0, 255)
    r = np.abs(noise_residual_np(img)).mean(2)
    assert r[20:44, 20:44].mean() > 5 * max(r[:10, :10].mean(), 0.01)


def test_residual_torch_range():
    x = torch.rand(2, 3, 32, 32)
    r = noise_residual_torch(x)
    assert r.shape == x.shape and r.abs().max() <= 1
