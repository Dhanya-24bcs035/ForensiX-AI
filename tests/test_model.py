import pytest
import torch

from deep_learning.architectures.forensix_net import MODES, ForensiXNet, load_checkpoint
from deep_learning.explainability.gradcam import grad_cam


@pytest.mark.parametrize("mode", MODES)
def test_forward_shapes(mode):
    m = ForensiXNet(mode, pretrained=False).eval()
    o = m(torch.randn(2, 3, 64, 64))
    assert o["cls_logits"].shape == (2, 3)
    assert o["mask_logits"].shape == (2, 1, 64, 64)
    assert o["features"].shape == (2, 256, 4, 4)


def test_branches_present_per_mode():
    assert ForensiXNet("rgb", pretrained=False).noise is None
    assert ForensiXNet("noise", pretrained=False).rgb is None
    both = ForensiXNet("rgb_noise_attn", pretrained=False)
    assert both.rgb is not None and both.noise is not None and not isinstance(ForensiXNet("rgb_noise", pretrained=False).attn, type(both.attn))


def test_gradients_reach_both_branches():
    m = ForensiXNet("rgb_noise_attn", pretrained=False).train()
    o = m(torch.randn(2, 3, 64, 64))
    (o["cls_logits"].sum() + o["mask_logits"].mean()).backward()
    assert m.rgb.layer1[0].conv1.weight.grad is not None
    assert m.noise.net[1][0].weight.grad.abs().sum() > 0


def test_gradcam_shape_range():
    m = ForensiXNet("rgb_noise_attn", pretrained=False)
    cam = grad_cam(m, torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64) and cam.min() >= 0 and cam.max() <= 1.0001


def test_checkpoint_roundtrip(tmp_path):
    m = ForensiXNet("noise", pretrained=False).eval()
    p = tmp_path / "c.pt"
    torch.save(dict(state_dict=m.state_dict(), mode="noise", img_size=64, class_names=["authentic", "splicing", "copy_move"]), p)
    m2, ck = load_checkpoint(p)
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(m(x)["cls_logits"], m2(x)["cls_logits"], atol=1e-5)
