import numpy as np

from deep_learning.preprocessing.augment import blur_perturb, eval_transform, jpeg_perturb, resize_perturb, train_transform


def test_mask_stays_aligned_with_image_under_augmentation():
    img = np.zeros((128, 128, 3), np.uint8)
    img[20:60, 70:110] = 255
    mask = np.zeros((128, 128), np.uint8)
    mask[20:60, 70:110] = 1
    t = train_transform(64)
    gaps = []
    for _ in range(40):
        o = t(image=img, mask=mask)
        im, m = o["image"][0].numpy(), o["mask"].numpy()
        if m.sum() > 0:
            gaps.append(im[m > 0.5].mean() - im[m < 0.5].mean())
    assert len(gaps) > 30 and min(gaps) > 1.0  # masked area is consistently the bright block


def test_eval_transform_shape_and_mask_binary():
    o = eval_transform(32)(image=np.zeros((50, 70, 3), np.uint8), mask=np.ones((50, 70), np.uint8))
    assert tuple(o["image"].shape) == (3, 32, 32) and set(o["mask"].unique().tolist()) <= {0, 1}


def test_perturbations_keep_shape_dtype():
    img = (np.random.rand(48, 64, 3) * 255).astype(np.uint8)
    for f in (jpeg_perturb(50), resize_perturb(0.5), blur_perturb(2)):
        o = f(img)
        assert o.shape == img.shape and o.dtype == np.uint8
    assert not np.array_equal(jpeg_perturb(30)(img), img)
