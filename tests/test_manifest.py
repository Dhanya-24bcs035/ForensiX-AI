import pandas as pd
import pytest

from deep_learning.datasets.manifest import assign_groups, group_split, verify_no_leakage


def _df():
    rows = []
    # an authentic photo ani00018 and two tampered images that reuse it must share a group
    rows.append(dict(image="Au/Au_ani_00018.jpg", mask="", label=0))
    rows.append(dict(image="Tp/Tp_D_CND_M_N_ani00018_sec00096_00138.tif", mask="", label=1))
    rows.append(dict(image="Tp/Tp_S_NRN_M_B_ani00018_ani00018_00200.tif", mask="", label=2))
    for i in range(100, 160):
        rows.append(dict(image=f"Au/Au_art_{i:05d}.jpg", mask="", label=0))
        rows.append(dict(image=f"Tp/Tp_D_CNN_M_B_art{i:05d}_art{i+500:05d}_0{i}.tif", mask="", label=1))
    return pd.DataFrame(rows)


def test_related_images_share_group():
    g = assign_groups(_df())
    first = g[g.image.str.contains("ani00018|ani_00018")]["group"].unique()
    assert len(first) == 1


def test_split_has_no_group_leakage():
    s = group_split(assign_groups(_df()), 0.2, 0.2, seed=1)
    verify_no_leakage(s)
    assert set(s["split"]) == {"train", "val", "test"}
    base = s[s.image.str.contains("ani00018|ani_00018")]["split"].unique()
    assert len(base) == 1


def test_leakage_detected():
    s = group_split(assign_groups(_df()), 0.2, 0.2, seed=1)
    s.loc[s.index[0], "split"] = "test" if s.loc[s.index[0], "split"] != "test" else "train"
    # force one group into two splits
    g0 = s.loc[s.index[0], "group"]
    idx = s.index[s["group"] == g0]
    if len(idx) > 1:
        s.loc[idx[0], "split"], s.loc[idx[1], "split"] = "train", "test"
        with pytest.raises(AssertionError):
            verify_no_leakage(s)
