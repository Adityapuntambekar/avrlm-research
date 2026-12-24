"""A7 step 3a: SemanticKITTI mapping, no motion rule, and one input scaling for every path."""
import os

import numpy as np
import torch

from avrlm.data import KittiFormatDataset, load_config
from avrlm.train import TorchFrames, network_input

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "configs")
KITTI, POSS = (load_config(os.path.join(HERE, f"remap_{n}.yaml")) for n in ("semkitti", "semposs"))
ALL = [0, 1, 10, 11, 13, 15, 16, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 52, 60, 70, 71, 72, 80, 81, 99, *range(252, 260)]


def _root(tmp_path, seqs, sem, intensity):
    """Scans without poses, calibration or neighbouring frames, as we download them."""
    g = np.random.default_rng(0)
    for q in seqs:
        for d in ("velodyne", "labels"):
            os.makedirs(tmp_path / "sequences" / q / d)
        for f in (0, 10):
            p = np.c_[g.uniform(-20, 20, (len(sem), 3)), g.choice(intensity, len(sem))].astype(np.float32)
            p.tofile(tmp_path / "sequences" / q / "velodyne" / f"{f:06d}.bin")
            (np.asarray(sem, np.uint32) | 7 << 16).astype(np.uint32).tofile(tmp_path / "sequences" / q / "labels" / f"{f:06d}.label")
    return str(tmp_path)


def test_labels_and_no_motion_rule(tmp_path):
    root = _root(tmp_path, [*KITTI["splits"]["train"], "08"], ALL, [0.0, 0.5, 0.99])
    ds = KittiFormatDataset(root, KITTI, split="test", num_points=64)
    lab = dict(zip(ALL, ds.full_labels(0)[1]))                       # would fail on missing poses with the motion rule
    assert ds.moving("08") == {}
    assert all(lab[k] == 2 for k in range(252, 260))
    assert all(lab[k] == 0 for k in (40, 44, 48, 49, 60, 72))
    assert all(lab[k] == 255 for k in (0, 1, 52, 99))
    assert all(lab[k] == 1 for k in set(ALL) - set(range(252, 260)) - {40, 44, 48, 49, 60, 72, 0, 1, 52, 99})
    train = {q for q, _ in KittiFormatDataset(root, KITTI, split="train").items}
    assert "08" not in train and len(train) == 10


def test_semanticposs_input_is_bit_identical_to_before():
    p = np.random.default_rng(1).uniform(-50, 255, (5000, 4)).astype(np.float32)
    old = p.astype(np.float32).copy()
    old[:, :3] /= float(POSS["sampling"]["crop_m"])
    old[:, 3] /= 255.0
    for samp in (POSS["sampling"], {"crop_m": 50.0}):                  # with and without the explicit setting
        assert np.array_equal(network_input(p, samp), old)


def test_training_and_extraction_see_the_same_input(tmp_path):
    root = _root(tmp_path, ["08"], ALL * 20, [0.0, 0.29, 0.99])
    ds = KittiFormatDataset(root, KITTI, split="test", num_points=256, seed=3)
    x = TorchFrames(ds)[0][0]
    it = KittiFormatDataset(root, KITTI, split="test", num_points=256, seed=3)[0]
    assert torch.equal(x, torch.from_numpy(network_input(ds.full_labels(0)[0][it["index"]], ds.samp).T.copy()))
    assert np.isclose(float(x[3].max()), 0.99)                         # not divided by 255


def test_only_one_place_scales_inputs():
    src = open(os.path.join(HERE, "..", "scripts", "a7_paper.py"), encoding="utf-8").read()
    assert "INTENSITY_SCALE" not in src and "network_input" in src
