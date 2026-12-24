"""A7 step 3: no test scan of a fold reaches training, validation or the class weights."""
import os

import numpy as np
import pytest
import yaml

from avrlm.data import KittiFormatDataset
from scripts import a7_folds as f


@pytest.fixture
def root(tmp_path):
    """Ten scans per sequence; sequence k holds 10 + k drivable points per scan, so counts name their source."""
    for q in f.SEQS:
        for d in ("velodyne", "labels"):
            os.makedirs(tmp_path / "sequences" / q / d)
        n = 10 + int(q)
        for i in range(10):
            np.ones((n, 4), np.float32).tofile(tmp_path / "sequences" / q / "velodyne" / f"{i:06d}.bin")
            np.full(n, 22, np.uint32).tofile(tmp_path / "sequences" / q / "labels" / f"{i:06d}.label")
    return str(tmp_path)


@pytest.mark.parametrize("test", f.TESTS)
def test_fold_keeps_its_test_sequence_out(root, test):
    cfg = f.fold_remap(test)
    items = {s: set(KittiFormatDataset(root, cfg, split=s).items) for s in ("train", "val", "test")}
    assert {q for q, _ in items["test"]} == {test} and len(items["test"]) == 10
    others = set(f.SEQS) - {test}
    assert {q for q, _ in items["train"]} == {q for q, _ in items["val"]} == others and "03" not in others
    assert not items["train"] & items["val"]
    cfg.pop("moving")                                                  # the fake scans have no poses
    st = f.class_stats(root, cfg)
    assert st["points"]["drivable"] == sum(9 * (10 + int(q)) for q in others)     # training scans only, not val or test


def test_only_the_split_changes():
    old, new = yaml.safe_load(open(f.REMAP)), f.fold_remap("00")
    assert {k: v for k, v in old.items() if k != "splits"} == {k: v for k, v in new.items() if k != "splits"}
    assert new["splits"]["val_fraction"] == old["splits"]["val_fraction"]
