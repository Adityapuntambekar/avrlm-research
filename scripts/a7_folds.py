"""A7 step 3, leave one sequence out on SemanticPOSS (dated note 2026-12-24): one setup per test sequence.

  python scripts/a7_folds.py 00   # CPU -> configs/a7f_00_remap.yaml, configs/a7f_00.yaml, results/a7/fold_00_class_stats.json
Only the split and the class weights change; everything else is copied from the SemanticPOSS configs.
"""
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from avrlm.data import KittiFormatDataset  # noqa: E402

SEQS = ("00", "01", "02", "04", "05")          # 03 has no instance ids: moving objects cannot be labelled
TESTS = ("00", "01", "04", "05")               # 02 = the existing seed 0
BASE, REMAP = "configs/a4_pointnet2.yaml", "configs/remap_semposs.yaml"
NAMES = ("drivable", "static", "dynamic")


def fold_remap(test):
    cfg = yaml.safe_load(open(REMAP))
    cfg["splits"] = {"train": [s for s in SEQS if s != test], "test": [test], "val_fraction": cfg["splits"]["val_fraction"]}
    return cfg


def class_stats(root, remap):
    """Counts over every labelled point of the training scans only."""
    ds = KittiFormatDataset(root, remap, split="train")
    c = np.zeros(256, np.int64)
    for i in range(len(ds)):
        c += np.bincount(ds.full_labels(i)[1], minlength=256)
    t = int(c[:3].sum())
    return {"frames": len(ds), "sequences": sorted({q for q, _ in ds.items}),
            "points": {**{k: int(c[i]) for i, k in enumerate(NAMES)}, "ignore": int(c[255])},
            "fraction_of_labelled": {k: float(c[i] / t) for i, k in enumerate(NAMES)}}


def main(test):
    assert test in TESTS, test
    base = yaml.safe_load(open(BASE))
    paths = f"configs/a7f_{test}_remap.yaml", f"configs/a7f_{test}.yaml", f"results/a7/fold_{test}_class_stats.json"
    remap = fold_remap(test)
    st = class_stats(base["data"]["root"], remap)
    base["run_name"] = f"a7f_{test}"
    base["data"].update(config=paths[0], class_stats=paths[2])
    for p, d in zip(paths[:2], (remap, base)):
        yaml.safe_dump(d, open(p, "w"), sort_keys=False)
    json.dump({"config": paths[0], "splits": {"train": st}}, open(paths[2], "w"), indent=2)
    print(test, st)


if __name__ == "__main__":
    main(sys.argv[1])
