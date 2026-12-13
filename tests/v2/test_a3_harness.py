"""A3 harness: ANN twin construction, metrics, and a tiny end-to-end CPU run on synthetic data."""
import json
import os

import numpy as np
import pytest
import torch
import yaml
import snntorch as snn

from avrlm.models import PointwiseSNN
from avrlm.models.twins import make_ann_twin
from avrlm.train import confusion, iou_from_conf, run, class_weights

CFG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "remap_semposs.yaml")


def test_twin_swaps_lif_and_keeps_weights():
    s = PointwiseSNN(num_steps=10)
    a = make_ann_twin(s)
    assert not any(isinstance(m, snn.Leaky) for m in a.modules())
    assert a.num_steps == 1 and s.num_steps == 10                 # original untouched
    conv = {k: v for k, v in s.state_dict().items() if k.startswith("conv")}
    assert conv.keys() == a.state_dict().keys()                  # only LIF buffers (beta, threshold) dropped
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in conv.items())
    x = torch.randn(2, 4, 50)
    out = a(x)
    assert out.shape == (1, 2, 3, 50)
    ref = a.conv3(torch.relu(a.conv2(torch.relu(a.conv1(x)))))    # ReLU MLP, logits = last pre-activation
    assert torch.allclose(out[0], ref, atol=1e-6)
    assert s(x).shape == (10, 2, 3, 50)


def test_iou_and_ignore():
    lab = np.array([0, 0, 1, 1, 2, 255])
    pred = np.array([0, 1, 1, 1, 0, 2])
    cm = confusion(pred, lab)
    assert cm.sum() == 5                                           # ignore excluded
    iou, miou = iou_from_conf(cm)
    assert np.allclose(iou, [1 / 3, 2 / 3, 0.0])
    assert np.isclose(miou, 1 / 3)


def test_class_weights_sqrt_inverse(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"splits": {"train": {"fraction_of_labelled": {"drivable": 0.25, "static": 0.64, "dynamic": 0.01}}}}))
    w = np.array(class_weights(str(p)))
    assert np.isclose(w.mean(), 1.0) and w[2] > w[0] > w[1]
    assert np.isclose(w[2] / w[0], 5.0)                            # sqrt(0.25 / 0.01)


@pytest.fixture
def tiny_root(tmp_path):
    g = np.random.default_rng(0)
    for seq in ("00", "02"):
        s = tmp_path / "sequences" / seq
        (s / "velodyne").mkdir(parents=True)
        (s / "labels").mkdir()
        for f in range(4):
            xyz = g.uniform(-20, 20, (300, 3)).astype(np.float32)
            sem = np.where(xyz[:, 2] < -5, 22, 15).astype(np.uint32)   # ground below, building above
            np.hstack([xyz, np.full((300, 1), 10, np.float32)]).tofile(s / "velodyne" / f"{f:06d}.bin")
            sem.tofile(s / "labels" / f"{f:06d}.label")
        np.savetxt(s / "poses.txt", np.tile(np.eye(4)[:3].ravel(), (4, 1)))
    cfg = yaml.safe_load(open(CFG))
    cfg["splits"].update(train=["00"], test=["02"], test_static=[], val_fraction=0.25)
    yaml.safe_dump(cfg, open(tmp_path / "remap.yaml", "w"))
    (tmp_path / "stats.json").write_text(json.dumps(
        {"splits": {"train": {"fraction_of_labelled": {"drivable": 0.3, "static": 0.69, "dynamic": 0.01}}}}))
    return tmp_path


P2 = {"npoints": [32, 16, 8], "radii_m": [5.0, 10.0, 20.0], "k": 8, "widths": [[16], [16], [32]],
      "fp_widths": [[32], [16], [16]], "train_T": 1, "infer_T": 4}


@pytest.mark.parametrize("model", ["pointwise_snn", "pointwise_ann", "pointnet2_snn", "pointnet2_ann"])
def test_tiny_end_to_end_run(tiny_root, model):
    extra = P2 if model.startswith("pointnet2") else {"num_steps": 4}
    cfg = {"run_name": f"t_{model}", "seed": 0, "device": "cpu",
           "model": {"name": model, "beta": 0.9, **extra},
           "data": {"root": str(tiny_root), "config": str(tiny_root / "remap.yaml"),
                    "class_stats": str(tiny_root / "stats.json"), "num_points": 64, "num_workers": 0},
           "train": {"epochs": 2, "batch_size": 2, "lr": 0.01, "grad_clip": 1.0}}
    out = run(cfg, out_dir=str(tiny_root / "res"), runs_dir=str(tiny_root / "runs"), log=lambda *_: None)
    saved = json.load(open(tiny_root / "res" / f"t_{model}.json"))
    assert saved["test"]["frames"] == 4 and len(saved["history"]) == 2
    assert 0.0 <= saved["test"]["miou"] <= 1.0
    assert np.array(saved["test"]["confusion_rows_true_cols_pred"]).sum() > 0
    assert saved["energy_per_frame"]["timesteps"] == (4 if model.endswith("snn") else 1)
    assert os.path.exists(tiny_root / "runs" / f"t_{model}" / "best.pt")
    assert out["latency_ms_per_frame"] > 0
