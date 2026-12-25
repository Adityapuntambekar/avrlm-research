"""A7: attention loss, resolution probe, rules, and the scoring loop on a synthetic scene."""
import numpy as np
import pytest
import torch

import scripts.a7_paper as a7
from avrlm.models.pointnet2_snn import PointNet2SNN
from avrlm.models.twins import make_q2_twin
from avrlm.train import SpikeAttentionLoss


def _net(q2):
    torch.manual_seed(0)
    m = PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                     widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                     threshold=0.2, chunk=64, spike_levels=3)
    return (make_q2_twin(m, 3) if q2 else m).train()


@pytest.mark.parametrize("q2", [False, True])
def test_attention_loss_teaches_moving_points_to_spike_more(q2):
    m = _net(q2)
    x = torch.rand(2, 4, 256, generator=torch.Generator().manual_seed(1)) * 2 - 1
    y = torch.where(x[:, 0] > 0.6, 2, 0)
    y[:, :5] = 255
    att = SpikeAttentionLoss(m, 1.0)
    opt = torch.optim.Adam(m.parameters(), 5e-3)

    def gap():
        m(x)
        r = att.out.mean(1)
        return (r[y == 2].mean() - r[y == 0].mean()).item()
    before, first = gap(), None
    for _ in range(80):
        m(x)
        loss = att(y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first and gap() > before + 0.1


def test_attention_loss_is_zero_without_moving_points():
    m = _net(False)
    att = SpikeAttentionLoss(m, 1.0)
    m(torch.rand(1, 4, 256))
    loss = att(torch.zeros(1, 256, dtype=torch.long))
    loss.backward()
    assert loss.item() == 0


def test_rules():
    ci = [0.01, 0.1]
    assert a7.clearance_verdict(0.04, 0.9, 0.3, ci) == "detail does not improve free space"
    assert a7.clearance_verdict(0.06, 0.75, 0.3, ci) == "supported"
    assert a7.clearance_verdict(0.06, 0.75, 0.70, ci) != "supported" and a7.clearance_verdict(0.06, 0.6, 0.3, ci) != "supported"
    assert a7.clearance_verdict(0.06, 0.75, 0.3, [-0.01, 0.1]) == "improvement not resolved on this sequence"
    q = {b: dict.fromkeys(a7.KEY, 0.2) for b in a7.BLOCKS} | {"nearest": {"0.1": 0.25, "0.2": 0.35}}
    assert not a7.blocks_rule(q)[1]
    q["sa2"] = {"0.1": 0.5, "0.2": 0.46}
    assert a7.blocks_rule(q) == ("sa2", True)
    q["sa2"] = {"0.1": 0.9, "0.2": 0.44}                                   # must beat nearest by 0.10 at both budgets
    assert a7.blocks_rule(q) == ("sa2", False)
    g = lambda sp: {"spike_density": dict.fromkeys(a7.KEY, sp), "semantic": dict.fromkeys(a7.KEY, 0.88), "nearest": dict.fromkeys(a7.KEY, 0.4)}
    assert a7.passes(g(0.79)) and not a7.passes(g(0.77))


def _scan(seed):
    g = np.random.default_rng(seed)
    ground = np.c_[g.uniform(-9, 9, (30000, 2)), g.normal(0, .01, 30000)]
    people = []
    for c in ((3.2, 3.2), (-4.3, 2.1), (6.1, -5.2)):                   # tall in the middle, lower at the edge
        o = g.normal(0, 0.1, (600, 2))
        people.append(np.c_[o + c, np.clip(1.7 - 4 * np.hypot(*o.T), 0.2, None)])
    pts = np.concatenate([ground, *people])
    return np.c_[pts, np.full(len(pts), 50.0)], np.r_[np.zeros(30000, np.int64), np.full(1800, 2)]


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Two fake scans behind the dataset interface, and a prediction file: labels right, spikes uninformative."""
    scans = [_scan(0), _scan(1)]

    class Raw:
        root, names, items = "", {"02": ["a", "b"]}, [("02", 0), ("02", 1)]

        def full_labels(self, f, scan):
            return scans[f]
    monkeypatch.setattr(a7.a6, "dataset", lambda split: (None, Raw()))
    monkeypatch.setattr(a7, "read_scan", lambda *_: None)
    g = np.random.default_rng(5)
    idx = np.stack([g.choice(31800, 8000, replace=False) for _ in scans])
    d = {"frames": np.array([0, 1]), "index": idx}
    for s in a7.SEEDS:
        d[f"snn_s{s}|pred"] = np.stack([lab[i] for (_, lab), i in zip(scans, idx)])
        d[f"snn_s{s}|conf"] = np.full(idx.shape, 0.9)
        d[f"snn_s{s}|sa"] = d[f"snn_s{s}|fp"] = g.random(idx.shape)
    p = tmp_path / "p.npz"
    np.savez(p, **d)
    return str(p)


def test_scoring_end_to_end(world):
    models = [f"snn_s{s}" for s in a7.SEEDS]
    jobs = [("semantic", "semantic", None), ("nearest", "nearest", None), ("spike_density", "spike_density", "sa"),
            ("points", "spike_density", "points"), ("sa3_own", "spike_density", "sa3_own")]
    rows = a7.score("val", world, models, jobs, extra=a7.perfect_signals)
    r = a7.table(rows)["snn_s0"]
    assert r["semantic"]["1.0"][a7.C] < r["semantic"]["0.0"][a7.C]                  # detail helps
    assert a7.share(r["semantic"], "0.05", a7.H) > 0.9 > 0.5 > a7.share(r["spike_density"], "0.05", a7.H)
    assert a7.share(r["points"], "0.1", a7.H) > 0.9                                  # a perfect per-point signal works
    ci = a7.block_ci(rows, "snn", ("semantic", "0.0"), ("semantic", "0.1"), n=50, block=1)
    assert ci["ci95_m"][0] <= ci["diff_m"] <= ci["ci95_m"][1] and ci["diff_m"] > 0


@pytest.mark.parametrize("q2", [False, True])
def test_block_tap_matches_spike_tap(q2):
    m = _net(q2)
    x = torch.rand(1, 4, 256) * 2 - 1
    with torch.no_grad():
        for _ in range(60):                                                # settles BN and the 2-bit steps
            m(x)
        m.eval()
        m.infer_T = 1
        old, new = a7.a6.SpikeTap(m), a7.BlockTap(m)
        m(x)
        r, (sa, fp) = new.per_point(), old.per_point()
    assert set(r) == set(a7.BLOCKS) and all(v.shape == (256,) and 0 <= v.min() and 0 < v.max() <= 3 + 1e-4 for v in r.values())
    assert torch.allclose(r["sa3"], sa) and torch.allclose(r["fp3"], fp)


def test_auc():
    pos = np.array([0, 0, 1, 1], bool)
    assert a7.auc(np.array([0., 1, 2, 3]), pos) == 1 and a7.auc(np.array([3., 2, 1, 0]), pos) == 0
    assert a7.auc(np.ones(4), pos) == 0.5


def test_truelabel_detail_helps(world, monkeypatch, tmp_path):
    monkeypatch.setattr(a7.a6, "NPZ", world.replace("p.npz", "{}.npz"))
    monkeypatch.setattr(a7, "OUT", str(tmp_path))
    import json, shutil
    shutil.copy(world, world.replace("p.npz", "val.npz"))
    a7.truelabel("val")
    r = json.load(open(tmp_path / "truelabel_val.json"))["results"]
    assert r["1.0"]["clearance_mae_m"] < r["0.0"]["clearance_mae_m"] and r["1.0"]["true_area_m2_per_scan"] > 0


def test_control_signals_are_cell_values():
    xyz = np.array([[1.1, 1.1, 0.2], [1.2, 1.3, 1.0], [2.1, 1.1, 0.5]])
    s = a7.control_signals(xyz, None, np.array([10., 30., 7.], np.float32))
    assert np.allclose(s["max_height"], [1.0, 1.0, 0.5]) and np.allclose(s["height_range"], [0.8, 0.8, 0])
    assert np.allclose(s["point_count"], [2, 2, 1]) and np.allclose(s["mean_intensity"], [20, 20, 7])


def test_controls_rule():
    g = lambda a, b: {"0.1": a, "0.2": b}
    assert a7.controls_rule(g(.5, .75), g(.3, .6)) == "activity carries more than simple geometry"
    assert "does better than" in a7.controls_rule(g(.5, .75), g(.65, .9))
    assert "no better than" in a7.controls_rule(g(.5, .75), g(.3, .7)) and "no better than" in a7.controls_rule(g(.5, .75), g(.55, .9))


def test_seed_runs_pair_each_taught_network_with_its_control():
    r = a7.seed_runs(1.0)
    assert len(r) == len(set(r)) == 10 and ("snn", 1.0, 0) not in r and [k for k, _, _ in r] == ["snn"] * 4 + ["q2"] * 6
    assert all(a[0] == b[0] and a[2] == b[2] and (a[1], b[1]) == (1.0, 0.0) for a, b in zip(r[::2], r[1::2]))
    assert a7.taught_name("snn", 0.0, 1)[0] == "a7t_w00" and a7.taught_name("snn", 1.0, 1)[0] == "a7t_w10"


def test_equal_memory_choice():
    from avrlm.mapping.foveation import choose_fine, fine_cost, parent_scores
    uk, cost, order = np.arange(4), np.array([5, 4, 3, 1]), np.array([0, 1, 2, 3])      # 13 fine cells in total
    pick = lambda b: list(choose_fine(uk, cost, order, b))
    assert pick(8 / 13) == [0, 2]                                                        # 1 does not fit, 2 does
    assert pick(0) == [] and pick(1) == [0, 1, 2, 3]
    xyz = np.array([[1.01, 1.01, 0], [1.02, 1.02, 1], [1.11, 1.01, 0], [2.01, 1.01, 0], [30, 30, 0]])
    k, _ = parent_scores(xyz, np.zeros(5, int), np.ones(5))
    assert sorted(fine_cost(xyz, k)) == [1, 2]                                           # far cells are not counted
    assert np.allclose(a7.control_signals(xyz, None, np.ones(5))["points_per_fine_cell"], [1.5, 1.5, 1.5, 1, 1])


def test_equal_memory_scoring_keeps_the_budget(world):
    jobs = [("semantic", "semantic", None), ("point_count", "spike_density", "point_count"), ("oracle", "oracle", None)]
    rows = a7.score("val", world, ["snn_s0"], jobs, extra=a7.control_signals, clearance=False, fine=True)
    for n in ("semantic", "point_count", "oracle"):
        for b in map(str, a7.FINE_BUDGETS):
            assert all(r["cells_fine"] <= float(b) * f["cells_fine"] + 1e-6 for r, f in zip(rows["snn_s0", n, b], rows["snn_s0", n, "1.0"]))
    same = a7.g_ci(rows, (["snn_s0"], "semantic", "0.1"), (["snn_s0"], "semantic", "0.1"), n=20, block=1)
    assert same["lead"] == 0 and same["ci95"] == [0, 0]
    r = a7.table(rows)["snn_s0"]
    d = a7.g_ci(rows, (["snn_s0"], "semantic", "0.1"), (["snn_s0"], "point_count", "0.1"), n=20, block=1)
    assert np.isclose(d["lead"], a7.share(r["semantic"], "0.1", a7.H) - a7.share(r["point_count"], "0.1", a7.H))


def test_memory_rule():
    ci = lambda x, lo: {"lead": x, "ci95": [lo, 1]}
    assert a7.memory_rule({"0.1": ci(.12, .02), "0.2": ci(.10, .01)})
    assert not a7.memory_rule({"0.1": ci(.12, -.01), "0.2": ci(.2, .1)}) and not a7.memory_rule({"0.1": ci(.3, .2), "0.2": ci(.09, .05)})


def test_no_run_starts_that_cannot_finish():
    from datetime import datetime
    t = lambda h, m: datetime(2026, 12, 25, h, m)
    assert a7.time_left_for_a_run("2026-12-25 23:00", t(21, 45)) and not a7.time_left_for_a_run("2026-12-25 23:00", t(21, 46))
    assert not a7.time_left_for_a_run("2026-12-24 23:00", t(9, 0))                       # yesterday's time starts nothing
