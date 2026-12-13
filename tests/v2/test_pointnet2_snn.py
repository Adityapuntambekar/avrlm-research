"""A4: Spiking PointNet++ geometry, shapes, timestep trick, ANN twin, and the small-overfit sanity test."""
import os

import numpy as np
import pytest
import torch
import snntorch as snn

from avrlm.models.pointnet2_snn import PointNet2SNN, ball_query, farthest_point_sample, three_nn_weights
from avrlm.models.twins import make_ann_twin

SMALL = dict(npoints=(128, 32, 8), radii_m=(5.0, 10.0, 20.0), k=8,
             widths=((16, 16), (32, 32), (64, 64)), fp_widths=((64,), (32,), (32,)))


def test_fps_spreads_points():
    xyz = torch.tensor([[[0, 0, 0], [0.01, 0, 0], [1, 0, 0], [0, 1, 0], [0.02, 0, 0]]], dtype=torch.float)
    idx = farthest_point_sample(xyz, 3)[0].tolist()
    assert idx[0] == 0 and set(idx[1:]) == {2, 3}


def test_ball_query_respects_radius():
    xyz = torch.tensor([[[0, 0, 0], [0.1, 0, 0], [5, 0, 0]]], dtype=torch.float)
    nb = ball_query(xyz, xyz[:, :1], radius=0.5, k=3)[0, 0].tolist()
    assert 2 not in nb and set(nb) <= {0, 1}                      # far point replaced by nearest


def test_three_nn_weights_sum_to_one_and_exact_hit():
    src = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]]], dtype=torch.float)
    idx, w = three_nn_weights(src[:, :1], src)
    assert torch.allclose(w.sum(-1), torch.ones(1, 1))
    assert idx[0, 0, 0] == 0 and w[0, 0, 0] > 0.99


def test_shapes_timesteps_and_twin():
    torch.manual_seed(0)
    m = PointNet2SNN(train_T=1, infer_T=3, **SMALL)
    x = torch.rand(2, 4, 256) * 2 - 1
    m.train()
    assert m.num_steps == 1 and m(x).shape == (1, 2, 3, 256)
    m.eval()
    assert m.num_steps == 3 and m(x).shape == (1, 2, 3, 256)
    a = make_ann_twin(m)
    assert not any(isinstance(z, snn.Leaky) for z in a.modules())
    assert a.train_T == a.infer_T == 1 and m.infer_T == 3
    assert a(x).shape == (1, 2, 3, 256)


def _toy_scene(n, g):
    """Learnable 3-class scene: flat ground, a wall, and compact blobs (stand-ins for people)."""
    ground = np.c_[g.uniform(-1, 1, (n // 2, 2)), np.full(n // 2, -0.2)]
    wall = np.c_[np.full(n // 4, 0.6), g.uniform(-1, 1, n // 4), g.uniform(-0.2, 0.4, n // 4)]
    nb = n - n // 2 - n // 4
    centers = g.uniform(-0.5, 0.3, (4, 2))
    blob = np.c_[centers[g.integers(0, 4, nb)] + g.normal(0, 0.01, (nb, 2)), g.uniform(-0.2, 0.0, nb)]
    xyz = np.r_[ground, wall, blob].astype(np.float32)
    lab = np.r_[np.zeros(n // 2), np.ones(n // 4), np.full(nb, 2)].astype(np.int64)
    x = np.c_[xyz, np.full((n, 1), 0.1, np.float32)].T
    return torch.from_numpy(x), torch.from_numpy(lab)


@pytest.mark.skipif(os.environ.get("AVRLM_SKIP_SLOW") == "1", reason="slow on CPU")
@pytest.mark.parametrize("kind", ["snn", "ann"])
def test_overfits_10_frames(kind):
    """SPEC A4 acceptance: overfit a 10-frame subset to > 90% point accuracy."""
    torch.manual_seed(0)
    g = np.random.default_rng(0)
    data = [_toy_scene(512, g) for _ in range(10)]
    X = torch.stack([d[0] for d in data])
    Y = torch.stack([d[1] for d in data])
    m = PointNet2SNN(train_T=1, infer_T=2, coord_scale_m=1.0, npoints=(128, 32, 8), radii_m=(0.1, 0.25, 0.6), k=16,
                     widths=((16, 16), (32, 32), (64, 64)), fp_widths=((64,), (32,), (32,)))
    if kind == "ann":
        m = make_ann_twin(m)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(150):
        m.train()
        loss = torch.nn.functional.cross_entropy(m(X).sum(0), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        acc = (m(X).sum(0).argmax(1) == Y).float().mean().item()
    assert acc > 0.9, acc
