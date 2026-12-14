"""A5 go/no-go event split: a static wall + one moving blob, seen from a moving robot.
After pose alignment the ON set must contain the blob and not the wall."""
import numpy as np

from scripts.gonogo_events import align, events

VOX = 0.1


def _pose(x, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    P = np.eye(4)
    P[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    P[0, 3] = x
    return P


def _to_lidar(world, P):
    inv = np.linalg.inv(P)
    return world @ inv[:3, :3].T + inv[:3, 3]


def _scene():
    rng = np.random.default_rng(0)
    # static wall at world x = 20 m, grid spaced on voxel centres so alignment is exact
    ys, zs = np.meshgrid(np.arange(-5, 5, VOX) + VOX / 2, np.arange(0, 2, VOX) + VOX / 2)
    wall = np.stack([np.full(ys.size, 20.05), ys.ravel(), zs.ravel()], 1)
    blob = rng.uniform(-0.3, 0.3, (300, 3))
    return wall, blob


def test_on_set_has_blob_not_wall():
    wall, blob = _scene()
    P0, P1 = _pose(0.0, 0.0), _pose(1.0, 0.0)               # robot drives 1 m forward
    blob0 = blob + [10.0, 3.0, 1.0]
    blob1 = blob + [10.0, 1.0, 1.0]                          # blob moves 2 m sideways
    prev = _to_lidar(np.vstack([wall, blob0]), P0)
    cur = _to_lidar(np.vstack([wall, blob1]), P1)
    on_pt, on_first, n_off = events(cur, align(prev, P0, P1), VOX, crop_m=50.0)
    nw = len(wall)
    assert not on_pt[:nw].any(), "static wall produced ON events after alignment"
    assert on_pt[nw:].all(), "moving blob not fully in the ON set"
    assert len(on_first) > 0 and np.all(on_first >= nw)
    assert n_off > 0                                        # the blob's old place emptied


def test_without_alignment_wall_fires():
    """Sanity: skipping pose alignment makes the static wall look like events."""
    wall, _ = _scene()
    P0, P1 = _pose(0.0, 0.0), _pose(1.0, 0.0)
    on_pt, _, _ = events(_to_lidar(wall, P1), _to_lidar(wall, P0), VOX, crop_m=50.0)
    assert on_pt.mean() > 0.9


def test_identical_scans_no_events():
    wall, blob = _scene()
    pts = np.vstack([wall, blob + 5.0])
    on_pt, on_first, n_off = events(pts, pts, VOX, crop_m=50.0)
    assert not on_pt.any() and len(on_first) == 0 and n_off == 0
