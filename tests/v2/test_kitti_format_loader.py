"""A2 acceptance: KITTI-format loader on a synthetic 2-frame fixture (no real data).

World: a parked car at (10, 0) and a car driving from (0, 10) to (2, 10). Between the frames the
UGV moves 1 m along x and turns 90 deg left, so in ego coordinates BOTH cars shift; only the pose
transform can tell which one really moved.
"""
import os
import numpy as np
import pytest

from avrlm.data import KittiFormatDataset, load_config, sample_points
from avrlm.data.kitti_format import read_poses

CFG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "remap_semposs.yaml")
YAW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
POSES = [(np.eye(3), np.zeros(3)), (YAW, np.array([1.0, 0.0, 0.0]))]


def blob(center, n=20, s=0.2):
    g = np.random.default_rng(len(center) + n)
    return np.asarray(center, float) + g.uniform(-s, s, (n, 3))


def world_objects(frame):
    return [  # (semantic, instance, world centre)
        (22, 0, (5.0, 5.0, -1.5)), (9, 0, (-5.0, 3.0, 0.0)), (0, 0, (3.0, -6.0, 0.0)),
        (20, 0, (-3.0, -3.0, 0.0)), (4, 0, (6.0, -2.0, 0.0)),
        (7, 5, (10.0, 0.0, 0.0)),                      # parked car
        (7, 6, (0.0 + 6.0 * frame, 10.0, 0.0)),        # moving car, 6 m per frame (> 5 m track rule)
        (7, 7, (-10.0, 0.0 + 1.0 * frame, 0.0)),       # parked car, partial-view centroid drift 1 m
    ]


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "sequences"
    for seq in ("00", "02", "03"):
        s = d / seq
        (s / "velodyne").mkdir(parents=True)
        (s / "labels").mkdir()
        rows = []
        start = 0 if seq == "00" else 1                     # real 01-05 start at 000001
        for f, (R, t) in enumerate(POSES):
            pts, lab = [], []
            for sem, inst, c in world_objects(f):
                w = blob(c)
                pts.append((w - t) @ R)                 # world -> ego: R^T (w - t)
                lab.append(np.full(len(w), (inst << 16) | sem, np.uint32))
            xyz = np.concatenate(pts).astype(np.float32)
            xyzi = np.hstack([xyz, np.ones((len(xyz), 1), np.float32)])
            xyzi.tofile(s / "velodyne" / f"{f + start:06d}.bin")
            np.concatenate(lab).tofile(s / "labels" / f"{f + start:06d}.label")
            rows.append(np.hstack([R, t[:, None]]).ravel())
        np.savetxt(s / "poses.txt", np.array(rows))
        (s / "calib.txt").write_text("Tr: 1 0 0 0 0 1 0 0 0 0 1 0\n")
    return str(tmp_path)


def labels_by_object(ds, i):
    pts, lab = ds.full_labels(i)
    seq, f = ds.items[i]
    sem = np.fromfile(os.path.join(ds.root, seq, "labels", ds.names[seq][f] + ".label"), np.uint32)
    out = {}
    for code in np.unique(sem):
        vals = np.unique(lab[sem == code])
        assert len(vals) == 1, "one object must get one label"
        out[(int(code) & 0xFFFF, int(code) >> 16)] = int(vals[0])
    return out


def test_label_split_and_remap(root):
    ds = KittiFormatDataset(root, CFG, split="test")
    got = labels_by_object(ds, 0)
    assert got[(22, 0)] == 0          # ground -> drivable
    assert got[(9, 0)] == 1           # plants -> static
    assert got[(0, 0)] == 255         # unlabeled -> ignore
    assert got[(20, 0)] == 255        # unlisted id -> ignore
    assert got[(4, 0)] == 1           # person without instance id: cannot be tracked -> static


def test_moving_instance_from_poses(root):
    ds = KittiFormatDataset(root, CFG, split="test")
    for i in range(2):
        got = labels_by_object(ds, i)
        assert got[(7, 6)] == 2, "driving car must be dynamic"
        assert got[(7, 5)] == 1, "parked car must stay static although it shifts in ego coords"
        assert got[(7, 7)] == 1, "1 m centroid drift passes the window test but fails the 5 m track rule"


def test_read_poses_applies_calib(root, tmp_path):
    seq = os.path.join(root, "sequences", "00")
    open(os.path.join(seq, "calib.txt"), "w").write("Tr: 0 -1 0 0 0 0 -1 0 1 0 0 0\n")
    Tr = np.eye(4)
    Tr[:3, :4] = np.array([0, -1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0.0]).reshape(3, 4)
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = POSES[1]
    assert np.allclose(read_poses(seq)[1], np.linalg.inv(Tr) @ P @ Tr)


def test_test_split_is_02_and_static_split_is_03(root):
    assert {q for q, _ in KittiFormatDataset(root, CFG, split="test").items} == {"02"}
    assert {q for q, _ in KittiFormatDataset(root, CFG, split="test_static").items} == {"03"}


def test_splits_and_sampling(root):
    cfg = load_config(CFG)
    cfg["splits"]["train"] = ["00"]                               # fixture has only 00, 02 and 03
    cfg["splits"]["val_fraction"] = 0.5
    tr, va = (KittiFormatDataset(root, cfg, split=s) for s in ("train", "val"))
    assert tr.items == [("00", 0)] and va.items == [("00", 1)]   # contiguous hold-out at the end
    item = KittiFormatDataset(root, CFG, split="test", num_points=64)[1]
    assert item["points"].shape == (64, 4) and item["points"].dtype == np.float32
    assert item["labels"].shape == (64,) and item["labels"].dtype == np.int64
    pts, lab = KittiFormatDataset(root, CFG, split="test").full_labels(1)
    assert np.array_equal(item["labels"], lab[item["index"]])      # back-projection indices


def test_corrupt_points_are_ignored(tmp_path):
    from avrlm.data import read_scan
    d = tmp_path / "s"
    (d / "velodyne").mkdir(parents=True)
    (d / "labels").mkdir()
    np.array([[1, 2, 0, 1], [3e38, 0, 0, 1], [0, 0, np.nan, 1]], np.float32).tofile(d / "velodyne" / "000000.bin")
    np.array([(5 << 16) | 7] * 3, np.uint32).tofile(d / "labels" / "000000.label")
    pts, sem, inst = read_scan(str(d), "000000")
    assert sem.tolist() == [7, 0, 0] and inst.tolist() == [5, 0, 0]
    idx, n = sample_points(pts, 50, 0.1, 4, np.random.default_rng(0))
    assert n == 1 and set(idx) == {0}


def test_sample_points_crop_and_voxel():
    rng = np.random.default_rng(0)
    p = np.array([[0, 0, 0, 1], [0.01, 0, 0, 1], [60, 0, 0, 1], [1, 1, 0, 1]], np.float32)
    idx, n = sample_points(p, crop_m=50, voxel_m=0.1, num_points=4, rng=rng)
    assert n == 2                      # duplicate voxel merged, 60 m point cropped
    assert set(idx) <= {0, 3}
