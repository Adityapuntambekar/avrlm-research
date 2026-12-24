"""KITTI-format LiDAR loader (SemanticKITTI / SemanticPOSS layout), NumPy only.

sequences/<seq>/velodyne/<frame>.bin   float32 x, y, z, intensity
sequences/<seq>/labels/<frame>.label   uint32: low 16 bits semantic id, high 16 bits instance id
                                        (instance ids are consistent across a sequence)
sequences/<seq>/poses.txt               one 3x4 row-major camera pose per frame
sequences/<seq>/calib.txt               "Tr:" = LiDAR->camera (identity in SemanticPOSS)

Output labels use the fixed AVRLM ids: 0 drivable, 1 static obstacle, 2 dynamic object, 255 ignore.
Points stay ego-centric (UGV at the origin); poses are used only to decide which instances move.
"""
import os
import numpy as np
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def frame_names(seq_dir):
    """Sorted scan names; the k-th name matches line k of poses.txt (SemanticPOSS sequences 01-05
    are numbered from 000001, sequence 00 from 000000)."""
    return sorted(f[:-4] for f in os.listdir(os.path.join(seq_dir, "velodyne")) if f.endswith(".bin"))


MAX_VALID_RANGE_M = 1000.0   # SemanticPOSS 03-05 hold a few corrupt points (|coord| > 10 km); see A2 HANDOFF


def read_scan(seq_dir, name):
    """points (N,4), semantic (N,), instance (N,). Corrupt points (non-finite or beyond
    MAX_VALID_RANGE_M) are kept in place, so indices still match the file, but get semantic 0 and
    instance 0, so they are ignored everywhere downstream."""
    pts = np.fromfile(os.path.join(seq_dir, "velodyne", name + ".bin"), np.float32).reshape(-1, 4)
    lab = np.fromfile(os.path.join(seq_dir, "labels", name + ".label"), np.uint32)
    if len(lab) != len(pts):
        raise ValueError(f"{seq_dir} scan {name}: {len(pts)} points but {len(lab)} labels")
    sem, inst = (lab & 0xFFFF).astype(np.uint16), (lab >> 16).astype(np.uint16)
    with np.errstate(invalid="ignore", over="ignore"):
        bad = ~(np.isfinite(pts[:, :3]).all(1) & (np.abs(pts[:, :3]).max(1) < MAX_VALID_RANGE_M))
    sem[bad] = 0
    inst[bad] = 0
    return pts, sem, inst


def read_poses(seq_dir):
    """LiDAR poses in the world frame, (F, 4, 4): Tr^-1 @ P_cam @ Tr (KITTI convention)."""
    raw = np.loadtxt(os.path.join(seq_dir, "poses.txt"), ndmin=2)
    P = np.tile(np.eye(4), (len(raw), 1, 1))
    P[:, :3, :4] = raw.reshape(-1, 3, 4)
    Tr = np.eye(4)
    calib = os.path.join(seq_dir, "calib.txt")
    if os.path.exists(calib):
        for line in open(calib):
            if line.startswith("Tr:"):
                Tr[:3, :4] = np.array(line.split()[1:], float).reshape(3, 4)
    return np.linalg.inv(Tr) @ P @ Tr


def instance_centroids(seq_dir, names, movable, poses):
    """{(semantic, instance): {frame index: world-frame centroid}} for movable instances (instance id > 0)."""
    if len(poses) != len(names):
        raise ValueError(f"{seq_dir}: {len(names)} scans but {len(poses)} poses")
    out = {}
    movable = np.asarray(movable)
    for f, name in enumerate(names):
        pts, sem, inst = read_scan(seq_dir, name)
        m = np.isin(sem, movable) & (inst > 0)
        if not m.any():
            continue
        key = sem[m].astype(np.int64) << 16 | inst[m]
        uniq, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        c = np.stack([np.bincount(inv, pts[m, d]) / cnt for d in range(3)], 1)
        cw = c @ poses[f][:3, :3].T + poses[f][:3, 3]
        for k, xyz in zip(uniq, cw):
            out.setdefault((int(k >> 16), int(k & 0xFFFF)), {})[f] = xyz
    return out


def moving_mask(centroids, threshold_m, half_window, min_track_m=None):
    """{frame: set of (semantic, instance)} moving in that frame: the centroid's displacement between
    the first and last frame it is seen in [t - h, t + h] exceeds threshold_m, AND the whole track's
    net displacement (first to last sighting) exceeds min_track_m[semantic] (if given)."""
    moving = {}
    min_track_m = {int(k): float(v) for k, v in (min_track_m or {}).items()}
    for key, track in centroids.items():
        fs = np.array(sorted(track))
        xyz = np.stack([track[f] for f in fs])
        if np.linalg.norm(xyz[-1] - xyz[0]) <= min_track_m.get(key[0], 0.0):
            continue
        for i, t in enumerate(fs):
            w = np.flatnonzero(np.abs(fs - t) <= half_window)
            if len(w) >= 2 and np.linalg.norm(xyz[w[-1]] - xyz[w[0]]) > threshold_m:
                moving.setdefault(int(t), set()).add(key)
    return moving


def sample_points(points, crop_m, voxel_m, num_points, rng):
    """Indices into `points`: horizontal crop, one point per voxel, then exactly num_points
    (random subset, or padded by repeats when fewer). Returns (idx, n_after_voxel)."""
    with np.errstate(invalid="ignore", over="ignore"):
        ok = np.isfinite(points[:, :3]).all(1) & (np.abs(points[:, :3]).max(1) < MAX_VALID_RANGE_M)
        keep = np.flatnonzero(ok & (np.hypot(points[:, 0], points[:, 1]) <= crop_m))
    vox = np.floor(points[keep, :3] / voxel_m).astype(np.int64) + (1 << 20)   # 21 bits per axis
    _, first = np.unique(vox[:, 0] << 42 | vox[:, 1] << 21 | vox[:, 2], return_index=True)
    keep = keep[np.sort(first)]
    n = len(keep)
    if n == 0:
        raise ValueError("no points inside the crop")
    sel = rng.choice(n, num_points, replace=n < num_points)
    return keep[sel], n


class KittiFormatDataset:
    """Frames of one split. Item = dict(points (N,4) float32, labels (N,) int64, index (N,) into the
    full scan, seq, frame (index within the sequence), name (scan file stem)). full_labels(i) gives the 3-class labels of every point of the scan."""

    def __init__(self, root, config, split="train", num_points=None, seed=0):
        self.cfg = load_config(config) if isinstance(config, str) else config
        self.root = os.path.join(root, "sequences")
        s = self.cfg["splits"]
        lut = np.full(1 << 16, self.cfg.get("ignore_label", 255), np.int64)
        for k, v in self.cfg["remap"].items():
            lut[int(k)] = v
        self.movable = [int(c) for c in self.cfg["movable"]]
        lut[self.movable] = 1
        self.lut = lut
        self.samp = dict(self.cfg["sampling"])
        if num_points:
            self.samp["num_points"] = num_points
        self.rng = np.random.default_rng(seed)
        self._moving = {}
        self.names = {}
        self.items = []
        seqs = {"test": s["test"], "test_static": s.get("test_static", [])}.get(split, s["train"])
        for seq in seqs:
            self.names[seq] = frame_names(os.path.join(self.root, seq))
            n = len(self.names[seq])
            n_val = int(round(n * s.get("val_fraction", 0.0)))
            if split == "train":
                frames = range(n - n_val)
            elif split == "val":
                frames = range(n - n_val, n)
            elif split in ("test", "test_static"):
                frames = range(n)
            else:
                raise ValueError(split)
            self.items += [(seq, f) for f in frames]

    def __len__(self):
        return len(self.items)

    def moving(self, seq):
        """{frame: set of moving (semantic, instance)} for a sequence, computed once. Without a `moving`
        block in the config the labels already say what moves (SemanticKITTI 252-259): no motion rule."""
        if "moving" not in self.cfg:
            return {}
        if seq not in self._moving:
            d = os.path.join(self.root, seq)
            poses = read_poses(d)
            cents = instance_centroids(d, self.names[seq], self.movable, poses)
            mv = self.cfg["moving"]
            self._moving[seq] = moving_mask(cents, mv["threshold_m"], mv["half_window"],
                                            mv.get("min_track_displacement_m"))
        return self._moving[seq]

    def full_labels(self, i, scan=None):
        seq, f = self.items[i]
        pts, sem, inst = scan if scan is not None else read_scan(os.path.join(self.root, seq), self.names[seq][f])
        lab = self.lut[sem]
        for s_id, i_id in self.moving(seq).get(f, ()):
            lab[(sem == s_id) & (inst == i_id)] = 2
        return pts, lab

    def __getitem__(self, i):
        seq, f = self.items[i]
        pts, lab = self.full_labels(i)
        idx, _ = sample_points(pts, self.samp["crop_m"], self.samp["voxel_m"],
                               self.samp["num_points"], self.rng)
        return dict(points=pts[idx], labels=lab[idx], index=idx, seq=seq, frame=f, name=self.names[seq][f])
