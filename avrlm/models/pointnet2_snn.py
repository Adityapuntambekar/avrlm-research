"""Spiking PointNet++ for per-point segmentation (SPEC A4), plain PyTorch (no compiled ops).

Encoder: 3 set-abstraction (SA) levels. Each picks centroids by farthest point sampling (FPS),
gathers K=32 neighbours within a radius (0.5 / 1.0 / 2.0 m), runs a shared 1x1 MLP with a LIF
neuron after every layer, and max-pools over the neighbours.
Decoder: 3 feature-propagation (FP) levels: 3-NN inverse-distance interpolation + skip + spiking
MLP. Head: 1x1 conv into a non-spiking leaky-integrator readout (membrane averaged over T = logits).

Time: the same input is presented at every timestep (direct encoding). The geometry (FPS, ball
query, 3-NN weights) does not depend on time and is computed once per forward. Spiking PointNet
trick (Ren et al., NeurIPS 2023): train with train_T (default 1), infer with infer_T (default 4).

Memory: distance matrices are computed in row chunks, so peak memory is bounded by `chunk`.
Coordinates arrive normalised by the 50 m crop (see avrlm.train.TorchFrames), so radii in metres
are divided by `coord_scale_m`.
Output: (1, B, n_classes, N) logits, so avrlm.train.logits_of (sum over dim 0) works unchanged.
"""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


# ---------------------------------------------------------------- geometry (no gradients)
@torch.no_grad()
def farthest_point_sample(xyz, m):
    """xyz (B, N, 3) -> indices (B, m). Deterministic start at point 0."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(m):
        idx[:, i] = far
        c = xyz[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


@torch.no_grad()
def ball_query(xyz, centers, radius, k, chunk=1024):
    """K nearest points within `radius` of each center; slots beyond the radius repeat the nearest.
    xyz (B, N, 3), centers (B, S, 3) -> (B, S, k) indices into N."""
    out = []
    k = min(k, xyz.shape[1])
    for s in range(0, centers.shape[1], chunk):
        d = torch.cdist(centers[:, s:s + chunk], xyz)               # (B, c, N)
        dk, ik = d.topk(k, dim=-1, largest=False)
        ik = torch.where(dk <= radius, ik, ik[..., :1].expand_as(ik))
        out.append(ik)
    return torch.cat(out, 1)


@torch.no_grad()
def three_nn_weights(dst, src, chunk=2048):
    """For each dst point, its 3 nearest src points and inverse-distance weights.
    dst (B, N, 3), src (B, S, 3) -> idx (B, N, 3), w (B, N, 3)."""
    idx, ws = [], []
    k = min(3, src.shape[1])
    for s in range(0, dst.shape[1], chunk):
        d, i = torch.cdist(dst[:, s:s + chunk], src).topk(k, dim=-1, largest=False)
        w = 1.0 / (d + 1e-8)
        ws.append(w / w.sum(-1, keepdim=True))
        idx.append(i)
    return torch.cat(idx, 1), torch.cat(ws, 1)


def gather(feat, idx):
    """feat (B, C, N), idx (B, ...) -> (B, C, ...)."""
    B, C, _ = feat.shape
    flat = idx.reshape(B, 1, -1).expand(-1, C, -1)
    return feat.gather(2, flat).reshape(B, C, *idx.shape[1:])


# ---------------------------------------------------------------- spiking blocks
def lif(beta, threshold):
    return snn.Leaky(beta=beta, threshold=threshold, spike_grad=surrogate.fast_sigmoid(), init_hidden=True)


class SpikingMLP(nn.Module):
    """1x1 conv -> BN -> LIF, repeated. conv = Conv2d for grouped (B,C,S,K) input, else Conv1d."""

    def __init__(self, c_in, widths, dims, beta, threshold):
        super().__init__()
        Conv, BN = (nn.Conv2d, nn.BatchNorm2d) if dims == 2 else (nn.Conv1d, nn.BatchNorm1d)
        layers = []
        for c in widths:
            layers += [Conv(c_in, c, 1, bias=False), BN(c), lif(beta, threshold)]
            c_in = c
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PointNet2SNN(nn.Module):
    def __init__(self, n_classes=3, in_features=4, beta=0.9, threshold=0.5, train_T=1, infer_T=4,
                 npoints=(4096, 1024, 256), radii_m=(0.5, 1.0, 2.0), k=32, coord_scale_m=50.0,
                 widths=((32, 32, 64), (64, 64, 128), (128, 128, 256)), fp_widths=((256, 256), (128, 128), (128, 128)),
                 readout_beta=0.9, chunk=1024):
        super().__init__()
        self.train_T, self.infer_T = train_T, infer_T
        self.npoints, self.k, self.chunk = npoints, k, chunk
        self.radii = [r / coord_scale_m for r in radii_m]
        extra = in_features - 3                                    # features besides xyz (intensity)
        self.sa = nn.ModuleList()
        c_prev, sa_out = extra, [extra]
        for w in widths:
            self.sa.append(SpikingMLP(c_prev + 3, w, 2, beta, threshold))   # + relative xyz
            c_prev = w[-1]
            sa_out.append(c_prev)
        self.fp = nn.ModuleList()
        c_up = sa_out[-1]
        for lvl, w in enumerate(fp_widths):
            skip = sa_out[-2 - lvl]
            self.fp.append(SpikingMLP(c_up + skip + (3 if lvl == len(fp_widths) - 1 else 0), w, 1, beta, threshold))
            c_up = w[-1]
        self.head = nn.Conv1d(c_up, n_classes, 1)
        self.readout_beta = readout_beta

    @property
    def num_steps(self):
        return self.train_T if self.training else self.infer_T

    @num_steps.setter
    def num_steps(self, t):          # used by make_ann_twin (T -> 1)
        self.train_T = self.infer_T = t

    def _geometry(self, xyz):
        """All time-independent indices: per SA level centroids + neighbours, per FP level 3-NN."""
        levels, cur = [], xyz
        for npt, r in zip(self.npoints, self.radii):
            npt = min(npt, cur.shape[1])
            ci = farthest_point_sample(cur, npt)
            cxyz = torch.gather(cur, 1, ci.unsqueeze(-1).expand(-1, -1, 3))
            nb = ball_query(cur, cxyz, r, self.k, self.chunk)
            levels.append((cur, ci, cxyz, nb))
            cur = cxyz
        interp = [three_nn_weights(levels[i][0], levels[i][2], self.chunk * 2) for i in range(len(levels) - 1, -1, -1)]
        return levels, interp

    def reset_state(self):
        # snntorch.utils.reset only finds LIF layers that are direct children; ours sit in Sequentials
        for mod in self.modules():
            if isinstance(mod, snn.Leaky):
                mod.reset_mem()

    def forward(self, x):
        self.reset_state()
        xyz = x[:, :3].transpose(1, 2).contiguous()                # (B, N, 3)
        feat0 = x[:, 3:]                                           # (B, extra, N)
        levels, interp = self._geometry(xyz)
        mem = None
        T = self.num_steps
        acc = 0
        for _ in range(T):
            feats, f = [feat0], feat0
            for (pts, ci, cxyz, nb), mlp in zip(levels, self.sa):
                rel = gather(pts.transpose(1, 2), nb) - cxyz.transpose(1, 2).unsqueeze(-1)   # (B,3,S,K)
                g = torch.cat([gather(f, nb), rel], 1)
                f = mlp(g).amax(-1)                                # max over neighbours -> (B, C, S)
                feats.append(f)
            up = f
            for lvl, ((idx, w), mlp) in enumerate(zip(interp, self.fp)):
                skip = feats[-2 - lvl]
                up = (gather(up, idx) * w.unsqueeze(1)).sum(-1)    # (B, C, N_level)
                parts = [up, skip] + ([x[:, :3]] if lvl == len(self.fp) - 1 else [])
                up = mlp(torch.cat(parts, 1))
            cur = self.head(up)
            mem = cur if mem is None else self.readout_beta * mem + cur
            acc = acc + mem
        return (acc / T).unsqueeze(0)
