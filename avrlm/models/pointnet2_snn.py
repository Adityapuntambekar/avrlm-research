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
class MultiLevelLeaky(snn.Leaky):
    """LIF that emits 0..levels spikes per timestep (multi-level / graded spikes, after Castagnetti
    et al. 2025, arXiv:2510.24637). The spike count is the sum of `levels` threshold steps at
    1x..levels x the threshold: forward = clamp(floor(mem / thr), 0, levels) (up to ties), backward =
    the sum of the surrogate gradients of the steps. Reset by subtraction removes count x threshold.
    levels=1 is exactly snn.Leaky. Still an snn.Leaky, so resets, the ANN twin and the energy meter
    treat it as a spiking layer; the meter counts a count of c as c accumulates."""

    def __init__(self, *args, levels=3, **kw):
        super().__init__(*args, **kw)
        self.levels = levels

    def _count(self, mem):
        return sum(self.spike_grad(mem - (l + 1) * self.threshold) for l in range(self.levels))

    def fire(self, mem):
        return self._count(mem) * self.graded_spikes_factor

    def mem_reset(self, mem):
        return self._count(mem).clone().detach()


def lif(beta, threshold, levels=1):
    if levels > 1:
        return MultiLevelLeaky(beta=beta, threshold=threshold, spike_grad=surrogate.fast_sigmoid(),
                               init_hidden=True, levels=levels)
    return snn.Leaky(beta=beta, threshold=threshold, spike_grad=surrogate.fast_sigmoid(), init_hidden=True)


class SpikingMLP(nn.Module):
    """1x1 conv -> BN -> LIF, repeated. conv = Conv2d for grouped (B,C,S,K) input, else Conv1d."""

    def __init__(self, c_in, widths, dims, beta, threshold, levels=1):
        super().__init__()
        Conv, BN = (nn.Conv2d, nn.BatchNorm2d) if dims == 2 else (nn.Conv1d, nn.BatchNorm1d)
        layers = []
        for c in widths:
            layers += [Conv(c_in, c, 1, bias=False), BN(c), lif(beta, threshold, levels)]
            c_in = c
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Blend(nn.Module):
    """3-NN inverse-distance interpolation: feat (B, C, S) -> (B, C, N). No parameters.
    count_macs tells avrlm.energy.EnergyMeter the work (whole batch; the meter divides by B):
    k multiply-adds per channel per output point."""

    def forward(self, feat, idx, w):
        return (gather(feat, idx) * w.unsqueeze(1)).sum(-1)

    @staticmethod
    def count_macs(inputs, output):
        return output.numel() * inputs[1].shape[-1]             # whole batch: B * C * N * k


def _sub_conv(conv, cols):
    """A 1x1 conv holding the given input-channel columns of `conv` (no bias, as in SpikingMLP)."""
    sub = type(conv)(len(cols), conv.out_channels, 1, bias=False).to(conv.weight.device, conv.weight.dtype)
    with torch.no_grad():
        sub.weight.copy_(conv.weight[:, cols])
    return sub


class SplitSA(nn.Module):
    """First conv of an SA block, split by input kind (exact: a 1x1 conv is a sum over input channels).
    `spk` sees only the gathered spikes; `stat` sees the time-invariant analog inputs (relative xyz,
    and at level 0 the raw intensity) and is computed once per forward, then reused every timestep."""

    def __init__(self, conv, n_spike):
        super().__init__()
        c_in = conv.in_channels
        self.spk = _sub_conv(conv, list(range(n_spike))) if n_spike else None
        self.stat = _sub_conv(conv, list(range(n_spike, c_in)))
        self.cache = None

    def forward(self, spikes, static):
        if self.cache is None:
            self.cache = self.stat(static)
        return self.cache if self.spk is None else self.cache + self.spk(spikes)


class SplitFP(nn.Module):
    """First conv of an FP block. Original: conv(cat[blend(up), skip, (xyz)]). Here, exactly:
    blend(conv_up(up)) + conv_skip(skip) [+ conv_stat(cat[skip, xyz]) when skip is analog].
    conv_up runs on the S coarse points' spikes (cheap accumulates); the blend weights sum to 1
    and both maps are linear, so W @ blend(up) == blend(W @ up)."""

    def __init__(self, conv, c_up, skip_static):
        super().__init__()
        c_in = conv.in_channels
        self.up = _sub_conv(conv, list(range(c_up)))
        self.blend = Blend()
        rest = list(range(c_up, c_in))
        self.spk = None if skip_static else _sub_conv(conv, rest)
        self.stat = _sub_conv(conv, rest) if skip_static else None
        self.cache = None

    def forward(self, up, idx, w, skip, static):
        z = self.blend(self.up(up), idx, w)
        if self.stat is not None:
            if self.cache is None:
                self.cache = self.stat(static)
            return z + self.cache
        return z + self.spk(skip)


def split_spiking_inputs(model):
    """Convert a trained PointNet2SNN in place so every synaptic layer after the input sees only
    spikes, and time-invariant analog inputs are multiplied once per forward (see SplitSA, SplitFP).
    The outputs are unchanged (tests/v2/test_split_exact.py). Returns the model."""
    for i, mlp in enumerate(model.sa):
        n_spike = 0 if i == 0 else mlp.net[0].in_channels - 3
        mlp.net[0] = SplitSA(mlp.net[0], n_spike)
    for lvl, mlp in enumerate(model.fp):
        c_up = (model.sa[-1] if lvl == 0 else model.fp[lvl - 1]).net[-2].num_features
        mlp.net[0] = SplitFP(mlp.net[0], c_up, skip_static=lvl == len(model.fp) - 1)
    model.split = True
    return model


class PointNet2SNN(nn.Module):
    def __init__(self, n_classes=3, in_features=4, beta=0.9, threshold=0.5, train_T=1, infer_T=4,
                 npoints=(4096, 1024, 256), radii_m=(0.5, 1.0, 2.0), k=32, coord_scale_m=50.0,
                 widths=((32, 32, 64), (64, 64, 128), (128, 128, 256)), fp_widths=((256, 256), (128, 128), (128, 128)),
                 readout_beta=0.9, chunk=1024, spike_levels=1):
        super().__init__()
        self.train_T, self.infer_T = train_T, infer_T
        self.npoints, self.k, self.chunk = npoints, k, chunk
        self.radii = [r / coord_scale_m for r in radii_m]
        extra = in_features - 3                                    # features besides xyz (intensity)
        self.sa = nn.ModuleList()
        c_prev, sa_out = extra, [extra]
        for w in widths:
            self.sa.append(SpikingMLP(c_prev + 3, w, 2, beta, threshold, spike_levels))   # + relative xyz
            c_prev = w[-1]
            sa_out.append(c_prev)
        self.fp = nn.ModuleList()
        c_up = sa_out[-1]
        for lvl, w in enumerate(fp_widths):
            skip = sa_out[-2 - lvl]
            self.fp.append(SpikingMLP(c_up + skip + (3 if lvl == len(fp_widths) - 1 else 0), w, 1, beta, threshold, spike_levels))
            c_up = w[-1]
        self.head = nn.Conv1d(c_up, n_classes, 1)
        self.readout_beta = readout_beta
        self.fp_blend = nn.ModuleList(Blend() for _ in fp_widths)    # no parameters: checkpoints unchanged
        self.split = False                                           # set by split_spiking_inputs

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
            elif isinstance(mod, (SplitSA, SplitFP)):
                mod.cache = None

    def forward(self, x):
        self.reset_state()
        xyz = x[:, :3].transpose(1, 2).contiguous()                # (B, N, 3)
        feat0 = x[:, 3:]                                           # (B, extra, N)
        levels, interp = self._geometry(xyz)
        if self.split:
            return self._forward_split(x, feat0, levels, interp)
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
                up = self.fp_blend[lvl](up, idx, w)                # (B, C, N_level)
                parts = [up, skip] + ([x[:, :3]] if lvl == len(self.fp) - 1 else [])
                up = mlp(torch.cat(parts, 1))
            cur = self.head(up)
            mem = cur if mem is None else self.readout_beta * mem + cur
            acc = acc + mem
        return (acc / T).unsqueeze(0)

    def _forward_split(self, x, feat0, levels, interp):
        """Same maths as forward(), after split_spiking_inputs: analog inputs only reach the cached
        `stat` convs; everything recomputed per timestep sees spikes."""
        static = []
        for i, (pts, ci, cxyz, nb) in enumerate(levels):           # time-invariant analog inputs
            rel = gather(pts.transpose(1, 2), nb) - cxyz.transpose(1, 2).unsqueeze(-1)
            static.append(torch.cat([gather(feat0, nb), rel], 1) if i == 0 else rel)
        fp_static = torch.cat([feat0, x[:, :3]], 1)                # skip of the last FP level + xyz
        mem, acc, T = None, 0, self.num_steps
        for _ in range(T):
            feats, f = [None], None
            for i, ((pts, ci, cxyz, nb), mlp) in enumerate(zip(levels, self.sa)):
                z = mlp.net[0](None if i == 0 else gather(f, nb), static[i])
                f = mlp.net[1:](z).amax(-1)
                feats.append(f)
            up = f
            last = len(self.fp) - 1
            for lvl, ((idx, w), mlp) in enumerate(zip(interp, self.fp)):
                z = mlp.net[0](up, idx, w, feats[-2 - lvl], fp_static if lvl == last else None)
                up = mlp.net[1:](z)
            cur = self.head(up)
            mem = cur if mem is None else self.readout_beta * mem + cur
            acc = acc + mem
        return (acc / T).unsqueeze(0)
