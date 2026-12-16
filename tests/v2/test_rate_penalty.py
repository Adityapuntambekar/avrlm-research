"""Optional firing-rate penalty (avrlm.train.RatePenalty)."""
import torch

from avrlm.models.pointnet2_snn import PointNet2SNN
from avrlm.train import RatePenalty


def _model(threshold):
    torch.manual_seed(0)
    return PointNet2SNN(npoints=(64, 16, 4), radii_m=(0.3, 0.6, 1.2), k=8, coord_scale_m=1.0,
                        widths=((8, 8, 16), (16, 16, 32), (32, 32, 64)), fp_widths=((32, 32), (16, 16), (16, 16)),
                        threshold=threshold, chunk=64).train()


def _x():
    return torch.rand(2, 4, 256, generator=torch.Generator().manual_seed(1)) * 2 - 1


def test_penalty_positive_and_has_gradient_when_firing_above_target():
    m = _model(threshold=0.05)                        # low threshold: fires a lot
    pen = RatePenalty(m, weight=1.0, target=0.05)
    m(_x()).sum().backward(retain_graph=True)          # normal forward fills pen.rates
    for p in m.parameters():
        p.grad = None
    loss, rate = pen()
    assert rate > 0.05 and loss.item() > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    assert pen.rates == []


def test_penalty_zero_below_target():
    m = _model(threshold=0.5)
    pen = RatePenalty(m, weight=1.0, target=0.99)
    m(_x())
    loss, rate = pen()
    assert loss.item() == 0.0 and rate < 0.99


def test_distill_loss_zero_iff_same_and_pulls_student_to_teacher():
    from avrlm.train import distill_loss
    g = torch.Generator().manual_seed(0)
    t = torch.randn(2, 3, 50, generator=g)
    assert distill_loss(t.clone(), t, 2.0).abs() < 1e-6
    s = torch.randn(2, 3, 50, generator=g, requires_grad=True)
    loss = distill_loss(s, t, 2.0)
    assert loss > 0
    loss.backward()
    with torch.no_grad():
        s2 = s - 0.5 * s.grad
    assert distill_loss(s2, t, 2.0) < loss
