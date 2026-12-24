"""A7.1 clearance measure: hand-checkable scenes."""
import numpy as np

from avrlm.mapping.clearance import CAP_M, evaluate_clearance, moving_region, reference, summarise_clearance
from avrlm.mapping.foveation import _key, parent_ij


def _scene():
    """Drivable grid at every 5 cm cell of x 1..5, y 1..5 plus a 20 x 20 cm person inside parent (6, 6)."""
    c = np.arange(1.025, 5, 0.05)
    gx, gy = np.meshgrid(c, c, indexing="ij")
    xy = np.c_[gx.ravel(), gy.ravel()]
    person = np.all((xy > 3.15) & (xy < 3.35), 1)
    return np.c_[xy, person * 1.7], np.where(person, 2, 0)


def _run(xyz, lab, keys, pred=None):
    return summarise_clearance([evaluate_clearance(reference(xyz, lab), xyz, lab if pred is None else pred, keys)])


def test_perfect_when_refined():
    xyz, lab = _scene()
    r = _run(xyz, lab, np.unique(_key(parent_ij(xyz[:, :2]))))
    assert r["clearance_mae_m"] == 0 and r["unsafe_share"] == 0 and r["outline_miss_m"] == 0 and r["outline_bloat_m"] == 0
    assert np.isclose(r["blocked_area_m2_per_scan"], 0.04)                  # the 20 x 20 cm person


def test_coarse_cell_drops_a_minority_person():
    xyz, lab = _scene()                                                      # 16 of 100 cells: majority is ground
    none = np.zeros(0, np.int64)
    assert len(moving_region(xyz, lab, none)) == 0
    r = _run(xyz, lab, none)
    assert r["outline_miss_m"] == CAP_M and r["unsafe_share"] > 0.5


def test_coarse_cell_bloats_a_majority_person():
    xyz, lab = _scene()
    w = np.where(lab == 2, 20, 1)                                            # many more points on the person
    xyz, lab = np.repeat(xyz, w, 0), np.repeat(lab, w)
    r = _run(xyz, lab, np.zeros(0, np.int64))
    assert np.isclose(r["blocked_area_m2_per_scan"], 0.25)                   # the whole 50 cm cell
    assert r["outline_miss_m"] == 0 and r["outline_bloat_m"] > 0 and r["unsafe_share"] == 0


def test_invented_object_is_charged_but_not_unsafe():
    xyz, lab = _scene()
    lab = np.zeros_like(lab)
    pred = lab.copy()
    pred[np.all(np.abs(xyz[:, :2] - 2.0) < 0.1, 1)] = 2
    r = _run(xyz, lab, np.unique(_key(parent_ij(xyz[:, :2]))), pred)
    assert r["clearance_mae_m"] > 0.3 and r["unsafe_share"] == 0 and r["outline_bloat_m"] == CAP_M


def test_no_moving_objects_gives_no_probes():
    xyz, lab = _scene()
    r = _run(xyz, np.zeros_like(lab), np.zeros(0, np.int64))
    assert r["probes"] == 0 and r["clearance_mae_m"] == 0
