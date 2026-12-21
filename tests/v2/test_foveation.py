"""A6 foveation: shared-origin fine indices, per-parent near-zone membership, policies, evaluation."""
import numpy as np

from avrlm.mapping.foveation import (COARSE, FINE, choose, evaluate_scan, fine_ij, near_parent_mask, parent_ij,
                                     parent_scores, summarise, _key)


def test_fine_cells_nest_in_parent_with_no_seam():
    g = np.random.default_rng(0)
    xy = g.uniform(-12, 12, (5000, 2))
    xy = np.r_[xy, [[10.0, 0.0], [9.999999, 0.0], [-0.0000001, 0.0], [0.4999999, 0.0]]]
    f, p = fine_ij(xy), parent_ij(xy)
    assert np.array_equal(np.floor_divide(f, 10), p)                       # every fine cell inside its parent
    lo = f * FINE
    assert np.all(xy >= lo - 1e-9) and np.all(xy < lo + FINE + 1e-9)        # and actually contains the point


def test_near_zone_is_decided_per_parent():
    ij = np.array([[19, 0], [20, 0], [-21, 0]])                             # centres 9.75, 10.25, -10.25 m
    assert near_parent_mask(ij).tolist() == [True, False, False]


def _scene():
    """Ground plane plus a person-sized blob of dynamic points at (3, 3) with a 1.7 m top."""
    g = np.random.default_rng(1)
    ground = np.c_[g.uniform(-9, 9, (20000, 2)), np.zeros(20000)]
    blob = np.c_[g.normal(3, 0.08, (2000, 2)), g.uniform(0, 1.7, 2000)]
    xyz = np.r_[ground, blob]
    lab = np.r_[np.zeros(20000, int), np.full(2000, 2)]
    return xyz, lab


def test_semantic_policy_refines_the_moving_object_first():
    xyz, lab = _scene()
    uk, sig = parent_scores(xyz, lab, np.ones(len(lab)))
    chosen = choose(uk, sig, "semantic", budget=0.01)
    blob_parents = np.unique(_key(parent_ij(xyz[lab == 2, :2])))
    assert len(chosen) >= len(blob_parents)
    assert np.isin(blob_parents, chosen).all()                          # every moving-object cell is refined
    top = choose(uk, sig, "semantic", budget=len(blob_parents) / len(uk))
    assert np.isin(top, blob_parents).all()                             # and ranked ahead of plain ground


def test_refining_the_object_improves_its_cells_and_costs_few_cells():
    xyz, lab = _scene()
    g = np.random.default_rng(2)
    sub = g.choice(len(xyz), 8000, replace=False)                        # the "sampled" points
    uk, sig = parent_scores(xyz[sub], lab[sub], np.ones(len(sub)))
    none = summarise([evaluate_scan(xyz, lab, xyz[sub], lab[sub], uk[:0])])
    sem = summarise([evaluate_scan(xyz, lab, xyz[sub], lab[sub], choose(uk, sig, "semantic", 0.02))])
    full = summarise([evaluate_scan(xyz, lab, xyz[sub], lab[sub], uk)])
    assert sem["iou_dynamic"] > none["iou_dynamic"]
    assert sem["fine_cells_per_scan"] < 0.2 * full["fine_cells_per_scan"]
    assert sem["iou_dynamic"] >= 0.8 * full["iou_dynamic"]


def test_budget_one_equals_all():
    xyz, lab = _scene()
    uk, sig = parent_scores(xyz, lab, np.ones(len(lab)))
    assert np.array_equal(choose(uk, sig, "random", 1.0, np.random.default_rng(0)), uk)
