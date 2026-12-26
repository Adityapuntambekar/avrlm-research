"""A7 section B: the 5-point verdicts and the two claims."""
from scripts import a7_taught as t

ci = lambda lead, lo, hi: {"lead": lead, "ci95": [lo, hi]}
both = lambda *a: {b: ci(*a) for b in t.KEY}


def test_five_point_rule():
    assert t.five(ci(.06, .01, .1)) == "better" and t.five(ci(-.06, -.1, -.01)) == "worse"
    assert t.five(ci(.01, -.04, .049)) == "as good as"
    assert t.five(ci(.08, -.01, .2)) == "not resolved" and t.five(ci(.02, -.06, .04)) == "not resolved"
    assert t.five(ci(.04, .01, .07)) == "not resolved"


def test_verdicts():
    base = {"best_control": both(.2, .1, .3), "semantic_control_net": both(-.05, -.1, 0), "semantic_taught_net": both(-.09, -.2, 0),
            "prob_control_net": both(.1, .05, .2), "prob_taught_net": both(.1, .05, .2)}
    v = t.verdicts(base)
    assert v["spikes_can_be_taught_to_show_where_to_look"] and v["own_moving_score"].startswith("better")
    assert "not a better read-out" in t.verdicts({**base, "prob_taught_net": both(0, -.02, .02)})["own_moving_score"]
    assert not t.verdicts({**base, "semantic_taught_net": both(-.11, -.2, 0)})["spikes_can_be_taught_to_show_where_to_look"]
    assert not t.verdicts({**base, "best_control": both(.2, -.01, .3)})["spikes_can_be_taught_to_show_where_to_look"]
    mixed = t.verdicts({**base, "prob_control_net": {"0.1": ci(.1, .05, .2), "0.2": ci(0, -.02, .02)}})
    assert mixed["overall"]["prob_control_net"].startswith("budgets disagree") and mixed["own_moving_score"].startswith("no claim")


def test_networks_are_the_agreed_twelve():
    assert len(t.NETS) == 12 and len(set(t.NETS.values())) == 12
    assert t.NETS["snnC_s0"][0] == "a4rpr_w000" and t.NETS["snnT_s1"] == ("a7t_w10", "pointnet2_snn", 1) and t.NETS["q2C_s0"][0] == "a7t_w00"
