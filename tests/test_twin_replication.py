import numpy as np
import pandas as pd

from scripts import twin_replication as tr


def test_pairs_and_clusters():
    twins = pd.DataFrame({"shot_id": [10, 20, 30], "other": [9, 19, 28]})
    triplets = pd.DataFrame({"shot_id": [10], "k1": [9], "k2": [8]})
    pairs = tr.one_repeat_pairs(twins, triplets)
    assert list(pairs["shot_id"]) == [20, 30] and list(pairs["k1"]) == [19, 28]
    # 40's repeat is 9, which is in the map's cluster with 10: it joins that cluster only through the map
    pairs = pd.DataFrame({"shot_id": [20, 40, 41], "k1": [19, 9, 19]})
    c = tr.joint_clusters(triplets, pairs)
    assert c[0] == c[2] and c[0] != c[1]


def test_pair_series_and_lead():
    stride = tr.td.STRIDE_S
    bins = np.arange(0, 100)
    by = {1: (bins, np.ones((100, 3)) * 2.0), 2: (bins[10:], np.ones((90, 3)))}
    lead, diff, vl, v1 = tr.pair_series(by, 1, 2, t_loss=60 * stride, t_from=20 * stride)
    assert lead.max() <= 40 * stride * 1000 + 1e-6 and np.all(diff == 1.0)
    assert tr.pair_series(by, 1, 3, 1.0) is None
    j = tr.at_lead(lead, lead[5])
    assert j == 5


def test_tests_and_outcomes():
    assert tr.flip_p(np.linspace(1.0, 2.0, 50), n_flips=200) < 0.05
    assert tr.flip_p(np.r_[np.linspace(1, 2, 25), -np.linspace(1, 2, 25)], n_flips=200) > 0.05
    assert tr.h1_outcome(0.01, 100, 900, 40) == "replicated"
    assert tr.h1_outcome(0.3, -500, 600, 40).startswith("smaller than the main-set benchmark")
    assert tr.size_flag(100, 900).startswith("interval reaches") and tr.size_flag(100, 800).startswith("interval below")
    se, pw = tr.power(300)
    assert 440 < se < 460 and 0.6 < pw[923.0] < 0.7
    assert tr.h1_outcome(0.3, -500, 1500, 40) == "inconclusive"
    assert tr.h1_outcome(0.01, 100, 900, 10).startswith("not evaluable")
    assert tr.h2_outcome(0.05, 0.3, 50) == "replicated"
    assert tr.h2_outcome(-0.3, -0.05, 50) == "contradicted"
    assert tr.h2_outcome(-0.1, 0.2, 50) == "inconclusive"
    sh, d = tr.shares_by_cluster(np.array(["L only", "K1 only", "L only", "both on"]), np.array([0, 0, 1, 2]),
                                 "L only", "K1 only", n_boot=50)
    assert np.isclose(sh, 2 / 3) and len(d) == 50
    assert tr.beam_state(2e5, 0.0) == "L only" and tr.beam_state(np.nan, 1.0) == "missing"


def test_joint_share_diff():
    rep = np.array(["L only", "L only", "K1 only", "both on"])
    rep_comp = [1, 1, 2, 3]
    pl = np.array(["L only", "K1 only", "missing"])
    pl_comp = [1, 2, 4]
    d, rs, ps, defined, n_undef, n_rep, n_pl = tr.joint_share_diff(rep, rep_comp, pl, pl_comp, n_boot=200)
    assert np.isclose(rs, 2 / 3) and np.isclose(ps, 0.5) and np.isclose(d, 2 / 3 - 0.5)
    assert n_rep == 2 and n_pl == 2 and len(defined) + n_undef == 200
    # component 1 alone carries rep 2/2 and placebo 1/1: draws of only component 1 give 0 difference
    assert np.all(np.abs(defined) <= 1)
    assert tr.h2_joint_outcome(defined, n_undef, 3, 2, 2).startswith("not evaluable")
    find = tr.union_find(pd.DataFrame({"shot_id": [10], "k1": [9], "k2": [8]}), pd.DataFrame({"shot_id": [20], "k1": [8]}))
    assert find(20) == find(10) and find(9) == find(8)


def test_kept_low_rule():
    from scripts.twin_replication import kept_low
    out = kept_low([700, 500, np.nan, 100], [-800, 800, 800, 0])
    assert out.tolist() == [False, True, False, False]


def test_h1_lines_empty_and_values():
    from scripts.twin_replication import h1_lines
    assert "no pairs" in h1_lines([], [], "x")[0]
    rows = [{"ip": v} for v in np.linspace(100, 1000, 40)]
    line = h1_lines(rows, np.arange(40), "all")[0]
    assert "40 pairs, 40 clusters" in line and "+550 A" in line
