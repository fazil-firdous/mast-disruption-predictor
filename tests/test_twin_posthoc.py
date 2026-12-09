import numpy as np
import pandas as pd

from scripts import twin_posthoc as tp


def test_detectable_scale():
    dc = np.zeros((1, 2, 100))
    dc[0, 0] = np.r_[np.full(50, 1.0), np.full(50, -1.0)]
    dc[0, 1, 20:] = np.nan  # only 20 clusters -> below MIN_CLUSTERS
    m = tp.detectable(dc, 3.0)
    assert np.isclose(m[0, 0], 3.0 * 1.4826 / 10) and np.isnan(m[0, 1])
    assert np.isclose(tp.detectable(dc, 3.0, tp.Z80)[0, 0], (3.0 + tp.Z80) * 1.4826 / 10)


def test_flow_counts():
    bins = np.arange(10)
    v = np.zeros((10, len(tp.td.SIGNALS)))
    by = {1: (bins, v), 2: (bins, v), 3: (bins, v)}
    trip = pd.DataFrame({"shot_id": [1, 1, 5], "k1": [2, 9, 2], "k2": [3, 3, 3]})
    f = tp.flow(trip, by, {1: 10 * tp.td.STRIDE_S, 5: np.nan}, {})
    assert f["no finite loss time"] == 1 and f["a shot without windows"] == 1 and f["analysed"] == 1


def test_informative_nulls_and_predicted_lead():
    t = pd.DataFrame({"signal": ["a", "b", "c", "ref"], "departure_ms": [np.nan, 10.0, np.nan, np.nan],
                      "power_note": [np.nan, np.nan, "low power (skewed)", np.nan]})
    assert tp.informative_nulls(t) == ["a"]
    leads = np.array([10.0, 20.0, 30.0, 40.0])
    assert tp.predicted_lead(np.array([3, 2, 1, 0.0]), np.full(4, 1.5), leads) == 20.0
    assert np.isnan(tp.predicted_lead(np.zeros(4), np.ones(4), leads))
    assert tp.predicted_lead(np.full(4, 2.0), np.ones(4), leads) == 40.0


def test_median_interval():
    m, lo, hi, n = tp.median_interval(np.r_[np.arange(50.0), np.nan], n_boot=200)
    assert n == 50 and lo <= m <= hi and m == 24.5


def test_spearman_interval_and_case_skew():
    x = np.arange(100.0)
    rho, lo, hi, n = tp.spearman_interval(x, 2 * x + 1, n_boot=100)
    assert np.isclose(rho, 1.0) and n == 100 and lo <= rho <= hi + 1e-12
    assert np.isnan(tp.spearman_interval(x[:10], x[:10])[0])
    rng = np.random.default_rng(0)
    dc = np.exp(rng.normal(0, 1, (1, 3, 200)))  # positively skewed
    res = {("main", "case"): {"dc": dc}, ("main", "placebo"): {"dc": -dc}}
    assert tp.case_skew(res, 0) > 1 and tp.tv.placebo_skew(res, 0) < -1


def test_mean_interval():
    m, lo, hi, n = tp.mean_interval(np.r_[np.arange(10.0), np.nan], n_boot=200)
    assert n == 10 and m == 4.5 and lo <= m <= hi


def test_correlation_lines():
    names = list(tp.td.SIGNALS)
    rng = np.random.default_rng(0)
    dc = rng.normal(size=(len(names), 1, 80))
    res = {("main", "case"): {"dc": dc}, ("main", "placebo"): {"dc": dc}}
    lines = tp.correlation_lines(res, names, 0)
    assert len(lines) == 6 and "case" in lines[0] and "placebo" in lines[3]


def test_split_by_zero():
    ref = np.array([0.0, 0.0, 5.0, np.nan, 0.0])
    ip = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    parts = tp.split_by_zero(ref, ip)
    assert list(parts["zero"]) == [1.0, 2.0] and list(parts["non-zero"]) == [3.0]


def test_strict_zero_and_paired_diff():
    diff = np.array([0.0, 0.0, 1.0, -1.0, 0.0, np.nan])
    cluster = np.array([0, 0, 1, 1, 2, 3])
    present, zero = tp.strict_zero(diff, cluster, 4)
    assert list(present) == [True, True, True, False] and list(zero) == [True, False, True, False]
    a, b = np.array([1.0, 2.0, 3.0, np.nan]), np.array([0.0, 1.0, 1.0, 5.0])
    d, lo, hi = tp.paired_mean_diff(a, b, n_boot=200)
    assert np.isclose(d, 2.0 - 1.75) and lo <= hi


def test_sign_share_and_within_rank_corr():
    sh, lo, hi, p, n = tp.sign_share(np.r_[np.ones(30), -np.ones(10), np.zeros(5), np.nan])
    assert n == 40 and sh == 0.75 and lo < 0.75 < hi and p < 0.01
    x = np.r_[np.arange(10.0), np.arange(10.0) + 100]
    g = np.r_[np.zeros(10), np.ones(10)]
    rho, n = tp.within_rank_corr(x, x[::-1].copy() * 0 + np.r_[np.arange(10.0), np.arange(10.0)], g)
    assert n == 20 and np.isclose(rho, 1.0)


def test_map_extremes_and_stratum_contrast():
    import collections
    R = collections.namedtuple("R", "shot_id k1 k2")
    rng = np.random.default_rng(1)
    ns = len(tp.td.SIGNALS)
    col = [(R(3 * j, 3 * j + 1, 3 * j + 2), np.arange(10, 310, 5.0), rng.normal(0, 1, (60, ns)),
            rng.normal(0, 1, (60, ns))) for j in range(60)]
    kept = pd.DataFrame([r._asdict() for r, *_ in col])
    old = tp.tv.N_FLIPS
    tp.tv.N_FLIPS = 200
    try:
        ext = tp.map_extremes(col, tp.tv.clusters(kept), ns)
    finally:
        tp.tv.N_FLIPS = old
    for crit, top, cell, p in ext.values():
        assert top > 0 and 0 <= p <= 1 and len(cell) == 2
    track_c, track_p = np.r_[np.ones(30), np.full(30, 5.0)], np.zeros(60)
    beam = np.r_[np.zeros(30), np.ones(30)]
    rows = tp.stratum_contrast(track_c, track_p, beam, beam, n_strata=2, n_boot=100)
    assert len(rows) == 2 and rows[0][5] == 1.0 and rows[1][5] == 5.0


def test_kelly_beam_state_shift():
    x = np.r_[np.zeros(80), np.full(20, 10.0)]
    assert tp.kelly(np.arange(101.0)) == 0.0 and tp.kelly(x) > 0
    assert tp.beam_state(2e6, 0.0) == "later on, earlier off" and tp.beam_state(0, 0) == "both off"
    assert tp.beam_state(np.nan, 1e6) == "missing" and tp.beam_state(1e6, 1e6) == "both on"
    a = np.arange(100.0) + 5
    rows = tp.shift_function(a, np.arange(100.0), qs=(10, 50, 90), n_boot=100)
    assert all(np.isclose(d, 5.0) and lo <= d <= hi for _, _, _, d, lo, hi in rows)


def test_trimmed_words_top():
    a = np.r_[np.arange(10.0), 1000.0]
    assert tp.trimmed_mean(a, 0.1) < np.mean(a)
    ta, tb, d, lo, hi = tp.paired_trimmed(np.arange(20.0) + 3, np.arange(20.0), n_boot=100)
    assert np.isclose(d, 3.0)
    assert tp.words_in("Deliberate VDE, beam trip", tp.EXPERIMENT_WORDS) == ["deliberate", "vde"]
    assert tp.words_in(None, tp.EXPERIMENT_WORDS) == []
    cluster = np.array([0, 0, 1, 2])
    case_row = np.array([1.0, -5.0, 2.0, np.nan])
    assert tp.top_triplets(np.array([3.0, 2.0, np.nan]), case_row, cluster, n_top=2) == [1, 2]


def test_standardised_median_and_boot():
    assert tp.weighted_median([1.0, 2.0, 3.0], [1, 1, 1]) == 2.0
    assert tp.weighted_median([1.0, 2.0, 3.0], [0, 0, 1]) == 3.0
    # case: 3 'both on' at 0 and 1 'later on' at 10; placebo: 1 'both on' at 0 and 3 'later on' at 10
    ip_c = np.array([0.0, 0.0, 0.0, 10.0])
    st_c = np.array(["both on"] * 3 + ["later on, earlier off"])
    ip_p = np.array([0.0, 10.0, 10.0, 10.0])
    st_p = np.array(["both on"] + ["later on, earlier off"] * 3)
    w, mc, mp = tp.standardised_median(ip_c, st_c, ip_p, st_p)
    assert mc == 0.0 and mp == 10.0 and w == 10.0
    assert np.isclose(tp.later_on_share(np.array(["later on, earlier off"] * 3 + ["later off, earlier on"])), 0.75)
    lo, hi = tp.cluster_boot(np.array([0, 0, 1, 1]), lambda i: float(len(i)), n_boot=50)
    assert lo == hi == 4.0


def test_ess_and_kept_ok():
    assert np.isclose(tp.ess([1, 1, 1, 1]), 4.0)
    assert tp.ess([1, 0, 0, 0]) == 1.0
    ip = np.array([[700.0, 500.0, np.nan], [700.0, 700.0, 700.0]])
    ref = np.array([[700.0, 700.0, 700.0], [-700.0, 700.0, np.nan]])
    assert list(tp.kept_ok(ip, ref)) == [True, False, True]


def test_kept_low_mask():
    from collections import namedtuple
    Row = namedtuple("Row", "shot_id k1 k2")
    stride = tp.td.STRIDE_S
    bins = np.arange(0, 200)
    good = np.column_stack([np.full(200, 700e3), np.full(200, 700e3)])
    low = good.copy()
    low[:, 0] = 300e3
    by = {1: (bins, good), 2: (bins, low), 3: (bins, good)}
    t_loss = {1: 150 * stride}
    lead = (t_loss[1] - bins[100:150] * stride) * 1000
    keep, role = tp.kept_low_mask([(Row(1, 2, 3), lead, None, None)], t_loss, by)
    i10 = tp.tv.MAIN_LEADS.index(10)
    assert not keep[i10, 0] and role[i10, 0] == "K1"


def test_programme_gap():
    from scripts.twin_posthoc import programme_gap
    assert abs(programme_gap(593e3, -500e3) - 93 / 593) < 1e-9
    assert np.isnan(programme_gap(np.nan, 1.0)) and np.isnan(programme_gap(0.0, 0.0))


def test_draw_shift_final_writes_files(tmp_path):
    import pandas as pd
    rows = [(h, q, 0.0, 0.0, 100.0 * q, 50.0 * q, 150.0 * q) for h in (10, 160) for q in (5, 25, 50, 75, 95)]
    frame = pd.DataFrame(rows, columns=["lead_ms", "quantile", "case", "placebo", "difference", "lo", "hi"])
    path = str(tmp_path / "s1")
    tp.draw_shift_final(frame, path)
    assert (tmp_path / "s1.png").exists() and (tmp_path / "s1.pdf").exists()
