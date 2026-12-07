import numpy as np
import pandas as pd

from scripts import twin_balance as tb


def _s(values, t0=0.0, dt=0.001):
    v = np.asarray(values, dtype=float)
    return np.arange(len(v)) * dt + t0, v


def test_pair_stats_and_means():
    t = np.linspace(0, 0.3, 301)
    a, b = (t, 1.0 + t), (t, 1.0 + 1.1 * t)
    st, rms, ma, mb = tb.pair_stats(a, b, 0.2)
    assert st == "both" and 0 < rms < 0.05 and ma < mb
    assert tb.pair_stats(None, b, 0.2)[0] == "missing"
    assert np.isnan(tb.mean_until(a, 0.0, 0.01))  # under the minimum overlap


def test_summarise_standardised_difference():
    rows = [{"arm": "case L-K1", "variable": "x", "state": "both", "rms": 0.005, "ma": 2.0, "mb": 1.0},
            {"arm": "case L-K1", "variable": "x", "state": "both", "rms": 0.05, "ma": 3.0, "mb": 2.0},
            {"arm": "placebo K1-K2", "variable": "x", "state": "missing", "rms": np.nan, "ma": np.nan, "mb": np.nan}]
    t = tb.summarise(rows).set_index(["variable", "arm"])
    c = t.loc[("x", "case L-K1")]
    assert c["under_1pct"] == 0.5 and c["under_10pct"] == 1.0
    assert np.isclose(c["std_diff"], 1.0 / np.std([2.0, 3.0, 1.0, 2.0]))
    assert np.isnan(t.loc[("x", "placebo K1-K2"), "std_diff"])


def test_beam_rows():
    trip = pd.DataFrame({"shot_id": [3], "k1": [2], "k2": [1]})
    w = pd.DataFrame({"shot_id": [3, 3, 2, 1], "t_end": [0.1, 0.5, 0.1, 0.1], "pnbi_mean": [2.0, 9.0, 1.0, 1.0]})
    rows = tb.beam_rows(trip, w, {3: 0.3})
    assert rows[0]["ma"] == 2.0 and rows[0]["mb"] == 1.0 and rows[1]["mb"] == 1.0


def test_smd_and_interval():
    ma, mb = np.array([2.0, 3.0, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(tb.smd(ma, mb), 1.0 / np.std(np.concatenate([ma, mb])))
    lo, hi = tb.smd_interval(ma, mb, np.array([0, 0, 1, 1]), n_boot=50)
    assert lo <= tb.smd(ma, mb) <= hi
    assert np.isnan(tb.smd_interval(ma, mb, np.zeros(4))[0])
