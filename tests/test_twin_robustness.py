import numpy as np
import pandas as pd

from scripts import twin_robustness as tr

N = len(tr.tv.MAIN_LEADS)


def _res(n_clusters, case_t=0.0, crit=3.0):
    t = np.zeros((2, N))
    t[0, :5] = case_t
    return {("main", "case"): {"n": np.full((2, N), n_clusters), "crit": crit, "t": t},
            ("main", "placebo"): {"t": np.zeros((2, N))}}


def _tab(dep, sign):
    return pd.DataFrame({"signal": ["a", "b"], "departure_ms": dep, "sign": sign})


def test_classify_rules():
    primary = pd.DataFrame({"signal": ["a", "b"], "departure_ms": [50.0, 30.0], "sign": [1, -1],
                            "interpreted": [True, False]})
    yes = (_tab([40.0, np.nan], [1, 0]), _res(100, case_t=4.0))  # rejects at 50 ms (lead index 4)
    no = (_tab([np.nan, np.nan], [0, 0]), _res(100))
    thin = (_tab([np.nan, np.nan], [0, 0]), _res(10))
    wrong_sign = (_tab([40.0, np.nan], [-1, 0]), _res(100, case_t=-4.0))
    assert list(tr.classify(primary, {"c": yes, "g": yes})["robustness"]) == ["robust"]
    assert list(tr.classify(primary, {"c": yes, "g": no})["robustness"]) == ["not robust"]
    assert list(tr.classify(primary, {"c": yes, "g": thin})["robustness"]) == ["robustness not evaluable"]
    assert list(tr.classify(primary, {"c": wrong_sign, "g": yes})["robustness"]) == ["not robust"]
    assert len(tr.classify(primary, {"c": yes})) == 1  # b is not interpreted: never upgraded
    out = tr.classify(primary, {"c": yes, "g": yes})
    assert out["c own lead"].iloc[0] == 40.0


def test_placebo_rate_and_gaps():
    t = np.zeros((19, N))
    t[0, :3] = 5.0
    res = {("main", "case"): {"crit": 3.0}, ("main", "placebo"): {"t": t}}
    line, k = tr.placebo_rate(res, [str(i) for i in range(19)])
    assert k == 1 and "1 of 19" in line and "3 of" in line
    kept = pd.DataFrame({"shot_id": [10, 20], "k1": [9, 15], "k2": [8, 14]})
    assert list(tr.gap_groups(kept)) == [True, False]


def test_beam_matching_rules():
    assert tr.rms_mismatch(None)[0] != tr.rms_mismatch(None)[0]  # NaN
    assert tr.rms_mismatch((None, np.array([np.nan, np.nan]), np.array([0.0, 0.0]))) == (0.0, 0.0)
    good = (None, np.array([0.05, 0.05]), np.array([0.0, 0.1]))
    bad = (None, np.array([0.3, 0.3]), np.array([0.0, 0.0]))
    assert list(tr.beam_matched([good, bad, None])) == [0]


def test_classify_with_missing_secondary():
    primary = pd.DataFrame({"signal": ["a", "b"], "departure_ms": [50.0, 30.0], "sign": [1, -1],
                            "interpreted": [True, False]})
    yes = (_tab([40.0, np.nan], [1, 0]), _res(100, case_t=4.0))
    out = tr.classify(primary, {"c": yes, "g": yes, "b": None})
    assert list(out["robustness"]) == ["robustness not evaluable"] and out["b"].iloc[0] == "not evaluable"


def test_beam_wording_min_clusters_and_hash():
    primary = pd.DataFrame({"signal": ["a", "b"], "departure_ms": [50.0, 30.0], "sign": [1, -1],
                            "interpreted": [True, False]})
    yes = (_tab([40.0, np.nan], [1, 0]), _res(100, case_t=4.0))
    no = (_tab([np.nan, np.nan], [0, 0]), _res(80))
    out = tr.classify(primary, {"cell-matched": yes, "gap-matched": yes, "beam-matched": no})
    assert out["robustness"].iloc[0] == "not robust to beam matching"
    assert out["beam-matched min clusters"].iloc[0] == 80
    t = pd.DataFrame({"signal": ["b", "a"], "departure_ms": [np.nan, 50.0], "sign": [0, 1], "far_flag": [False, False],
                      "placebo_departure_ms": [np.nan, np.nan], "placebo_skew": [0.1, 0.2], "sign_ok": [True, True]})
    assert tr.decision_hash(t) == tr.decision_hash(t.iloc[::-1])
    t2 = t.copy()
    t2.loc[1, "departure_ms"] = 60.0
    assert tr.decision_hash(t) != tr.decision_hash(t2)
    t3 = t.copy()
    t3.loc[1, "placebo_skew"] = 0.2 + 1e-12  # last-bit change: hash and tolerance both pass
    assert tr.decisions_match(t, t3)[:2] == (True, True)
    t3.loc[1, "placebo_skew"] = 0.21
    assert tr.decisions_match(t, t3)[:2] == (True, False)


def test_composition():
    kept = pd.DataFrame({"shot_id": [1, 2, 3, 4]})
    line = tr.composition(kept, {1: 0.2, 2: 0.3, 3: 0.4, 4: 0.5}, {1: "M5", 2: "M5", 3: "M6", 4: "M6"})
    assert "M5 50%" in line and "0.350" in line
