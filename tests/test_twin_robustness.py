import numpy as np
import pandas as pd

from scripts import twin_robustness as tr

N = len(tr.tv.MAIN_LEADS)


def _res(n_clusters, crit=3.0, placebo_t=None):
    t = np.zeros((2, N)) if placebo_t is None else placebo_t
    return {("main", "case"): {"n": np.full((2, N), n_clusters), "crit": crit},
            ("main", "placebo"): {"t": t}}


def _tab(dep, sign):
    return pd.DataFrame({"signal": ["a", "b"], "departure_ms": dep, "sign": sign})


def test_classify_rules():
    primary = pd.DataFrame({"signal": ["a", "b"], "departure_ms": [50.0, 30.0], "sign": [1, -1],
                            "interpreted": [True, False]})
    yes = (_tab([40.0, np.nan], [1, 0]), _res(100))
    no = (_tab([np.nan, np.nan], [0, 0]), _res(100))
    thin = (_tab([np.nan, np.nan], [0, 0]), _res(10))
    wrong_sign = (_tab([40.0, np.nan], [-1, 0]), _res(100))
    assert list(tr.classify(primary, {"c": yes, "g": yes})["robustness"]) == ["robust"]
    assert list(tr.classify(primary, {"c": yes, "g": no})["robustness"]) == ["not robust"]
    assert list(tr.classify(primary, {"c": yes, "g": thin})["robustness"]) == ["robustness not evaluable"]
    assert list(tr.classify(primary, {"c": wrong_sign, "g": yes})["robustness"]) == ["not robust"]
    assert len(tr.classify(primary, {"c": yes})) == 1  # b is not interpreted: never upgraded


def test_placebo_rate_and_gaps():
    t = np.zeros((19, N))
    t[0, :3] = 5.0
    res = {("main", "case"): {"crit": 3.0}, ("main", "placebo"): {"t": t}}
    line, k = tr.placebo_rate(res, [str(i) for i in range(19)])
    assert k == 1 and "1 of 19" in line and "3 of" in line
    kept = pd.DataFrame({"shot_id": [10, 20], "k1": [9, 15], "k2": [8, 14]})
    assert list(tr.gap_groups(kept)) == [True, False]
