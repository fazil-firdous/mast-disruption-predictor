import numpy as np
import pandas as pd

from scripts import landmark_mast_eq_schedule as es


def test_schedule_at_counts_age_gap_and_failures():
    conv = np.array([0.100, 0.105, 0.120, 0.150])
    fail = np.array([0.112])
    s = es.schedule_at(conv, fail, np.array([0.095, 0.120, 0.160]))
    # before the first reconstruction: nothing in the window, no age, no gap
    assert s["S1"][0] == 0 and np.isnan(s["S2"][0]) and np.isnan(s["S3"][0])
    # at 0.120: window (0.100, 0.120] holds 0.105 and 0.120 (0.100 is on the open edge)
    assert s["S1"][1] == 2 and abs(s["S2"][1]) < 1e-12
    assert abs(s["S3"][1] - np.median([0.005, 0.015])) < 1e-12 and s["S4"][1] == 1
    # at 0.160: only 0.150 in the window, age 10 ms, no failure
    assert s["S1"][2] == 1 and abs(s["S2"][2] - 0.010) < 1e-12 and s["S4"][2] == 0


def test_no_level1_times_gives_missing():
    s = es.schedule_at(None, None, np.array([0.1, 0.2]))
    assert all(np.isnan(v).all() for v in s.values())


def test_add_schedule_and_delay():
    table = pd.DataFrame({"shot_id": [1, 1, 1], "time": [0.100, 0.110, 0.130], "converged": [True, True, False]})
    times = es.schedule_times(table)
    assert np.allclose(times[1][0], [0.105, 0.115]) and np.allclose(times[1][1], [0.135])
    frame = pd.DataFrame({"shot_id": [1, 1, 2], "t_end": [0.115, 0.140, 0.2]})
    out = es.add_schedule(frame, times)
    assert out.loc[0, "S1"] == 2 and out.loc[1, "S4"] == 1 and abs(out.loc[1, "S2"] - 0.025) < 1e-12
    assert np.isnan(out.loc[2, "S1"])


def test_arm_columns_keep_values_out_of_schedule_arm():
    full = ["t_since_start", "sol_mean", "q95_mean", "li_last", "has_q95", "has_li", "ne_mean", "li_slope_long"]
    arms = es.arm_columns(full, ["t_since_start", "sol_mean"])
    assert "q95_mean" not in arms["M+S"] and "li_slope_long" not in arms["M+S"]
    assert {"S1", "S2", "S3", "S4", "has_q95"} <= set(arms["M+S"])
    assert {"q95_mean", "li_last", "li_slope_long", "has_q95"} <= set(arms["M+E"]) and "ne_mean" not in arms["M+E"]
    assert set(arms["M+S+E"]) == set(arms["M+S"]) | set(arms["M+E"])


def test_gains_for_sees_a_planted_schedule_signal():
    rng = np.random.default_rng(0)
    n_shots, rows = 160, []
    for s in range(n_shots):
        for k in range(40):
            y = int(k >= 30)
            rows.append({"shot_id": s, "t_since_start": k * 0.005, "sol_mean": rng.standard_normal(),
                         "S1": float(y * 2 + rng.integers(0, 2)), "S2": rng.random(), "S3": np.nan, "S4": 0.0,
                         "has_q95": 1.0, "q95_mean": rng.standard_normal(), "y": y})
    frame = pd.DataFrame(rows)
    arms = es.arm_columns(["t_since_start", "sol_mean", "q95_mean", "has_q95"], ["sol_mean"])
    part = np.where(frame["shot_id"] % 4 == 0, "test", "train")
    gains, counts = es.gains_for(frame, part, arms)
    assert gains[("M+S", "M")] > 0.01 and counts["decisions"] == 40 * 40
    assert abs(gains[("M+S+E", "M+S")]) < 0.01  # pure-noise values add nothing beyond the schedule
