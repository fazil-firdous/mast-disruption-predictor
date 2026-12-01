import numpy as np
import pandas as pd

from scripts import landmark_mast as lm


def fake_windows(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        lost = s % 2 == 0
        tq = rng.uniform(0.25, 0.45)
        for t in np.arange(0.05, tq + 0.03, 0.005):
            x = rng.standard_normal()
            sig = x + (2.0 if lost and tq - t < 0.1 else 0.0)
            rows.append({"shot_id": 1000 + s, "t_end": round(t, 6), "disrupted": lost and s % 4 == 0,
                         "candidate": lost and s % 4 == 2, "t_quench": tq if lost else np.nan,
                         "t_since_start": t, "ref_mean": 1.0, "sig": sig,
                         "split": "train" if s % 5 else "test", "split_temporal": "train" if s < 80 else "test"})
    return pd.DataFrame(rows)


def test_landmark_frame_labels():
    frame, late = lm.landmark_frame(fake_windows(20))
    to_go = frame["t_quench"] - frame["t_end"]
    assert (to_go > lm.LEAD_S).all() and late > 0
    assert ((frame["y"] == 1) == (to_go <= lm.HORIZON_S + 1e-9)).all()
    assert set(frame["kind"]) == {"recorded", "candidate"}


def test_split_and_summary():
    frame, _ = lm.landmark_frame(fake_windows())
    cols = {"C": ["t_since_start"], "P": ["t_since_start", "ref_mean"], "M": ["t_since_start", "ref_mean"],
            "F": ["t_since_start", "ref_mean", "sig"]}
    rows = []
    for seed in range(1, 6):
        r = lm.one_split(frame, frame["split"], cols)
        rows.append(lm.split_row(seed, r))
    assert rows[0]["G_F_M"] > 0  # the planted signal helps
    chrono = lm.one_split(frame, frame["split_temporal"], cols)
    out = lm.summary(rows, chrono)
    assert "PRIMARY: diagnostics over machine-side" in out and "Chronological split" in out


def test_rolling_helpers():
    from scripts import landmark_mast_rolling as lr
    frame, _ = lm.landmark_frame(fake_windows())
    frame["campaign"] = np.where(frame["shot_id"] < 1040, "M5", np.where(frame["shot_id"] < 1080, "M6", "M7"))
    cols = ["t_since_start", "ref_mean", "sig"]
    p = lr.fit_val_predict(frame[frame["campaign"] == "M5"], frame[frame["campaign"] == "M6"],
                           frame[frame["campaign"] == "M7"].reset_index(drop=True), cols)
    test = frame[frame["campaign"] == "M7"].reset_index(drop=True)
    assert len(p) == len(test)
    a, b = lr.calibration(p, test["y"].to_numpy())
    assert np.isfinite(a) and np.isfinite(b)
    lines, rows = [], []
    lr.describe("x", test, {"M": p * 0 + test["y"].mean(), "F": p}, 0.3, lines, rows)
    assert rows[0]["G_F_M"] > 0 and any("F over M" in l for l in lines)


def test_checks_helpers():
    from scripts import landmark_mast_checks as lc
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(float)
    rel, res, unc = lc.murphy(p, y)
    assert rel < 0.01 and res > 0.03 and abs((rel - res + unc) - np.mean((p - y) ** 2)) < 0.01
    t = np.linspace(0, 0.5, 501)
    ref = np.clip(t / 0.1, 0, 1) * np.where(t > 0.4, np.clip(1 - (t - 0.4) / 0.1, 0, 1), 1)
    onset, ok = lc.programme_onset(t, ref)
    assert ok and 0.40 < onset < 0.41
    pred = pd.DataFrame({"step": "to_M7", "fit": "M5", "stop": "M6", "shot_id": np.repeat(np.arange(40), 10),
                         "y": y[:400], "kind": np.where(np.repeat(np.arange(40), 10) < 10, "recorded", "candidate"),
                         "p_M": p[:400] * 0.5 + 0.25, "p_F": p[:400], "p_F_ns": p[:400]})
    out = lc.prediction_checks(pred)
    assert any("F_ns over F" in l for l in out) and any("recorded" in l for l in out)


def test_recalibration_helpers():
    from scripts import landmark_mast_recal as rc
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 3000)
    y = (rng.uniform(0, 1, 3000) < p).astype(int)
    over = np.clip(p * 1.6, 0, 0.99)  # an over-confident version
    fixed = rc.recalibrator(over, y)(over)
    assert np.mean((fixed - y) ** 2) < np.mean((over - y) ** 2)
    test = pd.DataFrame({"shot_id": np.repeat(np.arange(100), 30), "y": y[:3000]})
    early = rc.early_mask(test)
    assert early.sum() == 20 * 30 and test.loc[early, "shot_id"].max() < test.loc[~early, "shot_id"].min()
    out, gains = rc.step_lines(test, y[:3000], {"M": (over, over), "F": (p, p)})
    assert set(gains) == {"raw, all", "A, all", "raw, 80%", "B, 80%"} and len(out) == 4


def test_horizon_helpers():
    from scripts import landmark_mast_horizon as hz
    win = fake_windows(40)
    f = hz.band_frame(win, 50, 100)
    to_go = f["t_quench"] - f["t_end"]
    assert (to_go > 0.05).all() and ((f["y"] == 1) == (to_go <= 0.1 + 1e-9)).all()
    arms = hz.arm_columns(["t_since_start", "ref_mean", "prad_mean", "lm_mean", "ne_last"], ["t_since_start", "ref_mean"])
    assert arms["M+radiation"] == ["t_since_start", "ref_mean", "prad_mean"]
    assert "lm_mean" in arms["M+magnetics"] and "ne_last" in arms["M+density"]
    groups = {s: s // 2 for s in range(20)}
    split = hz.grouped_split(list(range(20)), groups, 1)
    for s in range(0, 20, 2):
        assert split[s] == split[s + 1]
