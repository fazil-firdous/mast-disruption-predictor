import numpy as np
import pandas as pd

from scripts import landmark_mast_eq_sensitivity as ls


def _preds(n, rng):
    y = (rng.random(n) < 0.3).astype(int)
    good = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.05, n), 0.01, 0.99)
    return y, {"M": np.full(n, 0.3), "M+S": np.full(n, 0.3), "M+S+E": good}


def test_gain_rows_sign_interval_and_size():
    rng = np.random.default_rng(0)
    y, preds = _preds(2000, rng)
    unit = np.repeat(np.arange(200), 10)
    rows = ls.gain_rows(preds, y, unit, 0.3, {"design": "grouped", "seed": 1})
    main = rows[0]
    assert main["comparison"] == "M+S+E over M+S"
    assert main["lo"] > 0 and main["lo"] <= main["gain"] <= main["hi"]
    assert np.isclose(main["relative"], main["gain"] / main["brier_ref"])
    assert main["discharges"] == 200
    assert abs(rows[1]["gain"]) < 1e-12  # M+S equals M here


def test_reading_follows_fixed_rules():
    def rows(design, gains, los, key):
        return [{"band": "10-50", "design": design, key: i, "comparison": "M+S+E over M+S", "gain": g, "lo": lo}
                for i, (g, lo) in enumerate(zip(gains, los))]
    t = pd.DataFrame(rows("grouped", [0.01] * 5, [0.001] * 5, "seed") + rows("rolling", [0.01, 0.02, 0.01],
                                                                              [0.001] * 3, "step"))
    assert ls.reading(t, "10-50") == ("grouped: values add beyond machine and schedule, with intervals; "
                                      "rolling: values add forward in time at this band")
    t = pd.DataFrame(rows("grouped", [0.01] * 5, [0.001] * 4 + [-0.001], "seed") +
                     rows("rolling", [0.01, -0.02, 0.01], [0.001, -0.03, 0.001], "step"))
    assert ls.reading(t, "10-50") == ("grouped: positive in all seeds, not resolved by intervals in every seed; "
                                      "rolling: not shown to transfer to later campaigns")
    t = pd.DataFrame(rows("grouped", [0.01] * 4 + [-0.01], [0.001] * 4 + [-0.02], "seed"))
    assert ls.reading(t, "10-50").startswith("grouped: not positive in all seeds")


def test_rolling_uses_campaign_steps(monkeypatch):
    rng = np.random.default_rng(1)
    camps = ["M5", "M6", "M7", "M8", "M9"]
    frame = pd.DataFrame({"shot_id": np.repeat(np.arange(100), 5), "campaign": np.repeat(camps, 100),
                          "y": (rng.random(500) < 0.3).astype(int), "x": rng.random(500)})
    calls = []

    def fake(fit_rows, val_rows, test, columns):
        calls.append((tuple(sorted(fit_rows["campaign"].unique())), val_rows["campaign"].iloc[0],
                      test["campaign"].iloc[0]))
        return np.full(len(test), 0.3)

    monkeypatch.setattr(ls.lr, "fit_val_predict", fake)
    out = ls.rolling(frame, {a: ["x"] for a in ls.ARMS})
    assert {r["step"] for r in out} == {"to_M7", "to_M8", "to_M9"}
    assert (("M5",), "M6", "M7") in calls and (("M5", "M6", "M7"), "M8", "M9") in calls
    assert len(out) == 3 * len(ls.PAIRS)


def test_summary_and_murphy_render():
    rng = np.random.default_rng(2)
    y, preds = _preds(500, rng)
    pooled = pd.DataFrame({"y": y, **{f"p_{a}": p for a, p in preds.items()}})
    lines = ls.murphy_lines(pooled)
    assert len(lines) == 2 and "resolution" in lines[1]
    rows = [{"band": "10-50", **r} for r in ls.gain_rows(preds, y, np.arange(500), 0.3, {"design": "grouped",
                                                                                          "seed": 1})]
    text = ls.summary(pd.DataFrame(rows), {"10-50": lines})
    assert "== 10-50 ms" in text and "Reading:" in text
