"""Landmark MAST, amendment 3 (docs/preregistration_landmark_mast.md, specified before computing): is the later-campaign
loss of the full model recoverable by recalibration? (A) map fitted on the stopping block; (B) map fitted on the first
20% of the test campaign's discharges, compared on the remaining 80%.

    python scripts/landmark_mast_recal.py

Writes RESULTS_DIR/landmark_mast/recal.txt. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import audit as au, landmark_mast as lm, landmark_mast_checks as lc, landmark_mast_rolling as lr
from src import config, dataset, notify

EARLY_SHARE = 0.20


def fit_val_test(fit_rows, val_rows, test, columns, seed=lm.SEED):
    """(p_val, p_test) at the iteration with the lowest log loss on val_rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import log_loss
    columns = [c for c in columns if c in fit_rows and fit_rows[c].notna().any()]
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed, early_stopping=False)
    model.fit(fit_rows[columns].to_numpy(dtype=float), fit_rows["y"].to_numpy())
    val_stages = list(model.staged_predict_proba(val_rows[columns].to_numpy(dtype=float)))
    losses = [log_loss(val_rows["y"].to_numpy(), p[:, 1], labels=[0, 1]) for p in val_stages]
    best = int(np.argmin(losses))
    for k, p in enumerate(model.staged_predict_proba(test[columns].to_numpy(dtype=float))):
        if k == best:
            return val_stages[best][:, 1], p[:, 1]
    return val_stages[best][:, 1], model.predict_proba(test[columns].to_numpy(dtype=float))[:, 1]


def recalibrator(p, y):
    """p -> sigmoid(a + b logit p), fitted by logistic regression on (logit p, y)."""
    from sklearn.linear_model import LogisticRegression
    z = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))).reshape(-1, 1)  # noqa: E731
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z(p), y)
    return lambda q: m.predict_proba(z(q))[:, 1]


def early_mask(test, share=EARLY_SHARE):
    """True for decisions of the first `share` of the test campaign's discharges by shot number."""
    shots = np.sort(test["shot_id"].unique())
    first = set(shots[:max(1, int(round(share * len(shots))))].tolist())
    return test["shot_id"].isin(first).to_numpy()


def line(label, pm, pf, y, shot):
    g = au.cluster_gain((pm - y) ** 2 - (pf - y) ** 2, shot)
    rel_m, res_m, _ = lc.murphy(pm, y)
    rel_f, res_f, _ = lc.murphy(pf, y)
    return (f"  {label}: F over M {g[0]:+.5f} ({g[1]:+.5f} to {g[2]:+.5f}); resolution M/F {res_m:.4f}/{res_f:.4f}, "
            f"reliability M/F {rel_m:.4f}/{rel_f:.4f}"), g


def step_lines(test, val_y, preds):
    """preds: {arm: (p_val, p_test)}; returns lines and {label: gain}."""
    y, shot = test["y"].to_numpy(), test["shot_id"].to_numpy()
    out, gains = [], {}
    (vm, tm), (vf, tf) = preds["M"], preds["F"]
    text, gains["raw, all"] = line("uncalibrated, all test discharges", tm, tf, y, shot)
    out.append(text)
    am, af = recalibrator(vm, val_y)(tm), recalibrator(vf, val_y)(tf)
    text, gains["A, all"] = line("(A) recalibrated on the stopping block", am, af, y, shot)
    out.append(text)
    early = early_mask(test)
    late = ~early
    text, gains["raw, 80%"] = line("uncalibrated, later 80% of the campaign", tm[late], tf[late], y[late], shot[late])
    out.append(text)
    bm = recalibrator(tm[early], y[early])(tm[late])
    bf = recalibrator(tf[early], y[early])(tf[late])
    text, gains["B, 80%"] = line("(B) recalibrated on the first 20% of the campaign", bm, bf, y[late], shot[late])
    out.append(text)
    return out, gains


def main():
    from scripts import saddle_correction as sc
    windows, shots = sc.load_tables()
    camp = shots.set_index("shot_id")["campaign"]
    frame, _ = lm.landmark_frame(dataset.labelled_windows(windows, shots))
    frame["campaign"] = frame["shot_id"].map(camp)
    cols = lr.arms()
    lines = ["Landmark MAST, amendment 3: recalibration (A: stopping block; B: first 20% of the test campaign, "
             "evaluated on the remaining 80%). Recalibration is monotone, so ranking is unchanged.", ""]
    for fit_c, val_c, test_c in lr.STEPS:
        fit_rows = frame[frame["campaign"].isin(fit_c)]
        val_rows = frame[frame["campaign"] == val_c]
        test = frame[frame["campaign"] == test_c].reset_index(drop=True)
        preds = {arm: fit_val_test(fit_rows, val_rows, test, cols[arm]) for arm in ("M", "F")}
        out, _ = step_lines(test, val_rows["y"].to_numpy(), preds)
        lines += [f"== into {test_c} (fit {'+'.join(fit_c)}, stop on {val_c})"] + out
        print(f"into {test_c} done", flush=True)
    lines += ["", "Reading rules (fixed before computing) are in the protocol, amendment 3."]
    out = "\n".join(lines)
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "recal.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Landmark MAST recalibration ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
