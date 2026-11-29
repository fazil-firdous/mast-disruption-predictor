"""Landmark MAST, amendment 1 (docs/preregistration_landmark_mast.md, written after the first result, before this was
computed): rolling-origin evaluation by campaign (primary for campaign claims), descriptive diagnostics of the
chronological split, and random splits grouped by repeat-programme cluster.

    python scripts/landmark_mast_rolling.py

Writes RESULTS_DIR/landmark_mast/rolling.txt and rolling_steps.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import audit as au, landmark_mast as lm, sampling_audit as sa
from src import config, dataset, notify

STEPS = ((("M5",), "M6", "M7"), (("M5", "M6"), "M7", "M8"), (("M5", "M6", "M7"), "M8", "M9"))  # (fit, validate, test)
SADDLE = (24782, 30473)
GROUP_SEEDS = range(1, 6)


def arms():
    from scripts import saddle_correction as sc
    cols = lm.model_columns()
    return {"M": cols["M"], "F": cols["F"], "F_ns": [c for c in cols["F"] if c not in sc.lm_columns(cols["F"])]}


def fit_val_predict(fit_rows, val_rows, test, columns, seed=lm.SEED):
    """Fit on fit_rows (up to 200 iterations), keep the iteration with the lowest log loss on val_rows, score test."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import log_loss
    columns = [c for c in columns if c in fit_rows and fit_rows[c].notna().any()]
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed, early_stopping=False)
    model.fit(fit_rows[columns].to_numpy(dtype=float), fit_rows["y"].to_numpy())
    losses = [log_loss(val_rows["y"].to_numpy(), p[:, 1], labels=[0, 1])
              for p in model.staged_predict_proba(val_rows[columns].to_numpy(dtype=float))]
    best = int(np.argmin(losses))
    for k, p in enumerate(model.staged_predict_proba(test[columns].to_numpy(dtype=float))):
        if k == best:
            return p[:, 1]
    return model.predict_proba(test[columns].to_numpy(dtype=float))[:, 1]


def calibration(p, y):
    """(intercept, slope) of a logistic fit of y on logit(p)."""
    from sklearn.linear_model import LogisticRegression
    q = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(q / (1 - q)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(m.intercept_[0]), float(m.coef_[0][0])


def describe(label, test, preds, base, lines, rows):
    y, shot = test["y"].to_numpy(), test["shot_id"].to_numpy()
    out = {"label": label, "discharges": int(test["shot_id"].nunique()), "decisions": len(y), "positive_share": y.mean(),
           "brier_const": float(np.mean((base - y) ** 2))}
    lines.append(f"== {label}: test discharges {out['discharges']:,}, decisions {len(y):,}, positive share "
                 f"{y.mean():.4f} (training {base:.4f}); constant Brier {out['brier_const']:.5f}")
    for name, p in preds.items():
        a, b = calibration(p, y)
        out[f"auc_{name}"], out[f"brier_{name}"], out[f"cal_a_{name}"], out[f"cal_b_{name}"] = \
            sa.auc(p, y), float(np.mean((p - y) ** 2)), a, b
        lines.append(f"  {name}: AUC {out[f'auc_{name}']:.4f}, Brier {out[f'brier_{name}']:.5f}, calibration "
                     f"intercept {a:+.3f}, slope {b:.3f}")
    for arm in [k for k in preds if k != "M"]:
        d = (preds["M"] - y) ** 2 - (preds[arm] - y) ** 2
        g = au.cluster_gain(d, shot)
        out[f"G_{arm}_M"], out[f"G_{arm}_M_lo"], out[f"G_{arm}_M_hi"] = g
        lines.append(f"  {arm} over M: G {g[0]:+.5f} ({g[1]:+.5f} to {g[2]:+.5f}, discharges resampled)")
        for kind in ("recorded", "candidate"):
            m = (test["kind"] == kind).to_numpy()
            if m.any():
                lines.append(f"    {kind} only ({int(test.loc[m, 'shot_id'].nunique()):,} discharges): G "
                             f"{float(np.mean(d[m])):+.5f}")
        if test["campaign"].nunique() > 1:
            for camp, idx in test.groupby("campaign").groups.items():
                m = test.index.isin(idx)
                lines.append(f"    test campaign {camp}: G {float(np.mean(d[m])):+.5f}")
    rows.append(out)


def campaign_table(frame, shots):
    lines = ["Campaigns (lost discharges with decisions; shot range; saddle period 24782-30473):"]
    for camp, g in frame.groupby("campaign"):
        ids = g["shot_id"].unique()
        rec = g.drop_duplicates("shot_id")["kind"].value_counts()
        lines.append(f"  {camp}: {len(ids):,} discharges ({int(rec.get('recorded', 0)):,} recorded, "
                     f"{int(rec.get('candidate', 0)):,} candidates); shots {ids.min()}-{ids.max()}; in saddle period "
                     f"{np.mean((ids >= SADDLE[0]) & (ids <= SADDLE[1])):.0%}")
    return lines


def twin_groups(shot_ids):
    """shot -> group id: connected components of the twin-pair graph; unpaired shots are their own group."""
    from scripts import v3_runs
    twins = pd.read_csv(v3_runs.TWINS)
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(twins["shot_id"], twins["other"]):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return {int(s): find(int(s)) for s in shot_ids}


def run():
    from scripts import saddle_correction as sc
    windows, shots = sc.load_tables()
    camp = shots.set_index("shot_id")["campaign"]
    win = dataset.labelled_windows(windows, shots)
    frame, _ = lm.landmark_frame(win)
    frame["campaign"] = frame["shot_id"].map(camp)
    cols = arms()
    lines = ["Landmark MAST, amendment 1 (after the first result): rolling origin by campaign (primary for campaign "
             "claims), diagnostics, grouped random splits. F_ns = F without the saddle-array columns.", ""]
    lines += campaign_table(frame, shots) + [""]
    rows, saved = [], []
    lines.append("ROLLING ORIGIN (fit on the earlier campaigns, early stopping on the last training campaign, test once):")
    for fit_c, val_c, test_c in STEPS:
        fit_rows = frame[frame["campaign"].isin(fit_c)]
        val_rows = frame[frame["campaign"] == val_c]
        test = frame[frame["campaign"] == test_c].reset_index(drop=True)
        preds = {name: fit_val_predict(fit_rows, val_rows, test, c) for name, c in cols.items()}
        saved.append(test[["shot_id", "y", "kind", "campaign"]].assign(step=f"to_{test_c}", fit="+".join(fit_c),
                                                                       stop=val_c, **{f"p_{k}": v for k, v in preds.items()}))
        base = float(pd.concat([fit_rows, val_rows])["y"].mean())
        describe(f"fit {'+'.join(fit_c)}, validate {val_c}, test {test_c}", test, preds, base, lines, rows)
        print(f"step to {test_c} done", flush=True)
    lines += ["", "REGISTERED CHRONOLOGICAL SPLIT, refitted with the registered settings (descriptive):"]
    test_mask = frame["split_temporal"] == "test"
    train = frame[frame["split_temporal"] == "train"]
    test = frame[test_mask].reset_index(drop=True)
    preds = {name: lm.fit_predict(train, test, [c for c in cols[name] if c in train and train[c].notna().any()])[0]
             for name in ("M", "F", "F_ns")}
    describe("M5-M7 to M8-M9", test, preds, float(train["y"].mean()), lines, rows)
    saved.append(test[["shot_id", "y", "kind", "campaign"]].assign(step="chronological", fit="M5+M6+M7 (train part)",
                                                                   stop="10% random training discharges",
                                                                   **{f"p_{k}": v for k, v in preds.items()}))
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    os.makedirs(folder, exist_ok=True)
    pd.concat(saved, ignore_index=True).to_parquet(os.path.join(folder, "rolling_predictions.parquet"), index=False)
    if "--predictions-only" in sys.argv:
        return "\n".join(lines), pd.DataFrame(rows)
    lines += ["", "RANDOM SPLITS GROUPED BY REPEAT-PROGRAMME CLUSTER (75% of groups train, 25% test; descriptive):"]
    groups = twin_groups(frame["shot_id"].unique())
    gid = frame["shot_id"].map(groups)
    uniq = np.array(sorted(set(groups.values())))
    for seed in GROUP_SEEDS:
        rng = np.random.default_rng(seed)
        test_groups = set(rng.choice(uniq, int(round(0.25 * len(uniq))), replace=False).tolist())
        part = np.where(gid.isin(test_groups), "test", "train")
        tr, te = frame[part == "train"], frame[part == "test"].reset_index(drop=True)
        p = {name: lm.fit_predict(tr, te, [c for c in cols[name] if c in tr and tr[c].notna().any()])[0]
             for name in ("M", "F")}
        y = te["y"].to_numpy()
        g = float(np.mean((p["M"] - y) ** 2 - (p["F"] - y) ** 2))
        lines.append(f"  seed {seed}: F over M G {g:+.5f} ({te['shot_id'].nunique():,} test discharges)")
        rows.append({"label": f"grouped seed {seed}", "G_F_M": g})
        print(f"grouped seed {seed} done", flush=True)
    lines += ["", "Decision rules (fixed before computing) are in the protocol, amendment 1."]
    return "\n".join(lines), pd.DataFrame(rows)


def main():
    out, table = run()
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "rolling_steps.csv"), index=False)
    with open(os.path.join(folder, "rolling.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Landmark MAST rolling ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
