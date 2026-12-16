"""Earliest-deviation map: how long before a disruption does a shot become distinguishable from clean shots?

Development campaigns only (M5-M7); M8-M9 are dropped before anything is read.

Part 1, information vs lead time. For each lead bin before t_disrupt (LEAD_BINS, ms) and each input family, a
gradient-boosting classifier separates windows of disrupted shots in that bin from windows of clean shots. Clean
windows are reweighted so their time-since-breakdown distribution matches the positives', and time itself is not
an input, so the classifier cannot win by knowing when disruptions tend to happen. Train M5+M6, score M7 (fold A)
and train M5, score M6 (fold B). Reported per bin: weighted window AUC against all clean shots, and against clean
shots from the same run days only (a programme-matched control). A curve that is flat and above 0.5 from early bins
means the disrupted shots sit in a riskier regime from the start; a curve rising towards t_disrupt is a precursor.

Part 2, earliest deviation per shot. One classifier separates windows within MAX_LEAD_MS of t_disrupt from clean
windows (same reweighting). On the test fold the threshold is set so FA_TARGET of clean shots ever raise the usual
K_CONSEC alarm, and for each disrupted shot we record
  first     lead of the first alarm
  onset     lead at the start of the final uninterrupted above-threshold run ending at t_disrupt
and report their distribution (share >= 10, 30, 50, 100, 200, 300 ms).

Usage: MAST_HOME=... python scripts/deviation_map.py [--features PATH] [--out DIR] [--max-clean N]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import alarms, config, features  # noqa: E402
import dev_l1  # noqa: E402

LEAD_BINS = [(0, 10), (10, 30), (30, 50), (50, 100), (100, 200), (200, 300), (300, 500)]
MAX_LEAD_MS = 500
SHARES_MS = (10, 30, 50, 100, 200, 300)
TIME_BIN_S = 0.01
SEED = config.RANDOM_SEED


def hgb():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=300, early_stopping=True,
                                          validation_fraction=0.1, random_state=SEED)


def time_weights(pos_t, neg_t):
    """Weights for negatives so their time-since-breakdown histogram matches the positives' (0 outside support)."""
    edges = np.arange(0, max(pos_t.max(), neg_t.max()) + 2 * TIME_BIN_S, TIME_BIN_S)
    hp, _ = np.histogram(pos_t, edges)
    hn, _ = np.histogram(neg_t, edges)
    ratio = np.where(hn > 0, hp / np.maximum(hn, 1), 0.0)
    w = ratio[np.clip(np.digitize(neg_t, edges) - 1, 0, len(ratio) - 1)]
    return w * len(pos_t) / max(w.sum(), 1e-12)


def fit_and_auc(train, test, cols, pos_train, pos_test, neg_train, neg_test, same_day_mask):
    tp, tn = train[pos_train], train[neg_train]
    if len(tp) < 30:
        return None
    wn = time_weights(tp["t_since_start"].to_numpy(), tn["t_since_start"].to_numpy())
    X = pd.concat([tp[cols], tn[cols]])
    y = np.r_[np.ones(len(tp)), np.zeros(len(tn))]
    w = np.r_[np.ones(len(tp)), wn]
    keep = w > 0
    model = hgb().fit(X[keep], y[keep], sample_weight=w[keep])
    ep, en = test[pos_test], test[neg_test]
    if len(ep) < 10:
        return None
    out = {"n_pos_test": int(len(ep)), "n_pos_shots": int(ep["shot_id"].nunique())}
    for tag, nmask in (("all_clean", np.ones(len(en), bool)), ("same_day", same_day_mask[neg_test])):
        en2 = en[nmask]
        if len(en2) < 50:
            out[tag] = None
            continue
        wn2 = time_weights(ep["t_since_start"].to_numpy(), en2["t_since_start"].to_numpy())
        s = model.predict_proba(pd.concat([ep[cols], en2[cols]]))[:, 1]
        yy = np.r_[np.ones(len(ep)), np.zeros(len(en2))]
        ww = np.r_[np.ones(len(ep)), wn2]
        k = ww > 0
        out[tag] = float(roc_auc_score(yy[k], s[k], sample_weight=ww[k]))
    return out


def earliest(train, test, cols):
    lead_tr = (train["t_disrupt"] - train["t_end"]) * 1e3
    pos = train["disrupted"] & (lead_tr < MAX_LEAD_MS)
    neg = ~train["disrupted"]
    tp, tn = train[pos], train[neg]
    wn = time_weights(tp["t_since_start"].to_numpy(), tn["t_since_start"].to_numpy())
    X = pd.concat([tp[cols], tn[cols]])
    y = np.r_[np.ones(len(tp)), np.zeros(len(tn))]
    w = np.r_[np.ones(len(tp)), wn]
    model = hgb().fit(X[w > 0], y[w > 0], sample_weight=w[w > 0])
    test = test.sort_values(["shot_id", "t_end"]).reset_index(drop=True)
    test["score"] = model.predict_proba(test[cols])[:, 1]
    thresholds = np.linspace(0, 1, 401)
    per_shot = []
    for sid, g in test.groupby("shot_id"):
        times = alarms.alarm_times(g["score"].to_numpy(), g["t_end"].to_numpy(), thresholds)
        per_shot.append((sid, bool(g["disrupted"].iloc[0]), float(g["t_disrupt"].iloc[0]), times, g))
    clean_fired = np.array([np.isfinite(t) for _, d, _, t, _ in per_shot if not d])
    fa = clean_fired.mean(0)
    j = np.flatnonzero(fa <= dev_l1.FA_TARGET)[0]
    thr = thresholds[j]
    first, onset = [], []
    for sid, d, td, times, g in per_shot:
        if not d:
            continue
        first.append((td - times[j]) * 1e3 if np.isfinite(times[j]) else np.nan)
        level = alarms.alarm_level(g["score"].to_numpy())
        above = np.nan_to_num(level, nan=-1) >= thr
        if above[-1]:
            k = len(above) - 1
            while k > 0 and above[k - 1]:
                k -= 1
            onset.append((td - g["t_end"].to_numpy()[k]) * 1e3)
        else:
            onset.append(np.nan)
    first, onset = np.array(first), np.array(onset)
    summary = {"threshold": float(thr), "clean_fa": float(fa[j]), "n_disrupted": int(len(first))}
    for name, arr in (("first", first), ("onset", onset)):
        summary[name] = {f"ge{m}": float(np.mean(np.nan_to_num(arr, nan=-1) >= m)) for m in SHARES_MS}
        summary[name]["median_ms_of_warned"] = float(np.nanmedian(arr)) if np.isfinite(arr).any() else None
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.join(config.HOME_DIR, "data", "level1", "l1_features_dev.parquet"))
    ap.add_argument("--out", default=os.path.join(config.HOME_DIR, "dev_l1"))
    ap.add_argument("--max-clean", type=int, default=400000, help="subsample clean training windows to this many")
    a = ap.parse_args()
    if not os.path.exists(a.features):
        print("no level-1 feature file; level-2 families only")
    win, shots = dev_l1.load(a.features, config.HORIZON_MS)
    day = shots.set_index("shot_id")["day"]
    win["day"] = win["shot_id"].map(day)
    base = [c for c in features.model_features() if c != "t_since_start"]
    machine = [c for c in features.model_features("machine") if c != "t_since_start"]
    bol = [c for c in win.columns if c.startswith("bol_")]
    pcs = [c for c in win.columns if c.startswith("pcs_")]
    fams = {"machine": machine, "baseline": base}
    if bol:
        fams.update({"+bol": base + bol, "+pcs": base + pcs, "+both": base + bol + pcs})
    rng = np.random.default_rng(SEED)
    report = {}
    for fold, (tr_c, te_c) in dev_l1.FOLDS.items():
        train = win[win["campaign"].isin(tr_c)].reset_index(drop=True)
        clean_idx = np.flatnonzero(~train["disrupted"].to_numpy())
        if len(clean_idx) > a.max_clean:
            drop = rng.choice(clean_idx, len(clean_idx) - a.max_clean, replace=False)
            train = train.drop(index=drop).reset_index(drop=True)
        test = win[win["campaign"].isin(te_c)].reset_index(drop=True)
        dis_days = set(test.loc[test["disrupted"], "day"])
        same_day = test["day"].isin(dis_days).to_numpy()
        lead_tr = ((train["t_disrupt"] - train["t_end"]) * 1e3).to_numpy()
        lead_te = ((test["t_disrupt"] - test["t_end"]) * 1e3).to_numpy()
        fold_rep = {"bins": {}, "earliest": {}}
        for fam, cols in fams.items():
            cols = [c for c in cols if train[c].notna().any()]
            rows = {}
            for lo, hi in LEAD_BINS:
                pos_tr = train["disrupted"].to_numpy() & (lead_tr >= lo) & (lead_tr < hi)
                pos_te = test["disrupted"].to_numpy() & (lead_te >= lo) & (lead_te < hi)
                r = fit_and_auc(train, test, cols, pos_tr, pos_te, ~train["disrupted"].to_numpy(),
                                ~test["disrupted"].to_numpy(), same_day)
                rows[f"{lo}-{hi}"] = r
                if r:
                    print(f"fold {fold} {fam:9s} lead {lo:>3}-{hi:<3} ms  AUC all {r['all_clean']:.3f}  "
                          f"same-day {r['same_day'] if r['same_day'] is None else round(r['same_day'], 3)}  "
                          f"pos shots {r['n_pos_shots']}", flush=True)
            fold_rep["bins"][fam] = rows
            e = earliest(train, test, cols)
            fold_rep["earliest"][fam] = e
            print(f"fold {fold} {fam:9s} earliest: FA {e['clean_fa']:.3f}  first {e['first']}  onset {e['onset']}",
                  flush=True)
        report[fold] = fold_rep
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "deviation_map.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
