"""Development screen for the level-1 signal families (bolometers, plasma control system) on M5-M7 only.

Folds (train -> test): A = M5+M6 -> M7, B = M5 -> M6. M8 and M9 are the locked test set and are dropped before
anything else is read; this script never scores them.

For each fold and input set (baseline = the project's v2 inputs; +bol; +pcs; +both) it fits one gradient-boosting
model with fixed settings, scores every test-fold window, and turns scores into shot alarms with the project's rule
(K_CONSEC windows in a row over threshold; alarm time = the window end of the K-th crossing). It then reports:

  matched   threshold set so that FA_TARGET of the test fold's clean shots alarm (ranking only, no calibration):
            share of disruptions warned >= 10, 30, 50, 100 ms before t_disrupt
  carried   threshold chosen on a validation slice of the training campaigns at FA_TARGET, applied unchanged
            to the test fold: realised false-alarm rate and the same warning shares (calibration + ranking)
  gain      new minus baseline at matched FA, with a 95% paired bootstrap interval that resamples run days
  recal     threshold reset on the first RECAL_N clean shots of the test campaign, applied to the later shots
  coverage  share of test-fold disrupted and clean shots with the family's features present in the last 100 ms

Alarms more than EARLY_MS before t_disrupt are counted separately (early_share) and not as warnings at 30 ms+
in the `catch30_le300` column.

Options:
  --delay-ms N   shift the new features N ms later within each shot (leak check: a real gain at >= 30 ms should
                 survive a 5 ms delay)
  --horizon-ms   training-label horizon (default config.HORIZON_MS)
  --judge clear  the project's E15 default: unrecorded flat-top quenches (candidates) left out of training, and the
                 threshold set and scored only on clear endings (noted disruptions the detector sees, no-quench shots)

Usage:  MAST_HOME=... python scripts/dev_l1.py [--features PATH] [--out DIR]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, dataset, evaluate, features, models  # noqa: E402

LOCKED = ("M8", "M9")
FOLDS = {"A": (("M5", "M6"), ("M7",)), "B": (("M5",), ("M6",))}
FA_TARGET = config.MAX_FALSE_ALARM_RATE
WARN_MS = (10, 30, 50, 100)
EARLY_MS = 300
HGB = {"learning_rate": 0.05, "max_leaf_nodes": 31}
N_BOOT = 1000
RECAL_N = 200   # clean shots at the start of a test campaign used to reset the threshold


def load(features_path, horizon_ms):
    windows = pd.read_parquet(os.path.join(config.PROCESSED_DIR, "windows.parquet"))
    shots = pd.read_parquet(os.path.join(config.PROCESSED_DIR, "shots.parquet"))
    from src.data import load_shot_table
    table = load_shot_table().set_index("shot_id")
    shots["campaign"] = shots["shot_id"].map(table["campaign"])
    shots["day"] = shots["shot_id"].map(pd.to_datetime(table["timestamp"]).dt.date.astype(str))
    shots = shots[~shots["campaign"].isin(LOCKED)].reset_index(drop=True)
    windows = windows[windows["shot_id"].isin(shots["shot_id"])].reset_index(drop=True)
    win = dataset.labelled_windows(windows, shots, horizon_ms=horizon_ms)
    if features_path and os.path.exists(features_path):
        l1 = pd.read_parquet(features_path)
        l1 = l1[l1["shot_id"].isin(shots["shot_id"])]
        win = win.merge(l1, on=["shot_id", "t_end"], how="left")
    win["campaign"] = win["shot_id"].map(shots.set_index("shot_id")["campaign"])
    return win, shots


def delay(win, cols, ms):
    """Each new feature takes the value of the window ms earlier in the same shot (NaN if none)."""
    steps = int(round(ms / config.STRIDE_MS))
    win = win.sort_values(["shot_id", "t_end"]).reset_index(drop=True)
    win[cols] = win.groupby("shot_id")[cols].shift(steps)
    return win


def split_train_val(train, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    per_shot = train.groupby("shot_id")["disrupted"].first()
    val = set()
    for flag in (True, False):
        ids = rng.permutation(per_shot.index[per_shot == flag].to_numpy())
        val |= set(ids[: int(round(config.TEMPORAL_VAL_FRACTION * len(ids)))])
    is_val = train["shot_id"].isin(val)
    return train[~is_val], train[is_val]


def alarm_matrix(frame, scores):
    shot_tab, times = evaluate.shot_alarm_table(frame, scores)
    return shot_tab, times


def rates(shot_tab, times, weights=None):
    """False-alarm rate per threshold, and per-threshold warning indicators for disrupted shots."""
    w = np.ones(len(shot_tab)) if weights is None else weights
    dis = shot_tab["disrupted"].to_numpy()
    fired = np.isfinite(times)
    fa = (w[~dis, None] * fired[~dis]).sum(0) / max(w[~dis].sum(), 1e-12)
    lead = (shot_tab["t_disrupt"].to_numpy()[:, None] - times) * 1e3  # ms, NaN where no alarm
    return fa, lead, dis, w


def matched_index(fa):
    ok = np.flatnonzero(fa <= FA_TARGET + 1e-12)
    return ok[0] if len(ok) else len(fa) - 1   # thresholds rise with index; lowest one inside the limit


def warn_shares(lead, dis, w, j):
    l = lead[dis, j]
    ww = w[dis]
    out = {f"catch{m}": float((ww * (l >= m)).sum() / ww.sum()) for m in WARN_MS}
    out["catch30_le300"] = float((ww * ((l >= 30) & (l <= EARLY_MS))).sum() / ww.sum())
    out["early_share"] = float((ww * (l > EARLY_MS)).sum() / ww.sum())
    return out


def coverage(test, cols):
    near = test["disrupted"] & (test["t_end"] >= test["t_disrupt"] - 0.1)
    clean = ~test["disrupted"]
    has = test[cols].notna().any(axis=1)
    return {"disrupted_shots": float(has[near].groupby(test.loc[near, "shot_id"]).any().mean()),
            "clean_shots": float(has[clean].groupby(test.loc[clean, "shot_id"]).any().mean())}


def run_fold(win, shots, train_c, test_c, sets, rng_seed=config.RANDOM_SEED, judge="all", drop_candidates=False):
    train_all = win[win["campaign"].isin(train_c)]
    if drop_candidates:   # unrecorded flat-top quenches are neither normal nor disruptions in training (E15)
        train_all = train_all[~train_all["candidate"]]
    test = win[win["campaign"].isin(test_c)].reset_index(drop=True)
    fit, val = split_train_val(train_all)
    if judge == "clear":  # tuned and judged on endings everyone agrees on: noted+detected disruptions, no quench
        val = val[val["clear"]]
        test = test[test["clear"]].reset_index(drop=True)
    res, mats = {}, {}
    for name, cols in sets.items():
        cols = [c for c in cols if fit[c].notna().any()]
        model = models.make_model("hgb", HGB).fit(fit[cols], fit["label"])
        vtab, vtimes = alarm_matrix(val, models.scores(model, val[cols]))
        vfa, _, _, _ = rates(vtab, vtimes)
        j_carry = matched_index(vfa)
        ttab, ttimes = alarm_matrix(test, models.scores(model, test[cols]))
        fa, lead, dis, w = rates(ttab, ttimes)
        j = matched_index(fa)
        # campaign-start recalibration: threshold from the first RECAL_N clean shots of the test campaign(s),
        # scored on the shots after the last of them (deployable: uses only shots that ended normally)
        order = ttab["shot_id"].to_numpy()
        clean_ids = np.sort(order[~dis])
        cut = clean_ids[min(RECAL_N, len(clean_ids)) - 1]
        cal, after = (order <= cut) & ~dis, order > cut
        cfa = np.isfinite(ttimes[cal]).mean(0)
        j_recal = matched_index(cfa)
        fa_a, lead_a, dis_a, w_a = rates(ttab[after].reset_index(drop=True), ttimes[after])
        res[name] = {"n_inputs": len(cols), "matched": {"fa": float(fa[j]), **warn_shares(lead, dis, w, j)},
                     "carried": {"fa": float(fa[j_carry]), **warn_shares(lead, dis, w, j_carry)},
                     "recal": {"fa": float(fa_a[j_recal]), "n_after": int(after.sum()),
                               **warn_shares(lead_a, dis_a, w_a, j_recal)}}
        mats[name] = (ttab, ttimes)
    # paired day bootstrap of the matched-FA gain at 30 ms
    base_tab = mats["baseline"][0]
    day = base_tab["shot_id"].map(shots.set_index("shot_id")["day"]).to_numpy()
    days, inv = np.unique(day, return_inverse=True)
    rng = np.random.default_rng(rng_seed)
    boots = {n: [] for n in sets if n != "baseline"}
    for _ in range(N_BOOT):
        counts = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(float)
        w = counts[inv]
        vals = {}
        for name, (tab, times) in mats.items():
            assert (tab["shot_id"].to_numpy() == base_tab["shot_id"].to_numpy()).all()
            fa, lead, dis, _ = rates(tab, times, w)
            vals[name] = warn_shares(lead, dis, w, matched_index(fa))["catch30"]
        for n in boots:
            boots[n].append(vals[n] - vals["baseline"])
    for n, b in boots.items():
        b = np.array(b)
        res[n]["gain30"] = {"point": res[n]["matched"]["catch30"] - res["baseline"]["matched"]["catch30"],
                            "lo": float(np.nanpercentile(b, 2.5)), "hi": float(np.nanpercentile(b, 97.5))}
    res["_n"] = {"test_disrupted": int(base_tab["disrupted"].sum()), "test_clean": int((~base_tab["disrupted"]).sum()),
                 "test_days": int(len(days))}
    return res, test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.join(config.HOME_DIR, "data", "level1", "l1_features_dev.parquet"))
    ap.add_argument("--out", default=os.path.join(config.HOME_DIR, "dev_l1"))
    ap.add_argument("--delay-ms", type=int, default=0)
    ap.add_argument("--horizon-ms", type=int, default=config.HORIZON_MS)
    ap.add_argument("--judge", choices=["all", "clear"], default="all",
                    help="clear: the project's E15 default (judge on clear endings, candidates out of training)")
    a = ap.parse_args()
    drop = a.judge == "clear"
    win, shots = load(a.features, a.horizon_ms)
    base = features.model_features()
    bol = [c for c in win.columns if c.startswith("bol_")]
    pcs = [c for c in win.columns if c.startswith("pcs_")]
    if a.delay_ms:
        win = delay(win, bol + pcs, a.delay_ms)
    sets = {"baseline": base, "+bol": base + bol, "+pcs": base + pcs, "+both": base + bol + pcs}
    os.makedirs(a.out, exist_ok=True)
    report = {}
    for fold, (tr, te) in FOLDS.items():
        res, test = run_fold(win, shots, tr, te, sets, judge=a.judge, drop_candidates=drop)
        res["_coverage"] = {"bol": coverage(test, bol), "pcs": coverage(test, pcs)}
        report[fold] = res
        print(f"fold {fold}: train {tr} -> test {te}  {res['_n']}  coverage {res['_coverage']}")
        for name in sets:
            r = res[name]
            g = r.get("gain30")
            gs = f"  gain30 {g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]" if g else ""
            m, c = r["matched"], r["carried"]
            print(f"  {name:9s} matched FA {m['fa']:.3f} c10 {m['catch10']:.3f} c30 {m['catch30']:.3f} "
                  f"c50 {m['catch50']:.3f} c100 {m['catch100']:.3f} early {m['early_share']:.3f} | "
                  f"carried FA {c['fa']:.3f} c30 {c['catch30']:.3f} | recal FA {r['recal']['fa']:.3f} "
                  f"c30 {r['recal']['catch30']:.3f}{gs}")
    tag = f"h{a.horizon_ms}_d{a.delay_ms}" + ("_clear" if a.judge == "clear" else "")
    with open(os.path.join(a.out, f"dev_l1_{tag}.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
