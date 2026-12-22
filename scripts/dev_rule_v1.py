"""Re-score the level-1 detector screen under Evaluation Rule v1 (docs/evaluation_rule_v1.md), M5-M7 only.

First pass: models trained as in scripts/dev_l1.py (label "both", 30 ms horizon, every training window), on 80% of
the training run days; the other 20% give the carried threshold. Input sets: baseline, +bol, +pcs, +both; 5 seeds each.
Scored only inside each shot's protected window W; positives = rule-v1 LOSS, negatives = END and SMOOTH.

Reports per fold and input set (mean over seeds, and the seed spread): realised false-alarm rate of the carried
threshold, false alarms per second of W, end-phase alarm rate (EPAR), catch@L for eligible losses and for all losses,
the transplant null(L), catch - null with a day-cluster interval, and the gain over baseline with its interval and
seed SD. Matched-threshold catch rates are printed as a secondary ranking.

Needs MAST_HOME/rule_v1/shot_classes_<tag>.parquet from scripts/rule_v1.py.
Usage: MAST_HOME=... python scripts/dev_rule_v1.py [--seeds 5] [--boot 2000] [--tag v1]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, features, models  # noqa: E402
import dev_l1  # noqa: E402

LEADS_MS = (10, 30, 50, 100)
FA = 0.05
ARM_ELIG_S = 0.025      # earliest time a K=2 alarm can exist in W, after t_FT0
VAL_DAY_SHARE = 0.20
N_NULL = 200
ENTRY = ("betan", "q95", "li", "fgw", "ne", "neutrons", "pnbi", "kappa", "ip_abs", "sol", "prad")
ENTRY_AGE = 0.045
NEAREST = 40


def k2_levels(frame, score):
    """Per window: the K=2 alarm level min(score, previous score in the same shot and frame).

    NaN where there is no confirming window: the first window of a shot, a missing score, or a skipped 5 ms tick.
    """
    s = pd.Series(score, index=frame.index)
    prev = s.groupby(frame["shot_id"]).shift(1)
    if not len(s):
        return np.array([])
    step = frame.groupby("shot_id")["t_end"].diff().to_numpy()
    # np.minimum keeps NaN; np.fmin would let a single window confirm itself
    return np.where(step < 0.0075, np.minimum(s.to_numpy(), prev.to_numpy()), np.nan)


def shot_table(frame, score, theta=None):
    """Per shot: level (max K=2 level) and, if theta is given, the first alarm time (NaN if none)."""
    lv = k2_levels(frame, score)
    df = pd.DataFrame({"shot_id": frame["shot_id"].to_numpy(), "t_end": frame["t_end"].to_numpy(), "lv": lv})
    out = df.groupby("shot_id")["lv"].max().rename("level").to_frame()
    if theta is not None:
        hit = df[df["lv"] >= theta]
        out["t_alarm"] = hit.groupby("shot_id")["t_end"].min()
    return out


def carried_theta(levels):
    lv = np.asarray(levels, float)
    lv = np.where(np.isfinite(lv), lv, -np.inf)
    return float(np.quantile(lv, 1 - FA, method="higher")) + 1e-12


def in_w(frame):
    return (frame["t_end"] >= frame["w_start"]) & (frame["t_end"] < frame["w_end"])


def null_pools(test_shots):
    """For each loss: the negatives of the same run day, else the NEAREST nearest shot numbers among negatives."""
    neg = test_shots[test_shots["neg"]]
    by_day = neg.groupby("day")["shot_id"].apply(np.array).to_dict()
    neg_ids = neg["shot_id"].to_numpy()
    pools = {}
    for r in test_shots[test_shots["pos"]].itertuples():
        p = by_day.get(r.day)
        if p is None or len(p) == 0:
            p = neg_ids[np.argsort(np.abs(neg_ids - r.shot_id))[:NEAREST]]
        pools[r.shot_id] = p
    return pools


def null_hits(test_shots, pools, rel_alarm, rng):
    """Per eligible-or-not loss and lead: share of N_NULL transplanted negative alarms that would count as a catch."""
    rel = rel_alarm  # dict negative shot -> first alarm time minus its t_FT0 (NaN if none)
    out = {L: {} for L in LEADS_MS}
    for r in test_shots[test_shots["pos"]].itertuples():
        d = rng.choice(pools[r.shot_id], N_NULL)
        rr = np.array([rel.get(x, np.nan) for x in d])
        tt = r.t_ft0 + rr
        for L in LEADS_MS:
            ok = np.isfinite(rr) & (tt >= r.t_ft0 + ARM_ELIG_S) & (tt <= r.t_d - L / 1e3)
            out[L][r.shot_id] = ok.mean()
    return out


def score_set(model, cols, test, test_shots, theta):
    """Per-shot outcomes for one fitted model at threshold theta."""
    s_all = models.scores(model, test[cols])
    w = in_w(test).to_numpy()
    tw = test[w]
    # theta is one number, or a Series of per-shot thresholds indexed by shot_id (rolling recalibration)
    th_all = test["shot_id"].map(theta).to_numpy(float) if isinstance(theta, pd.Series) else theta
    th_w = th_all[w] if isinstance(theta, pd.Series) else theta
    st = shot_table(tw, s_all[w], th_w)
    # end phase: negatives' windows at or after t_PE (the K=2 sequence continues across the boundary)
    full = shot_table(test, s_all, th_all)
    after_alarm = test.assign(lv=k2_levels(test, s_all), th=th_all)
    after_alarm = after_alarm[(after_alarm["t_end"] >= after_alarm["t_pe"]) & (after_alarm["lv"] >= after_alarm["th"])]
    alarmed_after = set(after_alarm["shot_id"].unique())
    ts = test_shots.set_index("shot_id")
    res = ts[["pos", "neg", "day", "t_ft0", "t_d", "w_start", "w_end"]].copy()
    res["level"] = st["level"].reindex(res.index)
    res["t_alarm"] = st["t_alarm"].reindex(res.index)
    res["end_alarm"] = res.index.isin(alarmed_after) & ~np.isfinite(res["t_alarm"].to_numpy(float))
    res["level_full"] = full["level"].reindex(res.index)
    return res


def rolling_theta(res, fallback, k_days, min_neg=20):
    """Per-shot threshold: the FA quantile of the negatives' levels from the previous k_days run days of the same
    campaign (their outcome is known by then); the carried threshold until min_neg such negatives exist."""
    days = np.sort(res["day"].dropna().unique())
    neg = res[res["neg"]]
    out = pd.Series(fallback, index=res.index, dtype=float)
    for i, d in enumerate(days):
        prior = neg[neg["day"].isin(days[max(0, i - k_days):i])]["level"]
        if len(prior) >= min_neg:
            out[res["day"] == d] = carried_theta(prior)
    return out


def summarise(res, null, boot_days, rng, n_boot):
    pos, neg = res[res["pos"]], res[res["neg"]]
    fa = np.isfinite(neg["t_alarm"].to_numpy(float))
    w_sec = (neg["w_end"] - neg["w_start"]).clip(lower=0).sum()
    out = {"fa": float(fa.mean()), "fa_per_s": float(fa.sum() / max(w_sec, 1e-9)),
           "epar": float(neg["end_alarm"].mean()), "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    for L in LEADS_MS:
        lead = (pos["t_d"] - pos["t_alarm"]) * 1e3
        catch = (lead >= L - 1e-6).to_numpy()
        elig = ((pos["t_d"] - L / 1e3) >= pos["t_ft0"] + ARM_ELIG_S).to_numpy()
        nl = pos.index.map(null[L]).to_numpy(float)
        out[f"catch{L}"] = float(catch[elig].mean()) if elig.any() else np.nan
        out[f"catch{L}_all"] = float(catch.mean())
        out[f"null{L}"] = float(nl[elig].mean()) if elig.any() else np.nan
        out[f"n_elig{L}"] = int(elig.sum())
    return out


def per_shot_catch(res, null, L):
    pos = res[res["pos"]]
    elig = ((pos["t_d"] - L / 1e3) >= pos["t_ft0"] + ARM_ELIG_S)
    pos = pos[elig]
    lead = (pos["t_d"] - pos["t_alarm"]) * 1e3
    return pd.DataFrame({"day": pos["day"], "catch": (lead >= L - 1e-6).astype(float),
                         "null": pos.index.map(null[L]).astype(float)}, index=pos.index)


def day_boot(frames, n_boot, rng):
    """Bootstrap over run days of mean(catch) - mean(null) for each frame (dict name -> per-shot frame), paired."""
    days = np.unique(np.concatenate([f["day"].to_numpy() for f in frames.values()]))
    out = {n: [] for n in frames}
    idx = {n: f.groupby("day").indices for n, f in frames.items()}
    for _ in range(n_boot):
        pick = rng.choice(days, len(days))
        for n, f in frames.items():
            rows = np.concatenate([idx[n][d] for d in pick if d in idx[n]] or [np.array([], int)])
            sub = f.iloc[rows]
            out[n].append((sub["catch"].mean(), sub["null"].mean()) if len(sub) else (np.nan, np.nan))
    return {n: np.array(v) for n, v in out.items()}


def main():
    global FA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.join(config.HOME_DIR, "data", "level1", "l1_features_dev.parquet"))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(config.HOME_DIR, "rule_v1"))
    ap.add_argument("--target", choices=("both", "rule"), default="both",
                    help="training label: 'both' = the old label (first pass); 'rule' = rule-v1 LOSS within the horizon, "
                         "trained only on W windows of LOSS/END/SMOOTH shots")
    ap.add_argument("--horizon-ms", type=float, default=None, help="training horizon for --target rule (default: config)")
    ap.add_argument("--sets", default="baseline,+bol,+pcs,+both")
    ap.add_argument("--recal-days", type=int, default=0,
                    help="campaign-start recalibration: the threshold comes from the END/SMOOTH shots of the test "
                         "campaign's first N run days, which are then left out of the scoring")
    ap.add_argument("--rolling-days", type=int, default=0,
                    help="rolling recalibration: each test day's threshold from the previous N days' END/SMOOTH shots")
    ap.add_argument("--save-shots", action="store_true", help="write per-shot outcomes (seed 1) for later analysis")
    ap.add_argument("--fa", type=float, default=FA, help="false-alarm share the threshold is set for (default 0.05)")
    ap.add_argument("--folds", default=None, help="e.g. 'C:M6>M7,D:M5>M7' (default: the A and B development folds)")
    ap.add_argument("--asm", default=os.path.join(config.HOME_DIR, "data", "level1", "asm_features.parquet"),
                    help="saddle-coil n=1 features from scripts/asm_features.py (sets +asm, +both+asm)")
    ap.add_argument("--ts", default=os.path.join(config.HOME_DIR, "data", "level2", "ts_features.parquet"),
                    help="Thomson profile features from scripts/ts_features.py (sets +ts, +ts+asm)")
    a = ap.parse_args()
    FA = a.fa
    cls = pd.read_parquet(os.path.join(config.HOME_DIR, "rule_v1", f"shot_classes_{a.tag}.parquet"))
    win, shots = dev_l1.load(a.features, config.HORIZON_MS)
    keep = ["shot_id", "cls", "t_ft0", "t_pe", "w_start", "w_end", "t_d"]
    win = win.drop(columns=[c for c in ("t_d",) if c in win.columns]).merge(cls[keep], on="shot_id", how="left")
    day = shots.set_index("shot_id")["day"]
    base = features.model_features()
    bol = [c for c in win.columns if c.startswith("bol_")]
    pcs = [c for c in win.columns if c.startswith("pcs_")]
    sets = {"baseline": base, "+bol": base + bol, "+pcs": base + pcs, "+both": base + bol + pcs}
    # entry state: each shot's plasma state ENTRY_AGE after flat-top start, carried on every later window
    # (NaN before that time, so nothing reaches back from the future), plus the flat-top age of the window
    ent_src = [c for c in (f + "_mean" for f in ENTRY) if c in win.columns]
    win = win.sort_values(["shot_id", "t_end"]).reset_index(drop=True)
    # one real row per shot: groupby.first() would fill a missing value from a later window
    first = (win[win["t_end"] >= win["t_ft0"] + ENTRY_AGE].drop_duplicates("shot_id").set_index("shot_id")[ent_src])
    ent = first.add_prefix("entry_")
    win = win.merge(ent, left_on="shot_id", right_index=True, how="left")
    early = win["t_end"] < win["t_ft0"] + ENTRY_AGE
    win.loc[early, list(ent.columns)] = np.nan
    win["ft_age"] = win["t_end"] - win["t_ft0"]
    sets["+entry"] = base + list(ent.columns) + ["ft_age"]
    sets["+entry+both"] = base + bol + pcs + list(ent.columns) + ["ft_age"]
    if any(k.endswith("asm") for k in a.sets.split(",")):
        asm = pd.read_parquet(a.asm)
        win = win.merge(asm, on=["shot_id", "t_end"], how="left")
        acols = [c for c in asm.columns if c.startswith("asm_")]
        sets["+asm"] = base + acols
        sets["+both+asm"] = base + bol + pcs + acols
    if any("ts" in k for k in a.sets.split(",")):
        ts = pd.read_parquet(a.ts)
        win = win.merge(ts, on=["shot_id", "t_end"], how="left")
        tcols = [c for c in ts.columns if c.startswith("ts_")]
        sets["+ts"] = base + tcols
        acols_ = [c for c in win.columns if c.startswith("asm_")]
        if "+ts+asm" in a.sets.split(","):
            sets["+ts+asm"] = base + tcols + acols_
        if "+all+ts+asm" in a.sets.split(","):
            sets["+all+ts+asm"] = base + bol + pcs + tcols + acols_
    sets = {k: v for k, v in sets.items() if k in a.sets.split(",")}
    hz = (a.horizon_ms or config.HORIZON_MS) / 1e3
    if a.target == "rule":
        win = win[win["cls"].isin(["LOSS", "END", "SMOOTH"])]
        win = win.assign(label=((win["cls"] == "LOSS") & (win["t_end"] >= win["t_d"] - hz)).astype(int))
    name_sfx = "" if a.target == "both" else f"_rule{int(round(hz * 1e3))}"
    name_sfx += f"_recal{a.recal_days}" if a.recal_days else ""
    name_sfx += f"_roll{a.rolling_days}" if a.rolling_days else ""
    name_sfx += f"_fa{a.fa:g}" if a.fa != 0.05 else ""
    rng = np.random.default_rng(config.RANDOM_SEED)
    report = {}
    folds = dev_l1.FOLDS
    if a.folds:
        folds = {}
        for item in a.folds.split(","):
            k, spec = item.split(":")
            tr, te = spec.split(">")
            folds[k] = (tuple(tr.split("+")), tuple(te.split("+")))
        assert not any(c in ("M8", "M9") for v in folds.values() for part in v for c in part), "M8-M9 are locked"
    for fold, (tr_c, te_c) in folds.items():
        train_all = win[win["campaign"].isin(tr_c)]
        tdays = np.sort(train_all["shot_id"].map(day).unique())
        val_days = set(np.random.default_rng(config.RANDOM_SEED).permutation(tdays)[: int(round(VAL_DAY_SHARE * len(tdays)))])
        is_val = train_all["shot_id"].map(day).isin(val_days)
        fit, val = train_all[~is_val], train_all[is_val]
        if a.target == "rule":
            fit = fit[in_w(fit)]
        val = val[val["cls"].isin(["END", "SMOOTH"]) & in_w(val)]
        test = win[win["campaign"].isin(te_c) & win["cls"].isin(["LOSS", "END", "SMOOTH"])]
        if a.recal_days:
            tday = test["shot_id"].map(day)
            first = set(np.sort(tday.unique())[: a.recal_days])
            early = tday.isin(first)
            val = test[early & test["cls"].isin(["END", "SMOOTH"]) & in_w(test)]
            val = val.sort_values(["shot_id", "t_end"]).reset_index(drop=True)
            test = test[~early]
        test = test.sort_values(["shot_id", "t_end"]).reset_index(drop=True)
        ts = cls[cls["shot_id"].isin(test["shot_id"].unique())].copy()
        ts["pos"], ts["neg"] = ts["cls"] == "LOSS", ts["cls"].isin(["END", "SMOOTH"])
        ts["day"] = ts["shot_id"].map(day)
        pools = null_pools(ts)
        fold_res = {}
        per_seed = {n: [] for n in sets}
        shot_frames = {n: {L: [] for L in LEADS_MS} for n in sets}
        for name, cols in sets.items():
            cols = [c for c in cols if fit[c].notna().any()]
            for seed in range(1, a.seeds + 1):
                m = models.make_model("hgb", dev_l1.HGB)
                m.set_params(random_state=seed)
                m.fit(fit[cols], fit["label"])
                vs = models.scores(m, val[cols])
                theta = carried_theta(shot_table(val, vs)["level"])
                res = score_set(m, cols, test, ts, theta)
                if a.rolling_days:
                    theta = rolling_theta(res, theta, a.rolling_days)
                    res = score_set(m, cols, test, ts, theta)
                if a.save_shots and seed == 1:
                    os.makedirs(a.out, exist_ok=True)
                    keep_c = ["shot_id", "cls", "note", "status_both", "campaign"]
                    (res.join(cls.set_index("shot_id")[keep_c[1:]]).assign(theta=theta)
                        .to_parquet(os.path.join(a.out, f"shots_{a.tag}{name_sfx}_{fold}_{name.replace('+', 'p')}.parquet")))
                neg = res[res["neg"]]
                rel = ((neg["t_alarm"] - neg["t_ft0"])).to_dict()
                null = null_hits(ts, pools, rel, rng)
                summ = summarise(res, null, None, rng, 0)
                # matched threshold (secondary): set on the test negatives' levels in W
                th_m = carried_theta(neg["level"])
                res_m = score_set(m, cols, test, ts, th_m)
                pm = res_m[res_m["pos"]]
                for L in LEADS_MS:
                    elig = ((pm["t_d"] - L / 1e3) >= pm["t_ft0"] + ARM_ELIG_S)
                    lead = (pm["t_d"] - pm["t_alarm"]) * 1e3
                    summ[f"matched_catch{L}"] = float((lead[elig] >= L - 1e-6).mean())
                    shot_frames[name][L].append(per_shot_catch(res, null, L))
                summ["theta"] = float(np.median(theta)) if isinstance(theta, pd.Series) else theta
                per_seed[name].append(summ)
                print(f"fold {fold} {name:9s} seed {seed}: FA {summ['fa']:.3f} EPAR {summ['epar']:.3f} "
                      + " ".join(f"c{L} {summ[f'catch{L}']:.3f}/null {summ[f'null{L}']:.3f}" for L in LEADS_MS),
                      flush=True)
        # seed means, catch-minus-null intervals and gains over baseline
        for name in sets:
            df = pd.DataFrame(per_seed[name])
            fold_res[name] = {"mean": df.mean(numeric_only=True).to_dict(), "sd": df.std(numeric_only=True).to_dict()}
        for L in LEADS_MS:
            frames = {}
            for name in sets:
                fr = pd.concat(shot_frames[name][L])
                frames[name] = fr.groupby(level=0).agg(day=("day", "first"), catch=("catch", "mean"),
                                                       null=("null", "mean"))
            boots = day_boot(frames, a.boot, rng)
            for name in sets:
                b = boots[name]
                d = b[:, 0] - b[:, 1]
                fold_res[name][f"cmn{L}"] = {"point": float(frames[name]["catch"].mean() - frames[name]["null"].mean()),
                                             "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5))}
                if name != "baseline":
                    g = b[:, 0] - boots["baseline"][:, 0]
                    seed_g = [s[f"catch{L}"] - bs[f"catch{L}"] for s, bs in zip(per_seed[name], per_seed["baseline"])]
                    point = float(frames[name]["catch"].mean() - frames["baseline"]["catch"].mean())
                    lo, hi = float(np.nanpercentile(g, 2.5)), float(np.nanpercentile(g, 97.5))
                    sd = float(np.std(seed_g, ddof=1)) if len(seed_g) > 1 else np.nan
                    fold_res[name][f"gain{L}"] = {"point": point, "lo": lo, "hi": hi, "seed_sd": sd,
                                                  "wins": bool(lo > 0 and point > 2 * sd)}
        report[fold] = fold_res
        print(f"\n== fold {fold}: train {tr_c} -> test {te_c}  LOSS {int(ts['pos'].sum())}, negatives "
              f"{int(ts['neg'].sum())} (END {int((ts['cls'] == 'END').sum())}, SMOOTH {int((ts['cls'] == 'SMOOTH').sum())})")
        for name in sets:
            m, sd = fold_res[name]["mean"], fold_res[name]["sd"]
            print(f"  {name:9s} carried FA {m['fa']:.3f} ({m['fa_per_s']:.3f}/s) EPAR {m['epar']:.3f} | "
                  + " | ".join(f"@{L}: {m[f'catch{L}']:.3f}±{sd[f'catch{L}']:.3f} null {m[f'null{L}']:.3f} "
                               f"c-n [{fold_res[name][f'cmn{L}']['lo']:+.3f},{fold_res[name][f'cmn{L}']['hi']:+.3f}]"
                               for L in LEADS_MS))
            for L in (30, 100):
                g = fold_res[name].get(f"gain{L}")
                if g:
                    print(f"            gain@{L} {g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}] seed SD "
                          f"{g['seed_sd']:.3f} -> {'WINS' if g['wins'] else 'no win'}")
            print(f"            matched: " + " ".join(f"@{L} {m[f'matched_catch{L}']:.3f}" for L in LEADS_MS)
                  + f"   eligible n: " + " ".join(f"@{L} {int(m[f'n_elig{L}'])}" for L in LEADS_MS))
        sys.stdout.flush()
    print("\n== rule v1 summary (carried threshold, eligible losses; c-n = catch minus transplant null, 95% day CI)")
    for fold, fr in report.items():
        for name, v in fr.items():
            m = v["mean"]
            line = (f"{fold} {name:9s} FA {m['fa']:.3f} EPAR {m['epar']:.3f} | "
                    + " ".join(f"@{L} {m[f'catch{L}']:.3f}-{m[f'null{L}']:.3f} [{v[f'cmn{L}']['lo']:+.3f},"
                               f"{v[f'cmn{L}']['hi']:+.3f}]" for L in (30, 100)))
            g = v.get("gain30")
            if g:
                line += f" | gain@30 {g['point']:+.3f} [{g['lo']:+.3f},{g['hi']:+.3f}] {'WINS' if g['wins'] else 'no win'}"
            print(line)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"dev_rule_{a.tag}{name_sfx}{'_' + a.folds.replace(':', '').replace('>', '').replace('+', '').replace(',', '_') if a.folds else ''}.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
