"""Equilibrium vs schedule, amendment 1 (docs/preregistration_equilibrium_schedule.md; specified after the primary
result and before this was computed; descriptive): cluster-bootstrap intervals and relative size of the gains on the
grouped splits, Murphy decomposition of M+S and M+S+E, and rolling origin by campaign.

    python scripts/landmark_mast_eq_sensitivity.py

Needs DATA_DIR/efit_times/efm_times.parquet. Writes RESULTS_DIR/landmark_mast/eq_sensitivity.txt and
eq_sensitivity.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import audit as au, landmark_mast as lm, landmark_mast_checks as lc, landmark_mast_eq_schedule as es
from scripts import landmark_mast_horizon as hz, landmark_mast_rolling as lr
from src import config, notify

N_BOOT = 1000
ARMS = ("M", "M+S", "M+S+E")
PAIRS = (("M+S+E", "M+S", "values beyond machine + schedule"), ("M+S", "M", "schedule over machine"))


def usable(train, cols):
    return [c for c in cols if c in train and train[c].notna().any()]


def gain_rows(preds, y, unit, base, meta):
    """One row per pair: gain of a over b (Brier of b minus Brier of a) with a cluster-bootstrap interval."""
    rows = []
    for a, b, _ in PAIRS:
        diff = (preds[b] - y) ** 2 - (preds[a] - y) ** 2
        g, lo, hi = au.cluster_gain(diff, unit, n_boot=N_BOOT, seed=lm.SEED)
        brier_b = float(np.mean((preds[b] - y) ** 2))
        rows.append({**meta, "comparison": f"{a} over {b}", "gain": g, "lo": lo, "hi": hi, "brier_ref": brier_b,
                     "relative": g / brier_b if brier_b > 0 else np.nan,
                     "brier_const": float(np.mean((base - y) ** 2)), "decisions": len(y),
                     "discharges": int(len(np.unique(unit)))})
    return rows


def grouped(frame, arms, groups):
    rows, pooled = [], []
    for seed in es.SEEDS:
        split = hz.grouped_split(frame["shot_id"].unique(), groups, seed)
        part = frame["shot_id"].map(split).to_numpy()
        train, test = frame[part == "train"], frame[part == "test"]
        y = test["y"].to_numpy()
        preds = {a: lm.fit_predict(train, test, usable(train, arms[a]))[0] for a in ARMS}
        unit = test["shot_id"].map(groups).to_numpy()
        rows += gain_rows(preds, y, unit, float(train["y"].mean()), {"design": "grouped", "seed": seed})
        pooled.append(pd.DataFrame({"y": y, **{f"p_{a}": preds[a] for a in ARMS}}))
    return rows, pd.concat(pooled, ignore_index=True)


def rolling(frame, arms):
    rows = []
    for fit_c, val_c, test_c in lr.STEPS:
        fit_rows = frame[frame["campaign"].isin(fit_c)]
        val_rows = frame[frame["campaign"] == val_c]
        test = frame[frame["campaign"] == test_c].reset_index(drop=True)
        if fit_rows.empty or val_rows.empty or test.empty:
            continue
        y = test["y"].to_numpy()
        preds = {a: lr.fit_val_predict(fit_rows, val_rows, test, usable(fit_rows, arms[a])) for a in ARMS}
        rows += gain_rows(preds, y, test["shot_id"].to_numpy(), float(fit_rows["y"].mean()),
                          {"design": "rolling", "step": f"to_{test_c}"})
    return rows


def murphy_lines(pooled):
    y = pooled["y"].to_numpy()
    out = []
    for a in ("M+S", "M+S+E"):
        p = pooled[f"p_{a}"].to_numpy()
        rel, res, unc = lc.murphy(p, y)
        out.append(f"    {a}: Brier {np.mean((p - y) ** 2):.5f} = reliability {rel:.5f} - resolution {res:.5f} "
                   f"+ uncertainty {unc:.5f}")
    return out


def reading(table, band):
    """The fixed readings of amendment 1 for one band."""
    out = []
    g = table[(table["band"] == band) & (table["design"] == "grouped") & (table["comparison"] == "M+S+E over M+S")]
    if len(g) == len(es.SEEDS) and ((g["gain"] > 0) & (g["lo"] > 0)).all():
        out.append("grouped: values add beyond machine and schedule, with intervals")
    elif len(g) == len(es.SEEDS) and (g["gain"] > 0).all():
        out.append("grouped: positive in all seeds, not resolved by intervals in every seed")
    else:
        out.append("grouped: not positive in all seeds")
    r = table[(table["band"] == band) & (table["design"] == "rolling") & (table["comparison"] == "M+S+E over M+S")]
    if len(r) == len(lr.STEPS) and ((r["gain"] > 0) & (r["lo"] > 0)).all():
        out.append("rolling: values add forward in time at this band")
    else:
        out.append("rolling: not shown to transfer to later campaigns")
    return "; ".join(out)


def fmt(r):
    return (f"{r['gain']:+.5f} ({r['lo']:+.5f} to {r['hi']:+.5f}), {r['relative']:+.1%} of reference Brier "
            f"{r['brier_ref']:.5f}; constant {r['brier_const']:.5f}; {r['discharges']:,} units, {r['decisions']:,} "
            "decisions")


def summary(table, murphy):
    lines = ["Equilibrium vs schedule, amendment 1 (docs/preregistration_equilibrium_schedule.md; after the primary "
             "result, specified before computing; descriptive). Gains are Brier of the reference arm minus Brier of "
             f"the richer arm; 95% intervals from {N_BOOT:,} resamples (grouped: programme clusters; rolling: "
             "discharges).", ""]
    for lo, hi in hz.BANDS_MS:
        band = f"{lo}-{hi}"
        lines.append(f"== {band} ms")
        for a, b, label in PAIRS:
            lines.append(f"  {a} over {b} ({label}):")
            sel = table[(table["band"] == band) & (table["comparison"] == f"{a} over {b}")]
            for _, r in sel[sel["design"] == "grouped"].iterrows():
                lines.append(f"    seed {int(r['seed'])}: {fmt(r)}")
            for _, r in sel[sel["design"] == "rolling"].iterrows():
                lines.append(f"    rolling {r['step']}: {fmt(r)}")
        lines.append("  Murphy decomposition, grouped splits pooled over seeds:")
        lines += murphy.get(band, [])
        lines.append(f"  Reading: {reading(table, band)}")
        lines.append("")
    lines.append("Not claimed: independence from the twin divergence map, a warning time or real-time availability.")
    return "\n".join(lines)


def main():
    from scripts import mast_source_audit as msa, saddle_correction as sc
    from src import dataset
    path = msa.table_path()
    if not os.path.exists(path):
        sys.exit(f"missing {path}: run python scripts/mast_source_audit.py --relay first")
    times = es.schedule_times(pd.read_parquet(path))
    windows, shots = sc.load_tables()
    camp = shots.set_index("shot_id")["campaign"]
    win = dataset.labelled_windows(windows, shots)
    cols = lm.model_columns()
    arms = es.arm_columns(cols["F"], cols["M"])
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    os.makedirs(folder, exist_ok=True)
    rows, murphy = [], {}
    for lo, hi in hz.BANDS_MS:
        band = f"{lo}-{hi}"
        frame = es.add_schedule(hz.band_frame(win, lo, hi), times)
        frame["campaign"] = frame["shot_id"].map(camp)
        groups = lr.twin_groups(frame["shot_id"].unique())
        g_rows, pooled = grouped(frame, arms, groups)
        murphy[band] = murphy_lines(pooled)
        rows += [{"band": band, **r} for r in g_rows]
        rows += [{"band": band, **r} for r in rolling(frame, arms)]
        pd.DataFrame(rows).to_csv(os.path.join(folder, "eq_sensitivity.csv"), index=False)
        print(f"band {band} done", flush=True)
    out = summary(pd.DataFrame(rows), murphy)
    with open(os.path.join(folder, "eq_sensitivity.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Equilibrium vs schedule, sensitivity ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
