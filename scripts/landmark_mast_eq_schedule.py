"""Information horizon follow-up (docs/preregistration_equilibrium_schedule.md, fixed before any statistic): does the
equilibrium group's gain come from the reconstructed values or from when reconstructions exist? Arms M, M+E, M+S
(level-1 reconstruction schedule only) and M+S+E per lead band; primary M+S+E over M+S.

    python scripts/landmark_mast_eq_schedule.py

Needs DATA_DIR/efit_times/efm_times.parquet (scripts/mast_source_audit.py). Writes RESULTS_DIR/landmark_mast/
eq_schedule.txt and eq_schedule.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import landmark_mast as lm, landmark_mast_horizon as hz, landmark_mast_rolling as lr
from src import config, features, notify

SEEDS = (1, 2, 3, 4, 5)
WINDOW_S = config.WINDOW_MS / 1000
GAP_SPAN_S = 0.100
DELAY_S = config.EFIT_DELAY_MS / 1000
EQ_SIGNALS = hz.GROUPS["equilibrium"]
S_COLUMNS = ["S1", "S2", "S3", "S4"]
TOL = 1e-9


def schedule_times(table):
    """{shot: (converged available times, unconverged available times)}, each sorted, from the level-1 table."""
    out = {}
    for shot, g in table.groupby("shot_id"):
        t = g["time"].to_numpy(dtype=float)
        c = g["converged"].to_numpy(dtype=bool)
        out[int(shot)] = (np.sort(t[c]) + DELAY_S, np.sort(t[~c]) + DELAY_S)
    return out


def schedule_at(conv, fail, t):
    """S1-S4 at decision times t (array) of one discharge; NaN arrays if the discharge has no level-1 times."""
    n = len(t)
    if conv is None:
        return {c: np.full(n, np.nan) for c in S_COLUMNS}
    hi = np.searchsorted(conv, t + TOL, side="right")
    lo = np.searchsorted(conv, t - WINDOW_S + TOL, side="right")
    s1 = (hi - lo).astype(float)
    s2 = np.where(hi > 0, t - conv[np.maximum(hi - 1, 0)], np.nan)
    lo100 = np.searchsorted(conv, t - GAP_SPAN_S + TOL, side="right")
    s3 = np.array([float(np.median(np.diff(conv[a:b]))) if b - a >= 2 else np.nan for a, b in zip(lo100, hi)])
    s4 = (np.searchsorted(fail, t + TOL, side="right") - np.searchsorted(fail, t - WINDOW_S + TOL, side="right")).astype(float)
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4}


def add_schedule(frame, times):
    """frame with S1-S4 added from {shot: (conv, fail)}; discharges missing from times get NaN."""
    out = frame.copy()
    for c in S_COLUMNS:
        out[c] = np.nan
    for shot, idx in out.groupby("shot_id").groups.items():
        conv, fail = times.get(int(shot), (None, None))
        vals = schedule_at(conv, fail, out.loc[idx, "t_end"].to_numpy(dtype=float))
        for c in S_COLUMNS:
            out.loc[idx, c] = vals[c]
    return out


def arm_columns(full, machine):
    eq = [c for c in full if any(features.uses_signal(c, s) for s in EQ_SIGNALS)]
    flags = [f"has_{s}" for s in EQ_SIGNALS]
    sched = S_COLUMNS + flags
    m = list(machine)
    return {"M": m, "M+E": list(dict.fromkeys(m + eq)), "M+S": list(dict.fromkeys(m + sched)),
            "M+S+E": list(dict.fromkeys(m + sched + eq))}


COMPARISONS = (("M+S+E", "M+S", "PRIMARY: values beyond machine + schedule"), ("M+S", "M", "schedule over machine"),
               ("M+E", "M", "equilibrium over machine (horizon repeat)"))


def gains_for(frame, part, arms):
    train, test = frame[part == "train"], frame[part == "test"]
    y = test["y"].to_numpy()
    preds = {a: lm.fit_predict(train, test, [c for c in cols if c in train and train[c].notna().any()])[0]
             for a, cols in arms.items()}
    loss = {a: (p - y) ** 2 for a, p in preds.items()}
    return {(a, b): float(np.mean(loss[b] - loss[a])) for a, b, _ in COMPARISONS}, \
        {"decisions": len(y), "positive": int(y.sum())}


def summary(table, coverage):
    lines = ["Information horizon follow-up (docs/preregistration_equilibrium_schedule.md): equilibrium values or "
             "reconstruction schedule? Grouped random splits, seeds 1-5; Brier gain, mean (min to max); * = positive "
             "in all five seeds.", "", coverage, ""]
    for a, b, label in COMPARISONS:
        lines.append(f"{label} ({a} over {b}):")
        for lo, hi in hz.BANDS_MS:
            g = table[(table["comparison"] == f"{a} over {b}") & (table["band"] == f"{lo}-{hi}")]["gain"]
            star = "*" if len(g) == len(SEEDS) and (g > 0).all() else " "
            lines.append(f"  {lo}-{hi} ms: {g.mean():+.4f}{star} ({g.min():+.4f} to {g.max():+.4f})")
    lines += ["", "Reading rules (fixed before computing) are in the protocol. Within seen campaigns; not a warning-time "
              "or real-time claim."]
    return "\n".join(lines)


def main():
    from scripts import mast_source_audit as msa, saddle_correction as sc
    from src import dataset
    path = msa.table_path()
    if not os.path.exists(path):
        sys.exit(f"missing {path}: run python scripts/mast_source_audit.py --relay first")
    times = schedule_times(pd.read_parquet(path))
    windows, shots = sc.load_tables()
    win = dataset.labelled_windows(windows, shots)
    cols = lm.model_columns()
    arms = arm_columns(cols["F"], cols["M"])
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    os.makedirs(folder, exist_ok=True)
    rows, coverage = [], ""
    for a, b in hz.BANDS_MS:
        frame = add_schedule(hz.band_frame(win, a, b), times)
        if not coverage:
            ids = frame["shot_id"].unique()
            coverage = (f"Level-1 times for {sum(int(s) in times for s in ids):,} of {len(ids):,} lost discharges; "
                        f"S2 missing (no reconstruction yet) in {frame['S2'].isna().mean():.1%} of decisions; "
                        f"equilibrium columns {len(arms['M+E']) - len(arms['M'])}, schedule columns "
                        f"{len(arms['M+S']) - len(arms['M'])}.")
        groups = lr.twin_groups(frame["shot_id"].unique())
        for seed in SEEDS:
            split = hz.grouped_split(frame["shot_id"].unique(), groups, seed)
            part = frame["shot_id"].map(split).to_numpy()
            gains, counts = gains_for(frame, part, arms)
            for (x, y), g in gains.items():
                rows.append({"band": f"{a}-{b}", "seed": seed, "comparison": f"{x} over {y}", "gain": g, **counts})
            pd.DataFrame(rows).to_csv(os.path.join(folder, "eq_schedule.csv"), index=False)
            print(f"band {a}-{b} seed {seed} done", flush=True)
    out = summary(pd.DataFrame(rows), coverage)
    with open(os.path.join(folder, "eq_schedule.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Equilibrium vs schedule ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
