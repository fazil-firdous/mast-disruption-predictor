"""Twin divergence, amendment 7 (docs/preregistration_twin_divergence.md; descriptive): balance of the triplets on
what was not matched. The triplets are matched on the programmed plasma current, the campaign and the shot order only.

    python scripts/twin_balance.py

For case pairs (L, K1) and placebo pairs (K1, K2), both up to L's loss, per variable: pairs where both shots have it
(and it changes in both), the median relative RMS difference and the shares under 1% and 10%
(`programme_signals.difference`), and the standardised difference of the per-shot means over the common time (mean of
the pair differences over the standard deviation of the per-shot means). Variables: toroidal field and shape coil
currents, requested density and height, gas valve requests (DATA_DIR/programme, `scripts/programme_signals.py`), and
beam power (20 ms window means). Writes RESULTS_DIR/twin_divergence/balance.txt and balance.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import programme_signals as ps, twin_check, twin_differences as td
from src import config

VARIABLES = ("tf_current", "coil_p2", "coil_p4", "coil_p5", "density_ref", "height_ref", "valves_ref")


def mean_until(s, start, stop):
    """Mean of a series on a 1 ms grid over [start, stop), or NaN."""
    if s is None or stop - start < twin_check.MIN_OVERLAP_S:
        return np.nan
    grid = np.arange(start, stop, twin_check.GRID_S)
    return float(np.mean(np.interp(grid, *s)))


def pair_stats(a, b, stop):
    """(state, relative RMS or NaN, mean of a, mean of b) over the time both cover up to stop."""
    st = ps.state(a, b)
    if a is None or b is None:
        return st, np.nan, np.nan, np.nan
    start, end = max(a[0][0], b[0][0]), min(a[0][-1], b[0][-1], stop)
    d = ps.difference(a, b, stop) if st == "both" else None
    return st, (np.nan if d is None else d["rms"]), mean_until(a, start, end), mean_until(b, start, end)


def summarise(rows):
    """rows: dicts with arm, variable, state, rms, ma, mb -> one line per (variable, arm)."""
    frame = pd.DataFrame(rows)
    out = []
    for (var, arm), g in frame.groupby(["variable", "arm"], sort=False):
        both = g[g["state"] == "both"]
        r = both["rms"].dropna()
        m = g.dropna(subset=["ma", "mb"])
        sd = np.std(np.concatenate([m["ma"], m["mb"]])) if len(m) else np.nan
        smd = float(np.mean(m["ma"] - m["mb"]) / sd) if len(m) and sd > 0 else np.nan
        out.append({"variable": var, "arm": arm, "pairs": len(g), "both_change": len(both),
                    "median_rel_rms": float(r.median()) if len(r) else np.nan,
                    "under_1pct": float((r < 0.01).mean()) if len(r) else np.nan,
                    "under_10pct": float((r < 0.10).mean()) if len(r) else np.nan,
                    "with_means": len(m), "std_diff": smd})
    return pd.DataFrame(out)


def beam_rows(triplets, windows, t_loss):
    """Per-shot mean beam power over the flat-top window rows up to L's loss, for both arms."""
    rows = []
    by = {s: g for s, g in windows.groupby("shot_id")}

    def m(shot, stop):
        g = by.get(int(shot))
        if g is None:
            return np.nan
        v = g.loc[g["t_end"] < stop, "pnbi_mean"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan

    for r in triplets.itertuples():
        stop = float(t_loss.get(r.shot_id, np.nan))
        for arm, a, b in (("case L-K1", r.shot_id, r.k1), ("placebo K1-K2", r.k1, r.k2)):
            rows.append({"arm": arm, "variable": "beam power (window means)", "state": "n/a", "rms": np.nan,
                         "ma": m(a, stop), "mb": m(b, stop)})
    return rows


def main():
    from scripts import saddle_correction as sc
    triplets = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    labels = pd.read_csv(td.LABELS_CSV)
    t_loss = labels.set_index("shot_id")["t_quench"].to_dict()
    path = os.path.join(ps.data_folder(), ps.TABLE)
    if not os.path.exists(path):
        sys.exit(f"missing {path}: run python scripts/programme_signals.py --collect first")
    ids = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    results = ps.from_table(pd.read_parquet(path), ids)
    rows = []
    for r in triplets.itertuples():
        stop = float(t_loss.get(r.shot_id, np.nan))
        stop = stop if np.isfinite(stop) else np.inf
        for arm, a, b in (("case L-K1", r.shot_id, r.k1), ("placebo K1-K2", r.k1, r.k2)):
            for var in VARIABLES:
                st, rms, ma, mb = pair_stats(results[a][1][var], results[b][1][var], stop)
                rows.append({"arm": arm, "variable": var, "state": st, "rms": rms, "ma": ma, "mb": mb})
    windows, _ = sc.load_tables()
    rows += beam_rows(triplets, windows[windows["shot_id"].isin(ids)][["shot_id", "t_end", "pnbi_mean"]], t_loss)
    table = summarise(rows)
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "balance.csv"), index=False)
    lines = [f"Twin divergence, balance on what was not matched (amendment 7; descriptive). {len(triplets):,} "
             "triplets; up to L's loss. Relative RMS where the variable changes in both shots; standardised "
             "difference of per-shot means (a - b) / SD of the means.", ""]
    for r in table.itertuples():
        lines.append(f"  {r.variable:<26} {r.arm:<14} changes in both {r.both_change:>5,} of {r.pairs:,}; median rel. "
                     f"RMS {r.median_rel_rms:.3f}; under 1% {r.under_1pct:.0%}, under 10% {r.under_10pct:.0%}; "
                     f"std. difference {r.std_diff:+.3f} ({r.with_means:,} pairs)")
    out = "\n".join(lines)
    with open(os.path.join(folder, "balance.txt"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
