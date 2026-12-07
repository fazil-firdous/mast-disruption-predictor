"""Twin divergence, amendment 5 (docs/preregistration_twin_divergence.md; descriptive, no statistic of the map):
which lost discharges enter the map, and how those that do not differ.

    python scripts/twin_population.py

Lost = ending group recorded or candidate (lost in the flat-top; scripts/twin_check.py). Groups: two earlier kept
same-programme repeats (the triplets of the map), one only (programme twins without a second), none. Per group:
count, campaign, recorded share, loss time and programmed-current peak (quartiles); for the triplets, the shot gaps
L - K1 and K1 - K2. Writes RESULTS_DIR/twin_divergence/population.txt and population.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_check, twin_differences as td, v3_runs
from src import config

ORDER = ("two repeats (in the map)", "one repeat only", "no repeat")


def assign(lost_ids, twins, triplets):
    """shot -> group name."""
    two, one = set(triplets["shot_id"].astype(int)), set(twins["shot_id"].astype(int))
    return {int(s): ORDER[0] if s in two else ORDER[1] if s in one else ORDER[2] for s in lost_ids}


def quartiles(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "n/a"
    q = np.percentile(x, [25, 50, 75])
    return f"{q[1]:.3g} ({q[0]:.3g} to {q[2]:.3g})"


def table(frame):
    """frame: one row per lost shot with group, campaign, recorded, t_quench, prog_peak."""
    lines, rows = [], []
    camps = sorted(frame["campaign"].astype(str).unique())
    for name in ORDER:
        g = frame[frame["group"] == name]
        share = g["campaign"].astype(str).value_counts(normalize=True)
        rows.append({"group": name, "n": len(g), "recorded_share": g["recorded"].mean() if len(g) else np.nan,
                     **{f"campaign_{c}": share.get(c, 0.0) for c in camps}})
        lines.append(f"  {name}: {len(g):,}; recorded {g['recorded'].mean():.1%}; loss time s "
                     f"{quartiles(g['t_quench'])}; programmed-current peak {quartiles(g['prog_peak'])}; campaigns "
                     + ", ".join(f"{c} {share.get(c, 0.0):.0%}" for c in camps))
    return lines, pd.DataFrame(rows)


def rank_sum_line(frame):
    """Amendment 8: loss time, map group against the rest (two-sided rank-sum test), descriptive."""
    from scipy.stats import mannwhitneyu
    a = frame.loc[frame["group"] == ORDER[0], "t_quench"].astype(float).dropna()
    b = frame.loc[frame["group"] != ORDER[0], "t_quench"].astype(float).dropna()
    if not len(a) or not len(b):
        return "  loss time, map group against the rest: n/a"
    u = mannwhitneyu(a, b, alternative="two-sided")
    return (f"  loss time, map group against the rest: medians {a.median():.3f} s and {b.median():.3f} s; rank-sum "
            f"p = {u.pvalue:.2g}; P(map later) = {u.statistic / (len(a) * len(b)):.3f} (descriptive; matching over a "
            "long common time can favour programmes with later losses)")


def gaps(triplets):
    a = (triplets["shot_id"] - triplets["k1"]).to_numpy(dtype=float)
    b = (triplets["k1"] - triplets["k2"]).to_numpy(dtype=float)
    return [f"  shot gap L - K1: median (quartiles) {quartiles(a)}, mean {a.mean():.1f}, max {a.max():.0f}",
            f"  shot gap K1 - K2: median (quartiles) {quartiles(b)}, mean {b.mean():.1f}, max {b.max():.0f}",
            f"  both gaps within a factor of two of each other: {np.mean(np.maximum(a, b) <= 2 * np.minimum(a, b)):.1%}"]


def prog_peak(shot):
    from src import extras
    p = twin_check.programme(extras.load_extras(int(shot), allow_download=False))
    return float(np.abs(p[1]).max()) if p is not None else np.nan


def main():
    labels = pd.read_csv(td.LABELS_CSV)
    group = twin_check.groups(labels)
    lost = labels[labels["shot_id"].map(group).isin(twin_check.LOST)].copy()
    twins = pd.read_csv(v3_runs.TWINS)
    triplets = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    lost["group"] = lost["shot_id"].map(assign(lost["shot_id"], twins, triplets))
    lost["recorded"] = lost["shot_id"].map(group).eq("recorded")
    lost["prog_peak"] = [prog_peak(s) for s in lost["shot_id"]]
    camp = lost["campaign"].astype(str)
    lines = ["Twin divergence population (docs/preregistration_twin_divergence.md, amendments 5 and 8; descriptive). The groups are described as similar on these variables, not as representative.",
             f"Lost in the flat-top (recorded or candidate): {len(lost):,}; of these in campaigns M5-M9 "
             f"{camp.isin(['M5', 'M6', 'M7', 'M8', 'M9']).sum():,}, campaign unknown {(~camp.str.startswith('M')).sum():,}"
             " (the landmark and horizon studies use M5-M9 discharges with a window before the loss).",
             f"With one or more earlier kept repeat within {twin_check.REACH} shots (programme twins): "
             f"{lost['shot_id'].isin(twins['shot_id']).sum():,}; with two (triplets of the map): {len(triplets):,}.",
             "", "By group:"]
    body, frame = table(lost)
    lines += body + [rank_sum_line(lost), "", "Triplets:"] + gaps(triplets)
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    frame.to_csv(os.path.join(folder, "population.csv"), index=False)
    out = "\n".join(lines)
    with open(os.path.join(folder, "population.txt"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
