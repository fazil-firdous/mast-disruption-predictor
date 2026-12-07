"""Twin divergence, amendments 6-7 (docs/preregistration_twin_divergence.md; sensitivity, not confirmatory): the map with
the look-back window for the kept repeats at 15 and 60 shots instead of 30.

    python scripts/twin_divergence_reach.py

The kept repeats are searched nearest first, so one search at 60 shots gives every window: a triplet belongs to the
window w if L - K2 <= w. At w = 30 this must reproduce the primary triplets (checked and reported). Same statistic,
null, leads, readings and labels as the primary map. Writes RESULTS_DIR/twin_divergence/reach.txt and
reach_triplets.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_differences as td, twin_divergence as tv
from src import config, notify

REACHES = (15, 30, 60)


def within(triplets, reach):
    """Triplets whose farther kept repeat K2 is at most `reach` shots before L."""
    return triplets[(triplets["shot_id"] - triplets["k2"]) <= reach].reset_index(drop=True)


def same_triplets(a, b):
    key = ["shot_id", "k1", "k2"]
    return a[key].astype(int).sort_values(key).reset_index(drop=True).equals(
        b[key].astype(int).sort_values(key).reset_index(drop=True))


def compare_windows(tables, ref=30):
    """One line per signal: departure lead (interval) at each window and the amendment-7 reading."""
    lines = []
    base = tables[ref].set_index("signal")
    for name in base.index:
        parts, notes = [], []
        b = base.loc[name]
        for w in sorted(tables):
            r = tables[w].set_index("signal").loc[name]
            dep = "none" if np.isnan(r["departure_ms"]) else (
                f"{r['departure_ms']:.0f} ({r['boot_lo']:.0f}-{r['boot_hi']:.0f})")
            parts.append(f"w{w} {dep} [{int(r['clusters']):,} cl.]")
            if w == ref:
                continue
            both = np.isfinite(r["departure_ms"]) and np.isfinite(b["departure_ms"])
            if both and not (b["boot_lo"] - 1e-9 <= r["departure_ms"] <= b["boot_hi"] + 1e-9):
                notes.append(f"window-dependent (w{w})")
            elif np.isfinite(r["departure_ms"]) != np.isfinite(b["departure_ms"]):
                notes.append(f"not shown at window {w if np.isnan(r['departure_ms']) else ref}")
        lines.append(f"  {name:<9} " + "; ".join(parts) + (" -> " + ", ".join(notes) if notes else " -> consistent"))
    return lines


def inputs_for(triplets):
    """(collected, kept) for a triplet table, as tv.mast_inputs does for the primary triplets."""
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    labels = pd.read_csv(td.LABELS_CSV)
    windows, _ = sc.load_tables()
    members = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    windows = windows[windows["shot_id"].isin(members)]
    by = td.by_shot(windows[["shot_id", "t_end"] + [f"{s}_mean" for s in td.SIGNALS]])
    t_loss = labels.set_index("shot_id")["t_quench"].to_dict()
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    t_start = {shot: v3_runs.flat_top_start(load(shot)) for shot in triplets["shot_id"]}
    collected = td.collect(triplets, by, t_loss, t_start)
    kept = pd.DataFrame([r._asdict() for r, *_ in collected])
    return collected, kept


def main():
    from src import extras
    labels = pd.read_csv(td.LABELS_CSV)
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    wide = td.kept_twins(labels, load, reach=max(REACHES))
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    wide.to_csv(os.path.join(folder, "reach_triplets.csv"), index=False)
    primary = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    check = same_triplets(within(wide, 30), primary)
    names = list(td.SIGNALS)
    lines = ["Twin divergence, look-back window sensitivity (amendment 6; not confirmatory). Kept repeats searched "
             f"up to {max(REACHES)} shots back; window w keeps triplets with L - K2 <= w.",
             f"Check: window 30 reproduces the primary triplets: {check} ({len(within(wide, 30)):,} against "
             f"{len(primary):,}).", ""]
    tables = {}
    for reach in REACHES:
        sub = within(wide, reach)
        collected, kept = inputs_for(sub)
        if len(collected) < 60:
            lines.append(f"== window {reach}: {len(collected)} triplets with shared windows, too few")
            continue
        cluster = tv.clusters(kept)
        res = tv.analyse(collected, cluster, len(names))
        tables[reach] = tv.verdicts(res, names).assign(clusters=int(cluster.max() + 1))
        lines += tv.map_text(f"window {reach} shots ({len(sub):,} triplets, {len(collected):,} with shared windows, "
                             f"{cluster.max() + 1:,} clusters)", res, tables[reach], names)
        lines.append("")
        print(f"window {reach} done", flush=True)
    if 30 in tables:
        lines += ["Reading (amendment 7): departure lead and bootstrap interval per window; window-dependent only if "
                  "the signal departs at two windows and the lead at 15 or 60 is outside the window-30 interval."]
        lines += compare_windows(tables)
    out = "\n".join(lines)
    with open(os.path.join(folder, "reach.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, window sensitivity ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
