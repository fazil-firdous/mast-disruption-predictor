"""Twin divergence, amendments 8-9 (docs/preregistration_twin_divergence.md): run after the primary map
(scripts/twin_divergence.py), it classifies each interpreted departure as robust or not from the cell-matched and
gap-matched maps, reports the placebo's false-departure rate for every map first, the gap split, and the SHA-256 of
the output files.

    python scripts/twin_robustness.py

Reads RESULTS_DIR/twin_divergence/departures.csv (primary verdicts). Writes robustness.txt and robustness.csv there.
Outside every stamp.
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_differences as td, twin_divergence as tv
from src import config, notify

NEAR_GAP = 2


def placebo_rate(res, names):
    """(line, k): the placebo's departures at the map's case critical value, with a Clopper-Pearson interval."""
    from scipy.stats import beta
    crit = res[("main", "case")]["crit"]
    dep = tv.departure(res[("main", "placebo")]["t"], crit, tv.MAIN_LEADS)
    k, n = sum(np.isfinite(d) for d, _ in dep), len(names)
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    pt = res[("main", "placebo")]["t"]
    sig, ok = int(np.sum(np.abs(pt) > crit)), int(np.sum(np.isfinite(pt)))
    return f"placebo: {k} of {n} signals depart at the case critical value {crit:.2f} (95% {lo:.2f}-{hi:.2f}); " \
           f"{sig} of {ok} evaluable cells significant", k


def departs_with(table, res, name, sign, dep):
    """(answer, own lead) for one signal in a secondary map (amendment 9): 'yes' if the secondary rejects under its own
    max-T at the primary's lead dep with the same sign; else 'not evaluable' if fewer than MIN_CLUSTERS clusters at any
    lead of the primary's run; else 'no'. own lead: the secondary's own first detectable departure (NaN if none)."""
    i = list(table["signal"]).index(name)
    own = float(table.set_index("signal").loc[name, "departure_ms"])
    k = tv.MAIN_LEADS.index(int(round(dep)))
    t, crit = res[("main", "case")]["t"][i, k], res[("main", "case")]["crit"]
    if np.isfinite(t) and abs(t) > crit and np.sign(t) == sign:
        return "yes", own
    run = [j for j, h in enumerate(tv.MAIN_LEADS) if h <= dep]
    n = res[("main", "case")]["n"][i]
    return ("not evaluable" if any(n[j] < tv.MIN_CLUSTERS for j in run) else "no"), own


def classify(primary, secondaries):
    """primary: departures table; secondaries: {label: (table, res)} -> one row per interpreted signal."""
    rows = []
    for r in primary[primary["interpreted"]].itertuples():
        got = {lab: departs_with(t, res, r.signal, r.sign, r.departure_ms) for lab, (t, res) in secondaries.items()}
        found = {lab: v[0] for lab, v in got.items()}
        own = {f"{lab} own lead": v[1] for lab, v in got.items()}
        vals = set(found.values())
        verdict = ("robust" if vals == {"yes"} else
                   "robustness not evaluable" if "not evaluable" in vals and "no" not in vals else
                   "not robust")
        rows.append({"signal": r.signal, "departure_ms": r.departure_ms, "sign": r.sign, **found, **own,
                     "robustness": verdict})
    return pd.DataFrame(rows)


def gap_groups(kept):
    """Boolean array: both shot gaps at most NEAR_GAP."""
    a = (kept["shot_id"] - kept["k1"]).to_numpy()
    b = (kept["k1"] - kept["k2"]).to_numpy()
    return (a <= NEAR_GAP) & (b <= NEAR_GAP)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    from scripts import saddle_correction as sc, twin_matching as tm, v3_runs
    from src import extras
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    primary = pd.read_csv(os.path.join(folder, "departures.csv"))
    primary["verdict"] = [tv.unmatched_input(n, v) for n, v in zip(primary["signal"], primary["verdict"])]
    primary["interpreted"] = primary["verdict"].str.startswith("first detectable")  # amendment 9, also for older runs
    collected, kept, _, t_loss = tv.mast_inputs()
    names = list(td.SIGNALS)
    cluster = tv.clusters(kept)
    lines = ["Twin divergence, amendment 8: robustness of interpreted departures, placebo rates per map, gap split.", ""]
    res_p = tv.analyse(collected, cluster, len(names), n_boot=0)
    lines.append("PRIMARY " + placebo_rate(res_p, names)[0])
    # gap-matched (amendment 3)
    a = (kept["shot_id"] - kept["k1"]).to_numpy()
    b = (kept["k1"] - kept["k2"]).to_numpy()
    idx = np.where((a <= 2 * b) & (b <= 2 * a))[0]
    res_g = tv.analyse([collected[i] for i in idx], tv.clusters(kept.iloc[idx]), len(names), n_boot=0)
    tab_g = tv.verdicts(res_g, names)
    lines.append(f"GAP-MATCHED ({len(idx):,} triplets, {tv.clusters(kept.iloc[idx]).max() + 1:,} clusters) "
                 + placebo_rate(res_g, names)[0])
    # cell-matched (amendment 7)
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    by_ref = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "ref_mean"]], signals=["ref"])
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    mism = [tm.ref_mismatch(by_ref, row, float(t_loss[row.shot_id]), v3_runs.flat_top_start(load(row.shot_id)))
            for row, *_ in collected]
    fixed = tv.far_cohort(collected)
    mask = {}
    for fam, leads in (("main", tv.MAIN_LEADS), ("far", tv.FAR_LEADS)):
        case, ctrl = tm.per_lead(mism, leads)
        if fam == "far":
            case[:, ~fixed], ctrl[:, ~fixed] = np.nan, np.nan
        mask[(fam, "case")] = mask[(fam, "placebo")] = tm.mask_for(case, ctrl, len(names))
    res_c = tv.analyse(collected, cluster, len(names), n_boot=0, mask=mask)
    tab_c = tv.verdicts(res_c, names)
    lines.append("CELL-MATCHED " + placebo_rate(res_c, names)[0])
    lines.append("")
    rob = classify(primary, {"cell-matched": (tab_c, res_c), "gap-matched": (tab_g, res_g)})
    lines.append("Interpreted departures of the primary map and their robustness (amendment 8):")
    if rob.empty:
        lines.append("  none interpreted in the primary map")
    for _, r in rob.iterrows():
        lines.append(f"  {r['signal']:<9} {r['departure_ms']:.0f} ms ({'+' if r['sign'] > 0 else '-'}): cell-matched "
                     f"{r['cell-matched']} (own lead {r['cell-matched own lead']:.0f}), gap-matched {r['gap-matched']} "
                     f"(own lead {r['gap-matched own lead']:.0f}) -> {r['robustness']}")
    # gap split (descriptive)
    near = gap_groups(kept)
    lines += ["", f"GAP SPLIT (descriptive): both gaps <= {NEAR_GAP} shots against the rest"]
    for label, sel in (("near", np.where(near)[0]), ("far", np.where(~near)[0])):
        if len(sel) < 60:
            lines.append(f"== {label}: {len(sel)} triplets, too few")
            continue
        cl = tv.clusters(kept.iloc[sel])
        res = tv.analyse([collected[i] for i in sel], cl, len(names))
        lines.append(f"== {label} ({len(sel):,} triplets, {cl.max() + 1:,} clusters) " + placebo_rate(res, names)[0])
        lines += tv.map_text(label, res, tv.verdicts(res, names), names)[1:]
    rob.to_csv(os.path.join(folder, "robustness.csv"), index=False)
    lines += ["", "SHA-256 of the output files:"]
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and name != "robustness.txt":
            lines.append(f"  {sha256(path)}  {name}")
    out = "\n".join(lines)
    with open(os.path.join(folder, "robustness.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, robustness ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
