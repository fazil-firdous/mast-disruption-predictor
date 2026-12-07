"""Twin divergence, amendments 8-11 (docs/preregistration_twin_divergence.md): run after the primary map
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


def min_clusters(v, name, dep):
    """Amendment 11: the smallest cluster count of a secondary over the main leads from 10 ms to dep (NaN if absent)."""
    if v is None:
        return np.nan
    i = list(v[0]["signal"]).index(name)
    run = [j for j, h in enumerate(tv.MAIN_LEADS) if h <= dep]
    return int(np.min(v[1][("main", "case")]["n"][i][run]))


DECISION_COLUMNS = ("departure_ms", "sign", "far_flag", "placebo_departure_ms", "sign_ok")  # on the lead grid / flags
SKEW_TOL = 1e-6  # placebo skewness: compared with a stated tolerance, not hashed (bug fix, see amendment 11 note)


def decision_hash(table):
    """SHA-256 of the categorical decision columns (leads are on the 10 ms grid, the rest are signs and flags), in
    signal order. Continuous values are not hashed; see decisions_match."""
    t = table.sort_values("signal")[["signal", *DECISION_COLUMNS]].copy()
    for c in ("departure_ms", "placebo_departure_ms"):
        t[c] = [("none" if not np.isfinite(v) else str(int(round(v)))) for v in t[c].astype(float)]
    t["sign"] = [str(int(np.sign(v))) if np.isfinite(v) else "0" for v in t["sign"].astype(float)]
    t["far_flag"] = t["far_flag"].astype(bool).astype(str)
    t["sign_ok"] = t["sign_ok"].astype(bool).astype(str)
    return hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()


def decisions_match(saved, again):
    """(hash equal, skewness within SKEW_TOL for every signal, largest skewness difference)."""
    a = saved.sort_values("signal")["placebo_skew"].astype(float).to_numpy()
    b = again.sort_values("signal")["placebo_skew"].astype(float).to_numpy()
    both = np.isfinite(a) & np.isfinite(b)
    same_nan = bool(np.array_equal(np.isfinite(a), np.isfinite(b)))
    gap = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
    return decision_hash(saved) == decision_hash(again), same_nan and gap <= SKEW_TOL, gap


def composition(kept, t_loss, campaign):
    """Campaign mix and loss-time quartiles of a set of triplets (amendment 11)."""
    camp = pd.Series([campaign.get(int(s), "?") for s in kept["shot_id"]]).value_counts(normalize=True)
    tq = np.array([t_loss.get(int(s), np.nan) for s in kept["shot_id"]], dtype=float)
    tq = tq[np.isfinite(tq)]
    q = np.percentile(tq, [25, 50, 75]) if len(tq) else [np.nan] * 3
    return (f"loss time {q[1]:.3f} s ({q[0]:.3f} to {q[2]:.3f}); campaigns "
            + ", ".join(f"{c} {v:.0%}" for c, v in sorted(camp.items())))


def classify(primary, secondaries):
    """primary: departures table; secondaries: {label: (table, res)} -> one row per interpreted signal."""
    rows = []
    for r in primary[primary["interpreted"]].itertuples():
        got = {lab: (("not evaluable", np.nan) if v is None else departs_with(v[0], v[1], r.signal, r.sign,
                                                                               r.departure_ms))
               for lab, v in secondaries.items()}
        found = {lab: v[0] for lab, v in got.items()}
        own = {f"{lab} own lead": v[1] for lab, v in got.items()}
        thin = {f"{lab} min clusters": min_clusters(v, r.signal, r.departure_ms) for lab, v in secondaries.items()}
        vals = set(found.values())
        verdict = ("robust" if vals == {"yes"} else
                   "robustness not evaluable" if "not evaluable" in vals and "no" not in vals else
                   "not robust")
        if (found.get("beam-matched") == "no" and found.get("cell-matched") == "yes"
                and found.get("gap-matched") == "yes"):
            verdict = "not robust to beam matching"
        rows.append({"signal": r.signal, "departure_ms": r.departure_ms, "sign": r.sign, **found, **own, **thin,
                     "robustness": verdict})
    return pd.DataFrame(rows)


BEAM_LIMIT = 0.10  # amendment 10: the programmed-current rule applied to beam power


def rms_mismatch(m):
    """(case, placebo) RMS of the per-bin relative mismatch over the common bins; two shots without beam (peak zero)
    count as matched (0)."""
    if m is None:
        return np.nan, np.nan
    _, c, k = m

    def r(x):
        x = np.asarray(x, dtype=float)
        return 0.0 if not np.isfinite(x).any() else float(np.sqrt(np.nanmean(x ** 2)))
    return r(c), r(k)


def beam_matched(mism):
    """Indices of triplets whose beam power matches within BEAM_LIMIT for both L - K1 and K1 - K2."""
    out = []
    for j, m in enumerate(mism):
        c, k = rms_mismatch(m)
        if np.isfinite(c) and np.isfinite(k) and c <= BEAM_LIMIT and k <= BEAM_LIMIT:
            out.append(j)
    return np.array(out, dtype=int)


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
    collected, kept, campaign, t_loss = tv.mast_inputs()
    names = list(td.SIGNALS)
    cluster = tv.clusters(kept)
    lines = ["Twin divergence, amendments 8-10: robustness of interpreted departures, placebo rates per map, gap split.", ""]
    res_p = tv.analyse(collected, cluster, len(names), n_boot=0)
    recomputed = tv.verdicts(res_p, names)
    same, skew_ok, gap = decisions_match(primary, recomputed)
    lines.append(f"Reproduction check (amendment 11; same seed {tv.SEED}): categorical decision columns saved "
                 f"{decision_hash(primary)[:16]}, recomputed {decision_hash(recomputed)[:16]} -> "
                 f"{'IDENTICAL' if same else 'DIFFERENT'}; placebo skewness within {SKEW_TOL:g}: {skew_ok} "
                 f"(largest difference {gap:.1e})")
    lines.append(f"PRIMARY ({len(collected):,} triplets; {composition(kept, t_loss, campaign)}) "
                 + placebo_rate(res_p, names)[0])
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
    # beam-matched (amendment 10)
    from scripts import twin_balance as tb
    by_nbi = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "pnbi_mean"]],
                        signals=["pnbi"])
    nbi = [tm.ref_mismatch(by_nbi, row, float(t_loss[row.shot_id]), v3_runs.flat_top_start(load(row.shot_id)))
           for row, *_ in collected]
    ib = beam_matched(nbi)
    secondaries = {"cell-matched": (tab_c, res_c), "gap-matched": (tab_g, res_g)}
    if len(ib) >= 60:
        sub = kept.iloc[ib]
        res_b = tv.analyse([collected[i] for i in ib], tv.clusters(sub), len(names), n_boot=0)
        secondaries["beam-matched"] = (tv.verdicts(res_b, names), res_b)
        w = windows[windows["shot_id"].isin(set(sub["shot_id"]) | set(sub["k1"]) | set(sub["k2"]))]
        bal = tb.summarise(tb.beam_rows(sub, w[["shot_id", "t_end", "pnbi_mean"]], t_loss))
        smds = ", ".join(f"{r.arm} {r.std_diff:+.3f}" for r in bal.itertuples())
        case_smd = bal.loc[bal["arm"] == "case L-K1", "std_diff"]
        flag = " IMBALANCE NOT REMOVED" if len(case_smd) and abs(float(case_smd.iloc[0])) > 0.10 else ""
        lines.append(f"BEAM-MATCHED{flag} ({len(ib):,} triplets, {tv.clusters(sub).max() + 1:,} clusters; beam power "
                     f"std. difference after restriction: {smds}; {composition(sub, t_loss, campaign)}) "
                     + placebo_rate(res_b, names)[0])
    else:
        lines.append(f"BEAM-MATCHED: {len(ib)} triplets, too few; robustness uses the other two maps and is "
                     "'not evaluable' for the beam-matched part")
        secondaries["beam-matched"] = None
    lines.append("")
    rob = classify(primary, secondaries)
    lines.append("Interpreted departures of the primary map and their robustness (amendments 8-10):")
    if rob.empty:
        lines.append("  none interpreted in the primary map")
    for _, r in rob.iterrows():
        parts = [f"{lab} {r[lab]} (own lead {r[lab + ' own lead']:.0f}; min clusters {r[lab + ' min clusters']:.0f})"
                 for lab in secondaries]
        lines.append(f"  {r['signal']:<9} {r['departure_ms']:.0f} ms ({'+' if r['sign'] > 0 else '-'}): "
                     + "; ".join(parts) + f" -> {r['robustness']}")
    for lab, v in secondaries.items():
        if v is not None:
            lines += [""] + tv.map_text(f"SECONDARY {lab}", v[1], v[0], names)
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
