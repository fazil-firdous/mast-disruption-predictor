"""Twin divergence, POST HOC (written after the primary MAST map was seen; changes no class; outside every stamp).

    python scripts/twin_posthoc.py              # MAST checks below, then the synthetic check of section 3
    python scripts/twin_posthoc.py --synthetic  # section 3 only (no data needed)

1. Flow from the triplets (scripts/twin_differences.py) to the analysed triplets: the reason each one drops out, and
   whether the dropped ones differ in campaign or loss time from the analysed ones.
2. Size of the null, for the informative nulls only (no departure, not labelled low power, non-zero scale): per lead,
   the median cluster difference at which the primary test rejects about half the time,
   crit x s / sqrt(n), and about 80% of the time, (crit + 0.84 x 1.2533) x s / sqrt(n), with s = 1.4826 median|d_c|
   and n = clusters present at the lead (1.2533 = SD of a sample median over that of a mean, normal data). s from the
   placebo (K1 - K2) and, to show how optimistic that is, from the case (L - K1). Beam power: the same sizes beside its
   L - K1 imbalance over the whole common time, in the same unit.
3. Check of the size formula on the synthetic precursor (family P, linear, onset 120 ms): the lead the formula
   predicts against the first detectable departure found.
4. Plasma current: the tracking-error map (measured minus programmed current; one signal, 30 leads, its own max-T; no
   claim across it and the primary map), and the plasma-current effect at 160 ms on all triplets against triplets
   whose programmed current matches within 1% (RMS of the per-bin mismatch) for both L - K1 and K1 - K2.
5. Effect sizes of each interpreted departure at its primary lead in the primary, gap-matched, beam-matched and
   near/far gap sets, so that a secondary's "no" can be read as a smaller effect or as less power.
Writes RESULTS_DIR/twin_divergence/posthoc.txt.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_differences as td, twin_divergence as tv
from src import config, notify

SHOW_LEADS = (10, 50, 100, 160, 200, 300)
TIGHT = 0.01
Z80 = 0.84 * 1.2533  # 80% power: one-sided normal quantile times the SD ratio of a median to a mean
N_BOOT = 2000


def reasons(triplets, by, t_loss, t_start):
    """Per triplet, why it drops out before the map (in td.collect's order), or 'analysed'."""
    out = []
    for row in triplets.itertuples():
        tq = t_loss.get(row.shot_id, np.nan)
        if not np.isfinite(tq):
            out.append("no finite loss time")
        elif any(s not in by for s in (row.shot_id, row.k1, row.k2)):
            out.append("a shot without windows")
        elif td.series(by, row, float(tq), t_start.get(row.shot_id)) is None:
            out.append("no common bins in the flat-top before the loss")
        else:
            out.append("analysed")
    return out


def flow(triplets, by, t_loss, t_start):
    why = pd.Series(reasons(triplets, by, t_loss, t_start))
    out = {"triplets": len(triplets)}
    out.update({k: int((why == k).sum()) for k in ("no finite loss time", "a shot without windows",
                                                   "no common bins in the flat-top before the loss", "analysed")})
    return out


def dropped_profile(triplets, why, campaign, t_loss):
    """Lines comparing dropped and analysed triplets on campaign and loss time."""
    is_drop = np.array([w != "analysed" for w in why])
    lines = []
    for label, sel in (("dropped", is_drop), ("analysed", ~is_drop)):
        sub = triplets[sel]
        if not len(sub):
            lines.append(f"  {label}: none")
            continue
        camp = pd.Series([campaign.get(int(s), "?") for s in sub["shot_id"]]).value_counts(normalize=True)
        tq = np.array([t_loss.get(int(s), np.nan) for s in sub["shot_id"]], dtype=float)
        tq = tq[np.isfinite(tq)]
        q = np.percentile(tq, [25, 50, 75]) if len(tq) else [np.nan] * 3
        lines.append(f"  {label} ({len(sub):,}): loss time {q[1]:.3f} s ({q[0]:.3f} to {q[2]:.3f}); campaigns "
                     + ", ".join(f"{c} {v:.0%}" for c, v in sorted(camp.items())))
    return lines


def detectable(dc, crit, extra=0.0):
    """(signals, leads): (crit + extra) x MAD scale / sqrt(n) of cluster values dc (signals, leads, clusters)."""
    n = np.isfinite(dc).sum(axis=-1)
    with np.errstate(all="ignore"):
        scale = tv.MAD * np.nanmedian(np.abs(dc), axis=-1)
        return np.where((n >= tv.MIN_CLUSTERS) & (scale > 0), (crit + extra) * scale / np.sqrt(n), np.nan)


def informative_nulls(table):
    """Signals with no departure, no low-power label and a defined scale (ref is excluded: zero scale)."""
    note = table["power_note"].fillna("").astype(str)
    sel = table["departure_ms"].isna() & (note == "") & (table["signal"] != "ref")
    return list(table.loc[sel, "signal"])


def median_interval(x, n_boot=N_BOOT, seed=42):
    """(median, 2.5%, 97.5%, n) of cluster values x, resampling clusters."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, len(x)
    rng = np.random.default_rng(seed)
    draws = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.median(x)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), len(x)


def effect_line(label, dc_row, unit=""):
    m, lo, hi, n = median_interval(dc_row)
    return f"    {label:<34} median cluster difference {m:+.4g}{unit} ({lo:+.4g} to {hi:+.4g}); {n:,} clusters"


def predicted_lead(shift, mdd, leads):
    """Last lead of the run from the first lead on which the planted shift reaches the size; NaN if none."""
    ok = np.isfinite(mdd) & (shift >= mdd)
    if not ok[0]:
        return np.nan
    k = np.argmin(ok) if not ok.all() else len(ok)
    return float(leads[k - 1])


def synthetic_check(amplitudes=(0.5, 1.0, 2.0), seeds=range(20261401, 20261411), onset=120.0, n_flips=300):
    """Section 3: the formula's predicted lead (50% and 80% sizes, placebo scale) against the departure found."""
    leads = np.array(tv.MAIN_LEADS, dtype=float)
    lines = [f"3. Check of the size formula on synthetic family P (linear ramp, onset {onset:.0f} ms, AR(1) 0.95, "
             f"{len(seeds)} runs per amplitude; planted shift amplitude x (1 - lead / onset)):"]
    for amp in amplitudes:
        rows = []
        for seed in seeds:
            collected, triplets, _ = tv.synthetic("P", seed, onset=onset, amplitude=amp)
            res = tv.analyse(collected, triplets["cluster"].to_numpy(), tv.SYN_SIGNALS, n_flips=n_flips, n_boot=0,
                             seed=seed)
            crit = res[("main", "case")]["crit"]
            dc = res[("main", "placebo")]["dc"][:1]
            shift = amp * np.clip(1 - leads / onset, 0, None)
            p50 = predicted_lead(shift, detectable(dc, crit)[0], leads)
            p80 = predicted_lead(shift, detectable(dc, crit, Z80)[0], leads)
            rows.append((p50, p80, res[("main", "case")]["departure"][0][0]))
        a = np.array(rows, dtype=float)
        found = a[:, 2]
        med = lambda v: "none" if not np.isfinite(v).any() else f"{np.nanmedian(v):.0f} ms"  # noqa: E731
        lines.append(f"  amplitude {amp:.1f}: predicted (50% size) {med(a[:, 0])}, (80% size) {med(a[:, 1])}; found "
                     f"{med(found)} (detected {int(np.isfinite(found).sum())}/{len(seeds)}; found minus 50% "
                     f"prediction median {np.nanmedian(found - a[:, 0]):+.0f} ms)")
    return lines


def bias_low(amplitudes=(0.1, 0.2, 0.3), onsets=(60.0, 120.0, 240.0), seeds=tv.BIAS_SEEDS, n_flips=300):
    """POST HOC extension of the bias grid below its smallest amplitude (linear ramp, AR(1) 0.95), to show where
    detection falls below 20 of 20. Same generator, seeds and flips as tv.run_bias_grid."""
    lines = ["Bias grid extension (POST HOC, descriptive): linear ramp, phi 0.95, amplitudes below the grid's 0.5:"]
    for onset in onsets:
        for amp in amplitudes:
            deps = []
            for seed in seeds:
                collected, triplets, _ = tv.synthetic("P", seed, onset=onset, amplitude=amp, phi=0.95)
                res = tv.analyse(collected, triplets["cluster"].to_numpy(), tv.SYN_SIGNALS, n_flips=n_flips,
                                 n_boot=0, seed=seed)
                deps.append(res[("main", "case")]["departure"][0][0])
            d = np.array(deps, dtype=float)
            bias = d - onset
            found = np.isfinite(d)
            txt = (f"bias median {np.nanmedian(bias):+.0f} ms ({np.nanmin(bias):+.0f} to {np.nanmax(bias):+.0f})"
                   if found.any() else "no run detected")
            lines.append(f"  onset {onset:.0f} ms amplitude {amp:.1f}: detected {int(found.sum())}/{len(d)}; {txt}; "
                         f"more than 10 ms early {int((bias > 2 * tv.STEP_MS).sum())}")
            print(lines[-1], flush=True)
    return lines


def one_signal(collected, cluster, transform):
    """Main-family map for one derived signal: transform(case, control) -> 1-D arrays per triplet."""
    rows = []
    for row, lead, c, k in collected:
        cc, kk = transform(c, k)
        rows.append((row, lead, cc[:, None], kk[:, None]))
    return tv.analyse(rows, cluster, 1, n_boot=tv.N_BOOT)


def describe(res, label):
    r = res[("main", "case")]
    dep, sign = r["departure"][0]
    p_dep, _ = res[("main", "placebo")]["departure"][0]
    boot = r.get("boot")
    iv = ""
    if boot is not None and np.isfinite(dep):
        lo, hi = np.percentile(np.nan_to_num(boot[0], nan=0.0), [2.5, 97.5])
        iv = f" (bootstrap {lo:.0f}-{hi:.0f})"
    d = "none" if np.isnan(dep) else f"{dep:.0f} ms{iv}, {'L above K1' if sign > 0 else 'L below K1'}"
    p = "none" if np.isnan(p_dep) else f"{p_dep:.0f} ms"
    return (f"  {label}: {r['dc'].shape[-1]:,} clusters; critical |T| {r['crit']:.2f}; case departure {d}; placebo "
            f"departure {p}")


def main():
    from scripts import saddle_correction as sc, twin_balance as tb, twin_matching as tm, twin_robustness as tr, v3_runs
    from src import extras
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref = names.index("ip_abs"), names.index("ref")
    lead_idx = [tv.MAIN_LEADS.index(h) for h in SHOW_LEADS]
    triplets = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    labels = pd.read_csv(td.LABELS_CSV)
    t_loss = labels.set_index("shot_id")["t_quench"].to_dict()
    windows, shots = sc.load_tables()
    campaign = shots.set_index("shot_id")["campaign"].to_dict() if "campaign" in shots else {}
    members = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    windows = windows[windows["shot_id"].isin(members)]
    by = td.by_shot(windows[["shot_id", "t_end"] + [f"{s}_mean" for s in td.SIGNALS]])
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    t_start = {shot: v3_runs.flat_top_start(load(shot)) for shot in triplets["shot_id"]}
    collected, kept, _, _ = tv.mast_inputs()
    cluster = tv.clusters(kept)
    lines = ["Twin divergence, POST HOC (written after the primary map was seen; changes no class; exploratory).", "",
             "1. Flow:"]
    why = reasons(triplets, by, t_loss, t_start)
    counts = flow(triplets, by, t_loss, t_start)
    lines += [f"  {k}: {v:,}" for k, v in counts.items()]
    if counts["analysed"] != len(collected):
        lines.append(f"  NOTE: the map analysed {len(collected):,}; the flow above does not account for "
                     f"{counts['analysed'] - len(collected):+,}")
    lines += dropped_profile(triplets, why, campaign, t_loss)

    # 2. size of the null
    table = pd.read_csv(os.path.join(folder, "departures.csv"))
    nulls = informative_nulls(table)
    res = tv.analyse(collected, cluster, len(names), n_boot=0)
    crit = res[("main", "case")]["crit"]
    size = {(arm, p): detectable(res[("main", arm)]["dc"], crit, extra)
            for arm in ("placebo", "case") for p, extra in ((50, 0.0), (80, Z80))}
    n_cl = res[("main", "placebo")]["n"]
    lines += ["", f"2. Size of the null (informative nulls: {', '.join(nulls)}). Median cluster difference the primary "
              f"test (critical |T| {crit:.2f}) rejects about 50% / 80% of the time, in the signal's stored unit, at "
              f"{', '.join(str(h) for h in SHOW_LEADS)} ms; scale from the placebo, then from the case:"]
    fmt = lambda v: "n/a" if not np.isfinite(v) else f"{v:.3g}"  # noqa: E731
    for name in nulls:
        i = names.index(name)
        level = windows[f"{name}_mean"].abs().median()
        lines.append(f"  {name} (median |window mean| {fmt(level)}; clusters "
                     + ", ".join(str(int(n_cl[i, k])) for k in lead_idx) + ")")
        for arm in ("placebo", "case"):
            lines.append(f"    {arm:<8} 50%: " + ", ".join(fmt(size[(arm, 50)][i, k]) for k in lead_idx)
                         + "   80%: " + ", ".join(fmt(size[(arm, 80)][i, k]) for k in lead_idx))
        ratio = size[("case", 50)][i, lead_idx] / size[("placebo", 50)][i, lead_idx]
        lines.append(f"    case over placebo scale: {np.nanmin(ratio):.2f} to {np.nanmax(ratio):.2f}")
    # beam power beside its imbalance
    beam = pd.DataFrame(tb.beam_rows(triplets, windows[["shot_id", "t_end", "pnbi_mean"]], t_loss,
                                     cluster=tv.clusters(triplets)))
    for arm in ("case L-K1", "placebo K1-K2"):
        b = beam[(beam["arm"] == arm)].dropna(subset=["ma", "mb"])
        d = (b["ma"] - b["mb"]).groupby(b["cluster"]).mean()
        m, lo, hi, n = median_interval(d.to_numpy())
        lines.append(f"  beam power imbalance over the whole common time, {arm}: mean paired difference "
                     f"{(b['ma'] - b['mb']).mean():+.4g}; median cluster difference {m:+.4g} ({lo:+.4g} to "
                     f"{hi:+.4g}; {n:,} clusters); std. difference {tb.smd(b['ma'], b['mb']):+.3f}")
    if "pnbi" not in nulls:
        i = names.index("pnbi")
        lines.append("  pnbi detectable sizes (placebo scale) 50%: "
                     + ", ".join(fmt(size[("placebo", 50)][i, k]) for k in lead_idx) + "   80%: "
                     + ", ".join(fmt(size[("placebo", 80)][i, k]) for k in lead_idx))

    # 3. synthetic check
    lines += [""] + synthetic_check()

    # 4. plasma current
    lines += ["", "4. Plasma current (exploratory; each map has its own max-T and no claim is made across maps):"]
    track = one_signal(collected, cluster, transform=lambda c, k: (c[:, i_ip] - c[:, i_ref], k[:, i_ip] - k[:, i_ref]))
    lines.append(describe(track, "tracking error (measured minus programmed current), L - K1 vs K1 - K2"))
    k160 = tv.MAIN_LEADS.index(160)
    by_ref = td.by_shot(windows[["shot_id", "t_end", "ref_mean"]], signals=["ref"])
    mism = [tm.ref_mismatch(by_ref, row, float(t_loss[row.shot_id]), t_start.get(row.shot_id))
            for row, *_ in collected]
    tight = []
    for j, m in enumerate(mism):
        c, k = tr.rms_mismatch(m)
        if np.isfinite(c) and np.isfinite(k) and c <= TIGHT and k <= TIGHT:
            tight.append(j)
    lines.append(f"  effect at 160 ms (case L - K1); {len(tight):,} of {len(collected):,} triplets have the programmed "
                 f"current within {TIGHT:.0%} for both pairs:")
    lines.append(effect_line("plasma current, all triplets", res[("main", "case")]["dc"][i_ip, k160]))
    lines.append(effect_line("tracking error, all triplets", track[("main", "case")]["dc"][0, k160]))
    if len(tight) >= 60:
        sub = [collected[j] for j in tight]
        cl_t = tv.clusters(kept.iloc[tight])
        res_t = one_signal(sub, cl_t, transform=lambda c, k: (c[:, i_ip], k[:, i_ip]))
        lines.append(effect_line(f"plasma current, within {TIGHT:.0%}", res_t[("main", "case")]["dc"][0, k160]))
        lines.append(describe(res_t, f"plasma-current map on the {len(tight):,} triplets within {TIGHT:.0%}"))
    else:
        lines.append(f"  within {TIGHT:.0%}: {len(tight)} triplets, too few for a map")

    # 5. effect sizes of interpreted departures across sets
    interp = table[table["interpreted"].astype(bool)]
    a = (kept["shot_id"] - kept["k1"]).to_numpy()
    b = (kept["k1"] - kept["k2"]).to_numpy()
    by_nbi = td.by_shot(windows[["shot_id", "t_end", "pnbi_mean"]], signals=["pnbi"])
    nbi = [tm.ref_mismatch(by_nbi, row, float(t_loss[row.shot_id]), t_start.get(row.shot_id))
           for row, *_ in collected]
    near = tr.gap_groups(kept)
    sets = {"primary": np.arange(len(collected)), "gap-matched": np.where((a <= 2 * b) & (b <= 2 * a))[0],
            "beam-matched": tr.beam_matched(nbi), "near gaps": np.where(near)[0], "far gaps": np.where(~near)[0]}
    lines += ["", "5. Effect sizes of the interpreted departures at their primary lead (case L - K1), by set; a smaller "
              "median with overlapping intervals points to less power, a median near zero to a smaller effect:"]
    for r in interp.itertuples():
        i, k = names.index(r.signal), tv.MAIN_LEADS.index(int(r.departure_ms))
        lines.append(f"  {r.signal} at {r.departure_ms:.0f} ms:")
        for label, idx in sets.items():
            if len(idx) < 60:
                lines.append(f"    {label:<34} {len(idx)} triplets, too few")
                continue
            sub = [collected[j] for j in idx]
            dc = tv.cluster_values(tv.cells(sub, tv.MAIN_LEADS, len(names))[0][i:i + 1, k:k + 1],
                                   tv.clusters(kept.iloc[idx]))[0, 0]
            lines.append(effect_line(label, dc))

    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc ({i // 3400 + 1})\n\n" + out[i:i + 3400])


def spearman_interval(x, y, n_boot=N_BOOT, seed=42):
    """(rho, 2.5%, 97.5%, n) of the rank correlation of paired cluster values, resampling clusters."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < tv.MIN_CLUSTERS:
        return np.nan, np.nan, np.nan, len(x)
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    draws = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return rho, float(lo), float(hi), len(x)


def case_skew(res, i):
    """Skewness of signal i's CASE cluster values over the main leads, standardised per lead as for the placebo."""
    return tv.placebo_skew({("main", "placebo"): res[("main", "case")]}, i)


QUANTILES = (10, 25, 50, 75, 90)


def beam_checks():
    """POST HOC, second set (after the outside review of the first post-hoc output; labelled, changes no class):
    (a) across clusters at 160 ms, the rank correlation of the plasma-current tracking-error difference (L - K1) with
    the beam-power and the solenoid-current differences at the same lead, and with the whole-time beam difference;
    (b) the plasma-current effect at 160 ms outside the beam-matched set (the complement); (c) quantiles of the
    beam-power cluster differences per lead, case and placebo, and the share of clusters above the detectable size;
    (d) skewness of the case cluster values per signal beside the placebo's (the label uses the placebo only)."""
    from scripts import saddle_correction as sc, twin_balance as tb, twin_matching as tm, twin_robustness as tr, v3_runs
    from src import extras
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref, i_nbi, i_sol = (names.index(n) for n in ("ip_abs", "ref", "pnbi", "sol"))
    collected, kept, _, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    windows = windows[windows["shot_id"].isin(members)]
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    res = tv.analyse(collected, cluster, len(names), n_boot=0)
    crit = res[("main", "case")]["crit"]
    k160 = tv.MAIN_LEADS.index(160)
    dc = res[("main", "case")]["dc"]
    track = dc[i_ip, k160] - dc[i_ref, k160]  # cluster means are linear, so this is the tracking-error difference
    lines = ["Twin divergence, POST HOC 2 (after the outside review of the first post-hoc output; changes no class; "
             "exploratory).", "", "(a) Rank correlation across clusters at 160 ms (case L - K1; cluster bootstrap):"]
    whole = pd.DataFrame(tb.beam_rows(kept, windows[["shot_id", "t_end", "pnbi_mean"]], t_loss, cluster=cluster))
    whole = whole[whole["arm"] == "case L-K1"]
    beam_whole = (whole["ma"] - whole["mb"]).groupby(whole["cluster"]).mean().reindex(range(dc.shape[-1]))
    for label, other in (("beam-power difference at 160 ms", dc[i_nbi, k160]),
                         ("solenoid-current difference at 160 ms", dc[i_sol, k160]),
                         ("beam-power difference over the whole common time", beam_whole.to_numpy())):
        rho, lo, hi, n = spearman_interval(track, other)
        lines.append(f"  tracking error vs {label}: rho {rho:+.3f} ({lo:+.3f} to {hi:+.3f}); {n:,} clusters")
    rho, lo, hi, n = spearman_interval(dc[i_nbi, k160], dc[i_sol, k160])
    lines.append(f"  beam power vs solenoid current at 160 ms: rho {rho:+.3f} ({lo:+.3f} to {hi:+.3f}); {n:,} clusters")
    by_nbi = td.by_shot(windows[["shot_id", "t_end", "pnbi_mean"]], signals=["pnbi"])
    nbi = [tm.ref_mismatch(by_nbi, row, float(t_loss[row.shot_id]), v3_runs.flat_top_start(load(row.shot_id)))
           for row, *_ in collected]
    ib = tr.beam_matched(nbi)
    rest = np.setdiff1d(np.arange(len(collected)), ib)
    lines += ["", "(b) Plasma current at 160 ms by beam stratum (case L - K1):"]
    for label, idx in (("beam-matched", ib), ("outside the beam-matched set", rest)):
        sub = [collected[j] for j in idx]
        v = tv.cluster_values(tv.cells(sub, tv.MAIN_LEADS, len(names))[0][i_ip:i_ip + 1, k160:k160 + 1],
                              tv.clusters(kept.iloc[idx]))[0, 0]
        lines.append(effect_line(f"{label} ({len(idx):,} triplets)", v, " A"))
    lines += ["", "(c) Beam-power cluster differences (W): quantiles " + "/".join(f"{q}%" for q in QUANTILES)
              + "; share of clusters above the 50% detectable size (placebo scale) at that lead:"]
    size = detectable(res[("main", "placebo")]["dc"], crit)
    for h in SHOW_LEADS:
        k = tv.MAIN_LEADS.index(h)
        for arm in ("case", "placebo"):
            x = res[("main", arm)]["dc"][i_nbi, k]
            x = x[np.isfinite(x)]
            q = np.percentile(x, QUANTILES) if len(x) else [np.nan] * 5
            share = float((x > size[i_nbi, k]).mean()) if len(x) else np.nan
            lines.append(f"  {h:>3} ms {arm:<8} " + " / ".join(f"{v:+.3g}" for v in q)
                         + f"; above {size[i_nbi, k]:.3g}: {share:.1%} ({len(x):,} clusters)")
    lines += ["", "(d) Skewness of the cluster values over the main leads (the low-power label uses the placebo):"]
    for i, name in enumerate(names):
        lines.append(f"  {name:<9} placebo {tv.placebo_skew(res, i):+.2f}; case {case_skew(res, i):+.2f}")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc2.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 2 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


def correlation_lines(res, names, k):
    """Rank correlations of the tracking-error difference with the beam-power and solenoid-current differences, and of
    beam power with solenoid current, at lead index k, for the case and the placebo."""
    i_ip, i_ref, i_nbi, i_sol = (names.index(n) for n in ("ip_abs", "ref", "pnbi", "sol"))
    lines = []
    for arm in ("case", "placebo"):
        dc = res[("main", arm)]["dc"]
        track = dc[i_ip, k] - dc[i_ref, k]
        for label, x, y in (("tracking error vs beam power", track, dc[i_nbi, k]),
                            ("tracking error vs solenoid current", track, dc[i_sol, k]),
                            ("beam power vs solenoid current", dc[i_nbi, k], dc[i_sol, k])):
            rho, lo, hi, n = spearman_interval(x, y)
            lines.append(f"  {arm:<8} {label:<36} rho {rho:+.3f} ({lo:+.3f} to {hi:+.3f}); {n:,} clusters")
    return lines


def beam_placebo(leads=(10, 50, 100, 160, 200)):
    """POST HOC 4: the correlations of POST HOC 2 (a) for the placebo K1 - K2 beside the case, per lead. If kept pairs
    show the same association, it is a property of repeat discharges, not of the loss."""
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    collected, kept, _, _ = tv.mast_inputs()
    res = tv.analyse(collected, tv.clusters(kept), len(names), n_flips=100, n_boot=0)
    lines = ["Twin divergence, POST HOC 4: rank correlations across clusters, case L - K1 against placebo K1 - K2 "
             "(cluster bootstrap 2,000).", ""]
    for h in leads:
        lines.append(f"{h} ms:")
        lines += correlation_lines(res, names, tv.MAIN_LEADS.index(h))
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc4.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 4 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


def mean_interval(x, n_boot=N_BOOT, seed=42):
    """(mean, 2.5%, 97.5%, n) of cluster values x, resampling clusters."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, len(x)
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), len(x)


def ref_check(leads=(10, 50, 100, 160, 200)):
    """POST HOC, third item (outside review): the programmed-current difference itself, L - K1 and K1 - K2, per
    lead: mean and median cluster difference with cluster-bootstrap intervals, and the share of clusters with an
    exact zero; beside it the plasma current and the tracking error, so the reader sees how much of the plasma-current
    difference the programme can carry."""
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref = names.index("ip_abs"), names.index("ref")
    collected, kept, _, _ = tv.mast_inputs()
    cluster = tv.clusters(kept)
    res = tv.analyse(collected, cluster, len(names), n_flips=100, n_boot=0)
    lines = ["Twin divergence, POST HOC 3: programmed-current difference per lead (A; cluster bootstrap 2,000).", ""]
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        for arm in ("case", "placebo"):
            dc = res[("main", arm)]["dc"]
            ref = dc[i_ref, k]
            m, lo, hi, n = mean_interval(ref)
            md, mlo, mhi, _ = median_interval(ref)
            zero = float((ref[np.isfinite(ref)] == 0).mean())
            ip, iplo, iphi, _ = mean_interval(dc[i_ip, k])
            lines.append(f"    {arm:<8} programmed: mean {m:+.1f} ({lo:+.1f} to {hi:+.1f}), median {md:+.1f} ({mlo:+.1f} to "
                         f"{mhi:+.1f}), exactly zero in {zero:.0%} of {n:,} clusters; plasma current mean {ip:+.1f} "
                         f"({iplo:+.1f} to {iphi:+.1f})")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc3.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    notify.send("Twin divergence, post hoc 3\n\n" + out[:3800])


def split_by_zero(ref, ip):
    """Plasma-current cluster values split by whether the programmed-current cluster difference is exactly zero:
    {"zero": values, "non-zero": values}, finite pairs only."""
    ref, ip = np.asarray(ref, dtype=float), np.asarray(ip, dtype=float)
    ok = np.isfinite(ref) & np.isfinite(ip)
    return {"zero": ip[ok & (ref == 0)], "non-zero": ip[ok & (ref != 0)]}


def zero_programme(leads=(10, 50, 100, 160, 200)):
    """POST HOC 5 (after POST HOC 3): the plasma-current difference only in clusters whose programmed-current
    difference is exactly zero at the lead, against the other clusters, for the case and the placebo. The programme is
    set before the shot, so this split does not condition on the outcome. If the case difference stays in the
    exactly-matched clusters, a programme residual cannot carry it."""
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref = names.index("ip_abs"), names.index("ref")
    collected, kept, _, _ = tv.mast_inputs()
    res = tv.analyse(collected, tv.clusters(kept), len(names), n_flips=100, n_boot=0)
    lines = ["Twin divergence, POST HOC 5: plasma-current difference (A) in clusters with an exactly zero "
             "programmed-current difference against the rest (median and mean; cluster bootstrap 2,000).", ""]
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        for arm in ("case", "placebo"):
            dc = res[("main", arm)]["dc"]
            for part, v in split_by_zero(dc[i_ref, k], dc[i_ip, k]).items():
                md, mlo, mhi, n = median_interval(v)
                m, lo, hi, _ = mean_interval(v)
                lines.append(f"    {arm:<8} {part:<8} median {md:+.1f} ({mlo:+.1f} to {mhi:+.1f}), mean {m:+.1f} "
                             f"({lo:+.1f} to {hi:+.1f}); {n:,} clusters")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc5.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    notify.send("Twin divergence, post hoc 5\n\n" + out[:3800])


def strict_zero(diff_row, cluster, n_clusters):
    """Per cluster, for one cell's triplet differences: (present, all_zero). present: at least one finite triplet;
    all_zero: present and every finite triplet difference is exactly zero."""
    ok = np.isfinite(diff_row)
    count = np.bincount(cluster[ok], minlength=n_clusters)
    nonzero = np.bincount(cluster[ok & (diff_row != 0)], minlength=n_clusters)
    present = count > 0
    return present, present & (nonzero == 0)


def paired_mean_diff(a, b, n_boot=N_BOOT, seed=42):
    """(mean a - mean b, 2.5%, 97.5%) over clusters, resampling the same clusters for both (a and b are values of
    the same clusters, NaN where absent)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # a resample may hold no cluster of one kind
        draws = np.nanmean(a[idx], axis=1) - np.nanmean(b[idx], axis=1)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(np.nanmean(a) - np.nanmean(b)), float(lo), float(hi)


def sign_share(x):
    """(share of non-zero clusters above zero, exact 95% interval low, high, two-sided p, n non-zero)."""
    from scipy.stats import binomtest
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x != 0)]
    if not len(x):
        return np.nan, np.nan, np.nan, np.nan, 0
    k = int((x > 0).sum())
    test = binomtest(k, len(x))
    ci = test.proportion_ci(method="exact")
    return k / len(x), float(ci.low), float(ci.high), float(test.pvalue), len(x)


def within_rank_corr(x, y, group):
    """Rank correlation pooled within groups: ranks taken within each group as percentiles and centred on the
    group's mean, then correlated (Pearson). Groups with fewer than 3 finite pairs are left out."""
    x, y, group = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(group)
    rx, ry = [], []
    for g in pd.unique(group):
        ok = (group == g) & np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        for v, out in ((x[ok], rx), (y[ok], ry)):
            r = pd.Series(v).rank().to_numpy() / ok.sum()
            out.append(r - r.mean())
    if not rx:
        return np.nan, 0
    rx, ry = np.concatenate(rx), np.concatenate(ry)
    return float(np.corrcoef(rx, ry)[0, 1]), len(rx)


TAIL_SIZE = 5000.0  # A: stated size for the share of clusters beyond it (about 0.7% of a 700 kA peak)


def tail_checks(leads=(10, 50, 100, 160, 200)):
    """POST HOC 6 (after the outside review of post hoc 3-5; changes no class; exploratory):
    (a) mean programmed-current residual, tracking error and measured plasma current, case and placebo and case minus
        placebo (paired cluster bootstrap): means are additive, medians are not;
    (b) exact sign test on the plasma-current cells: share of clusters with L above K1 (K1 above K2), exact interval;
    (c) quantiles of the plasma-current cluster difference and the share of clusters beyond +-TAIL_SIZE;
    (d) post hoc 5 with a strict definition: a cluster is programme-zero only if every triplet is exactly zero;
    (e) the tracking-error vs beam-power rank correlation at 160 ms per campaign and pooled within campaign, case and
        placebo, with the number of clusters that have a beam-power value."""
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref, i_nbi = (names.index(n) for n in ("ip_abs", "ref", "pnbi"))
    collected, kept, campaign, _ = tv.mast_inputs()
    cluster = tv.clusters(kept)
    n_cl = int(cluster.max()) + 1
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    arms = {"case": case, "placebo": ctrl}
    dc = {arm: tv.cluster_values(d, cluster) for arm, d in arms.items()}
    lines = ["Twin divergence, POST HOC 6: additive means, sign test, tail and strict programme split (A; cluster "
             "bootstrap 2,000).", "", "(a) Means: case L-K1, placebo K1-K2, case minus placebo (paired):"]
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        for label, f in (("programmed residual", lambda d: d[i_ref, k]),
                         ("tracking error", lambda d: d[i_ip, k] - d[i_ref, k]),
                         ("measured current", lambda d: d[i_ip, k])):
            a, b = f(dc["case"]), f(dc["placebo"])
            ma, alo, ahi, na = mean_interval(a)
            mb, blo, bhi, _ = mean_interval(b)
            dd, dlo, dhi = paired_mean_diff(a, b)
            lines.append(f"    {label:<20} case {ma:+.0f} ({alo:+.0f} to {ahi:+.0f}); placebo {mb:+.0f} ({blo:+.0f} to "
                         f"{bhi:+.0f}); difference {dd:+.0f} ({dlo:+.0f} to {dhi:+.0f}); {na:,} clusters")
    lines += ["", "(b) Exact sign test, plasma current: share of non-zero clusters with the later shot above:"]
    for h in SHOW_LEADS:
        k = tv.MAIN_LEADS.index(h)
        for arm in arms:
            sh, lo, hi, p, n = sign_share(dc[arm][i_ip, k])
            lines.append(f"  {h:>3} ms {arm:<8} {sh:.3f} ({lo:.3f} to {hi:.3f}); p {p:.2g}; {n:,} clusters")
    lines += ["", "(c) Plasma-current cluster differences (A): quantiles " + "/".join(f"{q}%" for q in QUANTILES)
              + f"; share above +{TAIL_SIZE:.0f} and below -{TAIL_SIZE:.0f}:"]
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        for arm in arms:
            x = dc[arm][i_ip, k]
            x = x[np.isfinite(x)]
            q = np.percentile(x, QUANTILES)
            lines.append(f"  {h:>3} ms {arm:<8} " + " / ".join(f"{v:+.0f}" for v in q)
                         + f"; above {(x > TAIL_SIZE).mean():.1%}, below {(x < -TAIL_SIZE).mean():.1%} "
                         f"({len(x):,} clusters)")
    lines += ["", "(d) Plasma current by programme split, strict (every triplet of the cluster exactly zero at the lead):"]
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        for arm, d in arms.items():
            present, zero = strict_zero(d[i_ref, k], cluster, n_cl)
            loose = present & (dc[arm][i_ref, k] == 0)
            ip = dc[arm][i_ip, k]
            for part, sel in (("zero", zero), ("non-zero", present & ~zero)):
                md, mlo, mhi, n = median_interval(ip[sel])
                m, lo, hi, _ = mean_interval(ip[sel])
                lines.append(f"    {arm:<8} {part:<8} median {md:+.0f} ({mlo:+.0f} to {mhi:+.0f}), mean {m:+.0f} "
                             f"({lo:+.0f} to {hi:+.0f}); {n:,} clusters")
            lines.append(f"    {arm:<8} clusters zero by the cluster mean but not strictly: {int((loose & ~zero).sum())}")
    k = tv.MAIN_LEADS.index(160)
    camp = pd.Series([campaign.get(int(s), "Unknown") for s in kept["shot_id"]]).groupby(cluster).agg(
        lambda c: c.mode().iloc[0]).reindex(range(n_cl)).to_numpy()
    lines += ["", "(e) Tracking error vs beam power at 160 ms, by campaign (rank correlation; clusters with both values):"]
    for arm in arms:
        track = dc[arm][i_ip, k] - dc[arm][i_ref, k]
        beam = dc[arm][i_nbi, k]
        has_ip, has_beam = np.isfinite(track), np.isfinite(beam)
        lines.append(f"  {arm}: {int(has_ip.sum()):,} clusters with a plasma-current value, {int((has_ip & has_beam).sum()):,}"
                     f" also with a beam-power value")
        for c in sorted(pd.unique(camp[has_ip & has_beam]), key=str):
            sel = camp == c
            rho, lo, hi, n = spearman_interval(track[sel], beam[sel])
            lines.append(f"    {str(c):<8} rho {rho:+.3f} ({lo:+.3f} to {hi:+.3f}); {n:,} clusters")
        rho, n = within_rank_corr(track, beam, camp)
        rng = np.random.default_rng(42)
        draws = [within_rank_corr(track[i], beam[i], camp[i])[0]
                 for i in (rng.integers(0, n_cl, n_cl) for _ in range(N_BOOT))]
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        lines.append(f"    pooled within campaign: rho {rho:+.3f} ({lo:+.3f} to {hi:+.3f}); {n:,} clusters")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc6.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 6 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


def map_extremes(collected, cluster, n_signals, mask=None):
    """Main-lead map for case and placebo: {arm: (own critical |T|, largest |T|, (signal index, lead index), global p)}
    with the global p the share of sign-flip draws whose maximum |T| is at least the observed maximum (same draws as
    the map: N_FLIPS, SEED)."""
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, n_signals)
    if mask is not None:
        case = np.where(mask[("main", "case")], case, np.nan)
        ctrl = np.where(mask[("main", "placebo")], ctrl, np.nan)
    out = {}
    for arm, diff in (("case", case), ("placebo", ctrl)):
        dc = tv.cluster_values(diff, cluster)
        t = np.abs(tv.tstat(dc))
        null = tv.max_t_null(dc, tv.N_FLIPS, tv.SEED)
        top = float(np.nanmax(t))
        cell = np.unravel_index(int(np.nanargmax(t)), t.shape)
        out[arm] = (float(np.quantile(null, 1 - tv.ALPHA)), top, cell, float((null >= top).mean()))
    return out


def stratum_contrast(track_c, track_p, beam_c, beam_p, n_strata=3, n_boot=N_BOOT, seed=42):
    """Case against placebo tracking error within strata of the beam-power difference (strata from the pooled
    quantiles of both arms). [(stratum label, n case, n placebo, case median, placebo median, median difference with
    2.5-97.5%, mean difference with 2.5-97.5%)]; the bootstrap resamples clusters, the same for both arms."""
    beam_all = np.r_[beam_c[np.isfinite(beam_c)], beam_p[np.isfinite(beam_p)]]
    edges = np.quantile(beam_all, np.linspace(0, 1, n_strata + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    rng = np.random.default_rng(seed)
    takes = [rng.integers(0, len(track_c), len(track_c)) for _ in range(n_boot)]
    rows = []
    for k in range(n_strata):
        lo_e, hi_e = edges[k], edges[k + 1]

        def pick(track, beam):
            sel = np.isfinite(track) & np.isfinite(beam) & (beam >= lo_e) & (beam < hi_e)
            return np.where(sel, track, np.nan)

        a, b = pick(track_c, beam_c), pick(track_p, beam_p)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dmed = [np.nanmedian(a[t]) - np.nanmedian(b[t]) for t in takes]
            dmean = [np.nanmean(a[t]) - np.nanmean(b[t]) for t in takes]
        label = f"{'-inf' if k == 0 else f'{lo_e:+.3g}'} to {'+inf' if k == n_strata - 1 else f'{hi_e:+.3g}'} W"
        rows.append((label, int(np.isfinite(a).sum()), int(np.isfinite(b).sum()), float(np.nanmedian(a)),
                     float(np.nanmedian(b)), float(np.nanmedian(a) - np.nanmedian(b)),
                     *np.nanpercentile(dmed, [2.5, 97.5]), float(np.nanmean(a) - np.nanmean(b)),
                     *np.nanpercentile(dmean, [2.5, 97.5])))
    return rows


def closeness_checks(strata_leads=(100, 160)):
    """POST HOC 7 (after the outside review of post hoc 6 and Figure 1; changes no class; exploratory):
    (a) for the primary, cell-matched, gap-matched and beam-matched maps, case and placebo: own critical |T|, the
        largest |T| and its cell, and the global p (share of sign-flip draws with maximum |T| at least that large);
    (b) the exact sign test at every cell of the plasma-current run (10-160 ms), as the skew rule would have applied
        had the label used the case skewness: pass only if it agrees at every cell;
    (c) case against placebo tracking error within tertiles of the beam-power difference at the lead;
    (d) shot gaps (L - K1, K1 - K2) of triplets in clusters whose programmed-current difference is exactly zero at
        160 ms (strict), against the rest."""
    from scripts import saddle_correction as sc, twin_matching as tm, twin_robustness as tr, v3_runs
    from src import extras
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref, i_nbi = (names.index(n) for n in ("ip_abs", "ref", "pnbi"))
    collected, kept, _, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    windows = windows[windows["shot_id"].isin(members)]
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    lines = ["Twin divergence, POST HOC 7: how close each map came to firing, the sign test on the plasma-current run, "
             "tracking error within beam strata, and gaps of the programme-zero set.", "",
             "(a) Per map: own critical |T|; largest |T| (signal, lead); global p = share of sign-flip draws with max |T| "
             "at least that large:"]
    maps = {"primary": (collected, cluster, None)}
    a = (kept["shot_id"] - kept["k1"]).to_numpy()
    b = (kept["k1"] - kept["k2"]).to_numpy()
    ig = np.where((a <= 2 * b) & (b <= 2 * a))[0]
    maps["gap-matched"] = ([collected[i] for i in ig], tv.clusters(kept.iloc[ig]), None)
    by_ref = td.by_shot(windows[["shot_id", "t_end", "ref_mean"]], signals=["ref"])
    mism = [tm.ref_mismatch(by_ref, row, float(t_loss[row.shot_id]), v3_runs.flat_top_start(load(row.shot_id)))
            for row, *_ in collected]
    case_m, ctrl_m = tm.per_lead(mism, tv.MAIN_LEADS)
    m = tm.mask_for(case_m, ctrl_m, len(names))
    maps["cell-matched"] = (collected, cluster, {("main", "case"): m, ("main", "placebo"): m})
    by_nbi = td.by_shot(windows[["shot_id", "t_end", "pnbi_mean"]], signals=["pnbi"])
    nbi = [tm.ref_mismatch(by_nbi, row, float(t_loss[row.shot_id]), v3_runs.flat_top_start(load(row.shot_id)))
           for row, *_ in collected]
    ib = tr.beam_matched(nbi)
    maps["beam-matched"] = ([collected[i] for i in ib], tv.clusters(kept.iloc[ib]), None)
    for label, (col, cl, mask) in maps.items():
        ext = map_extremes(col, cl, len(names), mask)
        for arm, (crit, top, (i, k), p) in ext.items():
            lines.append(f"  {label:<13} {arm:<8} critical {crit:.2f}; largest |T| {top:.2f} ({names[i]}, "
                         f"{tv.MAIN_LEADS[k]} ms); global p {p:.3f}")
    dc_c = tv.cluster_values(tv.cells(collected, tv.MAIN_LEADS, len(names))[0], cluster)
    dc_p = tv.cluster_values(tv.cells(collected, tv.MAIN_LEADS, len(names))[1], cluster)
    lines += ["", "(b) Exact sign test at each cell of the plasma-current run (case; two-sided 5%, direction L above K1):"]
    agree = []
    for h in range(10, 161, 10):
        k = tv.MAIN_LEADS.index(h)
        ok = tv.sign_agrees(dc_c[i_ip, k], 1)
        sh, lo, hi, p, n = sign_share(dc_c[i_ip, k])
        agree.append(ok)
        lines.append(f"  {h:>3} ms share {sh:.3f} ({lo:.3f} to {hi:.3f}); p {p:.2g}; {n:,} clusters -> "
                     f"{'agrees' if ok else 'does not agree'}")
    lines.append(f"  run 10-160 ms: {'PASS (agrees at every cell)' if all(agree) else 'FAIL'}")
    lines += ["", "(c) Tracking error (A), case against placebo, within tertiles of the beam-power difference at the "
              "lead (pooled tertiles; cluster bootstrap):"]
    for h in strata_leads:
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        rows = stratum_contrast(dc_c[i_ip, k] - dc_c[i_ref, k], dc_p[i_ip, k] - dc_p[i_ref, k],
                                dc_c[i_nbi, k], dc_p[i_nbi, k])
        for lab, nc, npl, mc, mp, dmed, mlo, mhi, dmean, alo, ahi in rows:
            lines.append(f"    beam difference {lab}: case median {mc:+.0f} ({nc:,}), placebo {mp:+.0f} ({npl:,}); "
                         f"median difference {dmed:+.0f} ({mlo:+.0f} to {mhi:+.0f}); mean difference {dmean:+.0f} "
                         f"({alo:+.0f} to {ahi:+.0f})")
    k = tv.MAIN_LEADS.index(160)
    case_t = tv.cells(collected, tv.MAIN_LEADS, len(names))[0]
    _, zero = strict_zero(case_t[i_ref, k], cluster, int(cluster.max()) + 1)
    in_zero = zero[cluster] & np.isfinite(case_t[i_ref, k])
    has = np.isfinite(case_t[i_ref, k])
    lines += ["", "(d) Shot gaps at 160 ms (triplets with a value), programme-zero clusters (strict) against the rest; "
              "quartiles 25/50/75%:"]
    for label, sel in (("programme-zero", in_zero), ("the rest", has & ~in_zero)):
        qa, qb = np.percentile(a[sel], [25, 50, 75]), np.percentile(b[sel], [25, 50, 75])
        lines.append(f"  {label:<15} L-K1 {qa[1]:.0f} ({qa[0]:.0f}-{qa[2]:.0f}); K1-K2 {qb[1]:.0f} ({qb[0]:.0f}-"
                     f"{qb[2]:.0f}); L-K1 of 1 shot {np.mean(a[sel] == 1):.0%}; {int(sel.sum()):,} triplets")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc7.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 7 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


SHIFT_Q = (5, 10, 25, 50, 75, 90, 95)
BEAM_OFF_W = 1e5  # a window mean below 0.1 MW counts as no beam
FLAG_WORDS = ("deliberate", "intentional", "vde", "test", "perturb", "kick", "ramp", "trip", "fault")


def shift_function(a, b, qs=SHIFT_Q, n_boot=N_BOOT, seed=42):
    """Quantiles of case values a and placebo values b (same clusters, NaN where absent) and their difference with a
    paired cluster bootstrap: [(q, case, placebo, difference, 2.5%, 97.5%)]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        t = rng.integers(0, len(a), len(a))
        draws.append(np.nanpercentile(a[t], qs) - np.nanpercentile(b[t], qs))
    lo, hi = np.nanpercentile(np.array(draws), [2.5, 97.5], axis=0)
    qa, qb = np.nanpercentile(a, qs), np.nanpercentile(b, qs)
    return [(q, float(x), float(y), float(x - y), float(l), float(h)) for q, x, y, l, h in zip(qs, qa, qb, lo, hi)]


def kelly(x):
    """Kelly's skewness (q90 + q10 - 2 q50) / (q90 - q10)."""
    x = np.asarray(x, dtype=float)
    q10, q50, q90 = np.nanpercentile(x, [10, 50, 90])
    return float((q90 + q10 - 2 * q50) / (q90 - q10)) if q90 > q10 else np.nan


def kelly_interval(x, n_boot=N_BOOT, seed=42):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    draws = [kelly(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return kelly(x), float(lo), float(hi)


def beam_state(p_a, p_b, off=BEAM_OFF_W):
    """Category of a pair of beam powers (W): 'both off', 'both on', 'later on, earlier off', 'later off, earlier on',
    or 'missing'."""
    if not (np.isfinite(p_a) and np.isfinite(p_b)):
        return "missing"
    on_a, on_b = p_a >= off, p_b >= off
    if on_a and on_b:
        return "both on"
    if not on_a and not on_b:
        return "both off"
    return "later on, earlier off" if on_a else "later off, earlier on"


def value_at(by, shot, t_end, k):
    """Window mean of column k for shot at window end t_end (s), NaN if absent."""
    if shot not in by:
        return np.nan
    bins, values = by[shot]
    b = int(round(t_end / td.STRIDE_S))
    i = np.searchsorted(bins, b)
    return float(values[i, k]) if i < len(bins) and bins[i] == b else np.nan


def comment_table():
    """shot_id -> post-shot comment, from the cached FAIR-MAST shot table (empty if unavailable)."""
    try:
        from src import data
        table = data.load_shot_table()
        return table.set_index("shot_id")["shot_postshot_comment"].to_dict()
    except Exception as exc:  # noqa: BLE001 - descriptive only
        print("shot comments unavailable:", exc)
        return {}


def referee_checks(shift_leads=(10, 100, 160), n_top=20):
    """POST HOC 8 (after the outside review of post hoc 6; changes no class; exploratory; questions a referee is likely
    to ask about the plasma-current difference):
    (a) shift function: quantiles of the plasma-current cluster difference, case minus placebo, with a paired cluster
        bootstrap band; Kelly skewness of each arm;
    (b) solenoid current: its L - K1 (K1 - K2) difference at the first common window after the flat-top start and at
        160 ms; the difference in its rate of change at 160 ms (windows 160 and 180 ms); the kept shot's own level and
        slope there, so the sign of a difference can be read;
    (c) beam states at 160 ms (on = window mean at least 0.1 MW): counts and the plasma-current difference per state;
    (d) the lost shot's own plasma-current change between the windows at 30 and 10 ms against its kept repeat's;
    (e) the clusters with the largest plasma-current differences at 160 and 10 ms: shots, campaign, values and the
        post-shot comment of the lost shot, to be read by eye."""
    from scripts import saddle_correction as sc
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip, i_ref, i_sol = (names.index(n) for n in ("ip_abs", "ref", "sol"))
    collected, kept, campaign, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    dc = {"case": tv.cluster_values(case, cluster), "placebo": tv.cluster_values(ctrl, cluster)}
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    cols = ["ip_abs", "sol", "pnbi"]
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end"] + [f"{c}_mean" for c in cols]],
                    signals=cols)
    k_ip, k_sol, k_nbi = 0, 1, 2
    lines = ["Twin divergence, POST HOC 8: shift function, solenoid current, beam states, last-window change and the "
             "largest clusters (plasma current in A).", "",
             "(a) Quantiles of the cluster difference, case L-K1 and placebo K1-K2, and case minus placebo (paired "
             "cluster bootstrap):"]
    for h in shift_leads:
        k = tv.MAIN_LEADS.index(h)
        a, b = dc["case"][i_ip, k], dc["placebo"][i_ip, k]
        lines.append(f"  {h} ms:")
        for q, x, y, d, lo, hi in shift_function(a, b):
            lines.append(f"    {q:>2}%: case {x:+.0f}, placebo {y:+.0f}; difference {d:+.0f} ({lo:+.0f} to {hi:+.0f})")
        for arm, v in (("case", a), ("placebo", b)):
            kk, klo, khi = kelly_interval(v)
            q10, q90 = np.nanpercentile(v, [10, 90])
            lines.append(f"    {arm:<8} Kelly skewness {kk:+.3f} ({klo:+.3f} to {khi:+.3f}); 10-90% midpoint "
                         f"{(q10 + q90) / 2:+.0f}; 10-90% range {q90 - q10:.0f}")
    # per-triplet values from the collected series
    start_c, start_p, rate_c, rate_p, k1_level, k1_slope = ([] for _ in range(6))
    states_c, states_p, ip_c, ip_p, own_l, own_k1 = ([] for _ in range(6))
    for (row, lead, c, kd) in collected:
        lead = np.asarray(lead, dtype=float)
        first = int(np.argmax(lead))
        start_c.append(c[first, i_sol])
        start_p.append(kd[first, i_sol])
        tq = float(t_loss[row.shot_id])

        def at(h):
            hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0]
            return hit[-1] if len(hit) else None

        j160, j180, j10, j30 = at(160), at(180), at(10), at(30)
        if j160 is not None and j180 is not None:
            rate_c.append((c[j160, i_sol] - c[j180, i_sol]) / 0.02)
            rate_p.append((kd[j160, i_sol] - kd[j180, i_sol]) / 0.02)
            t160, t180 = tq - lead[j160] / 1000, tq - lead[j180] / 1000
            s160, s180 = value_at(by, row.k1, t160, k_sol), value_at(by, row.k1, t180, k_sol)
            k1_level.append(s160)
            k1_slope.append((s160 - s180) / (t160 - t180))
        else:
            rate_c.append(np.nan), rate_p.append(np.nan), k1_level.append(np.nan), k1_slope.append(np.nan)
        if j160 is not None:
            t160 = tq - lead[j160] / 1000
            pl, p1, p2 = (value_at(by, s, t160, k_nbi) for s in (row.shot_id, row.k1, row.k2))
            states_c.append(beam_state(pl, p1))
            states_p.append(beam_state(p1, p2))
            ip_c.append(c[j160, i_ip])
            ip_p.append(kd[j160, i_ip])
        else:
            states_c.append("missing"), states_p.append("missing"), ip_c.append(np.nan), ip_p.append(np.nan)
        if j10 is not None and j30 is not None:
            t10, t30 = tq - lead[j10] / 1000, tq - lead[j30] / 1000
            own_l.append(value_at(by, row.shot_id, t10, k_ip) - value_at(by, row.shot_id, t30, k_ip))
            own_k1.append(value_at(by, row.k1, t10, k_ip) - value_at(by, row.k1, t30, k_ip))
        else:
            own_l.append(np.nan), own_k1.append(np.nan)
    arr = {k: np.asarray(v, dtype=float) for k, v in (("start_c", start_c), ("start_p", start_p), ("rate_c", rate_c),
           ("rate_p", rate_p), ("k1_level", k1_level), ("k1_slope", k1_slope), ("ip_c", ip_c), ("ip_p", ip_p),
           ("own_l", own_l), ("own_k1", own_k1))}

    def per_cluster(x):
        return tv.cluster_values(x[None, None, :], cluster)[0, 0]

    lines += ["", "(b) Solenoid current (A; A/s), cluster values, median and mean with cluster-bootstrap intervals:"]
    k160 = tv.MAIN_LEADS.index(160)
    for label, key_c, key_p in (("difference at the first common window after the flat-top start", "start_c", "start_p"),
                                ("difference in the rate of change at 160 ms (windows 160 and 180 ms)", "rate_c",
                                 "rate_p")):
        lines.append(f"  {label}:")
        for arm, key in (("case", key_c), ("placebo", key_p)):
            v = per_cluster(arr[key])
            md, mlo, mhi, n = median_interval(v)
            m, lo, hi, _ = mean_interval(v)
            lines.append(f"    {arm:<8} median {md:+.4g} ({mlo:+.4g} to {mhi:+.4g}), mean {m:+.4g} ({lo:+.4g} to "
                         f"{hi:+.4g}); {n:,} clusters")
    lines.append(f"  difference at 160 ms (for comparison): case median {np.nanmedian(dc['case'][i_sol, k160]):+.4g}, "
                 f"placebo {np.nanmedian(dc['placebo'][i_sol, k160]):+.4g}")
    lvl, slp = arr["k1_level"], arr["k1_slope"]
    lines.append(f"  kept shot K1 itself at 160 ms: solenoid current median {np.nanmedian(lvl):+.4g} A (quartiles "
                 f"{np.nanpercentile(lvl, 25):+.4g} to {np.nanpercentile(lvl, 75):+.4g}); slope median "
                 f"{np.nanmedian(slp):+.4g} A/s, negative in {np.nanmean(slp[np.isfinite(slp)] < 0):.0%} of "
                 f"{int(np.isfinite(slp).sum()):,} triplets")
    rho, lo, hi, n = spearman_interval(per_cluster(arr["rate_c"]), dc["case"][names.index("pnbi"), k160])
    lines.append(f"  case: rate-of-change difference vs beam-power difference at 160 ms, rho {rho:+.3f} ({lo:+.3f} to "
                 f"{hi:+.3f}); {n:,} clusters")
    rho, lo, hi, n = spearman_interval(per_cluster(arr["rate_p"]), dc["placebo"][names.index("pnbi"), k160])
    lines.append(f"  placebo: the same, rho {rho:+.3f} ({lo:+.3f} to {hi:+.3f}); {n:,} clusters")
    lines += ["", "(c) Beam states at 160 ms (window mean at least 0.1 MW = on), triplets; plasma-current difference "
              "(triplet level) median and mean:"]
    for arm, states, ip in (("case L vs K1", states_c, arr["ip_c"]), ("placebo K1 vs K2", states_p, arr["ip_p"])):
        st = np.asarray(states)
        lines.append(f"  {arm}:")
        for name in ("both on", "both off", "later on, earlier off", "later off, earlier on", "missing"):
            sel = (st == name) & np.isfinite(ip)
            if (st == name).sum() == 0:
                continue
            md = np.median(ip[sel]) if sel.any() else np.nan
            mn = np.mean(ip[sel]) if sel.any() else np.nan
            lines.append(f"    {name:<22} {int((st == name).sum()):>5,} triplets; plasma current median {md:+.0f}, mean "
                         f"{mn:+.0f}")
    lines += ["", "(d) Own plasma-current change from the window at 30 ms to the window at 10 ms (A), lost shot L "
              "against its kept repeat K1 at the same times:"]
    for label, key in (("lost L", "own_l"), ("kept K1", "own_k1")):
        v = arr[key][np.isfinite(arr[key])]
        lines.append(f"  {label:<8} median {np.median(v):+.0f}; quartiles {np.percentile(v, 25):+.0f} to "
                     f"{np.percentile(v, 75):+.0f}; above +5 kA {np.mean(v > 5000):.1%}, below -5 kA "
                     f"{np.mean(v < -5000):.1%}; {len(v):,} triplets")
    comments = comment_table()
    lines += ["", f"(e) The {n_top} clusters with the largest plasma-current difference (case), by lead; for each, its "
              "triplet with the largest |L - K1|: L, K1, K2, campaign, L - K1 plasma current and programme (kA), beam "
              "L/K1 (MW), loss time (s), flag words and the start of L's post-shot comment:"]
    for h in (160, 10):
        k = tv.MAIN_LEADS.index(h)
        v = dc["case"][i_ip, k]
        top = np.argsort(-np.nan_to_num(np.abs(v), nan=-1))[:n_top]
        lines.append(f"  {h} ms:")
        for cl in top:
            idx = np.where((cluster == cl) & np.isfinite(case[i_ip, k]))[0]
            if not len(idx):
                continue
            j = idx[np.argmax(np.abs(case[i_ip, k, idx]))]
            row, lead, *_ = collected[j]
            lead = np.asarray(lead, dtype=float)
            hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0][-1]
            t = float(t_loss[row.shot_id]) - lead[hit] / 1000
            pl, p1 = value_at(by, row.shot_id, t, k_nbi), value_at(by, row.k1, t, k_nbi)
            text_ = str(comments.get(int(row.shot_id), "") or "")
            flags = ",".join(w for w in FLAG_WORDS if w in text_.lower()) or "-"
            lines.append(f"    cluster {v[cl] / 1e3:+.1f} kA; L {row.shot_id} K1 {row.k1} K2 {row.k2} "
                         f"{campaign.get(int(row.shot_id), '?')}; L-K1 {case[i_ip, k, j] / 1e3:+.1f} kA, programme "
                         f"{case[i_ref, k, j] / 1e3:+.1f} kA; beam {pl / 1e6:.2f}/{p1 / 1e6:.2f} MW; loss "
                         f"{float(t_loss[row.shot_id]):.3f} s; flags {flags}; \"{text_[:90]}\"")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc8.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 8 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


EXPERIMENT_WORDS = ("deliberate", "intentional", "vde", "perturb", "kick")  # fixed before post hoc 8 was read
TECHNICAL_WORDS = ("test", "ramp", "trip", "fault")  # reported only
TRIM = 0.10  # trimmed mean, chosen before the shift function was read
FLAG_TRIGGER = 3  # experiment-flagged among the 20 largest clusters at either lead -> sensitivity map without them


def trimmed_mean(x, cut=TRIM):
    from scipy.stats import trim_mean
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(trim_mean(x, cut)) if len(x) else np.nan


def paired_trimmed(a, b, n_boot=N_BOOT, seed=42):
    """(trimmed mean a, of b, a minus b, 2.5%, 97.5%) with a paired cluster bootstrap."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        t = rng.integers(0, len(a), len(a))
        draws.append(trimmed_mean(a[t]) - trimmed_mean(b[t]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    ta, tb = trimmed_mean(a), trimmed_mean(b)
    return ta, tb, ta - tb, float(lo), float(hi)


def words_in(text, words):
    t = str(text or "").lower()
    return [w for w in words if w in t]


def top_triplets(dc_row, case_row, cluster, n_top=20):
    """Indices of the triplets shown by post hoc 8 (e): for the n_top clusters with the largest |cluster value|, the
    triplet with the largest |L - K1|."""
    top = np.argsort(-np.nan_to_num(np.abs(dc_row), nan=-1))[:n_top]
    out = []
    for cl in top:
        idx = np.where((cluster == cl) & np.isfinite(case_row))[0]
        if len(idx):
            out.append(int(idx[np.argmax(np.abs(case_row[idx]))]))
    return out


def summary_and_flags(leads=(10, 50, 100, 160, 200), thresholds=(0.05e6, 0.1e6, 0.2e6)):
    """POST HOC 9 (rules fixed before post hoc 8 was read; changes no class):
    (a) 10% trimmed mean of the plasma-current cluster difference, case L-K1, placebo K1-K2 and case minus placebo
        (paired cluster bootstrap): the one extra summary, chosen before the shift function was read;
    (b) beam states at 160 ms at three thresholds (0.05, 0.1, 0.2 MW), case and placebo;
    (c) own plasma-current change, window ending 10 ms minus window ending 30 ms before L's loss (positive = rose
        towards the loss), for L, K1 and K2 at the same times;
    (d) post-shot comments: lost shots whose comment has an experiment word (EXPERIMENT_WORDS) or a technical word;
        among the triplets of post hoc 8 (e); if at least FLAG_TRIGGER of the 20 at either lead carry an experiment
        word, the primary map is rerun without every triplet whose L carries one (sensitivity, post hoc)."""
    from scripts import saddle_correction as sc
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip = names.index("ip_abs")
    collected, kept, campaign, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    dc = {"case": tv.cluster_values(case, cluster), "placebo": tv.cluster_values(ctrl, cluster)}
    lines = ["Twin divergence, POST HOC 9: trimmed mean, beam thresholds, own current change and post-shot flags "
             "(rules fixed before post hoc 8 was read; plasma current in A).", "",
             f"(a) {TRIM:.0%} trimmed mean of the cluster difference; case L-K1, placebo K1-K2, case minus placebo "
             "(paired cluster bootstrap):"]
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        ta, tb, d, lo, hi = paired_trimmed(dc["case"][i_ip, k], dc["placebo"][i_ip, k])
        lines.append(f"  {h:>3} ms: case {ta:+.0f}, placebo {tb:+.0f}; difference {d:+.0f} ({lo:+.0f} to {hi:+.0f})")
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "ip_abs_mean", "pnbi_mean"]],
                    signals=["ip_abs", "pnbi"])
    beams, ip_c, ip_p, own = [], [], [], {"L": [], "K1": [], "K2": []}
    for (row, lead, c, kd) in collected:
        lead = np.asarray(lead, dtype=float)
        tq = float(t_loss[row.shot_id])

        def at(h):
            hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0]
            return hit[-1] if len(hit) else None

        j160, j10, j30 = at(160), at(10), at(30)
        if j160 is not None:
            t = tq - lead[j160] / 1000
            beams.append(tuple(value_at(by, s, t, 1) for s in (row.shot_id, row.k1, row.k2)))
            ip_c.append(c[j160, i_ip])
            ip_p.append(kd[j160, i_ip])
        else:
            beams.append((np.nan,) * 3), ip_c.append(np.nan), ip_p.append(np.nan)
        for key, shot in (("L", row.shot_id), ("K1", row.k1), ("K2", row.k2)):
            if j10 is not None and j30 is not None:
                t10, t30 = tq - lead[j10] / 1000, tq - lead[j30] / 1000
                own[key].append(value_at(by, shot, t10, 0) - value_at(by, shot, t30, 0))
            else:
                own[key].append(np.nan)
    ip_c, ip_p = np.asarray(ip_c), np.asarray(ip_p)
    lines += ["", "(b) Beam states at 160 ms by threshold (triplets; plasma-current difference median):"]
    for thr in thresholds:
        lines.append(f"  on = at least {thr / 1e6:.2f} MW:")
        for arm, pairs, ip in (("case L vs K1", [(b[0], b[1]) for b in beams], ip_c),
                               ("placebo K1 vs K2", [(b[1], b[2]) for b in beams], ip_p)):
            st = np.array([beam_state(x, y, thr) for x, y in pairs])
            parts = []
            for name in ("both on", "both off", "later on, earlier off", "later off, earlier on"):
                sel = (st == name) & np.isfinite(ip)
                md = f"{np.median(ip[sel]):+.0f}" if sel.any() else "-"
                parts.append(f"{name} {int((st == name).sum()):,} ({md})")
            lines.append(f"    {arm:<17} " + "; ".join(parts))
    lines += ["", "(c) Own plasma-current change, window ending 10 ms minus window ending 30 ms before L's loss "
              "(positive = rose towards the loss):"]
    for key, v in own.items():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        lines.append(f"  {key:<3} median {np.median(v):+.0f}; quartiles {np.percentile(v, 25):+.0f} to "
                     f"{np.percentile(v, 75):+.0f}; above +5 kA {np.mean(v > 5000):.1%}, below -5 kA "
                     f"{np.mean(v < -5000):.1%}; {len(v):,} triplets")
    comments = comment_table()
    exp = np.array([bool(words_in(comments.get(int(r.shot_id)), EXPERIMENT_WORDS)) for r, *_ in collected])
    tech = np.array([bool(words_in(comments.get(int(r.shot_id)), TECHNICAL_WORDS)) for r, *_ in collected])
    lines += ["", f"(d) Post-shot comments of the lost shots ({len(comments):,} comments available): experiment words "
              f"{', '.join(EXPERIMENT_WORDS)}; technical words {', '.join(TECHNICAL_WORDS)}.",
              f"  all triplets: experiment-flagged {int(exp.sum()):,} of {len(exp):,}; technical-flagged "
              f"{int(tech.sum()):,}"]
    trigger = False
    for h in (160, 10):
        k = tv.MAIN_LEADS.index(h)
        idx = top_triplets(dc["case"][i_ip, k], case[i_ip, k], cluster)
        n_exp = int(exp[idx].sum())
        trigger |= n_exp >= FLAG_TRIGGER
        shots = ", ".join(str(int(collected[j][0].shot_id)) for j in idx)
        lines.append(f"  20 largest at {h} ms: experiment-flagged {n_exp}, technical-flagged {int(tech[idx].sum())}; "
                     f"lost shots {shots}")
    if trigger:
        keep = np.where(~exp)[0]
        sub = [collected[i] for i in keep]
        res = tv.analyse(sub, tv.clusters(kept.iloc[keep]), len(names))
        lines += ["", f"  rule met (at least {FLAG_TRIGGER} experiment-flagged among 20): primary map without the "
                  f"{int(exp.sum()):,} experiment-flagged triplets (sensitivity, post hoc):"]
        lines += tv.map_text("without experiment-flagged", res, tv.verdicts(res, names), names)
    else:
        lines.append(f"  rule not met (fewer than {FLAG_TRIGGER} experiment-flagged among 20 at both leads): "
                     "no sensitivity map")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc9.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 9 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


STATES = ("both on", "both off", "later on, earlier off", "later off, earlier on", "missing")


def weighted_median(x, w):
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return np.nan
    o = np.argsort(x[ok])
    xs, cw = x[ok][o], np.cumsum(w[ok][o])
    return float(xs[np.searchsorted(cw, 0.5 * cw[-1])])


def standardised_median(ip_c, st_c, ip_p, st_p):
    """Median of the case values reweighted to the placebo's state mix (weight of a case triplet in state s:
    share of s among placebo triplets / share among case triplets), and the plain case and placebo medians."""
    ok_c, ok_p = np.isfinite(ip_c), np.isfinite(ip_p)
    w = np.zeros(len(ip_c))
    for s in STATES:
        pc, pp = np.mean(st_c[ok_c] == s), np.mean(st_p[ok_p] == s)
        if pc > 0:
            w[(st_c == s) & ok_c] = pp / pc
    return weighted_median(ip_c, w), float(np.median(ip_c[ok_c])), float(np.median(ip_p[ok_p]))


def cluster_boot(cluster, stat, n_boot=N_BOOT, seed=42):
    """Percentile interval of stat(index array) over a whole-cluster bootstrap of triplet indices."""
    groups = [np.where(cluster == c)[0] for c in np.unique(cluster)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(stat(np.concatenate([groups[i] for i in pick])))
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return lo, hi


def later_on_share(states):
    """Share of beam-discordant triplets in which the later shot has the beam."""
    up, down = np.sum(states == "later on, earlier off"), np.sum(states == "later off, earlier on")
    return up / (up + down) if up + down else np.nan


def kelly_beam_levels(leads=(10, 50, 100, 160, 200, 300), beam_leads=(10, 100, 160), n_top=20):
    """POST HOC 10 (after post hoc 7 and 8 and the outside review of the combined draft were read; changes no class):
    (a) Kelly skewness of the plasma-current cluster difference by lead, case and placebo, and the paired difference;
        sign-test share (later shot higher) case minus placebo (paired cluster bootstrap);
    (b) beam composition at 0.05, 0.1 and 0.2 MW: share of beam-discordant triplets where the later shot has the beam,
        case against placebo (whole-cluster bootstrap);
    (c) the case-minus-placebo plasma-current median (triplet level) before and after reweighting the case to the
        placebo's beam-state mix at 0.1 MW (states: both on, both off, later on, later off, missing), and per state;
    (d) plasma-current levels of L, K1 and K2 for the triplets of post hoc 8 (e): at the lead, the programme of L and
        K1, each shot's highest window mean and its last window end, so it can be read whether L was high or K1 low."""
    from scripts import saddle_correction as sc
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip = names.index("ip_abs")
    collected, kept, campaign, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    dc = {"case": tv.cluster_values(case, cluster), "placebo": tv.cluster_values(ctrl, cluster)}
    lines = ["Twin divergence, POST HOC 10: Kelly skewness by lead, beam composition, beam-standardised medians and "
             "plasma-current levels of the largest clusters (A; after post hoc 7 and 8 were read).", "",
             "(a) Kelly skewness and sign-test share by lead (cluster values; paired cluster bootstrap):"]
    rng_seed = 42
    for h in leads:
        k = tv.MAIN_LEADS.index(h)
        a, b = dc["case"][i_ip, k], dc["placebo"][i_ip, k]
        ka, kalo, kahi = kelly_interval(a)
        kb, kblo, kbhi = kelly_interval(b)
        rng = np.random.default_rng(rng_seed)
        dk, ds = [], []
        for _ in range(N_BOOT):
            t = rng.integers(0, len(a), len(a))
            dk.append(kelly(a[t]) - kelly(b[t]))
            ds.append(sign_share(a[t])[0] - sign_share(b[t])[0])
        dklo, dkhi = np.nanpercentile(dk, [2.5, 97.5])
        dslo, dshi = np.nanpercentile(ds, [2.5, 97.5])
        sa, sb = sign_share(a)[0], sign_share(b)[0]
        lines.append(f"  {h:>3} ms: Kelly case {ka:+.3f} ({kalo:+.3f} to {kahi:+.3f}), placebo {kb:+.3f} ({kblo:+.3f} "
                     f"to {kbhi:+.3f}), difference {ka - kb:+.3f} ({dklo:+.3f} to {dkhi:+.3f}); share case {sa:.3f}, "
                     f"placebo {sb:.3f}, difference {sa - sb:+.3f} ({dslo:+.3f} to {dshi:+.3f})")
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    cols = ["ip_abs", "ref", "pnbi"]
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end"] + [f"{c}_mean" for c in cols]],
                    signals=cols)
    k_ip, k_ref, k_nbi = 0, 1, 2

    def at(lead, h):
        hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0]
        return hit[-1] if len(hit) else None

    lines += ["", "(b) Beam-discordant triplets: share in which the later shot has the beam (case: L on, K1 off; "
              "placebo: K1 on, K2 off); whole-cluster bootstrap:"]
    per_lead = {}
    for h in beam_leads:
        beams, ip_c, ip_p = [], [], []
        for (row, lead, c, kd) in collected:
            lead = np.asarray(lead, dtype=float)
            j = at(lead, h)
            if j is None:
                beams.append((np.nan,) * 3), ip_c.append(np.nan), ip_p.append(np.nan)
                continue
            t = float(t_loss[row.shot_id]) - lead[j] / 1000
            beams.append(tuple(value_at(by, s, t, k_nbi) for s in (row.shot_id, row.k1, row.k2)))
            ip_c.append(c[j, i_ip])
            ip_p.append(kd[j, i_ip])
        per_lead[h] = (beams, np.asarray(ip_c), np.asarray(ip_p))
        for thr in (0.05e6, 0.1e6, 0.2e6):
            st_c = np.array([beam_state(b[0], b[1], thr) for b in beams])
            st_p = np.array([beam_state(b[1], b[2], thr) for b in beams])
            lo, hi = cluster_boot(cluster, lambda i: later_on_share(st_c[i]) - later_on_share(st_p[i]))
            n_c = int(np.isin(st_c, STATES[2:4]).sum())
            n_p = int(np.isin(st_p, STATES[2:4]).sum())
            sc_, sp_ = later_on_share(st_c), later_on_share(st_p)
            lines.append(f"  {h:>3} ms, on = at least {thr / 1e6:.2f} MW: case {sc_:.3f} of {n_c:,}, placebo {sp_:.3f} "
                         f"of {n_p:,}; difference {sc_ - sp_:+.3f} ({lo:+.3f} to {hi:+.3f})")
    lines += ["", "(c) Plasma-current difference (triplet level), case minus placebo median, plain and with the case "
              "reweighted to the placebo's beam-state mix (on = at least 0.1 MW); whole-cluster bootstrap; then per "
              "state:"]
    for h in beam_leads:
        beams, ip_c, ip_p = per_lead[h]
        st_c = np.array([beam_state(b[0], b[1]) for b in beams])
        st_p = np.array([beam_state(b[1], b[2]) for b in beams])

        def stat(i):
            w, mc, mp = standardised_median(ip_c[i], st_c[i], ip_p[i], st_p[i])
            return [mc - mp, w - mp]

        (lo1, lo2), (hi1, hi2) = cluster_boot(cluster, stat)
        w, mc, mp = standardised_median(ip_c, st_c, ip_p, st_p)
        lines.append(f"  {h:>3} ms: plain {mc - mp:+.0f} ({lo1:+.0f} to {hi1:+.0f}); standardised {w - mp:+.0f} "
                     f"({lo2:+.0f} to {hi2:+.0f}) [case {mc:+.0f}, standardised case {w:+.0f}, placebo {mp:+.0f}]")
        for s in STATES:
            def stat_s(i, s=s):
                a, b = ip_c[i][st_c[i] == s], ip_p[i][st_p[i] == s]
                a, b = a[np.isfinite(a)], b[np.isfinite(b)]
                return np.median(a) - np.median(b) if len(a) and len(b) else np.nan
            a = ip_c[(st_c == s) & np.isfinite(ip_c)]
            b = ip_p[(st_p == s) & np.isfinite(ip_p)]
            if not len(a) or not len(b):
                continue
            lo, hi = cluster_boot(cluster, stat_s)
            lines.append(f"      {s:<22} case {np.median(a):+.0f} ({len(a):,}), placebo {np.median(b):+.0f} "
                         f"({len(b):,}); difference {np.median(a) - np.median(b):+.0f} ({lo:+.0f} to {hi:+.0f})")
    lines += ["", "(d) Plasma-current levels (kA) for the triplets of post hoc 8 (e): at the lead, measured L / K1 / K2 "
              "and programme L / K1; highest window mean L / K1 / K2; last window end L / K1 / K2 (s):"]
    for h in (160, 10):
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        for j in top_triplets(dc["case"][i_ip, k], case[i_ip, k], cluster, n_top):
            row, lead, *_ = collected[j]
            lead = np.asarray(lead, dtype=float)
            t = float(t_loss[row.shot_id]) - lead[at(lead, h)] / 1000
            shots = (row.shot_id, row.k1, row.k2)
            ip = [value_at(by, s, t, k_ip) / 1e3 for s in shots]
            ref = [value_at(by, s, t, k_ref) / 1e3 for s in shots[:2]]
            peak = [np.nanmax(by[s][1][:, k_ip]) / 1e3 if s in by else np.nan for s in shots]
            end = [by[s][0][-1] * td.STRIDE_S if s in by else np.nan for s in shots]
            lines.append(f"    L {row.shot_id} (t {t:.3f} s): measured {ip[0]:.0f} / {ip[1]:.0f} / {ip[2]:.0f}; "
                         f"programme {ref[0]:.0f} / {ref[1]:.0f}; highest {peak[0]:.0f} / {peak[1]:.0f} / "
                         f"{peak[2]:.0f}; last window {end[0]:.3f} / {end[1]:.3f} / {end[2]:.3f}")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc10.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 10 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


def draw_shift(rows, path, common=False):
    """rows: {lead: [(q, case, placebo, difference, lo, hi)]} -> small multiples of the shift function (kA); the 5th
    and 95th percentiles are drawn lightly. common=True puts every panel on one y-axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    leads = sorted(rows)
    fig, axes = plt.subplots(1, len(leads), figsize=(2.3 * len(leads), 2.8), sharey=common)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, leads):
        r = np.array([x[:1] + x[3:] for x in rows[h]], dtype=float)
        q, d, lo, hi = r[:, 0], r[:, 1] / 1e3, r[:, 2] / 1e3, r[:, 3] / 1e3
        x = np.arange(len(q))  # quantiles evenly spaced, so labels do not collide
        ax.axhline(0, color="#888888", lw=0.8, zorder=1)
        outer = np.isin(q, (5, 95))
        for sel, colour in ((~outer, "#2a5d8f"), (outer, "#a9bfd6")):
            ax.vlines(x[sel], lo[sel], hi[sel], color=colour, lw=2, zorder=2)
            ax.plot(x[sel], d[sel], "o", ms=5, color=colour, mec="white", mew=1, zorder=3)
        ax.set_title(f"{h} ms before the loss", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(v)}" for v in q], fontsize=7)
        ax.set_xlabel("quantile (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("case minus placebo (kA)", fontsize=8)
    fig.suptitle("Figure S1. Shift function of the plasma-current cluster difference (L-K1 against K1-K2); "
                 "pointwise 95% intervals (paired cluster bootstrap, not simultaneous); 5th and 95th percentiles light; "
                 + ("common scale" if common else "each panel has its own scale"), fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def shift_figure(leads=(10, 50, 100, 160, 200)):
    """Figure S1 (post hoc; draws post hoc 8's shift function at five leads; computes nothing new beyond the two
    extra leads): saves figure_s1_shift.png/pdf and shift_function.csv and sends the figure."""
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip = names.index("ip_abs")
    collected, kept, *_ = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    dc_c, dc_p = tv.cluster_values(case, cluster), tv.cluster_values(ctrl, cluster)
    rows = {h: shift_function(dc_c[i_ip, tv.MAIN_LEADS.index(h)], dc_p[i_ip, tv.MAIN_LEADS.index(h)]) for h in leads}
    pd.DataFrame([(h,) + r for h in leads for r in rows[h]],
                 columns=["lead_ms", "quantile", "case", "placebo", "difference", "lo", "hi"]).to_csv(
        os.path.join(folder, "shift_function.csv"), index=False)
    path = os.path.join(folder, "figure_s1_shift")
    draw_shift(rows, path)
    draw_shift(rows, path + "_common", common=True)
    print("written", path)
    notify.send_file(path + ".png", "Twin divergence, Figure S1 (shift function)")
    notify.send_file(path + "_common.png", "Twin divergence, Figure S1 (common scale)")


def draw_shift_final(frame, path):
    """Submission version of Figure S1, drawn only from the saved shift_function.csv (no recomputation): one panel
    per lead, each on its own scale, no title inside the figure (the caption is in the paper). Quantile, case minus
    placebo (kA) and its pointwise 95% interval; the 5th and 95th percentiles in a lighter colour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    leads = sorted(frame["lead_ms"].unique())[::-1]  # time runs towards the loss, as in Figure 1
    fig, axes = plt.subplots(1, len(leads), figsize=(2.5 * len(leads), 3.0))
    axes = np.atleast_1d(axes)
    for k, (ax, h) in enumerate(zip(axes, leads)):
        r = frame[frame["lead_ms"] == h].sort_values("quantile")
        q = r["quantile"].to_numpy(dtype=float)
        d, lo, hi = (r[c].to_numpy(dtype=float) / 1e3 for c in ("difference", "lo", "hi"))
        x = np.arange(len(q))
        ax.axhline(0, color="#888888", lw=0.8, zorder=1)
        outer = np.isin(q, (5, 95))
        for sel, colour in ((~outer, "#2a5d8f"), (outer, "#a9bfd6")):
            ax.vlines(x[sel], lo[sel], hi[sel], color=colour, lw=2, zorder=2)
            ax.plot(x[sel], d[sel], "o", ms=5, color=colour, mec="white", mew=1, zorder=3)
        ax.set_title(f"({chr(97 + k)}) {int(h)} ms before the loss", fontsize=10, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(v)}" for v in q], fontsize=9)
        ax.set_xlabel("quantile (%)", fontsize=9)
        ax.tick_params(labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("case minus placebo (kA)", fontsize=10)
    fig.tight_layout()
    for ext, dpi in (("png", 600), ("pdf", None)):
        fig.savefig(f"{path}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def figure_s1_final():
    """Figure S1 for submission: redrawn from the saved shift_function.csv (written by --shift-figure); prints the
    table it draws so that it can be checked against Table S4d, and sends the figure."""
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    src = os.path.join(folder, "shift_function.csv")
    frame = pd.read_csv(src)
    path = os.path.join(folder, "figure_s1_final")
    draw_shift_final(frame, path)
    lines = [f"Figure S1 (final drawing) from {src}, modified "
             f"{pd.Timestamp(os.path.getmtime(src), unit='s'):%Y-%m-%d %H:%M:%S} UTC; values in A:"]
    for h, g in frame.groupby("lead_ms"):
        lines.append(f"  {int(h)} ms: " + "; ".join(f"q{int(r.quantile)} {r.difference:+.0f} ({r.lo:+.0f} to {r.hi:+.0f})"
                                                   for r in g.sort_values("quantile").itertuples()))
    out = "\n".join(lines)
    print(out)
    print("written", path + ".png / .pdf")
    notify.send(out[:3500])
    notify.send_file(path + ".png", "Twin divergence, Figure S1 (final drawing)")


KEPT_SHARE = 0.8  # data-quality rule, fixed before use: a kept shot below 80% of its own programme at the lead is out
FOUR = STATES[:4]


def ess(w):
    w = np.asarray(w, dtype=float)
    w = w[w > 0]
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else np.nan


def kept_ok(ip_kept, ref_kept, share=KEPT_SHARE):
    """True unless a kept shot's measured current is below share x |programme| (unknown values keep the cell)."""
    ip_kept, ref_kept = np.asarray(ip_kept, dtype=float), np.abs(np.asarray(ref_kept, dtype=float))
    bad = np.isfinite(ip_kept) & np.isfinite(ref_kept) & (ref_kept > 0) & (ip_kept < share * ref_kept)
    return ~bad.any(axis=0)


def final_checks(beam_leads=(10, 50, 100, 160, 200, 250, 300), n_top=20):
    """POST HOC 11, the last before the analyses are frozen (after the outside review of post hoc 7-8 and v10;
    changes no class):
    (a) data-quality sensitivity, rule fixed before use: drop every cell where K1 or K2 ran below 80% of its own
        programmed current at that lead (the kept shots only; L's deviation is the outcome); rerun the primary map;
    (b) for the triplets of post hoc 8 (e): which of L, K1, K2 has the largest |measured - programmed| at the lead;
    (c) rank correlation of the case and placebo differences across triplets (K1 enters both with opposite signs);
    (d) among beam-discordant triplets, share in which the later shot has the beam, case against placebo, by lead and
        at the first common window, and by campaign at 160 ms (0.1 MW; whole-cluster bootstrap);
    (e) whether the shot without the beam at 160 ms had it earlier in the flat-top (a trip) or never;
    (f) manipulation check: neutron-rate difference in the beam-discordant cells;
    (g) four beam states at 160 ms, case against placebo medians with intervals, for the plasma current, the
        solenoid rate of change and beta_N; effective sample size of the beam-state reweighting of post hoc 10."""
    from scipy.stats import spearmanr
    from scripts import saddle_correction as sc
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    ix = {n: names.index(n) for n in ("ip_abs", "ref", "sol", "betan", "neutrons")}
    collected, kept, campaign, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    cols = ["ip_abs", "ref", "pnbi"]
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end"] + [f"{c}_mean" for c in cols]],
                    signals=cols)

    def at(lead, h):
        hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0]
        return hit[-1] if len(hit) else None

    lines = ["Twin divergence, POST HOC 11 (last before freezing): data-quality sensitivity, outlier roles, arm "
             "correlation, beam composition by lead and campaign, trips, neutron check, four-cell tables.", ""]
    # (a)
    nl = len(tv.MAIN_LEADS)
    keep = np.ones((len(names), nl, len(collected)), dtype=bool)
    dropped = np.zeros(nl, dtype=int)
    for j, (row, lead, *_) in enumerate(collected):
        lead = np.asarray(lead, dtype=float)
        tq = float(t_loss[row.shot_id])
        for i, h in enumerate(tv.MAIN_LEADS):
            jj = at(lead, h)
            if jj is None:
                continue
            t = tq - lead[jj] / 1000
            ip_k = [value_at(by, s, t, 0) for s in (row.k1, row.k2)]
            ref_k = [value_at(by, s, t, 1) for s in (row.k1, row.k2)]
            if not kept_ok(np.array(ip_k)[:, None], np.array(ref_k)[:, None])[0]:
                keep[:, i, j] = False
                dropped[i] += 1
    far = np.ones((len(names), len(tv.FAR_LEADS), len(collected)), dtype=bool)
    mask = {("main", "case"): keep, ("main", "placebo"): keep, ("far", "case"): far, ("far", "placebo"): far}
    res = tv.analyse(collected, cluster, len(names), mask=mask)
    k160 = tv.MAIN_LEADS.index(160)
    md, lo, hi, n = median_interval(res[("main", "case")]["dc"][ix["ip_abs"], k160])
    lines += [f"(a) Kept shot below {KEPT_SHARE:.0%} of its programme: cells dropped at 10 / 160 / 300 ms "
              f"{dropped[0]:,} / {dropped[k160]:,} / {dropped[-1]:,} triplets. Primary map rerun:"]
    lines += tv.map_text("data-quality sensitivity", res, tv.verdicts(res, names), names)
    lines.append(f"  plasma current at 160 ms: median {md:+.0f} A ({lo:+.0f} to {hi:+.0f}); {n:,} clusters")
    # (b)
    dc_case = tv.cluster_values(case, cluster)
    lines += ["", "(b) Largest |measured - programmed| among L, K1, K2 for the triplets of post hoc 8 (e) (kA):"]
    for h in (160, 10):
        k = tv.MAIN_LEADS.index(h)
        roles = {"L": 0, "K1": 0, "K2": 0, "unknown": 0}
        rows_txt = []
        for j in top_triplets(dc_case[ix["ip_abs"], k], case[ix["ip_abs"], k], cluster, n_top):
            row, lead, *_ = collected[j]
            lead = np.asarray(lead, dtype=float)
            t = float(t_loss[row.shot_id]) - lead[at(lead, h)] / 1000
            te = [(value_at(by, s, t, 0) - abs(value_at(by, s, t, 1))) / 1e3 for s in (row.shot_id, row.k1, row.k2)]
            role = ("L", "K1", "K2")[int(np.nanargmax(np.abs(te)))] if np.isfinite(te).any() else "unknown"
            roles[role] += 1
            rows_txt.append(f"{row.shot_id}: {te[0]:+.0f} / {te[1]:+.0f} / {te[2]:+.0f} -> {role}")
        lines.append(f"  {h} ms: largest is L {roles['L']}, K1 {roles['K1']}, K2 {roles['K2']}, unknown "
                     f"{roles['unknown']}")
        lines += ["    " + x for x in rows_txt]
    # (c)
    lines += ["", "(c) Rank correlation of case (L-K1) and placebo (K1-K2) plasma-current differences across "
              "triplets (whole-cluster bootstrap):"]
    for h in (10, 100, 160):
        k = tv.MAIN_LEADS.index(h)
        a, b = case[ix["ip_abs"], k], ctrl[ix["ip_abs"], k]
        ok = np.isfinite(a) & np.isfinite(b)

        def rho(i, a=a, b=b, ok=ok):
            i = i[ok[i]]
            return spearmanr(a[i], b[i])[0] if len(i) > 2 else np.nan
        r_lo, r_hi = cluster_boot(cluster, rho)
        lines.append(f"  {h:>3} ms: rho {spearmanr(a[ok], b[ok])[0]:+.3f} ({r_lo:+.3f} to {r_hi:+.3f}); "
                     f"{int(ok.sum()):,} triplets")
    # beam values per lead
    def beams_at(h):
        out, idx = [], []
        for j, (row, lead, *_) in enumerate(collected):
            lead = np.asarray(lead, dtype=float)
            jj = int(np.argmax(lead)) if h == "first" else at(lead, h)
            if jj is None:
                out.append((np.nan,) * 3)
                idx.append(None)
                continue
            t = float(t_loss[row.shot_id]) - lead[jj] / 1000
            out.append(tuple(value_at(by, s, t, 2) for s in (row.shot_id, row.k1, row.k2)))
            idx.append(jj)
        st_c = np.array([beam_state(b[0], b[1]) for b in out])
        st_p = np.array([beam_state(b[1], b[2]) for b in out])
        return st_c, st_p, idx

    lines += ["", "(d) Beam-discordant triplets, share with the beam in the later shot (0.1 MW):"]
    states = {}
    for h in ("first",) + tuple(beam_leads):
        st_c, st_p, idx = beams_at(h)
        states[h] = (st_c, st_p, idx)
        b_lo, b_hi = cluster_boot(cluster, lambda i: later_on_share(st_c[i]) - later_on_share(st_p[i]))
        n_c, n_p = int(np.isin(st_c, FOUR[2:]).sum()), int(np.isin(st_p, FOUR[2:]).sum())
        label = "first common window" if h == "first" else f"{h} ms"
        lines.append(f"  {label:<19} case {later_on_share(st_c):.3f} of {n_c:,}, placebo {later_on_share(st_p):.3f} of "
                     f"{n_p:,}; difference {later_on_share(st_c) - later_on_share(st_p):+.3f} ({b_lo:+.3f} to "
                     f"{b_hi:+.3f})")
    st_c, st_p, idx160 = states[160]
    camp = np.array([campaign.get(int(r.shot_id), "Unknown") for r, *_ in collected])
    lines.append("  by campaign at 160 ms:")
    for cname in sorted(set(camp)):
        sel = camp == cname
        n_c, n_p = int(np.isin(st_c[sel], FOUR[2:]).sum()), int(np.isin(st_p[sel], FOUR[2:]).sum())
        lines.append(f"    {cname:<8} case {later_on_share(st_c[sel]):.3f} of {n_c:,}, placebo "
                     f"{later_on_share(st_p[sel]):.3f} of {n_p:,}")
    # (e)
    lines += ["", "(e) Beam-discordant at 160 ms: did the shot without the beam have it earlier in the common "
              "flat-top windows (at least 0.1 MW in any window)?"]
    for arm, st, pair in (("case", st_c, (0, 1)), ("placebo", st_p, (1, 2))):
        for name in FOUR[2:]:
            sel = np.where(st == name)[0]
            off_pos = pair[1] if name == "later on, earlier off" else pair[0]
            earlier = 0
            for j in sel:
                row, lead, *_ = collected[j]
                lead = np.asarray(lead, dtype=float)
                tq = float(t_loss[row.shot_id])
                shot = (row.shot_id, row.k1, row.k2)[off_pos]
                vals = [value_at(by, shot, tq - x / 1000, 2) for x in lead if x >= lead[idx160[j]]]
                earlier += int(np.nanmax(vals) >= BEAM_OFF_W) if np.isfinite(vals).any() else 0
            lines.append(f"  {arm:<8} {name:<22} {len(sel):,}; the shot without the beam had it earlier in "
                         f"{earlier:,}")
    # (f), (g)
    sol_rate = np.full((2, len(collected)), np.nan)
    for j, (row, lead, c, kd) in enumerate(collected):
        lead = np.asarray(lead, dtype=float)
        a160, a180 = at(lead, 160), at(lead, 180)
        if a160 is not None and a180 is not None:
            sol_rate[0, j] = (c[a160, ix["sol"]] - c[a180, ix["sol"]]) / 0.02
            sol_rate[1, j] = (kd[a160, ix["sol"]] - kd[a180, ix["sol"]]) / 0.02
    quantities = (("neutron rate (1/s)", case[ix["neutrons"], k160], ctrl[ix["neutrons"], k160]),
                  ("plasma current (A)", case[ix["ip_abs"], k160], ctrl[ix["ip_abs"], k160]),
                  ("solenoid rate (A/s)", sol_rate[0], sol_rate[1]),
                  ("beta_N", case[ix["betan"], k160], ctrl[ix["betan"], k160]))
    lines += ["", "(f, g) Four beam states at 160 ms (0.1 MW): case and placebo medians (triplets with a value), "
              "case minus placebo (whole-cluster bootstrap):"]
    for qname, vc, vp in quantities:
        lines.append(f"  {qname}:")
        for name in FOUR:
            a, b = vc[(st_c == name) & np.isfinite(vc)], vp[(st_p == name) & np.isfinite(vp)]
            if not len(a) or not len(b):
                continue

            def diff(i, name=name, vc=vc, vp=vp):
                x, y = vc[i][(st_c[i] == name)], vp[i][(st_p[i] == name)]
                x, y = x[np.isfinite(x)], y[np.isfinite(y)]
                return np.median(x) - np.median(y) if len(x) and len(y) else np.nan
            d_lo, d_hi = cluster_boot(cluster, diff)
            lines.append(f"    {name:<22} case {np.median(a):+.4g} ({len(a):,}), placebo {np.median(b):+.4g} "
                         f"({len(b):,}); difference {np.median(a) - np.median(b):+.4g} ({d_lo:+.4g} to {d_hi:+.4g})")
    ip_c, ip_p = case[ix["ip_abs"], k160], ctrl[ix["ip_abs"], k160]
    ok_c, ok_p = np.isfinite(ip_c), np.isfinite(ip_p)
    w = np.zeros(len(ip_c))
    for name in STATES:
        pc, pp = np.mean(st_c[ok_c] == name), np.mean(st_p[ok_p] == name)
        if pc > 0:
            w[(st_c == name) & ok_c] = pp / pc
    lines.append(f"  reweighting of post hoc 10 at 160 ms: effective sample size {ess(w):,.0f} of {int(ok_c.sum()):,} "
                 f"case triplets; largest weight {w.max():.2f}")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc11.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 11 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


def kept_low_mask(collected, t_loss, by, share=KEPT_SHARE):
    """(keep (leads, triplets), low role (leads, triplets): '' / 'K1' / 'K2' / 'both') for the data-quality rule of
    post hoc 11; by has columns ip_abs (0) and ref (1)."""
    nl = len(tv.MAIN_LEADS)
    keep = np.ones((nl, len(collected)), dtype=bool)
    role = np.full((nl, len(collected)), "", dtype=object)
    for j, (row, lead, *_) in enumerate(collected):
        lead = np.asarray(lead, dtype=float)
        tq = float(t_loss[row.shot_id])
        for i, h in enumerate(tv.MAIN_LEADS):
            hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0]
            if not len(hit):
                continue
            t = tq - lead[hit[-1]] / 1000
            low = [not bool(kept_ok(np.array([[value_at(by, s, t, 0)]]), np.array([[value_at(by, s, t, 1)]]), share)[0])
                   for s in (row.k1, row.k2)]
            if any(low):
                keep[i, j] = False
                role[i, j] = "both" if all(low) else ("K1" if low[0] else "K2")
    return keep, role


def last_diagnostics(kelly_leads=(10, 50, 100, 160, 200), shift_leads=(10, 100, 160)):
    """POST HOC 12 (after the outside review of post hoc 11; no new rule; changes no class; the map's analyses are
    frozen after this):
    (a) Kelly skewness by lead and the shift function, case and placebo, on the set of post hoc 11's data-quality rule
        (cells where K1 or K2 ran below 80% of its programme removed), next to the full set;
    (b) the removed cells at 10 and 160 ms: which kept shot was low, the low kept shot's last window against L's loss
        time, and its ending group;
    (c) the plasma-current median cluster difference at 160 ms by campaign, case and placebo, and their paired
        difference (cluster bootstrap)."""
    from scripts import saddle_correction as sc, twin_check
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip = names.index("ip_abs")
    collected, kept, campaign, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "ip_abs_mean", "ref_mean"]],
                    signals=["ip_abs", "ref"])
    keep, role = kept_low_mask(collected, t_loss, by)
    full = {"case": tv.cluster_values(case, cluster), "placebo": tv.cluster_values(ctrl, cluster)}
    masked = {"case": tv.cluster_values(np.where(keep[None], case, np.nan), cluster),
              "placebo": tv.cluster_values(np.where(keep[None], ctrl, np.nan), cluster)}
    lines = ["Twin divergence, POST HOC 12 (last; after post hoc 11): the 80%-rule set, the removed cells, and the "
             "plasma current by campaign (A).", "", "(a) Kelly skewness, full set and 80%-rule set (cluster values):"]
    for h in kelly_leads:
        k = tv.MAIN_LEADS.index(h)
        parts = []
        for label, d in (("full", full), ("80% rule", masked)):
            for arm in ("case", "placebo"):
                kk, lo, hi = kelly_interval(d[arm][i_ip, k])
                parts.append(f"{label} {arm} {kk:+.3f} ({lo:+.3f} to {hi:+.3f})")
        lines.append(f"  {h:>3} ms: " + "; ".join(parts))
    lines += ["", "  shift function on the 80%-rule set, case minus placebo (paired cluster bootstrap):"]
    for h in shift_leads:
        k = tv.MAIN_LEADS.index(h)
        lines.append(f"  {h} ms:")
        for q, x, y, d, lo, hi in shift_function(masked["case"][i_ip, k], masked["placebo"][i_ip, k]):
            lines.append(f"    {q:>2}%: case {x:+.0f}, placebo {y:+.0f}; difference {d:+.0f} ({lo:+.0f} to {hi:+.0f})")
    labels = pd.read_csv(td.LABELS_CSV)
    group = twin_check.groups(labels)
    lines += ["", "(b) Removed cells (kept shot below 80% of its programme):"]
    for h in (10, 160):
        i = tv.MAIN_LEADS.index(h)
        sel = np.where(~keep[i])[0]
        roles = pd.Series(role[i, sel]).value_counts().to_dict()
        gaps, ends = [], []
        for j in sel:
            row = collected[j][0]
            shot = row.k1 if role[i, j] in ("K1", "both") else row.k2
            if shot in by:
                gaps.append((by[shot][0][-1] * td.STRIDE_S - float(t_loss[row.shot_id])) * 1000)
            ends.append(group.get(int(shot), "unknown"))
        g = np.asarray(gaps, dtype=float)
        ends = pd.Series(ends).value_counts().to_dict()
        lines.append(f"  {h} ms: {len(sel):,} triplets; low kept shot {roles}; its last window end minus L's loss time "
                     f"median {np.median(g):+.0f} ms (quartiles {np.percentile(g, 25):+.0f} to "
                     f"{np.percentile(g, 75):+.0f}); ended before L's loss {np.mean(g < 0):.0%}; ending groups {ends}")
    k160 = tv.MAIN_LEADS.index(160)
    cl_campaign = {}
    for j, (row, *_) in enumerate(collected):
        cl_campaign.setdefault(cluster[j], campaign.get(int(row.shot_id), "Unknown"))
    camp = np.array([cl_campaign.get(c, "Unknown") for c in range(full["case"].shape[-1])])
    lines += ["", "(c) Plasma-current median cluster difference at 160 ms by campaign (cluster bootstrap):"]
    for cname in sorted(set(camp)):
        sel = camp == cname
        a, b = full["case"][i_ip, k160, sel], full["placebo"][i_ip, k160, sel]
        ma, alo, ahi, n = median_interval(a)
        mb, blo, bhi, _ = median_interval(b)
        _, _, _, d, dlo, dhi = shift_function(a, b, qs=(50,))[0]
        lines.append(f"  {cname:<8} case {ma:+.0f} ({alo:+.0f} to {ahi:+.0f}), placebo {mb:+.0f} ({blo:+.0f} to "
                     f"{bhi:+.0f}); difference {d:+.0f} ({dlo:+.0f} to {dhi:+.0f}); {n:,} clusters")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc12.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc 12 ({i // 3400 + 1})\n\n" + out[i:i + 3400])


PROG_GAP = (0.05, 0.10)  # descriptive thresholds for the programme difference at the lead


def programme_gap(ref_a, ref_b):
    """|ref_a - ref_b| / max(|ref_a|, |ref_b|), NaN if either is unknown or both are zero."""
    a, b = abs(float(ref_a)), abs(float(ref_b))
    if not (np.isfinite(a) and np.isfinite(b)) or max(a, b) <= 0:
        return np.nan
    return abs(a - b) / max(a, b)


def ramp_share(leads=(10, 100, 160, 200)):
    """DESCRIPTIVE OF THE DESIGN (outside review of post hoc 10; no difference of any outcome is computed; changes
    nothing): where the cells at each lead fall. The flat-top start is the first time the programmed current reaches
    90% of its peak (v3_runs.FLAT_TOP_SHARE); cells are at or after L's. For each lead: time since L's flat-top start;
    share of cells where K1 (and K2) is still before its own flat-top start; share where the programmes of L and K1
    (and K1 and K2) differ by more than 5% and 10% at that instant."""
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    collected, kept, _, t_loss = tv.mast_inputs()
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "ref_mean"]], signals=["ref"])
    start = {}
    for shot in members:
        start[int(shot)] = v3_runs.flat_top_start(extras.load_extras(int(shot), allow_download=False))
    lines = ["Twin divergence, RAMP SHARE (descriptive of the design; no outcome computed): where the cells fall. "
             "Flat-top start = programmed current first at 90% of its peak; cells are at or after L's.", ""]
    for h in leads:
        since, k_pre, k2_pre, g1, g2 = [], [], [], [], []
        for row, lead, *_ in collected:
            lead = np.asarray(lead, dtype=float)
            hit = np.where((lead >= h - 1e-6) & (lead < h + tv.STEP_MS - 1e-6))[0]
            if not len(hit):
                continue
            t = float(t_loss[row.shot_id]) - lead[hit[-1]] / 1000
            sl, s1, s2 = (start.get(int(x)) for x in (row.shot_id, row.k1, row.k2))
            since.append((t - sl) * 1000 if sl is not None else np.nan)
            k_pre.append(np.nan if s1 is None else float(t < s1))
            k2_pre.append(np.nan if s2 is None else float(t < s2))
            rl, r1, r2 = (value_at(by, x, t, 0) for x in (row.shot_id, row.k1, row.k2))
            g1.append(programme_gap(rl, r1))
            g2.append(programme_gap(r1, r2))
        since, k_pre, k2_pre, g1, g2 = (np.asarray(x, dtype=float) for x in (since, k_pre, k2_pre, g1, g2))
        q = np.nanpercentile(since, [25, 50, 75]) if np.isfinite(since).any() else [np.nan] * 3
        gaps = "; ".join(f"programmes differ by more than {g:.0%}: L-K1 {np.nanmean(g1 > g):.1%}, K1-K2 "
                         f"{np.nanmean(g2 > g):.1%}" for g in PROG_GAP)
        lines.append(f"  {h:>3} ms: {len(since):,} triplets; time since L's flat-top start median {q[1]:.0f} ms "
                     f"(quartiles {q[0]:.0f}-{q[2]:.0f}); within 50 ms of it {np.nanmean(since < 50):.1%}; K1 before "
                     f"its own flat-top start {np.nanmean(k_pre):.1%}, K2 {np.nanmean(k2_pre):.1%}; {gaps}")
    out = "\n".join(lines)
    with open(os.path.join(folder, "ramp_share.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    notify.send(out[:3900])


def addendum_12(kelly_leads=(10, 50, 100, 160, 200), drop="M7"):
    """POST HOC 12 ADDENDUM (outside review of post hoc 12; written down before it ran; changes no class; nothing
    further after it):
    (a) the paired case-minus-placebo Kelly difference with its paired cluster bootstrap interval on the 80%-rule set
        (post hoc 12 (a) gave each arm only);
    (b) one leave-one-campaign-out line: the plasma-current case-minus-placebo median cluster difference at 160 ms
        without M7 (the largest campaign and the only one whose interval excluded zero), the statistic of post hoc
        12 (c), 2,000 paired cluster draws. Reading fixed before the run: if its interval includes zero it is "not
        resolved without M7" (not "carried by M7"); otherwise "present without M7"."""
    from scripts import saddle_correction as sc
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    names = list(td.SIGNALS)
    i_ip = names.index("ip_abs")
    collected, kept, campaign, t_loss = tv.mast_inputs()
    cluster = tv.clusters(kept)
    case, ctrl = tv.cells(collected, tv.MAIN_LEADS, len(names))
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "ip_abs_mean", "ref_mean"]],
                    signals=["ip_abs", "ref"])
    keep, _ = kept_low_mask(collected, t_loss, by)
    m_case = tv.cluster_values(np.where(keep[None], case, np.nan), cluster)
    m_pl = tv.cluster_values(np.where(keep[None], ctrl, np.nan), cluster)
    lines = ["Twin divergence, POST HOC 12 ADDENDUM (the last; rule written down before the run): the Kelly difference "
             "on the 80%-rule set, and the 160 ms contrast without M7 (A).", "",
             "(a) Kelly skewness on the 80%-rule set, case minus placebo (paired cluster bootstrap):"]
    for h in kelly_leads:
        k = tv.MAIN_LEADS.index(h)
        a, b = m_case[i_ip, k], m_pl[i_ip, k]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        rng = np.random.default_rng(42)
        dk = []
        for _ in range(N_BOOT):
            t = rng.integers(0, len(a), len(a))
            dk.append(kelly(a[t]) - kelly(b[t]))
        lo, hi = np.nanpercentile(dk, [2.5, 97.5])
        lines.append(f"  {h:>3} ms: case {kelly(a):+.3f}, placebo {kelly(b):+.3f}, difference {kelly(a) - kelly(b):+.3f} "
                     f"({lo:+.3f} to {hi:+.3f}); {len(a):,} clusters with both arms")
    full_case, full_pl = tv.cluster_values(case, cluster), tv.cluster_values(ctrl, cluster)
    k160 = tv.MAIN_LEADS.index(160)
    cl_campaign = {}
    for j, (row, *_) in enumerate(collected):
        cl_campaign.setdefault(cluster[j], campaign.get(int(row.shot_id), "Unknown"))
    camp = np.array([cl_campaign.get(c, "Unknown") for c in range(full_case.shape[-1])])
    lines += ["", "(b) Plasma current at 160 ms, case minus placebo median cluster difference:"]
    for label, sel in (("all campaigns", np.ones(len(camp), dtype=bool)), (f"without {drop}", camp != drop)):
        a, b = full_case[i_ip, k160, sel], full_pl[i_ip, k160, sel]
        n = int((np.isfinite(a) & np.isfinite(b)).sum())
        _, x, y, d, lo, hi = shift_function(a, b, qs=(50,))[0]
        reading = "" if label == "all campaigns" else (
            " -> not resolved without " + drop if lo <= 0 <= hi else " -> present without " + drop)
        lines.append(f"  {label}: case {x:+.0f}, placebo {y:+.0f}; difference {d:+.0f} ({lo:+.0f} to {hi:+.0f}); "
                     f"{n:,} clusters{reading}")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc12_addendum.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    notify.send(out[:3900])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--bias-low", action="store_true")
    ap.add_argument("--beam-checks", action="store_true")
    ap.add_argument("--ref-check", action="store_true")
    ap.add_argument("--beam-placebo", action="store_true")
    ap.add_argument("--zero-programme", action="store_true")
    ap.add_argument("--tail", action="store_true")
    ap.add_argument("--closeness", action="store_true")
    ap.add_argument("--referee", action="store_true")
    ap.add_argument("--summary-flags", action="store_true")
    ap.add_argument("--kelly-beam", action="store_true")
    ap.add_argument("--shift-figure", action="store_true")
    ap.add_argument("--figure-s1-final", action="store_true")
    ap.add_argument("--final-checks", action="store_true")
    ap.add_argument("--last-diagnostics", action="store_true")
    ap.add_argument("--ramp-share", action="store_true")
    ap.add_argument("--addendum-12", action="store_true")
    args = ap.parse_args()
    if args.synthetic:
        print("\n".join(synthetic_check()))
    elif args.bias_low:
        bias_low()
    elif args.beam_checks:
        beam_checks()
    elif args.ref_check:
        ref_check()
    elif args.beam_placebo:
        beam_placebo()
    elif args.zero_programme:
        zero_programme()
    elif args.tail:
        tail_checks()
    elif args.closeness:
        closeness_checks()
    elif args.referee:
        referee_checks()
    elif args.summary_flags:
        summary_and_flags()
    elif args.kelly_beam:
        kelly_beam_levels()
    elif args.shift_figure:
        shift_figure()
    elif args.figure_s1_final:
        figure_s1_final()
    elif args.final_checks:
        final_checks()
    elif args.ramp_share:
        ramp_share()
    elif args.addendum_12:
        addendum_12()
    elif args.last_diagnostics:
        last_diagnostics()
    else:
        main()
