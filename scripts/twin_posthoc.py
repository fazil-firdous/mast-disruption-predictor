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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--bias-low", action="store_true")
    args = ap.parse_args()
    if args.synthetic:
        print("\n".join(synthetic_check()))
    elif args.bias_low:
        bias_low()
    else:
        main()
