"""Twin divergence, POST HOC (written after the primary MAST map was seen; changes no class; NOTES labels it so).

    python scripts/twin_posthoc.py

1. Flow from the triplets (scripts/twin_differences.py) to the analysed triplets, with the reason each one drops out.
2. Size of the null: per signal and lead, the smallest median cluster difference the primary test could detect,
   critical |T| x 1.4826 median|d_c| / sqrt(n), from the placebo cluster values (in the signal's own unit), and the
   same as a share of the median absolute K1 level.
3. Plasma current: the map of the tracking error (measured minus programmed current) for L - K1 and K1 - K2, and the
   plasma-current map on triplets whose programmed current matches within 1% (RMS over the larger peak) at every
   bin; both on one signal over the 30 main leads with their own max-T.
Writes RESULTS_DIR/twin_divergence/posthoc.txt. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_differences as td, twin_divergence as tv
from src import config, notify

SHOW_LEADS = (10, 50, 100, 160, 200, 300)
TIGHT = 0.01


def flow(triplets, by, t_loss, t_start):
    """Counts of triplets lost at each step of td.collect, in its order."""
    out = {"triplets": len(triplets), "no finite loss time": 0, "a shot without windows": 0,
           "no common bins in the flat-top before the loss": 0}
    for row in triplets.itertuples():
        tq = t_loss.get(row.shot_id, np.nan)
        if not np.isfinite(tq):
            out["no finite loss time"] += 1
        elif any(s not in by for s in (row.shot_id, row.k1, row.k2)):
            out["a shot without windows"] += 1
        elif td.series(by, row, float(tq), t_start.get(row.shot_id)) is None:
            out["no common bins in the flat-top before the loss"] += 1
    out["analysed"] = out["triplets"] - sum(v for k, v in out.items() if k != "triplets")
    return out


def tight_match(by, row, t_loss, t_from, i_ref, limit=TIGHT):
    """True if the programmed current of L, K1 and K2 matches within `limit` (RMS over the larger peak) for both
    L - K1 and K1 - K2 on the triplet's common flat-top bins before the loss."""
    b = by[row.shot_id], by[row.k1], by[row.k2]
    common = np.intersect1d(np.intersect1d(b[0][0], b[1][0]), b[2][0])
    start = -np.inf if t_from is None else t_from
    common = common[(common * td.STRIDE_S >= start - 1e-9) & (common * td.STRIDE_S < t_loss - 1e-9)]
    if not len(common):
        return False
    refs = [v[np.searchsorted(bins, common), i_ref] for bins, v in b]
    peak = max(np.nanmax(np.abs(r)) for r in refs)
    if not np.isfinite(peak) or peak <= 0:
        return False
    m1 = np.sqrt(np.nanmean((refs[0] - refs[1]) ** 2)) / peak
    m2 = np.sqrt(np.nanmean((refs[1] - refs[2]) ** 2)) / peak
    return bool(m1 <= limit and m2 <= limit)


def detectable(dc, crit):
    """(signals, leads): critical |T| x MAD scale / sqrt(n) of cluster values dc (signals, leads, clusters)."""
    n = np.isfinite(dc).sum(axis=-1)
    with np.errstate(all="ignore"):
        scale = tv.MAD * np.nanmedian(np.abs(dc), axis=-1)
        return np.where(n >= tv.MIN_CLUSTERS, crit * scale / np.sqrt(n), np.nan)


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
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    names = list(td.SIGNALS)
    i_ip, i_ref = names.index("ip_abs"), names.index("ref")
    triplets = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    labels = pd.read_csv(td.LABELS_CSV)
    t_loss = labels.set_index("shot_id")["t_quench"].to_dict()
    windows, _ = sc.load_tables()
    members = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    windows = windows[windows["shot_id"].isin(members)]
    by = td.by_shot(windows[["shot_id", "t_end"] + [f"{s}_mean" for s in td.SIGNALS]])
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    t_start = {shot: v3_runs.flat_top_start(load(shot)) for shot in triplets["shot_id"]}
    lines = ["Twin divergence, POST HOC (after the primary map was seen; changes no class).", "", "1. Flow:"]
    lines += [f"  {k}: {v:,}" for k, v in flow(triplets, by, t_loss, t_start).items()]
    collected, kept, _, _ = tv.mast_inputs()
    cluster = tv.clusters(kept)
    res = tv.analyse(collected, cluster, len(names), n_boot=0)
    crit = res[("main", "case")]["crit"]
    mdd = detectable(res[("main", "placebo")]["dc"], crit)
    lead_idx = [tv.MAIN_LEADS.index(h) for h in SHOW_LEADS]
    lines += ["", "2. Smallest detectable median cluster difference (placebo scale, primary critical |T| "
              f"{crit:.2f}), signal's own unit, at {', '.join(str(h) for h in SHOW_LEADS)} ms:"]
    level = {}
    for name in names:
        col = windows[f"{name}_mean"].to_numpy(dtype=float)
        level[name] = float(np.nanmedian(np.abs(col))) if np.isfinite(col).any() else np.nan
    for i, name in enumerate(names):
        vals = ", ".join("n/a" if not np.isfinite(mdd[i, k]) else f"{mdd[i, k]:.3g}" for k in lead_idx)
        share = mdd[i, lead_idx[0]] / level[name] if level[name] else np.nan
        lines.append(f"  {name:<9} {vals}  (at 10 ms: {share:.1%} of the median |window mean|)")
    lines += ["", "3. Plasma current (one signal, 30 main leads, own max-T):"]
    track = one_signal(collected, cluster, transform=lambda c, k: (c[:, i_ip] - c[:, i_ref], k[:, i_ip] - k[:, i_ref]))
    lines.append(describe(track, "tracking error (measured minus programmed current), L - K1 vs K1 - K2"))
    tight = []
    for j, (row, *_rest) in enumerate(collected):
        if tight_match(by, row, float(t_loss[row.shot_id]), t_start.get(row.shot_id), i_ref):
            tight.append(j)
    if len(tight) >= 60:
        sub = [collected[j] for j in tight]
        res_t = one_signal(sub, tv.clusters(kept.iloc[tight]), transform=lambda c, k: (c[:, i_ip], k[:, i_ip]))
        lines.append(describe(res_t, f"plasma current on triplets with programmed current within 1% "
                                     f"({len(tight):,} triplets)"))
    else:
        lines.append(f"  programmed current within 1%: {len(tight)} triplets, too few")
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    out = "\n".join(lines)
    with open(os.path.join(folder, "posthoc.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, post hoc ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
