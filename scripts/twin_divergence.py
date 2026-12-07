"""Calibrated twin divergence map (docs/preregistration_twin_divergence.md, fixed before any MAST statistic): per signal
and lead before the loss, does a lost discharge differ from its nearest kept same-programme repeat, with max-T control
over signals and leads, a kept-kept placebo and a far-lead matching check? No model.

    python scripts/twin_divergence.py --synthetic   # validation of the estimator (run first)
    python scripts/twin_divergence.py               # MAST

Writes RESULTS_DIR/twin_divergence/. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_differences as td
from src import config, notify

MAIN_LEADS = tuple(range(10, 301, 10))
FAR_LEADS = (500, 750, 1000)
STEP_MS = config.STRIDE_MS
N_FLIPS, N_BOOT, SEED = 2000, 400, 42
MIN_CLUSTERS = 30
ALPHA = 0.05
MAD = 1.4826


def clusters(triplets):
    """Cluster index per triplet: connected components of the graph joining L, K1 and K2 of every triplet."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for row in triplets.itertuples():
        for other in (row.k1, row.k2):
            ra, rb = find(int(row.shot_id)), find(int(other))
            if ra != rb:
                parent[ra] = rb
    roots = [find(int(s)) for s in triplets["shot_id"]]
    _, idx = np.unique(roots, return_inverse=True)
    return idx


def cells(collected, leads, n_signals):
    """(case, placebo): arrays (signals, leads, triplets) of L - K1 and K1 - K2 at each lead h, from the bin with
    T - t in [h, h + STEP_MS); NaN where a triplet has no such bin."""
    n = len(collected)
    case = np.full((n_signals, len(leads), n), np.nan)
    ctrl = np.full_like(case, np.nan)
    for j, (_, lead_ms, c, k) in enumerate(collected):
        lead_ms = np.asarray(lead_ms, dtype=float)
        for i, h in enumerate(leads):
            hit = np.where((lead_ms >= h - 1e-6) & (lead_ms < h + STEP_MS - 1e-6))[0]
            if len(hit):
                case[:, i, j] = c[hit[-1]]
                ctrl[:, i, j] = k[hit[-1]]
    return case, ctrl


def cluster_values(diff, cluster):
    """(signals, leads, clusters): mean of each cluster's triplet differences per cell (NaN where it has none)."""
    m = np.zeros((len(cluster), cluster.max() + 1))
    m[np.arange(len(cluster)), cluster] = 1.0
    ok = np.isfinite(diff)
    total = np.where(ok, diff, 0.0) @ m
    count = ok.astype(float) @ m
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)


def _t(values, scale, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.sqrt(n) * np.nanmedian(values, axis=-1) / scale
    return np.where((n >= MIN_CLUSTERS) & (scale > 0), t, np.nan)


def tstat(dc):
    """T per cell, shape (signals, leads)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = MAD * np.nanmedian(np.abs(dc), axis=-1)
    return _t(dc, scale, np.isfinite(dc).sum(axis=-1))


def max_t_null(dc, n_flips=N_FLIPS, seed=SEED):
    """Per-draw maximum |T| over all cells under whole-cluster sign flips (the same flip for every cell)."""
    import warnings
    rng = np.random.default_rng(seed)
    flat = dc.reshape(-1, dc.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = MAD * np.nanmedian(np.abs(flat), axis=1)
        n = np.isfinite(flat).sum(axis=1)
        out = np.empty(n_flips)
        for b in range(n_flips):
            f = rng.choice((-1.0, 1.0), flat.shape[1])
            out[b] = np.nanmax(np.abs(_t(flat * f, scale, n)))
    return out


def departure(t, crit, leads):
    """Per signal (departure lead or NaN, sign): the largest lead h such that every lead from the first to h is
    significant (|T| > crit) with one sign."""
    out = []
    for row in t:
        sig = np.isfinite(row) & (np.abs(row) > crit)
        if not sig[0]:
            out.append((np.nan, 0))
            continue
        sign = np.sign(row[0])
        k = 0
        while k < len(leads) and sig[k] and np.sign(row[k]) == sign:
            k += 1
        out.append((float(leads[k - 1]), int(sign)))
    return out


def boot_departure(dc, crit, leads, n_boot=N_BOOT, seed=SEED):
    """(signals, n_boot) departure leads (NaN = none) from cluster resamples, at the original critical value."""
    rng = np.random.default_rng(seed + 1)
    n_c = dc.shape[-1]
    out = np.full((dc.shape[0], n_boot), np.nan)
    for b in range(n_boot):
        take = rng.integers(0, n_c, n_c)
        out[:, b] = [d for d, _ in departure(tstat(dc[..., take]), crit, leads)]
    return out


def analyse(collected, cluster, n_signals, n_flips=N_FLIPS, n_boot=N_BOOT, seed=SEED):
    """Everything the reading needs for one set of triplets: main and far maps for case and placebo."""
    out = {}
    for fam, leads in (("main", MAIN_LEADS), ("far", FAR_LEADS)):
        case, ctrl = cells(collected, leads, n_signals)
        for arm, diff in (("case", case), ("placebo", ctrl)):
            dc = cluster_values(diff, cluster)
            t = tstat(dc)
            crit = float(np.quantile(max_t_null(dc, n_flips, seed), 1 - ALPHA))
            res = {"t": t, "crit": crit, "dc": dc}
            if fam == "main":
                res["departure"] = departure(t, crit, leads)
                if arm == "case" and n_boot:
                    res["boot"] = boot_departure(dc, crit, leads, n_boot, seed)
            out[(fam, arm)] = res
    return out


def verdicts(res, names):
    """Per signal: departure lead, sign, far flag, placebo departure, and the protocol's verdict."""
    rows = []
    for i, name in enumerate(names):
        dep, sign = res[("main", "case")]["departure"][i]
        far = res[("far", "case")]
        far_flag = bool(np.any(np.abs(far["t"][i]) > far["crit"]))
        pdep, _ = res[("main", "placebo")]["departure"][i]
        if np.isnan(dep):
            verdict = "no departure shown"
        elif far_flag:
            verdict = "far-lead difference: matching not good enough, not interpreted"
        elif np.isfinite(pdep):
            verdict = "placebo departs too: not interpreted"
        else:
            verdict = f"departs from {dep:.0f} ms"
        boot = res[("main", "case")].get("boot")
        lo = hi = np.nan
        if boot is not None and np.isfinite(dep):
            b = np.nan_to_num(boot[i], nan=0.0)
            lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append({"signal": name, "departure_ms": dep, "sign": sign, "boot_lo": lo, "boot_hi": hi,
                     "far_flag": far_flag, "placebo_departure_ms": pdep, "verdict": verdict})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- synthetic validation

SYN_FAMILIES = ("N", "P", "D", "PD")
SYN_SIGNALS = 5
ONSET_MS, PRECURSOR, DRIFT = 120.0, 1.0, 0.3
SYN_SEEDS = range(20261207, 20261227)


def synthetic(family, seed, n_clusters=600):
    """(collected, triplets, true onset or None): triplets in programme clusters; signal 0 carries the precursor
    (P, PD), signal 1 the shot-order drift (D, PD). Each shot: the cluster's programme trajectory plus an AR(1)
    noise process (coefficient 0.95 per 5 ms step, unit variance); 5% of values missing."""
    rng = np.random.default_rng(seed)
    lead_grid = np.arange(1100.0, 0.0, -STEP_MS)
    n_t = len(lead_grid)
    sizes = rng.integers(1, 4, n_clusters)
    cluster = np.repeat(np.arange(n_clusters), sizes)
    n_trip = len(cluster)
    programme = np.cumsum(rng.normal(0, 0.2, (n_clusters, SYN_SIGNALS, n_t)), axis=2)[cluster]
    e = rng.normal(0, 1, (n_trip, 3, SYN_SIGNALS, n_t))
    noise = np.empty_like(e)
    noise[..., 0] = e[..., 0]
    for k in range(1, n_t):
        noise[..., k] = 0.95 * noise[..., k - 1] + np.sqrt(1 - 0.95 ** 2) * e[..., k]
    v = programme[:, None] + noise  # (triplet, order 0=K2 1=K1 2=L, signal, time)
    if family in ("D", "PD"):
        v[:, :, 1, :] += DRIFT * np.arange(3)[None, :, None]
    if family in ("P", "PD"):
        v[:, 2, 0, :] += PRECURSOR * np.clip(1 - lead_grid / ONSET_MS, 0, None)
    v[rng.random(v.shape) < 0.05] = np.nan
    offsets = rng.uniform(0, STEP_MS, n_trip)
    collected = [(None, lead_grid + offsets[j], (v[j, 2] - v[j, 1]).T, (v[j, 1] - v[j, 0]).T) for j in range(n_trip)]
    triplets = pd.DataFrame({"shot_id": 3 * np.arange(n_trip) + 2, "k1": 3 * np.arange(n_trip) + 1,
                             "k2": 3 * np.arange(n_trip), "cluster": cluster})
    return collected, triplets, (ONSET_MS if family in ("P", "PD") else None)


def synthetic_run(family, seed, n_flips=500, n_clusters=600):
    collected, triplets, _ = synthetic(family, seed, n_clusters)
    res = analyse(collected, triplets["cluster"].to_numpy(), SYN_SIGNALS, n_flips=n_flips, n_boot=0, seed=seed)
    return verdicts(res, [f"s{i}" for i in range(SYN_SIGNALS)])


def synthetic_rules(table):
    """Pass/fail per family from the per-run verdict tables (columns family, seed, signal, departure_ms, far_flag,
    placebo_departure_ms)."""
    out, lines = {}, []
    for fam in SYN_FAMILIES:
        f = table[table["family"] == fam]
        runs = f["seed"].nunique()
        departs = f["departure_ms"].notna() & ~f["far_flag"] & f["placebo_departure_ms"].isna()
        other = departs & ~f["signal"].isin(["s0"] if "P" in fam else []) & ~f["signal"].isin(
            ["s1"] if "D" in fam else [])
        clean = runs - f.loc[other, "seed"].nunique()
        ok = clean >= 18
        msg = f"{fam}: runs with no unexpected departure {clean}/{runs}"
        if "P" in fam:
            p = f[f["signal"] == "s0"]
            hit = int((p["departure_ms"].notna()).sum())
            early = int((p["departure_ms"] > ONSET_MS + STEP_MS * 2).sum())
            bias = (p["departure_ms"] - ONSET_MS).dropna()
            ok = ok and hit >= 18 and early == 0
            msg += (f"; precursor departs {hit}/{runs}, above onset + 10 ms {early}; departure minus onset median "
                    f"{bias.median() if len(bias) else np.nan:+.0f} ms (range {bias.min() if len(bias) else np.nan:+.0f}"
                    f" to {bias.max() if len(bias) else np.nan:+.0f})")
        if "D" in fam:
            d = f[f["signal"] == "s1"]
            flagged = int((d["far_flag"] | d["placebo_departure_ms"].notna()).sum())
            ok = ok and flagged >= 18
            msg += f"; drift flagged by far family or placebo {flagged}/{runs}"
        out[fam] = ok
        lines.append(f"  {msg} -> {'PASS' if ok else 'FAIL'}")
    return out, lines


def run_synthetic():
    rows = []
    for fam in SYN_FAMILIES:
        for seed in SYN_SEEDS:
            v = synthetic_run(fam, seed)
            rows.append(v.assign(family=fam, seed=seed))
            print(f"{fam} {seed} done", flush=True)
    table = pd.concat(rows, ignore_index=True)
    ok, lines = synthetic_rules(table)
    text = "\n".join(["Twin divergence, synthetic validation (docs/preregistration_twin_divergence.md): 20 runs per "
                      "family, 600 clusters, 500 flips per run; onset 120 ms.", ""] + lines +
                     ["", f"Overall: {'PASS' if all(ok.values()) else 'FAIL'}"])
    return text, table


# ---------------------------------------------------------------- MAST

def mast_inputs():
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    triplets = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    labels = pd.read_csv(td.LABELS_CSV)
    windows, shots = sc.load_tables()
    members = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    windows = windows[windows["shot_id"].isin(members)]
    by = td.by_shot(windows[["shot_id", "t_end"] + [f"{s}_mean" for s in td.SIGNALS]])
    t_loss = labels.set_index("shot_id")["t_quench"].to_dict()
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    t_start = {shot: v3_runs.flat_top_start(load(shot)) for shot in triplets["shot_id"]}
    collected = td.collect(triplets, by, t_loss, t_start)
    kept = pd.DataFrame([r._asdict() for r, *_ in collected])
    campaign = shots.set_index("shot_id")["campaign"].to_dict() if "campaign" in shots else {}
    return collected, kept, campaign


def map_text(label, res, table, names):
    lines = [f"== {label}: {res[('main', 'case')]['dc'].shape[-1]:,} clusters; critical |T| main {res[('main', 'case')]['crit']:.2f}"
             f" (placebo {res[('main', 'placebo')]['crit']:.2f}), far {res[('far', 'case')]['crit']:.2f}"]
    for _, r in table.iterrows():
        dep = "none" if np.isnan(r["departure_ms"]) else (f"{r['departure_ms']:.0f} ms ({'+' if r['sign'] > 0 else '-'}; "
                                                          f"{r['boot_lo']:.0f} to {r['boot_hi']:.0f})")
        pdep = "none" if np.isnan(r["placebo_departure_ms"]) else f"{r['placebo_departure_ms']:.0f} ms"
        lines.append(f"  {r['signal']:<9} departure {dep}; far {'FLAG' if r['far_flag'] else 'ok'}; placebo {pdep} -> "
                     f"{r['verdict']}")
    return lines


def run_mast():
    collected, kept, campaign = mast_inputs()
    names = list(td.SIGNALS)
    cluster = clusters(kept)
    res = analyse(collected, cluster, len(names))
    table = verdicts(res, names)
    lines = ["Calibrated twin divergence map on MAST (docs/preregistration_twin_divergence.md). Case L - K1, placebo "
             "K1 - K2; max-T over 19 signals x 30 leads (10-300 ms); far leads 500, 750, 1000 ms. No model.",
             f"Triplets with shared windows: {len(collected):,}.", ""]
    lines += map_text("all campaigns (primary)", res, table, names)
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "departures.csv"), index=False)
    for arm in ("case", "placebo"):
        pd.DataFrame(res[("main", arm)]["t"], index=names, columns=MAIN_LEADS).to_csv(
            os.path.join(folder, f"t_main_{arm}.csv"))
    # secondary: per campaign, and the sign test share
    lines += ["", "SECONDARY (not confirmatory): per campaign"]
    camp = np.array([campaign.get(int(s), "?") for s in kept["shot_id"]])
    for c in sorted(set(camp)):
        idx = np.where(camp == c)[0]
        if len(idx) < 60:
            lines.append(f"== {c}: {len(idx)} triplets, too few")
            continue
        sub = [collected[i] for i in idx]
        r = analyse(sub, clusters(kept.iloc[idx]), len(names), n_boot=0)
        lines += map_text(f"campaign {c} ({len(idx):,} triplets)", r, verdicts(r, names), names)
    dc = res[("main", "case")]["dc"]
    with np.errstate(invalid="ignore"):
        share = np.nanmean(np.where(np.isfinite(dc), (dc > 0).astype(float), np.nan), axis=-1)
    pd.DataFrame(share, index=names, columns=MAIN_LEADS).to_csv(os.path.join(folder, "sign_share_main_case.csv"))
    lines += ["", "Sign-test shares (clusters with L above K1) are in sign_share_main_case.csv. Reading rules are in "
              "the protocol."]
    return "\n".join(lines)


def main():
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    if "--synthetic" in sys.argv:
        out, table = run_synthetic()
        table.to_csv(os.path.join(folder, "synthetic_runs.csv"), index=False)
        name, title = "synthetic.txt", "Twin divergence, synthetic validation"
    else:
        out, name, title = run_mast(), "mast.txt", "Twin divergence map, MAST"
    with open(os.path.join(folder, name), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"{title} ({i // 3400 + 1})\n\n" + out[i:i + 3400])
    if "--synthetic" in sys.argv and "Overall: PASS" not in out:
        sys.exit(1)  # the protocol: no MAST run until the validation passes


if __name__ == "__main__":
    main()
