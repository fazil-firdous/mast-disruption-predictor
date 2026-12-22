"""Calibrated twin divergence map (docs/preregistration_twin_divergence.md, fixed before any MAST statistic): per signal
and lead before the loss, does a lost discharge differ from its nearest kept same-programme repeat, with max-T control
over signals and leads, a kept-kept placebo and a far-lead matching check? No model.

    python scripts/twin_divergence.py --synthetic   # validation of the estimator (run first)
    python scripts/twin_divergence.py --bias-grid   # descriptive bias of the departure lead (amendment 1)
    python scripts/twin_divergence.py               # MAST

Writes RESULTS_DIR/twin_divergence/. Outside every stamp.
"""
import os
import sys
import warnings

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
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # a cell without any cluster is NaN
        t = np.sqrt(n) * np.nanmedian(values, axis=-1) / scale
    return np.where((n >= MIN_CLUSTERS) & (scale > 0), t, np.nan)


def tstat(dc):
    """T per cell, shape (signals, leads)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = MAD * np.nanmedian(np.abs(dc), axis=-1)
    return _t(dc, scale, np.isfinite(dc).sum(axis=-1))


def max_t_null(dc, n_flips=N_FLIPS, seed=SEED, blocks=None):
    """Per-draw maximum |T| over all cells under whole-cluster sign flips (the same flip for every cell). blocks, if
    given, maps each cluster to a block and flips whole blocks together (amendment 2 sensitivity)."""
    rng = np.random.default_rng(seed)
    flat = dc.reshape(-1, dc.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = MAD * np.nanmedian(np.abs(flat), axis=1)
        n = np.isfinite(flat).sum(axis=1)
        out = np.empty(n_flips)
        for b in range(n_flips):
            f = rng.choice((-1.0, 1.0), flat.shape[1]) if blocks is None else \
                rng.choice((-1.0, 1.0), int(blocks.max()) + 1)[blocks]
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


def far_cohort(collected, leads=FAR_LEADS):
    """True for triplets whose common bins cover every far lead (amendment 1: the far family on a fixed cohort)."""
    out = []
    for _, lead_ms, _, _ in collected:
        lead_ms = np.asarray(lead_ms, dtype=float)
        out.append(all(((lead_ms >= h - 1e-6) & (lead_ms < h + STEP_MS - 1e-6)).any() for h in leads))
    return np.array(out, dtype=bool)


def analyse(collected, cluster, n_signals, n_flips=N_FLIPS, n_boot=N_BOOT, seed=SEED, mask=None):
    """Everything the reading needs for one set of triplets: main and far maps for case and placebo. mask, if given,
    maps (family, arm) to a boolean array (signals, leads, triplets) of differences to keep."""
    out = {}
    fixed = far_cohort(collected)
    for fam, leads in (("main", MAIN_LEADS), ("far", FAR_LEADS)):
        case, ctrl = cells(collected, leads, n_signals)
        if fam == "far":
            case[..., ~fixed] = np.nan
            ctrl[..., ~fixed] = np.nan
        if mask is not None:
            case = np.where(mask[(fam, "case")], case, np.nan)
            ctrl = np.where(mask[(fam, "placebo")], ctrl, np.nan)
        for arm, diff in (("case", case), ("placebo", ctrl)):
            dc = cluster_values(diff, cluster)
            t = tstat(dc)
            crit = float(np.quantile(max_t_null(dc, n_flips, seed), 1 - ALPHA))
            res = {"t": t, "crit": crit, "dc": dc, "n": np.isfinite(dc).sum(axis=-1)}
            if fam == "main":
                res["departure"] = departure(t, crit, leads)
                if arm == "case" and n_boot:
                    res["boot"] = boot_departure(dc, crit, leads, n_boot, seed)
            out[(fam, arm)] = res
    out["far_cohort"] = int(fixed.sum())
    return out


SKEW_LIMIT = 1.0  # amendment 3: |skewness| of the placebo's standardised cluster values above this -> sign-test check


def placebo_skew(res, i):
    """Sample skewness of signal i's placebo cluster values over the main leads, each lead standardised by its MAD."""
    dc = res[("main", "placebo")]["dc"][i]
    vals = []
    for row in dc:
        x = row[np.isfinite(row)]
        if len(x) >= MIN_CLUSTERS:
            sc = MAD * np.median(np.abs(x))
            if sc > 0:
                vals.append(x / sc)
    if not vals:
        return np.nan
    x = np.concatenate(vals)
    sd = x.std()
    return float(np.mean((x - x.mean()) ** 3) / sd ** 3) if sd > 0 else np.nan


def sign_agrees(dc_row, sign):
    """Two-sided exact sign test on one cell's cluster values: significant at 5% in the direction of sign."""
    from scipy.stats import binomtest
    x = dc_row[np.isfinite(dc_row) & (dc_row != 0)]
    if len(x) < MIN_CLUSTERS:
        return False
    k = int((x > 0).sum())
    return binomtest(k, len(x)).pvalue < 0.05 and np.sign(k / len(x) - 0.5) == sign


def verdicts(res, names, leads=MAIN_LEADS, imbalanced=None):
    """Per signal: departure lead, sign, far flag, placebo departure, skew check, and the protocol's verdict."""
    imbalanced = imbalanced_inputs() if imbalanced is None else imbalanced
    rows = []
    for i, name in enumerate(names):
        dep, sign = res[("main", "case")]["departure"][i]
        skew = placebo_skew(res, i)
        sign_ok = True
        if np.isfinite(dep) and np.isfinite(skew) and abs(skew) > SKEW_LIMIT:
            run = [k for k, h in enumerate(leads) if h <= dep]
            sign_ok = all(sign_agrees(res[("main", "case")]["dc"][i, k], sign) for k in run)
        far = res[("far", "case")]
        far_flag = bool(np.any(np.abs(far["t"][i]) > far["crit"]))
        pdep, _ = res[("main", "placebo")]["departure"][i]
        if np.isnan(dep):
            verdict = "no departure shown"
        elif far_flag:
            verdict = "departure not attributable to the loss (far-lead difference)"
        elif np.isfinite(pdep):
            verdict = "departure not attributable to the loss (placebo departs)"
        elif not sign_ok:
            verdict = "departure not attributable to the loss (skewed signal; sign test does not agree)"
        else:
            verdict = f"first detectable departure {dep:.0f} ms"
        verdict = unmatched_input(name, verdict, imbalanced)
        boot = res[("main", "case")].get("boot")
        lo = hi = np.nan
        if boot is not None and np.isfinite(dep):
            b = np.nan_to_num(boot[i], nan=0.0)
            lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append({"signal": name, "departure_ms": dep, "sign": sign, "boot_lo": lo, "boot_hi": hi,
                     "far_flag": far_flag, "placebo_departure_ms": pdep, "placebo_skew": skew, "sign_ok": sign_ok,
                     "interpreted": verdict.startswith("first detectable"), "verdict": verdict,
                     "power_note": low_power(skew)})
    return pd.DataFrame(rows)


UNMATCHED_INPUTS = {"pnbi": "beam power (window means)", "sol": "solenoid current (window means)"}
SMD_LIMIT = 0.10  # amendment 10: |L - K1 standardised difference| above this -> label


def imbalanced_inputs(path=None):
    """Amendment 10: the unmatched inputs whose L - K1 standardised difference exceeds SMD_LIMIT, from the balance
    table (scripts/twin_balance.py). Without the table, beam power only (the amendment 9 finding)."""
    path = path or os.path.join(config.RESULTS_DIR, "twin_divergence", "balance.csv")
    if not os.path.exists(path):
        return {"pnbi"}
    b = pd.read_csv(path)
    out = set()
    for sig, label in UNMATCHED_INPUTS.items():
        row = b[(b["variable"] == label) & (b["arm"] == "case L-K1")]
        if len(row) and abs(float(row["std_diff"].iloc[0])) > SMD_LIMIT:
            out.add(sig)
    return out


def unmatched_input(name, verdict, imbalanced=None):
    """Amendments 9-10: an interpreted departure of an imbalanced unmatched input is not interpreted."""
    imbalanced = imbalanced_inputs() if imbalanced is None else imbalanced
    if name in imbalanced and verdict.startswith("first detectable"):
        return f"unmatched input imbalanced over the whole common time ({verdict.split(' ', 3)[-1]})"
    return verdict


def low_power(skew):
    """Amendment 4: signals with |placebo skewness| > 1 are labelled low power; absence there is uninformative."""
    return "low power (skewed)" if np.isfinite(skew) and abs(skew) > SKEW_LIMIT else ""


# ---------------------------------------------------------------- synthetic validation

SYN_FAMILIES = ("N", "P", "D", "PD", "L", "S", "SP")  # L, S: amendment 2; SP: amendment 3 (descriptive)
T_LATE_S, LATE_RAMP_S = 0.25, 0.10  # L: an order drift that appears only after this absolute time
BURST_SCALE = (0.0, 0.5, 1.0)  # S: skewed zero-median bursts, by shot order (K2, K1, L)
SYN_SIGNALS = 5
ONSET_MS, PRECURSOR, DRIFT = 120.0, 1.0, 0.3
SYN_SEEDS = range(20261207, 20261227)


def synthetic(family, seed, n_clusters=600, onset=None, amplitude=PRECURSOR, shape="linear", phi=0.95):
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
        noise[..., k] = phi * noise[..., k - 1] + np.sqrt(1 - phi ** 2) * e[..., k]
    v = programme[:, None] + noise  # (triplet, order 0=K2 1=K1 2=L, signal, time)
    t_loss = rng.uniform(0.35, 0.80, n_trip)
    if family == "L":
        absolute = t_loss[:, None] - lead_grid[None, :] / 1000
        late = np.clip((absolute - T_LATE_S) / LATE_RAMP_S, 0, 1)
        v[:, :, 2, :] += DRIFT * np.arange(3)[None, :, None] * late[:, None, :]
    if family in ("S", "SP"):
        bursts = np.exp(rng.normal(0, 1, (n_trip, 3, 2, n_t))) - 1.0  # median 0, positive skew
        v[:, :, 2:4, :] += bursts * np.array(BURST_SCALE)[None, :, None, None]
    if family in ("D", "PD"):
        v[:, :, 1, :] += DRIFT * np.arange(3)[None, :, None]
    onset = ONSET_MS if onset is None else onset
    if family in ("P", "PD", "SP"):
        ramp = np.clip(1 - lead_grid / onset, 0, None) if shape == "linear" else (lead_grid < onset).astype(float)
        v[:, 2, 2 if family == "SP" else 0, :] += amplitude * ramp
    v[rng.random(v.shape) < 0.05] = np.nan
    offsets = rng.uniform(0, STEP_MS, n_trip)
    collected = [(None, lead_grid + offsets[j], (v[j, 2] - v[j, 1]).T, (v[j, 1] - v[j, 0]).T) for j in range(n_trip)]
    triplets = pd.DataFrame({"shot_id": 3 * np.arange(n_trip) + 2, "k1": 3 * np.arange(n_trip) + 1,
                             "k2": 3 * np.arange(n_trip), "cluster": cluster})
    return collected, triplets, (onset if family in ("P", "PD", "SP") else None)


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
        departs = f["interpreted"].astype(bool)
        other = departs & ~f["signal"].isin(["s0"] if fam in ("P", "PD") else []) & ~f["signal"].isin(
            ["s2"] if fam == "SP" else []) & ~f["signal"].isin(
            ["s1"] if "D" in fam else []) & ~f["signal"].isin(["s2"] if fam == "L" else [])
        clean = runs - f.loc[other, "seed"].nunique()
        ok = clean >= 18
        msg = f"{fam}: runs with no unexpected departure {clean}/{runs}"
        if fam in ("P", "PD"):
            p = f[f["signal"] == "s0"]
            hit = int(p["interpreted"].astype(bool).sum())
            early = int((p["departure_ms"] > ONSET_MS + STEP_MS * 2).sum())
            bias = (p["departure_ms"] - ONSET_MS).dropna()
            ok = ok and hit >= 18 and early == 0
            msg += (f"; precursor interpreted {hit}/{runs}, above onset + 10 ms {early}; departure minus onset median "
                    f"{bias.median() if len(bias) else np.nan:+.0f} ms (range {bias.min() if len(bias) else np.nan:+.0f}"
                    f" to {bias.max() if len(bias) else np.nan:+.0f})")
        if "D" in fam:
            d = f[f["signal"] == "s1"]
            flagged = int((d["far_flag"] | d["placebo_departure_ms"].notna()).sum())
            ok = ok and flagged >= 18
            msg += f"; drift flagged by far family or placebo {flagged}/{runs}"
        if fam == "L":
            d = f[f["signal"] == "s2"]
            flagged = int((d["far_flag"] | d["placebo_departure_ms"].notna()).sum())
            ok = ok and flagged >= 18
            msg += f"; late-time order drift flagged by far family or placebo {flagged}/{runs}"
        if fam == "SP":
            p = f[f["signal"] == "s2"]
            ok = clean >= 18  # descriptive for the precursor: power under skew is reported, no pass rule
            msg += (f"; precursor on a bursty signal: raw departure {int(p['departure_ms'].notna().sum())}/{runs}, "
                    f"interpreted {int(p['interpreted'].astype(bool).sum())}/{runs} (descriptive)")
        if fam == "S":
            raw = f[f["signal"].isin(["s2", "s3"])]
            msg += (f"; raw case departures on the bursty signals (before the checks) in "
                    f"{raw.loc[raw['departure_ms'].notna(), 'seed'].nunique()}/{runs} runs")
        out[fam] = ok
        lines.append(f"  {msg} -> {'PASS' if ok else 'FAIL'}")
    return out, lines


BIAS_GRID = {"onset_ms": (60.0, 120.0, 240.0), "amplitude": (0.5, 1.0, 2.0), "shape": ("linear", "step"),
             "phi": (0.9, 0.95)}
BIAS_SEEDS = range(20261301, 20261321)  # 20 runs per condition (amendment 2)


def run_bias_grid(n_flips=300):
    """Descriptive (amendment 1): first detectable departure minus true onset of the planted precursor over onset x
    amplitude x shape x noise persistence, 20 runs each. No pass rule."""
    import itertools
    rows = []
    for onset, amp, shape, phi in itertools.product(*BIAS_GRID.values()):
        for seed in BIAS_SEEDS:
            collected, triplets, _ = synthetic("P", seed, onset=onset, amplitude=amp, shape=shape, phi=phi)
            res = analyse(collected, triplets["cluster"].to_numpy(), SYN_SIGNALS, n_flips=n_flips, n_boot=0, seed=seed)
            dep = res[("main", "case")]["departure"][0][0]
            rows.append({"onset_ms": onset, "amplitude": amp, "shape": shape, "phi": phi, "seed": seed,
                         "departure_ms": dep, "bias_ms": dep - onset})
        print(f"bias grid {onset} {amp} {shape} {phi} done", flush=True)
    table = pd.DataFrame(rows)
    g = table.groupby(["shape", "phi", "onset_ms", "amplitude"]).agg(
        detected=("departure_ms", lambda x: int(x.notna().sum())), runs=("seed", "nunique"), bias_median=("bias_ms", "median"),
        bias_min=("bias_ms", "min"), bias_max=("bias_ms", "max")).reset_index()
    lines = ["Twin divergence, bias grid (descriptive, amendment 1): first detectable departure minus planted onset, "
             "20 runs per condition; main leads stop at 300 ms, so onsets beyond 300 ms are capped there.", ""]
    for _, r in g.iterrows():
        lines.append(f"  {r['shape']:<6} phi {r['phi']:.2f} onset {r['onset_ms']:.0f} ms amplitude {r['amplitude']:.1f}: "
                     f"detected {r['detected']}/{r['runs']}; bias median {r['bias_median']:+.0f} ms "
                     f"({r['bias_min']:+.0f} to {r['bias_max']:+.0f})")
    early = table["bias_ms"] > STEP_MS * 2
    lines += ["", f"Departures more than 10 ms earlier than the planted onset: {int(early.sum())} of "
              f"{int(table['departure_ms'].notna().sum())} detected runs."]
    return "\n".join(lines), table


def run_synthetic():
    rows = []
    for fam in SYN_FAMILIES:
        for seed in SYN_SEEDS:
            v = synthetic_run(fam, seed)
            rows.append(v.assign(family=fam, seed=seed))
            print(f"{fam} {seed} done", flush=True)
    table = pd.concat(rows, ignore_index=True)
    ok, lines = synthetic_rules(table)
    text = "\n".join(["Twin divergence, synthetic validation (docs/preregistration_twin_divergence.md, amendments 1-3): 20 runs "
                      "per family, 600 clusters, 500 flips per run; onset 120 ms; L = late-time order drift, S = skewed "
                      "zero-median bursts.", ""] + lines +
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
    return collected, kept, campaign, t_loss


EFIT_SIGNALS = ("q95", "li", "betan", "kappa", "zmag")


def efit_mask(collected, kept, t_loss, times, names):
    """(family, arm) -> keep-mask (signals, leads, triplets) for the EFIT secondary (amendment 1): EFIT signals only,
    at cells where both shots of the difference had a converged reconstruction available in the 20 ms window.
    times: {shot: sorted available times of converged reconstructions}."""
    def has(shot, t):
        a = times.get(int(shot))
        return a is not None and bool(((a > t - 0.020 + 1e-9) & (a <= t + 1e-9)).any())

    rows = np.array([n in EFIT_SIGNALS for n in names])
    out = {}
    retained = {}
    for fam, leads in (("main", MAIN_LEADS), ("far", FAR_LEADS)):
        case = np.zeros((len(names), len(leads), len(collected)), dtype=bool)
        ctrl = np.zeros_like(case)
        for j, ((_, lead_ms, _, _), (_, r)) in enumerate(zip(collected, kept.iterrows())):
            lead_ms = np.asarray(lead_ms, dtype=float)
            tq = float(t_loss.get(int(r["shot_id"]), np.nan))
            for i, h in enumerate(leads):
                hit = np.where((lead_ms >= h - 1e-6) & (lead_ms < h + STEP_MS - 1e-6))[0]
                if not len(hit) or not np.isfinite(tq):
                    continue
                t = tq - lead_ms[hit[-1]] / 1000
                l_, k1, k2 = has(r["shot_id"], t), has(r["k1"], t), has(r["k2"], t)
                if fam == "main":
                    retained.setdefault(h, []).append((l_, k1, k2))
                case[rows, i, j] = l_ and k1
                ctrl[rows, i, j] = k1 and k2
        out[(fam, "case")], out[(fam, "placebo")] = case, ctrl
        if fam == "main":
            out["retained"] = retained
    return out


def efit_fixed(mask, leads=MAIN_LEADS):
    """The EFIT mask restricted to triplets whose case cells are kept at every main lead (a fixed cohort)."""
    keep_case = mask[("main", "case")].any(axis=0).all(axis=0)  # triplets kept at every lead (EFIT rows share it)
    keep_ctrl = mask[("main", "placebo")].any(axis=0).all(axis=0)
    out = {}
    for key, m in mask.items():
        if key == "retained":
            continue
        out[key] = m & (keep_case if key[1] == "case" else keep_ctrl)[None, None, :]
    return out, int(keep_case.sum()), int(keep_ctrl.sum())


def counts_line(res, names):
    n = res[("main", "case")]["n"]
    picks = [MAIN_LEADS.index(h) for h in (10, 100, 200, 300)]
    lo = {h: int(np.min(n[:, i])) for h, i in zip((10, 100, 200, 300), picks)}
    hi = {h: int(np.max(n[:, i])) for h, i in zip((10, 100, 200, 300), picks)}
    return ("  clusters per cell (min-max over signals): " + ", ".join(f"{h} ms {lo[h]}-{hi[h]}" for h in lo) +
            f"; far family on a fixed cohort of {res['far_cohort']:,} triplets covering 500, 750 and 1000 ms")


def map_text(label, res, table, names):
    lines = [f"== {label}: {res[('main', 'case')]['dc'].shape[-1]:,} clusters; critical |T| main {res[('main', 'case')]['crit']:.2f}"
             f" (placebo {res[('main', 'placebo')]['crit']:.2f}), far {res[('far', 'case')]['crit']:.2f}"]
    far_ok = np.isfinite(res[("far", "case")]["crit"])  # bug fix: with an empty far cohort the check is not evaluable
    for _, r in table.iterrows():
        dep = "none" if np.isnan(r["departure_ms"]) else (f"{r['departure_ms']:.0f} ms ({'+' if r['sign'] > 0 else '-'}; "
                                                          f"{r['boot_lo']:.0f} to {r['boot_hi']:.0f})")
        pdep = "none" if np.isnan(r["placebo_departure_ms"]) else f"{r['placebo_departure_ms']:.0f} ms"
        far = ("FLAG" if r["far_flag"] else "ok") if far_ok else "not evaluable"
        lines.append(f"  {r['signal']:<9} departure {dep}; far {far}; placebo {pdep} -> "
                     f"{r['verdict']}" + (f" [{r['power_note']}]" if r.get("power_note") else ""))
    return lines


def run_mast():
    collected, kept, campaign, t_loss = mast_inputs()
    names = list(td.SIGNALS)
    cluster = clusters(kept)
    res = analyse(collected, cluster, len(names))
    table = verdicts(res, names)
    lines = ["Calibrated twin divergence map on MAST (docs/preregistration_twin_divergence.md, amendments 1-6). Case "
             "L - K1, placebo K1 - K2; max-T over 19 signals x 30 leads (10-300 ms); far leads 500, 750, 1000 ms on a "
             "fixed cohort. First detectable departure = an approximate lower bound (late by 20-40 ms in the "
             "validation), not an onset. No model.", f"Triplets with shared windows: {len(collected):,}.", ""]
    lines += map_text("all campaigns (primary)", res, table, names)
    lines.append(counts_line(res, names))
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "departures.csv"), index=False)
    for arm in ("case", "placebo"):
        pd.DataFrame(res[("main", arm)]["t"], index=names, columns=MAIN_LEADS).to_csv(
            os.path.join(folder, f"t_main_{arm}.csv"))
        pd.DataFrame(res[("main", arm)]["n"], index=names, columns=MAIN_LEADS).to_csv(
            os.path.join(folder, f"n_clusters_main_{arm}.csv"))
    from scipy.stats import beta
    pdep_real = departure(res[("main", "placebo")]["t"], res[("main", "case")]["crit"], MAIN_LEADS)
    k = sum(np.isfinite(d) for d, _ in pdep_real)
    lo = beta.ppf(0.025, k, len(names) - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, len(names) - k) if k < len(names) else 1.0
    pt = res[("main", "placebo")]["t"]
    cells_sig = int(np.sum(np.abs(pt) > res[("main", "case")]["crit"]))
    cells_ok = int(np.sum(np.isfinite(pt)))
    lines.append(f"  placebo at the case's critical value: {k} of {len(names)} signals depart (95% {lo:.2f}-{hi:.2f}); "
                 f"{cells_sig} of {cells_ok} evaluable cells significant; placebo triplets {len(collected):,} in "
                 f"{cluster.max() + 1:,} clusters")
    dcs = res[("main", "case")]["dc"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zero = (np.nanmedian(np.abs(dcs), axis=-1) == 0) & (np.isfinite(dcs).sum(axis=-1) >= MIN_CLUSTERS)
    lines.append("  cells not evaluable because of zero scale: " + (", ".join(
        f"{n} {int(z)}" for n, z in zip(names, zero.sum(axis=1)) if z) or "none"))
    gap_case = (kept["shot_id"] - kept["k1"]).to_numpy()
    gap_ctrl = (kept["k1"] - kept["k2"]).to_numpy()
    lines.append(f"  shot-number gaps, median (quartiles): L-K1 {np.median(gap_case):.0f} "
                 f"({np.percentile(gap_case, 25):.0f}-{np.percentile(gap_case, 75):.0f}), K1-K2 {np.median(gap_ctrl):.0f} "
                 f"({np.percentile(gap_ctrl, 25):.0f}-{np.percentile(gap_ctrl, 75):.0f}); the lost shot is always the "
                 "later one of its pair, as the kept K1 is of the placebo pair")
    # secondary (amendment 3): triplets whose two gaps are within a factor of two of each other
    matched = np.where((gap_case <= 2 * gap_ctrl) & (gap_ctrl <= 2 * gap_case))[0]
    if len(matched) >= 60:
        rm = analyse([collected[i] for i in matched], clusters(kept.iloc[matched]), len(names), n_boot=0)
        lines += [""] + map_text(f"SECONDARY gap-matched triplets ({len(matched):,})", rm, verdicts(rm, names), names)
    # sensitivity (amendment 2): whole blocks of ten consecutive clusters flipped together
    first = pd.Series(kept[["shot_id", "k1", "k2"]].min(axis=1).to_numpy()).groupby(cluster).min()
    order = np.argsort(np.argsort(first.to_numpy()))
    blocks = (order // 10)[np.arange(cluster.max() + 1)]
    crit_b = float(np.quantile(max_t_null(res[("main", "case")]["dc"], N_FLIPS, SEED, blocks), 1 - ALPHA))
    dep_b = departure(res[("main", "case")]["t"], crit_b, MAIN_LEADS)
    lines += ["", f"SENSITIVITY: block flips (10 consecutive clusters per block), critical |T| {crit_b:.2f}:"]
    lines += [f"  {n:<9} departure {'none' if np.isnan(d) else f'{d:.0f} ms'}" for n, (d, _) in zip(names, dep_b)]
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
    from scripts import mast_source_audit as msa
    if os.path.exists(msa.table_path()):
        et = pd.read_parquet(msa.table_path())
        et = et[et["converged"].astype(bool)]
        times = {int(k): np.sort(g["time"].to_numpy(dtype=float)) + config.EFIT_DELAY_MS / 1000
                 for k, g in et.groupby("shot_id")}
        mask = efit_mask(collected, kept, t_loss, times, names)
        r = analyse(collected, cluster, len(names), n_boot=0, mask=mask)
        v = verdicts(r, names)
        lines += ["", "SECONDARY: EFIT signals only where both shots had a converged reconstruction in the window"]
        ret = mask["retained"]
        lines.append("  share of triplets with a reconstruction in the window, L / K1 / K2, at 10, 100, 200, 300 ms: " +
                     "; ".join(f"{h} ms " + "/".join(f"{np.mean([x[k] for x in ret[h]]):.2f}" for k in range(3))
                               for h in (10, 100, 200, 300) if h in ret))
        lines += map_text("all campaigns, EFIT both-reconstructed", r, v[v["signal"].isin(EFIT_SIGNALS)], names)
        fixed_mask, n_case, n_ctrl = efit_fixed(mask)
        r2 = analyse(collected, cluster, len(names), n_boot=0, mask=fixed_mask)
        v2 = verdicts(r2, names)
        lines += map_text(f"EFIT both-reconstructed at every main lead (fixed cohort: {n_case:,} case, {n_ctrl:,} placebo "
                          "triplets)", r2, v2[v2["signal"].isin(EFIT_SIGNALS)], names)
    else:
        lines += ["", "SECONDARY EFIT both-reconstructed: not run (no level-1 times)"]
    dc = res[("main", "case")]["dc"]
    with np.errstate(invalid="ignore"):
        share = np.nanmean(np.where(np.isfinite(dc), (dc > 0).astype(float), np.nan), axis=-1)
    pd.DataFrame(share, index=names, columns=MAIN_LEADS).to_csv(os.path.join(folder, "sign_share_main_case.csv"))
    lines += ["", "Sign-test shares (clusters with L above K1) are in sign_share_main_case.csv. Reading rules are in "
              "the protocol."]
    return "\n".join(lines)


def run_stamp():
    """Amendment 9: start time (UTC) and code commit of the MAST run, printed at once and kept in the output."""
    import datetime
    import subprocess
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, cwd=here).stdout.strip()
        except OSError:
            return None

    commit = git("rev-parse", "HEAD") or "unknown"
    status = git("status", "--porcelain", "--untracked-files=no")
    clean = "unknown" if status is None else ("clean" if status == "" else "NOT clean")
    hashes = []
    for name in ("twin_divergence.py", "twin_differences.py", "twin_check.py", "saddle_correction.py"):
        with open(os.path.join(here, name), "rb") as f:
            hashes.append(f"{name} {hashlib.sha256(f.read()).hexdigest()[:16]}")
    line = (f"MAST run started {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} at "
            f"commit {commit} (working tree {clean}); scripts sha256: " + ", ".join(hashes))
    print(line, flush=True)
    return line


def main():
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    if "--bias-grid" in sys.argv:
        out, table = run_bias_grid()
        table.to_csv(os.path.join(folder, "bias_grid.csv"), index=False)
        name, title = "bias_grid.txt", "Twin divergence, bias grid"
    elif "--synthetic" in sys.argv:
        out, table = run_synthetic()
        table.to_csv(os.path.join(folder, "synthetic_runs.csv"), index=False)
        name, title = "synthetic.txt", "Twin divergence, synthetic validation"
    else:
        started = run_stamp()
        out, name, title = run_mast(), "mast.txt", "Twin divergence map, MAST"
        out = started + "\n" + out
    with open(os.path.join(folder, name), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"{title} ({i // 3400 + 1})\n\n" + out[i:i + 3400])
    if "--synthetic" in sys.argv and "Overall: PASS" not in out:
        sys.exit(1)  # the protocol: no MAST run until the validation passes


if __name__ == "__main__":
    main()
