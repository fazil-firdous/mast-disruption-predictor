"""Twin divergence, frozen replication on the one-repeat sample (docs/preregistration_one_repeat_replication.md).

The lost discharges with exactly one earlier kept same-programme repeat (programme twins without a second; not in
the map) are compared with that repeat, L - K1, at the window ending 160 ms before the loss. Two hypotheses, fixed
before this sample's differences were computed:
  H1: the median cluster difference of the plasma current at 160 ms is positive;
  H2: among pairs with exactly one beam on at 160 ms (window mean at least 0.1 MW), the share in which L has the
      beam exceeds the main set's placebo share (0.618; amendment 1: two-sample form, both shares bootstrapped).
Run once; every outcome is reported.

    python scripts/twin_replication.py --counts   # amendment 1: counts and power only, before the run
    python scripts/twin_replication.py            # the run: writes RESULTS_DIR/twin_divergence/replication.txt
    python scripts/twin_replication.py --posthoc  # POST HOC, after the run was read: replication_posthoc.txt
    python scripts/twin_replication.py --campaign-mix  # counts only: campaign mix of pairs and map triplets
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_check, twin_differences as td, twin_divergence as tv  # noqa: E402
from src import config, notify  # noqa: E402

LEAD = 160
DESCRIPTIVE_LEADS = (10, 100, 200)
BEAM_ON_W = 1e5
BEAM_THRESHOLDS = (0.05e6, 0.2e6)  # descriptive only
H2_NULL = 0.618  # 298 of 482 in the main set's placebo at 160 ms, 0.1 MW (benchmark; the test uses the two-sample form)
REFERENCE = 867.0  # amendment 1: main-set case-minus-placebo median at 160 ms (A), for the size flag and "not replicated"
MAX_GAP = 6  # amendment 1: gap sensitivity, the main set's upper quartile of L - K1
MAIN_SCALE = 6200.0  # amendment 1: main-set scale at 160 ms (A), from T 4.14 with 762 clusters; for the power table
N_FLIPS = 2000
N_BOOT = 2000
SEED = 42
MIN_CLUSTERS = 30


def one_repeat_pairs(twins, triplets):
    """Programme twins whose lost shot is not in the map's triplet list: DataFrame shot_id, k1."""
    main = set(triplets["shot_id"].astype(int))
    rows = twins[~twins["shot_id"].astype(int).isin(main)]
    return pd.DataFrame({"shot_id": rows["shot_id"].astype(int).to_numpy(), "k1": rows["other"].astype(int).to_numpy()})


def pair_series(by, shot, k1, t_loss, t_from=None):
    """(lead in ms, L - K1 values (windows, signals)) on the bins both shots have, from t_from to the loss."""
    if shot not in by or k1 not in by:
        return None
    (bl, vl), (b1, v1) = by[shot], by[k1]
    common = np.intersect1d(bl, b1)
    start = -np.inf if t_from is None else t_from
    common = common[(common * td.STRIDE_S >= start - 1e-9) & (common * td.STRIDE_S < t_loss - 1e-9)]
    if not len(common):
        return None
    il, i1 = np.searchsorted(bl, common), np.searchsorted(b1, common)
    return (t_loss - common * td.STRIDE_S) * 1000, vl[il] - v1[i1], vl[il], v1[i1]


def at_lead(lead_ms, h):
    hit = np.where((lead_ms >= h - 1e-6) & (lead_ms < h + tv.STEP_MS - 1e-6))[0]
    return hit[-1] if len(hit) else None


def union_find(triplets, pairs):
    """find(shot) -> root shot of its connected component over the union of the map's triplets and the pairs."""
    parent = {}

    def find(a):
        a = int(a)
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in triplets.itertuples():
        for other in (r.k1, r.k2):
            ra, rb = find(r.shot_id), find(other)
            if ra != rb:
                parent[ra] = rb
    for r in pairs.itertuples():
        ra, rb = find(r.shot_id), find(r.k1)
        if ra != rb:
            parent[ra] = rb
    return find


MIN_DRAWS_DEFINED = 0.99  # amendment 2: at most 1% of joint draws may have a zero denominator in either arm


def joint_share_diff(rep_states, rep_comp, pl_states, pl_comp, first="L only", second="K1 only", n_boot=N_BOOT,
                     seed=SEED):
    """Amendment 2: joint whole-component bootstrap of (replication share - placebo share). States and component
    labels per unit (pair or triplet). Each draw resamples the components with replacement and applies the same
    multiplicity to both arms; eligible discordant counts are pooled per arm; a component with no eligible unit in an
    arm adds zero there; a draw with a zero denominator in either arm is undefined.
    Returns (observed difference, rep share, placebo share, defined draws, n undefined, contributing components
    replication, contributing components placebo)."""
    rep_states, pl_states = np.asarray(rep_states), np.asarray(pl_states)
    labels, inv = np.unique(np.concatenate([np.asarray(rep_comp), np.asarray(pl_comp)]), return_inverse=True)
    k = len(labels)
    rc, pc = inv[:len(rep_states)], inv[len(rep_states):]
    counts = np.zeros((4, k))
    for row, (st, comp, name) in enumerate(((rep_states, rc, first), (rep_states, rc, second),
                                            (pl_states, pc, first), (pl_states, pc, second))):
        np.add.at(counts[row], comp, (st == name).astype(float))

    def diff(m):
        up_r, dn_r, up_p, dn_p = counts @ m
        if up_r + dn_r == 0 or up_p + dn_p == 0:
            return np.nan
        return up_r / (up_r + dn_r) - up_p / (up_p + dn_p)

    ones = np.ones(k)
    up_r, dn_r, up_p, dn_p = counts @ ones
    rep_share = up_r / (up_r + dn_r) if up_r + dn_r else np.nan
    pl_share = up_p / (up_p + dn_p) if up_p + dn_p else np.nan
    rng = np.random.default_rng(seed)
    draws = np.array([diff(np.bincount(rng.integers(0, k, k), minlength=k).astype(float)) for _ in range(n_boot)])
    defined = draws[np.isfinite(draws)]
    n_rep = int(((counts[0] + counts[1]) > 0).sum())
    n_pl = int(((counts[2] + counts[3]) > 0).sum())
    return diff(ones), rep_share, pl_share, defined, n_boot - len(defined), n_rep, n_pl


def h2_joint_outcome(defined, n_undefined, n_disc, n_rep, n_pl, n_boot=N_BOOT):
    if n_disc < MIN_CLUSTERS or n_rep < MIN_CLUSTERS or n_pl < MIN_CLUSTERS:
        return "not evaluable (fewer than 30 discordant pairs or contributing components in an arm)"
    if len(defined) < MIN_DRAWS_DEFINED * n_boot:
        return f"not evaluable ({n_undefined} of {n_boot} draws undefined)"
    lo5, hi95 = np.percentile(defined, [5, 95])
    return h2_outcome(lo5, hi95, n_disc)


def joint_clusters(triplets, pairs):
    """Cluster index of each pair: connected components over the union of the map's triplets and the pairs."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb

    for r in triplets.itertuples():
        join(r.shot_id, r.k1)
        join(r.shot_id, r.k2)
    for r in pairs.itertuples():
        join(r.shot_id, r.k1)
    roots = [find(int(s)) for s in pairs["shot_id"]]
    _, idx = np.unique(roots, return_inverse=True)
    return idx


def cluster_means(x, cluster):
    x = np.asarray(x, dtype=float)
    out = []
    for c in np.unique(cluster):
        v = x[(cluster == c) & np.isfinite(x)]
        if len(v):
            out.append(v.mean())
    return np.asarray(out)


def flip_p(values, n_flips=N_FLIPS, seed=SEED):
    """One-sided p for median > 0: share of whole-cluster sign flips with a median at least the observed one."""
    values = np.asarray(values, dtype=float)
    obs = np.median(values)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, len(values)))
    return float(np.mean(np.median(signs * values, axis=1) >= obs))


def boot(values_fn, n_groups, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.array([values_fn(rng.integers(0, n_groups, n_groups)) for _ in range(n_boot)], dtype=float)


def flip_p_two_sided(values, n_flips=N_FLIPS, seed=SEED):
    values = np.asarray(values, dtype=float)
    obs = abs(np.median(values))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, len(values)))
    return float(np.mean(np.abs(np.median(signs * values, axis=1)) >= obs))


def h1_outcome(p, lo, hi, n):
    if n < MIN_CLUSTERS:
        return "not evaluable (fewer than 30 clusters)"
    if p < 0.05:
        return "replicated"
    if hi < REFERENCE:
        return "smaller than the main-set benchmark (p >= 0.05 and interval below it)"  # wording: amendment 3
    return "inconclusive"


def size_flag(lo, hi):
    """Amendment 2: a descriptive comparison with a fixed benchmark, not a between-sample test."""
    return ("interval reaches the main-set benchmark" if hi >= REFERENCE else
            "interval below the main-set benchmark")


def h2_outcome(lo5, hi95, n):
    """lo5, hi95: 5th and 95th percentiles of (new share - main placebo share) (amendment 1: two-sample form)."""
    if n < MIN_CLUSTERS:
        return "not evaluable (fewer than 30 discordant pairs)"
    if lo5 > 0:
        return "replicated"
    if hi95 < 0:
        return "contradicted"
    return "inconclusive"


def power(n, effects=(923.0, 600.0, 400.0), scale=MAIN_SCALE):
    """Approximate one-sided 5% power of the median test with n clusters: SE = 1.2533 scale / sqrt(n)."""
    from scipy.stats import norm
    se = 1.2533 * scale / np.sqrt(n)
    return se, {e: float(norm.cdf(e / se - 1.6449)) for e in effects}


def shares_by_cluster(states, cluster, first, second, n_boot=N_BOOT, seed=SEED):
    """Pooled share first / (first + second) and its whole-cluster bootstrap draws."""
    states = np.asarray(states)
    groups = [np.where(cluster == c)[0] for c in np.unique(cluster)]
    rng = np.random.default_rng(seed)

    def share(idx):
        s = states[idx]
        up, down = np.sum(s == first), np.sum(s == second)
        return up / (up + down) if up + down else np.nan

    draws = np.array([share(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]))
                      for _ in range(n_boot)])
    return share(np.arange(len(states))), draws


def beam_state(p_l, p_k, thr=BEAM_ON_W):
    if not (np.isfinite(p_l) and np.isfinite(p_k)):
        return "missing"
    a, b = p_l >= thr, p_k >= thr
    return "both on" if a and b else "both off" if not a and not b else "L only" if a else "K1 only"


def analyse(pairs, cluster, rows, label, main_placebo, find):
    """rows: per pair dict with ip, te, beam (L, K1) at LEAD and ip at the descriptive leads. main_placebo: (states,
    L shots) of the main set's placebo at LEAD and 0.1 MW ('L only' = the later kept shot has the beam); find: the
    union-component function (amendment 2)."""
    lines = [f"== {label}: {len(pairs):,} pairs with a window at {LEAD} ms, {len(np.unique(cluster)):,} clusters"]
    if not len(pairs):
        return lines + ["  not evaluable (no pairs)"]
    ip = np.array([r["ip"] for r in rows])
    dc = cluster_means(ip, cluster)
    n = len(dc)
    p = flip_p(dc)
    p2 = flip_p_two_sided(dc)
    draws = boot(lambda i: np.median(dc[i]), n)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    lines.append(f"  H1 plasma current L - K1 at {LEAD} ms: median {np.median(dc):+.0f} A ({lo:+.0f} to {hi:+.0f}); "
                 f"one-sided sign-flip p {p:.4f} (two-sided {p2:.4f}); {n:,} clusters -> {h1_outcome(p, lo, hi, n)}; "
                 f"size: {size_flag(lo, hi)} ({REFERENCE:+.0f} A, a fixed descriptive benchmark)")
    te = cluster_means([r["te"] for r in rows], cluster)
    lines.append(f"  descriptive: tracking error at {LEAD} ms, median {np.median(te):+.0f} A; {len(te):,} clusters")
    for h in DESCRIPTIVE_LEADS:
        v = cluster_means([r["lead_ip"].get(h, np.nan) for r in rows], cluster)
        if len(v):
            lines.append(f"  descriptive: plasma current at {h} ms, median {np.median(v):+.0f} A; {len(v):,} clusters")
    for thr in (BEAM_ON_W,) + BEAM_THRESHOLDS:
        st = np.array([beam_state(r["beam"][0], r["beam"][1], thr) for r in rows])
        disc = int(np.isin(st, ("L only", "K1 only")).sum())
        if thr == BEAM_ON_W:
            pl_states, pl_shots = main_placebo
            rep_comp = [find(x) for x in pairs["shot_id"]]
            pl_comp = [find(x) for x in pl_shots]
            d, sh, m_sh, defined, n_undef, n_rep, n_pl = joint_share_diff(st, rep_comp, pl_states, pl_comp)
            lo5, hi95 = np.percentile(defined, [5, 95]) if len(defined) else (np.nan, np.nan)
            from scipy.stats import binomtest
            k = int(np.sum(st == "L only"))
            bp = binomtest(k, disc, H2_NULL, alternative="greater").pvalue if disc else np.nan
            lines.append(f"  H2 beam at {LEAD} ms (0.10 MW): L has it in {k:,} of {disc:,} discordant pairs, share "
                         f"{sh:.3f}; main placebo {m_sh:.3f}; difference {d:+.3f}, joint component bootstrap 5th-95th "
                         f"percentile {lo5:+.3f} to {hi95:+.3f} ({n_undef} undefined draws; contributing components "
                         f"{n_rep:,} replication, {n_pl:,} placebo) -> "
                         f"{h2_joint_outcome(defined, n_undef, disc, n_rep, n_pl)}; exact binomial p against "
                         f"{H2_NULL} {bp:.2g} (ignores clusters and the benchmark's error)")
            counts = ", ".join(f"{x} {int(np.sum(st == x)):,}" for x in ("both on", "both off", "L only", "K1 only",
                                                                            "missing"))
            lines.append(f"    states: {counts} (missing = no beam value)")
        else:
            sh = shares_by_cluster(st, cluster, "L only", "K1 only", n_boot=1)[0]
            lines.append(f"  descriptive: beam at {thr / 1e6:.2f} MW, share {sh:.3f} of {disc:,} discordant pairs")
    return lines


def load_pairs():
    """(map triplets, one-repeat pairs, per-shot windows, loss times, flat-top start function)."""
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    triplets = pd.read_csv(os.path.join(td.OUT_DIR, "triplets.csv"))
    twins = pd.read_csv(os.path.join(twin_check.EVENTS_DIR, "programme_twins.csv"))
    labels = pd.read_csv(td.LABELS_CSV)
    t_loss = labels.set_index("shot_id")["t_quench"].to_dict()
    pairs = one_repeat_pairs(twins, triplets)
    windows, _ = sc.load_tables()
    cols = ["ip_abs", "ref", "pnbi"]
    members = set(pairs["shot_id"]) | set(pairs["k1"])
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end"] + [f"{c}_mean" for c in cols]],
                    signals=cols)
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    return triplets, pairs, by, t_loss, lambda shot: v3_runs.flat_top_start(load(shot))


def has_lead(by, r, t_loss, start):
    """Lead series of the pair (bins only are used by the counts), or None."""
    tq = t_loss.get(r.shot_id, np.nan)
    if not np.isfinite(tq):
        return None
    s = pair_series(by, r.shot_id, r.k1, float(tq), start(r.shot_id))
    if s is None or at_lead(s[0], LEAD) is None:
        return None
    return s


def counts():
    """Amendment 1: counts only, before the run (no difference is computed or printed): pairs, pairs with a window at
    LEAD, L - K1 shot gaps, clusters, pairs sharing a kept shot with the map, and the approximate power."""
    triplets, pairs, by, t_loss, start = load_pairs()
    ok = [r.Index for r in pairs.itertuples() if has_lead(by, r, t_loss, start) is not None]
    used = pairs.loc[ok].reset_index(drop=True)
    cluster = joint_clusters(triplets, used)
    main_shots = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    alone = np.array([int(k) not in main_shots for k in used["k1"]])
    gaps = (used["shot_id"] - used["k1"]).to_numpy()
    n_cl = len(np.unique(cluster))
    n_alone = len(np.unique(joint_clusters(triplets, used[alone]))) if alone.any() else 0
    n_gap = len(np.unique(joint_clusters(triplets, used[gaps <= MAX_GAP]))) if (gaps <= MAX_GAP).any() else 0
    q = np.percentile(gaps, [25, 50, 75]) if len(gaps) else [np.nan] * 3
    lines = ["Twin divergence, replication COUNTS (amendment 1; no difference computed).", "",
             f"one-repeat pairs {len(pairs):,}; with a common window at {LEAD} ms after L's flat-top start {len(used):,} "
             f"in {n_cl:,} clusters",
             f"L - K1 shot gap: median {q[1]:.0f} (quartiles {q[0]:.0f}-{q[2]:.0f}); at most {MAX_GAP} shots "
             f"{int((gaps <= MAX_GAP).sum()):,} pairs in {n_gap:,} clusters (main set: 2, 1-6)",
             f"kept shot also in the map: {int((~alone).sum()):,} pairs; not: {int(alone.sum()):,} pairs in {n_alone:,} "
             f"clusters"]
    for label, n in (("all", n_cl), ("no shared kept shot", n_alone), (f"gap at most {MAX_GAP}", n_gap)):
        if n:
            se, pw = power(n)
            lines.append(f"approximate power ({label}, {n:,} clusters; SE of the median {se:.0f} A): " +
                         ", ".join(f"{e:+.0f} A {v:.0%}" for e, v in pw.items()))
    out = "\n".join(lines)
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    with open(os.path.join(folder, "replication_counts.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    notify.send(out)


def main_placebo_states():
    """Main set's placebo at LEAD (0.1 MW): beam state per triplet ('L only' = the later kept shot K1 has the beam)
    and the triplet's lost shot (for its union component)."""
    collected, kept, _, t_loss = tv.mast_inputs()
    from scripts import saddle_correction as sc
    windows, _ = sc.load_tables()
    members = set(kept["k1"]) | set(kept["k2"])
    by = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "pnbi_mean"]], signals=["pnbi"])
    states = []
    for row, lead, *_ in collected:
        lead = np.asarray(lead, dtype=float)
        j = at_lead(lead, LEAD)
        if j is None:
            states.append("missing")
            continue
        t = float(t_loss[row.shot_id]) - lead[j] / 1000
        b = int(round(t / td.STRIDE_S))

        def val(shot):
            if shot not in by:
                return np.nan
            bins, v = by[shot]
            i = np.searchsorted(bins, b)
            return float(v[i, 0]) if i < len(bins) and bins[i] == b else np.nan
        states.append(beam_state(val(row.k1), val(row.k2)))
    return np.array(states), [int(r.shot_id) for r, *_ in collected]


def run(rows_for, used, triplets, main_shots, main_pl, lines):
    cluster = joint_clusters(triplets, used)
    find = union_find(triplets, used)
    lines += analyse(used, cluster, rows_for(np.arange(len(used))), "primary: all pairs (clusters over both samples)",
                     main_pl, find)
    alone = np.array([int(k) not in main_shots for k in used["k1"]])
    gaps = (used["shot_id"] - used["k1"]).to_numpy()
    for sel, label in ((alone, "robustness: pairs sharing no discharge with the map"),
                      (gaps <= MAX_GAP, f"robustness: L - K1 gap at most {MAX_GAP} shots")):
        idx = np.where(sel)[0]
        sub = used.iloc[idx].reset_index(drop=True)
        lines += analyse(sub, joint_clusters(triplets, sub), rows_for(idx), label, main_pl,
                         union_find(triplets, sub)) if len(idx) else \
            [f"== {label}: no pairs; not evaluable"]


KEPT_SHARE = 0.8  # post hoc: the main map's data-quality rule of post hoc 11, unchanged


def kept_low(ip_k1, ref_k1, share=KEPT_SHARE):
    """True where the kept shot's measured current is below share x |programme| (unknown values keep the pair)."""
    ip_k1, ref_k1 = np.asarray(ip_k1, dtype=float), np.abs(np.asarray(ref_k1, dtype=float))
    return np.isfinite(ip_k1) & np.isfinite(ref_k1) & (ref_k1 > 0) & (ip_k1 < share * ref_k1)


def h1_lines(rows, cluster, label):
    """H1's statistic on a subset, for the post hoc report only (no outcome label is attached)."""
    if not len(rows):
        return [f"  {label}: no pairs"]
    dc = cluster_means([r["ip"] for r in rows], cluster)
    n = len(dc)
    draws = boot(lambda i: np.median(dc[i]), n)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [f"  {label}: {len(rows):,} pairs, {n:,} clusters; median L - K1 at {LEAD} ms {np.median(dc):+.0f} A "
            f"({lo:+.0f} to {hi:+.0f}); one-sided sign-flip p {flip_p(dc):.4f} (two-sided {flip_p_two_sided(dc):.4f})"]


def posthoc(rows, used, triplets, main_shots):
    """POST HOC, after the replication's output was read (outside review); changes no outcome of the plan:
    (a) the main map's data-quality rule of post hoc 11, unchanged: drop pairs whose kept shot ran below 80% of its own
        programmed current at 160 ms; H1's statistic on the rest, all pairs and the two robustness subsets;
    (b) the complement of the no-share subset: the pairs whose kept shot is also in the map, with and without the rule.
    """
    low = kept_low([r["k1_ip"] for r in rows], [r["k1_ref"] for r in rows])
    alone = np.array([int(k) not in main_shots for k in used["k1"]])
    gaps = (used["shot_id"] - used["k1"]).to_numpy()
    lines = ["Twin divergence, REPLICATION POST HOC (after the run's output was read; labelled; changes no outcome of "
             "the frozen plan).", "",
             f"(a) Main map's data-quality rule (post hoc 11, unchanged): kept shot below {KEPT_SHARE:.0%} of its "
             f"programme at {LEAD} ms in {int(low.sum()):,} of {len(rows):,} pairs (shared kept shot "
             f"{int((low & ~alone).sum()):,}, not shared {int((low & alone).sum()):,})."]
    for sel, label in ((np.ones(len(rows), dtype=bool), "all pairs"), (alone, "no shared kept shot"),
                       (gaps <= MAX_GAP, f"gap at most {MAX_GAP}"), (~alone, "shared kept shot (complement)")):
        for rule, tag in ((np.ones(len(rows), dtype=bool), "full"), (~low, "80% rule")):
            idx = np.where(sel & rule)[0]
            sub = used.iloc[idx].reset_index(drop=True)
            lines += h1_lines([rows[i] for i in idx], joint_clusters(triplets, sub) if len(idx) else [],
                              f"{label}, {tag}")
    return lines


def campaign_mix():
    """Counts only (outside review of v12; no difference computed): the campaign mix of the replication pairs with a
    window at LEAD, next to the map's triplets with a window at LEAD (campaign of the lost shot)."""
    triplets, pairs, by, t_loss, start = load_pairs()
    labels = pd.read_csv(td.LABELS_CSV)
    camp = labels.set_index("shot_id")["campaign"].to_dict() if "campaign" in labels else {}
    rep = [camp.get(int(r.shot_id), "Unknown") for r in pairs.itertuples() if has_lead(by, r, t_loss, start) is not None]
    collected, _, _, _ = tv.mast_inputs()
    main = [camp.get(int(row.shot_id), "Unknown") for row, lead, *_ in collected
            if at_lead(np.asarray(lead, dtype=float), LEAD) is not None]
    rep_c, main_c = pd.Series(rep).fillna("Unknown").value_counts(), pd.Series(main).fillna("Unknown").value_counts()
    names = sorted(set(rep_c.index) | set(main_c.index), key=str)
    lines = [f"Twin divergence, CAMPAIGN MIX at {LEAD} ms (counts only; no difference computed): replication pairs "
             f"{len(rep):,}, map triplets {len(main):,}."]
    for n in names:
        a, b = int(rep_c.get(n, 0)), int(main_c.get(n, 0))
        lines.append(f"  {n}: replication {a:,} ({a / max(len(rep), 1):.1%}), map {b:,} ({b / max(len(main), 1):.1%})")
    out = "\n".join(lines)
    with open(os.path.join(config.RESULTS_DIR, "twin_divergence", "campaign_mix.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    notify.send(out)


def main(post=False):
    stamp = tv.run_stamp()
    triplets, pairs, by, t_loss, start = load_pairs()
    rows, keep = [], []
    for r in pairs.itertuples():
        s = has_lead(by, r, t_loss, start)
        if s is None:
            continue
        lead, diff, vl, v1 = s
        j = at_lead(lead, LEAD)
        lead_ip = {h: diff[jj, 0] for h in DESCRIPTIVE_LEADS if (jj := at_lead(lead, h)) is not None}
        te = (vl[j, 0] - abs(vl[j, 1])) - (v1[j, 0] - abs(v1[j, 1]))
        rows.append({"ip": diff[j, 0], "te": te, "beam": (vl[j, 2], v1[j, 2]), "lead_ip": lead_ip,
                     "k1_ip": v1[j, 0], "k1_ref": v1[j, 1]})
        keep.append(r.Index)
    used = pairs.loc[keep].reset_index(drop=True)
    main_shots = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    if post:
        out = "\n".join([stamp] + posthoc(rows, used, triplets, main_shots))
        with open(os.path.join(folder, "replication_posthoc.txt"), "w") as f:
            f.write(out + "\n")
        print(out)
        notify.send(out[:3900])
        return
    main_pl = main_placebo_states()
    lines = ["Twin divergence, REPLICATION on the one-repeat sample (frozen plan with amendments 1 and 2; run once).", stamp,
             "", f"One-repeat pairs: {len(pairs):,}; with a common window at {LEAD} ms after the flat-top start "
             f"{len(used):,}. Main-set placebo states at {LEAD} ms: " + ", ".join(
                 f"{x} {int(np.sum(main_pl[0] == x)):,}" for x in ("both on", "both off", "L only", "K1 only",
                                                                  "missing")) + " ('L only' = later kept shot)."]
    run(lambda idx: [rows[i] for i in idx], used, triplets, main_shots, main_pl, lines)
    out = "\n".join(lines)
    with open(os.path.join(folder, "replication.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, replication ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    if "--counts" in sys.argv:
        counts()
    elif "--campaign-mix" in sys.argv:
        campaign_mix()
    else:
        main(post="--posthoc" in sys.argv)
