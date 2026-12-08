"""Twin divergence, frozen replication on the one-repeat sample (docs/preregistration_one_repeat_replication.md).

The lost discharges with exactly one earlier kept same-programme repeat (programme twins without a second; not in
the map) are compared with that repeat, L - K1, at the window ending 160 ms before the loss. Two hypotheses, fixed
before this sample's differences were computed:
  H1: the median cluster difference of the plasma current at 160 ms is positive;
  H2: among pairs with exactly one beam on at 160 ms (window mean at least 0.1 MW), the share in which L has the
      beam exceeds 0.618 (the main set's placebo share).
Run once; every outcome is reported.

    python scripts/twin_replication.py     # writes RESULTS_DIR/twin_divergence/replication.txt and sends it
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
H2_NULL = 0.618  # 298 of 482 in the main set's placebo at 160 ms, 0.1 MW
PRIMARY_MEDIAN = 923.0  # main-set median at 160 ms (A); used only to name an inconclusive outcome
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


def h1_outcome(p, lo, hi, n):
    if n < MIN_CLUSTERS:
        return "not evaluable (fewer than 30 clusters)"
    if p < 0.05:
        return "replicated"
    if hi < PRIMARY_MEDIAN:
        return "not replicated (interval excludes the main-set median)"
    return "inconclusive"


def h2_outcome(lo5, hi95, n):
    if n < MIN_CLUSTERS:
        return "not evaluable (fewer than 30 discordant pairs)"
    if lo5 > H2_NULL:
        return "replicated"
    if hi95 < H2_NULL:
        return "contradicted"
    return "inconclusive"


def beam_state(p_l, p_k, thr=BEAM_ON_W):
    if not (np.isfinite(p_l) and np.isfinite(p_k)):
        return "missing"
    a, b = p_l >= thr, p_k >= thr
    return "both on" if a and b else "both off" if not a and not b else "L only" if a else "K1 only"


def analyse(pairs, cluster, rows, label):
    """rows: per pair dict with ip, te, beam (L, K1) at LEAD and ip at the descriptive leads."""
    lines = [f"== {label}: {len(pairs):,} pairs with a window at {LEAD} ms, {len(np.unique(cluster)):,} clusters"]
    ip = np.array([r["ip"] for r in rows])
    cl_ids = np.unique(cluster)
    groups = [np.where(cluster == c)[0] for c in cl_ids]
    dc = cluster_means(ip, cluster)
    n = len(dc)
    p = flip_p(dc) if n else np.nan
    draws = boot(lambda i: np.median(dc[i]), n) if n else np.array([np.nan])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    lines.append(f"  H1 plasma current L - K1 at {LEAD} ms: median {np.median(dc):+.0f} A ({lo:+.0f} to {hi:+.0f}); "
                 f"one-sided sign-flip p {p:.4f}; {n:,} clusters -> {h1_outcome(p, lo, hi, n)}")
    te = cluster_means([r["te"] for r in rows], cluster)
    lines.append(f"  tracking error at {LEAD} ms (descriptive): median {np.median(te):+.0f} A; {len(te):,} clusters")
    for h in DESCRIPTIVE_LEADS:
        v = cluster_means([r["lead_ip"].get(h, np.nan) for r in rows], cluster)
        if len(v):
            lines.append(f"  plasma current at {h} ms (descriptive): median {np.median(v):+.0f} A; {len(v):,} clusters")
    for thr in (BEAM_ON_W,) + BEAM_THRESHOLDS:
        st = np.array([beam_state(r["beam"][0], r["beam"][1], thr) for r in rows])

        def share(idx, st=st):
            s = st[idx]
            up, down = np.sum(s == "L only"), np.sum(s == "K1 only")
            return up / (up + down) if up + down else np.nan

        disc = int(np.isin(st, ("L only", "K1 only")).sum())
        sh = share(np.arange(len(st)))
        if thr == BEAM_ON_W:
            d = boot(lambda i: share(np.concatenate([groups[g] for g in i])), len(groups))
            lo5, hi95 = np.nanpercentile(d, [5, 95])
            from scipy.stats import binomtest
            k = int(np.sum(st == "L only"))
            bp = binomtest(k, disc, H2_NULL, alternative="greater").pvalue if disc else np.nan
            lines.append(f"  H2 beam at {LEAD} ms (0.10 MW): L has it in {k:,} of {disc:,} discordant pairs, share "
                         f"{sh:.3f}; cluster-bootstrap 90% interval {lo5:.3f} to {hi95:.3f} against {H2_NULL}; exact "
                         f"binomial p {bp:.2g} (ignores clusters) -> {h2_outcome(lo5, hi95, disc)}")
            counts = ", ".join(f"{s} {int(np.sum(st == s)):,}" for s in ("both on", "both off", "L only", "K1 only",
                                                                            "missing"))
            lines.append(f"    states: {counts}")
        else:
            lines.append(f"  beam at {thr / 1e6:.2f} MW (descriptive): share {sh:.3f} of {disc:,} discordant pairs")
    return lines


def main():
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    stamp = tv.run_stamp()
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
    rows, keep = [], []
    for r in pairs.itertuples():
        tq = t_loss.get(r.shot_id, np.nan)
        if not np.isfinite(tq):
            continue
        s = pair_series(by, r.shot_id, r.k1, float(tq), v3_runs.flat_top_start(load(r.shot_id)))
        if s is None:
            continue
        lead, diff, vl, v1 = s
        j = at_lead(lead, LEAD)
        if j is None:
            continue
        lead_ip = {}
        for h in DESCRIPTIVE_LEADS:
            jj = at_lead(lead, h)
            if jj is not None:
                lead_ip[h] = diff[jj, 0]
        te = (vl[j, 0] - abs(vl[j, 1])) - (v1[j, 0] - abs(v1[j, 1]))
        rows.append({"ip": diff[j, 0], "te": te, "beam": (vl[j, 2], v1[j, 2]), "lead_ip": lead_ip})
        keep.append(r.Index)
    used = pairs.loc[keep].reset_index(drop=True)
    cluster = joint_clusters(triplets, used)
    main_shots = set(triplets["shot_id"]) | set(triplets["k1"]) | set(triplets["k2"])
    lines = ["Twin divergence, REPLICATION on the one-repeat sample (frozen plan; run once).", stamp, "",
             f"One-repeat pairs: {len(pairs):,} lost shots with exactly one earlier kept repeat; {len(used):,} with a "
             f"common window at {LEAD} ms after the flat-top start."]
    lines += analyse(used, cluster, rows, "primary (clusters formed over both samples)")
    alone = np.array([int(k) not in main_shots for k in used["k1"]])
    lines.append(f"  pairs whose kept shot is also in the map: {int((~alone).sum()):,}")
    if alone.any():
        sub = used[alone].reset_index(drop=True)
        lines += analyse(sub, joint_clusters(triplets, sub), [rows[i] for i in np.where(alone)[0]],
                         "sensitivity: pairs sharing no discharge with the map")
    out = "\n".join(lines)
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    with open(os.path.join(folder, "replication.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, replication ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
