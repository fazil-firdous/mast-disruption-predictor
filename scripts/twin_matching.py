"""Twin divergence, amendment 7 (docs/preregistration_twin_divergence.md; descriptive and secondary): how well the
programmed current is matched at each lead, and the map on cell-matched cells only.

    python scripts/twin_matching.py

For each triplet and lead bin: |ref_L - ref_K1| / max(peak ref_L, peak ref_K1) (case) and the same for K1 - K2
(placebo), from the window means of the programmed current on the triplet's common bins, peaks over those bins.
Reported per lead: the share of triplets above 0.10. Secondary map: only cells where both mismatches are at most 0.10.
Writes RESULTS_DIR/twin_divergence/matching.txt and matching.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import twin_differences as td, twin_divergence as tv
from src import config, notify

LIMIT = 0.10


def relative(a, b):
    """|a - b| / max(peak |a|, peak |b|) per bin; NaN where the peak is zero."""
    peak = max(np.nanmax(np.abs(a)) if len(a) else 0.0, np.nanmax(np.abs(b)) if len(b) else 0.0)
    if not np.isfinite(peak) or peak <= 0:
        return np.full(len(a), np.nan)
    return np.abs(a - b) / peak


def ref_mismatch(by_ref, row, t_loss, t_from=None):
    """(lead ms, case mismatch, placebo mismatch) on the triplet's common bins, as td.series selects them."""
    if any(shot not in by_ref for shot in (row.shot_id, row.k1, row.k2)):
        return None
    (bl, vl), (b1, v1), (b2, v2) = by_ref[row.shot_id], by_ref[row.k1], by_ref[row.k2]
    common = np.intersect1d(np.intersect1d(bl, b1), b2)
    start = -np.inf if t_from is None else t_from
    common = common[(common * td.STRIDE_S >= start - 1e-9) & (common * td.STRIDE_S < t_loss - 1e-9)]
    if len(common) == 0:
        return None
    il, i1, i2 = (np.searchsorted(b, common) for b in (bl, b1, b2))
    l_, k1, k2 = vl[il, 0], v1[i1, 0], v2[i2, 0]
    return (t_loss - common * td.STRIDE_S) * 1000, relative(l_, k1), relative(k1, k2)


def per_lead(mism, leads):
    """(case, placebo): arrays (leads, triplets) of the mismatch at each lead's bin; NaN where there is none."""
    case = np.full((len(leads), len(mism)), np.nan)
    ctrl = np.full_like(case, np.nan)
    for j, m in enumerate(mism):
        if m is None:
            continue
        lead_ms, c, k = m
        for i, h in enumerate(leads):
            hit = np.where((lead_ms >= h - 1e-6) & (lead_ms < h + tv.STEP_MS - 1e-6))[0]
            if len(hit):
                case[i, j], ctrl[i, j] = c[hit[-1]], k[hit[-1]]
    return case, ctrl


def mask_for(case, ctrl, n_signals):
    """Keep-mask (signals, leads, triplets): cells where both mismatches are known and at most LIMIT."""
    ok = np.isfinite(case) & np.isfinite(ctrl) & (case <= LIMIT) & (ctrl <= LIMIT)
    return np.broadcast_to(ok, (n_signals,) + ok.shape).copy()


def share_rows(case, ctrl, leads, family):
    rows = []
    for i, h in enumerate(leads):
        c, k = case[i][np.isfinite(case[i])], ctrl[i][np.isfinite(ctrl[i])]
        rows.append({"family": family, "lead_ms": h, "triplets": len(c),
                     "case_above": float(np.mean(c > LIMIT)) if len(c) else np.nan,
                     "placebo_above": float(np.mean(k > LIMIT)) if len(k) else np.nan,
                     "case_median": float(np.median(c)) if len(c) else np.nan,
                     "placebo_median": float(np.median(k)) if len(k) else np.nan})
    return rows


def main():
    from scripts import saddle_correction as sc, v3_runs
    from src import extras
    collected, kept, _, t_loss = tv.mast_inputs()
    windows, _ = sc.load_tables()
    members = set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"])
    by_ref = td.by_shot(windows[windows["shot_id"].isin(members)][["shot_id", "t_end", "ref_mean"]], signals=["ref"])
    load = lambda shot: extras.load_extras(int(shot), allow_download=False)  # noqa: E731
    mism = []
    for row, *_ in collected:
        mism.append(ref_mismatch(by_ref, row, float(t_loss[row.shot_id]), v3_runs.flat_top_start(load(row.shot_id))))
    names = list(td.SIGNALS)
    rows, mask = [], {}
    fixed = tv.far_cohort(collected)
    for fam, leads in (("main", tv.MAIN_LEADS), ("far", tv.FAR_LEADS)):
        case, ctrl = per_lead(mism, leads)
        if fam == "far":
            case[:, ~fixed], ctrl[:, ~fixed] = np.nan, np.nan
        rows += share_rows(case, ctrl, leads, fam)
        mask[(fam, "case")] = mask[(fam, "placebo")] = mask_for(case, ctrl, len(names))
    table = pd.DataFrame(rows)
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    os.makedirs(folder, exist_ok=True)
    table.to_csv(os.path.join(folder, "matching.csv"), index=False)
    lines = ["Twin divergence, programme match per cell (amendment 7). Mismatch = |ref_a - ref_b| / larger peak of the "
             f"two on the triplet's common bins; share of triplets above {LIMIT:.2f}, case (L - K1) and placebo "
             "(K1 - K2), and the medians."]
    for r in table.itertuples():
        lines.append(f"  {r.family} {r.lead_ms:>4} ms: {r.triplets:,} triplets; above {LIMIT:.2f}: case "
                     f"{r.case_above:.1%}, placebo {r.placebo_above:.1%}; median {r.case_median:.3f} / "
                     f"{r.placebo_median:.3f}")
    res = tv.analyse(collected, tv.clusters(kept), len(names), n_boot=0, mask=mask)
    lines += ["", "SECONDARY (not confirmatory): cell-matched map, only cells where both mismatches are at most "
              f"{LIMIT:.2f}"]
    lines += tv.map_text("cell-matched", res, tv.verdicts(res, names), names)
    out = "\n".join(lines)
    with open(os.path.join(folder, "matching.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Twin divergence, programme match ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
