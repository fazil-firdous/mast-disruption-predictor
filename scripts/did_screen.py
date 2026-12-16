"""Within-shot difference-in-differences screen: which features change before a loss, and how early?

Development campaigns only (M5-M7); M8-M9 are dropped before anything is read.

For a feature x and a shot s with reference time T_s (the loss time t_disrupt, or a pseudo-event in a clean shot):
  b_s       median of x over windows ending in [ft0 + 20, ft0 + 70] ms (early programmed flat-top; ft0 from the
            shot table's plasma_flat_top_start_time)
  D_s(L)    x at the last window ending at or before T_s - L, minus b_s; used only if that window ends after the
            baseline stretch (ft0 + 70 ms), so every comparison is inside the flat-top
  delta_s(L) = D_s(L) - mean over the shot's controls c of D_c(L)
Controls: clean shots from the same run day (else the nearest clean shot numbers), still alive with windows at
T'_c = ft0_c + (T_s - ft0_s); their pseudo-event is T'_c. Up to N_CONTROLS per loss.
delta is standardised by the clean shots' median within-flat-top MAD of (x - b). The mean of delta over losses,
with a run-day cluster bootstrap and a simultaneous (max-T over leads) 95% band, gives each feature's curve.
Population onset L* = the largest lead L such that the band excludes 0 on the same side at every lead <= L.

Placebo: the same estimator with clean shots playing the losses (their pseudo-events drawn the same way). The share
of features flagged at >= 100 ms in the placebo run is the screen's false-positive rate.

Usage: MAST_HOME=... python scripts/did_screen.py [--features PATH] [--out DIR] [--placebo]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402
import dev_l1  # noqa: E402

LEADS_MS = np.array([10, 20, 30, 50, 75, 100, 150, 200, 250, 300])
BASE_MS = (20, 70)
N_CONTROLS = 5
N_BOOT = 1000
SEED = config.RANDOM_SEED
SKIP = {"shot_id", "t_end", "t_start", "label", "disrupted", "t_disrupt", "t_quench", "near_quench", "termination",
        "candidate", "clear", "note", "campaign", "split", "split_temporal", "day", "t_since_start"}


def feature_columns(win):
    cols = [c for c in win.columns if c not in SKIP and not c.startswith("has_")
            and pd.api.types.is_numeric_dtype(win[c])]
    return cols


def per_shot(win, cols, ft0):
    """shot -> (t_end array, feature matrix, baseline vector, flat-top start)."""
    out = {}
    for sid, g in win.groupby("shot_id"):
        f0 = ft0.get(sid, np.nan)
        if not np.isfinite(f0):
            continue
        g = g.sort_values("t_end")
        t = g["t_end"].to_numpy()
        X = g[cols].to_numpy(dtype=float)
        sel = (t >= f0 + BASE_MS[0] / 1e3) & (t <= f0 + BASE_MS[1] / 1e3)
        if sel.sum() < 3:
            continue
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b = np.nanmedian(X[sel], axis=0)
        out[sid] = (t, X, b, f0)
    return out


def at_leads(entry, T):
    """D(L) for every lead: feature at the last window ending <= T - L, minus baseline; NaN if not past baseline."""
    t, X, b, f0 = entry
    tl = T - LEADS_MS / 1e3
    idx = np.searchsorted(t, tl + 1e-9, side="right") - 1
    ok = (idx >= 0) & (tl >= f0 + BASE_MS[1] / 1e3) & (t[np.clip(idx, 0, None)] > tl - 0.006)
    D = np.full((len(LEADS_MS), X.shape[1]), np.nan)
    D[ok] = X[idx[ok]] - b
    return D


def scale(shots, clean_ids, cols):
    mads = []
    for sid in clean_ids:
        if sid not in shots:
            continue
        t, X, b, f0 = shots[sid]
        sel = t > f0 + BASE_MS[1] / 1e3
        if sel.sum() < 5:
            continue
        with np.errstate(all="ignore"):
            r = X[sel] - b
            mads.append(np.nanmedian(np.abs(r - np.nanmedian(r, 0)), 0))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = np.nanmedian(np.array(mads), axis=0) * 1.4826
    return np.where(s > 0, s, np.nan)


def controls_for(sid, T, shots, meta, clean_ids, rng):
    """Clean shots of the same day (else nearest shot numbers) alive at the matched flat-top time."""
    f0 = shots[sid][3]
    day = meta.at[sid, "day"]
    pool = [c for c in clean_ids if c != sid and c in shots and meta.at[c, "day"] == day]
    if len(pool) < 2:
        near = sorted((abs(c - sid), c) for c in clean_ids if c != sid and c in shots)[:40]
        pool = [c for _, c in near]
    out = []
    for c in rng.permutation(pool):
        tc, _, _, f0c = shots[c]
        Tc = f0c + (T - f0)
        if tc[-1] >= Tc - 1e-9:
            out.append((c, Tc))
        if len(out) >= N_CONTROLS:
            break
    return out


def screen(cases, shots, meta, clean_ids, cols, sc, rng):
    deltas, days = [], []
    for sid, T in cases:
        ctl = controls_for(sid, T, shots, meta, clean_ids, rng)
        if not ctl:
            continue
        Ds = at_leads(shots[sid], T)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Dc = np.nanmean(np.stack([at_leads(shots[c], Tc) for c, Tc in ctl]), axis=0)
        deltas.append((Ds - Dc) / sc)
        days.append(meta.at[sid, "day"])
    A = np.stack(deltas)          # cases x leads x features
    return A, np.array(days)


def summarise(A, days, cols, rng):
    import warnings
    warnings.simplefilter("ignore")
    mean = np.nanmean(A, 0)
    n = np.sum(np.isfinite(A), 0)
    ud, inv = np.unique(days, return_inverse=True)
    boots = np.empty((N_BOOT,) + mean.shape)
    for k in range(N_BOOT):
        pick = rng.integers(0, len(ud), len(ud))
        w = np.bincount(pick, minlength=len(ud))[inv].astype(float)
        num = np.nansum(A * w[:, None, None], 0)
        den = np.sum(np.isfinite(A) * w[:, None, None], 0)
        boots[k] = num / np.where(den > 0, den, np.nan)
    se = np.nanstd(boots, 0)
    tmax = np.nanmax(np.abs(boots - mean) / se, axis=1)           # per bootstrap, per feature: max over leads
    crit = np.nanpercentile(tmax, 95, axis=0)                      # per feature
    lo, hi = mean - crit * se, mean + crit * se
    rows = []
    for j, c in enumerate(cols):
        sign = 0
        onset = 0
        for i, L in enumerate(LEADS_MS):
            s = 1 if lo[i, j] > 0 else (-1 if hi[i, j] < 0 else 0)
            if s == 0 or (sign and s != sign):
                break
            sign, onset = s, L
        row = {"feature": c, "onset_ms": int(onset), "sign": sign, "crit": float(crit[j])}
        for i, L in enumerate(LEADS_MS):
            row[f"d{L}"] = float(mean[i, j])
            row[f"n{L}"] = int(n[i, j])
        rows.append(row)
    res = pd.DataFrame(rows)
    res["abs_d100"] = res["d100"].abs()
    return res.sort_values(["onset_ms", "abs_d100"], ascending=False).drop(columns="abs_d100")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.join(config.HOME_DIR, "data", "level1", "l1_features_dev.parquet"))
    ap.add_argument("--out", default=os.path.join(config.HOME_DIR, "dev_l1"))
    ap.add_argument("--placebo", action="store_true")
    ap.add_argument("--campaigns", nargs="+", default=["M5", "M6", "M7"])
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    win, shots_tab = dev_l1.load(a.features, config.HORIZON_MS)
    win = win[win["campaign"].isin(a.campaigns)]
    from src.data import load_shot_table
    table = load_shot_table().set_index("shot_id")
    ft0 = table["plasma_flat_top_start_time"].to_dict()
    meta = shots_tab.set_index("shot_id")
    cols = feature_columns(win)
    shots = per_shot(win, cols, ft0)
    dis = shots_tab[shots_tab["disrupted"] & shots_tab["campaign"].isin(a.campaigns)]
    clean_ids = [int(s) for s in shots_tab.loc[~shots_tab["disrupted"] & shots_tab["campaign"].isin(a.campaigns),
                                                  "shot_id"]]
    sc = scale(shots, clean_ids, cols)
    if a.placebo:
        pseudo = rng.choice([c for c in clean_ids if c in shots], size=min(len(dis), len(clean_ids)), replace=False)
        cases = []
        for c in pseudo:
            t, _, _, f0 = shots[c]
            span = t[-1] - (f0 + BASE_MS[1] / 1e3)
            if span > 0.02:
                cases.append((c, f0 + BASE_MS[1] / 1e3 + rng.uniform(0.02, span)))
        pool = [c for c in clean_ids if c not in set(pseudo)]
    else:
        cases = [(int(r.shot_id), float(r.t_disrupt)) for r in dis.itertuples() if int(r.shot_id) in shots]
        pool = clean_ids
    A, days = screen(cases, shots, meta, pool, cols, sc, rng)
    res = summarise(A, days, cols, rng)
    os.makedirs(a.out, exist_ok=True)
    tag = "placebo" if a.placebo else "losses"
    res.to_csv(os.path.join(a.out, f"did_screen_{tag}.csv"), index=False)
    flagged = (res["onset_ms"] >= 100).mean()
    print(f"{tag}: {len(A)} cases, {len(cols)} features; share with onset >= 100 ms: {flagged:.3f}; >= 50 ms: "
          f"{(res['onset_ms'] >= 50).mean():.3f}")
    show = ["feature", "onset_ms", "sign"] + [f"d{L}" for L in LEADS_MS] + ["n100", "n200"]
    print(res[show].head(40).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
