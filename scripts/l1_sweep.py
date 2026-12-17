"""Screen every level-1 diagnostic for early disruption warning (M5-M7 only; M8-M9 stay locked).

For a sample of shots (rule-v1 classes from scripts/rule_v1.py), read each level-1 group over the flat top and take,
for every time-resolved signal (2-D signals: the mean and the spread over channels):
  LOSS shots:     20 ms windows ending L ms before t_d, for L in LEADS_MS
  END/SMOOTH:     20 ms windows ending at flat-top ages drawn from the LOSS ages (so both sides are compared at
                  similar times in the pulse); the window's age is kept so the analysis can control for it
and per window: mean, std, and the change of the mean against the window 100 ms earlier.

Output: MAST_HOME/l1_sweep/points.parquet (one row per shot and point, one column per group:signal:stat).
The ranking (AUC per feature, lead and campaign) is done by --analyse, which reads that file.

Usage: MAST_HOME=... python scripts/l1_sweep.py --per-class 250 --campaigns M7 [--workers 16]
       MAST_HOME=... python scripts/l1_sweep.py --analyse
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402

URL = "https://s3.echo.stfc.ac.uk/mast/level1/shots/{shot}.zarr"
GROUPS = ["ama", "esm", "ane", "aim", "xim", "ahx", "xsx", "asm", "aga", "amh", "anb", "amc", "amb", "amm", "efm"]
LEADS_MS = (10, 30, 100, 200)
WIN = 0.020
PREV = 0.100
OUT_DIR = os.path.join(config.HOME_DIR, "l1_sweep")
LOCKED = ("M8", "M9")


def time_dim(ds, var):
    for d in var.dims:
        if d in ds.variables and ds[d].ndim == 1 and ds[d].size > 100:
            t = np.asarray(ds[d].values)
            if np.issubdtype(t.dtype, np.number) and -1 < np.nanmin(t) < 0.5 and 0.2 < np.nanmax(t) < 5:
                return d
    return None


def group_series(ds, t_lo, t_hi):
    """{signal name: (t, values)} over [t_lo, t_hi]; 2-D signals become channel mean and channel spread."""
    out = {}
    for name, v in ds.data_vars.items():
        if v.ndim not in (1, 2) or not np.issubdtype(v.dtype, np.number):
            continue
        td = time_dim(ds, v)
        if td is None:
            continue
        t = np.asarray(ds[td].values, dtype=np.float64)
        if len(t) < 2 or np.nanmedian(np.diff(t)) > 0.0051:
            continue
        idx = np.flatnonzero((t >= t_lo) & (t <= t_hi))
        if len(idx) < 5:
            continue
        x = np.asarray(v.isel({td: slice(idx[0], idx[-1] + 1)}).transpose(td, ...).values, dtype=np.float64)
        tt = t[idx[0]:idx[-1] + 1]
        if x.ndim == 1:
            out[name] = (tt, x)
        else:
            with np.errstate(all="ignore"):
                out[name + "|chmean"] = (tt, np.nanmean(x, axis=1))
                out[name + "|chspread"] = (tt, np.nanstd(x, axis=1))
    return out


def stats_at(series, te):
    row = {}
    for name, (t, x) in series.items():
        sel = (t > te - WIN) & (t <= te)
        prev = (t > te - PREV - WIN) & (t <= te - PREV)
        if sel.sum() < 3:
            continue
        xs = x[sel]
        if not np.isfinite(xs).any():
            continue
        with np.errstate(all="ignore"):
            m = np.nanmean(xs)
            row[f"{name}:mean"] = m
            row[f"{name}:std"] = np.nanstd(xs)
            if prev.sum() >= 3:
                row[f"{name}:chg"] = m - np.nanmean(x[prev])
    return row


def one_shot(r, points, retries=3):
    import xarray as xr
    t_lo = min(points) - PREV - WIN - 0.005
    t_hi = max(points) + 0.001
    feats = [dict() for _ in points]
    for g in GROUPS:
        for attempt in range(retries):
            try:
                try:
                    ds = xr.open_zarr(URL.format(shot=r.shot_id), group=g, consolidated=True)
                except (FileNotFoundError, KeyError):
                    break
                series = group_series(ds, t_lo, t_hi)
                for i, te in enumerate(points):
                    feats[i].update({f"{g}:{k}": v for k, v in stats_at(series, te).items()})
                break
            except Exception:   # network hiccups: back off and retry, then give up on this group
                time.sleep(2 * 2 ** attempt)
    return feats


def sample_points(cls, per_class, seed):
    rng = np.random.default_rng(seed)
    pos = cls[cls["cls"] == "LOSS"]
    neg = cls[cls["cls"] != "LOSS"]
    pos = pos.sample(min(per_class, len(pos)), random_state=rng.integers(1 << 30))
    neg = neg.sample(min(per_class, len(neg)), random_state=rng.integers(1 << 30))
    plan = []
    ages = []
    for r in pos.itertuples():
        pts = [(L, r.t_d - L / 1e3) for L in LEADS_MS if r.t_d - L / 1e3 >= r.t_ft0 + 0.030]
        ages += [te - r.t_ft0 for _, te in pts]
        if pts:
            plan.append((r, pts))
    ages = np.array(ages)
    for r in neg.itertuples():
        room = ages[(ages >= 0.030) & (r.t_ft0 + ages <= r.w_end)]
        if len(room) == 0:
            continue
        a = rng.choice(room, size=min(2, len(room)), replace=False)
        plan.append((r, [(0, r.t_ft0 + x) for x in a]))
    return plan


def collect(a):
    cls = pd.read_parquet(os.path.join(config.HOME_DIR, "rule_v1", f"shot_classes_{a.tag}.parquet"))
    camps = [c for c in a.campaigns.split(",") if c not in LOCKED]
    cls = cls[cls["campaign"].isin(camps) & cls["cls"].isin(["LOSS", "END", "SMOOTH"])]
    os.makedirs(os.path.join(OUT_DIR, "parts"), exist_ok=True)
    plan = []
    for camp in camps:
        plan += sample_points(cls[cls["campaign"] == camp], a.per_class, a.seed)
    done = {f.split(".")[0] for f in os.listdir(os.path.join(OUT_DIR, "parts"))}
    plan = [p for p in plan if str(p[0].shot_id) not in done]
    print(f"l1 sweep: {len(plan)} shots to read", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_shot, r, [te for _, te in pts]): (r, pts) for r, pts in plan}
        for i, f in enumerate(as_completed(futs), 1):
            r, pts = futs[f]
            try:
                feats = f.result()
            except Exception as err:
                print(f"  failed {r.shot_id}: {err!r}", flush=True)
                continue
            rows = [dict(shot_id=r.shot_id, campaign=r.campaign, cls=r.cls, lead_ms=L, t=te, age=te - r.t_ft0, **ft)
                    for (L, te), ft in zip(pts, feats)]
            pd.DataFrame(rows).to_parquet(os.path.join(OUT_DIR, "parts", f"{r.shot_id}.parquet"))
            if i % 50 == 0:
                print(f"  {i}/{len(futs)} shots, {time.time() - t0:.0f} s", flush=True)
    parts = [pd.read_parquet(os.path.join(OUT_DIR, "parts", f)) for f in os.listdir(os.path.join(OUT_DIR, "parts"))]
    pd.concat(parts, ignore_index=True).to_parquet(os.path.join(OUT_DIR, "points.parquet"))
    print("l1 sweep: points written", flush=True)


def analyse(a):
    from sklearn.metrics import roc_auc_score
    d = pd.read_parquet(os.path.join(OUT_DIR, "points.parquet"))
    feats = [c for c in d.columns if ":" in c]
    rows = []
    for camp, g in d.groupby("campaign"):
        neg = g[g["cls"] != "LOSS"]
        for L in LEADS_MS:
            pos = g[(g["cls"] == "LOSS") & (g["lead_ms"] == L)]
            both = pd.concat([pos, neg])
            y = (both["cls"] == "LOSS").to_numpy()
            if y.sum() < 30:
                continue
            rows.append(dict(campaign=camp, lead=L, feature="age", auc=roc_auc_score(y, both["age"]),
                             n_pos=int(y.sum()), cover=1.0))
            for f in feats:
                v = both[f].to_numpy(dtype=float)
                ok = np.isfinite(v)
                if ok.sum() < 60 or y[ok].sum() < 20 or (~y[ok]).sum() < 20:
                    continue
                rows.append(dict(campaign=camp, lead=L, feature=f, auc=roc_auc_score(y[ok], v[ok]),
                                 n_pos=int(y[ok].sum()), cover=ok.mean()))
    r = pd.DataFrame(rows)
    r["sep"] = (r["auc"] - 0.5).abs() + 0.5
    r.to_parquet(os.path.join(OUT_DIR, "auc.parquet"))
    piv = r.pivot_table(index=["feature", "lead"], columns="campaign", values="auc")
    camps = list(piv.columns)
    if len(camps) > 1:   # replicated: same direction in every campaign; rank by the weakest campaign
        same = piv[camps].notna().all(axis=1) & (np.sign(piv[camps] - 0.5).nunique(axis=1) == 1)
        piv["min_sep"] = (piv[camps] - 0.5).abs().min(axis=1) + 0.5
        piv = piv[same]
    else:
        piv["min_sep"] = (piv[camps[0]] - 0.5).abs() + 0.5
    for L in LEADS_MS:
        top = piv.xs(L, level="lead").sort_values("min_sep", ascending=False).head(a.top)
        print(f"\n== lead {L} ms: top features by AUC (age alone: "
              + ", ".join(f"{c} {piv.loc[('age', L), c]:.3f}" for c in camps if ('age', L) in piv.index) + ")")
        print(top.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--campaigns", default="M7")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    analyse(a) if a.analyse else collect(a)


if __name__ == "__main__":
    main()
