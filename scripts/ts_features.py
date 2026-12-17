"""Causal window features from FAIR-MAST level-2 Thomson scattering profiles (n_e, T_e on a major-radius grid).

Thomson fires about every 4.2 ms (with gaps). For each window the latest profile with time <= window end is used
(no later sample), plus the profile about 20 ms earlier for changes. From each profile (points with finite n_e > 1e18
and T_e > 5 eV):
  ts_te0, ts_ne0      core T_e (eV) and n_e (m^-3) from the data set's own core values
  ts_tpk, ts_npk      peaking: core value over the profile mean
  ts_ne_edge, ts_te_edge   n_e and T_e averaged over the outermost 4 cm of valid outboard points
  ts_gne, ts_gte      outboard gradients over the outer 10 cm of valid points (per m, from a linear fit)
  ts_nustar           edge collisionality proxy n_e_edge / T_e_edge^2 (scaled; q and R enter through the baseline)
  ts_pe_edge          edge electron pressure n_e_edge * T_e_edge (kPa)
  ts_width            outboard minus inboard valid radius (m)
  ts_inout            inboard over outboard edge density (the 4 cm averages)
  ts_dte0, ts_dne0, ts_dtpk, ts_dnu   change against the profile about 20 ms earlier
  ts_age              window end minus the profile time (s)
Real-time Thomson would add a processing delay; this is the best case for the diagnostic.

Campaigns M8 and M9 are the locked test set and are refused.
Output: MAST_HOME/data/level2/ts_features.parquet

Usage: MAST_HOME=... python scripts/ts_features.py [--campaigns M5,M6,M7] [--workers 16] [--limit N]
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

URL = "https://s3.echo.stfc.ac.uk/mast/level2/shots/{shot}.zarr"
LOCKED = ("M8", "M9")
OUT_DIR = os.path.join(config.HOME_DIR, "data", "level2")
PART_DIR = os.path.join(OUT_DIR, "ts_parts")
OUT = os.path.join(OUT_DIR, "ts_features.parquet")
PREV_S = 0.020


def profile_stats(R, ne, te, ne0, te0):
    ok = np.isfinite(ne) & np.isfinite(te) & (ne > 1e18) & (te > 5)
    nanrow = dict(ts_te0=te0, ts_ne0=ne0)
    if ok.sum() < 8:
        return nanrow
    r, n, t = R[ok], ne[ok], te[ok]
    r_in, r_out = r.min(), r.max()
    out4, in4 = r >= r_out - 0.04, r <= r_in + 0.04
    out10 = r >= r_out - 0.10
    ne_e, te_e = n[out4].mean(), t[out4].mean()
    s = dict(nanrow)
    s["ts_tpk"] = te0 / t.mean() if np.isfinite(te0) else np.nan
    s["ts_npk"] = ne0 / n.mean() if np.isfinite(ne0) else np.nan
    s["ts_ne_edge"], s["ts_te_edge"] = ne_e, te_e
    if out10.sum() >= 3:
        s["ts_gne"] = np.polyfit(r[out10], n[out10], 1)[0]
        s["ts_gte"] = np.polyfit(r[out10], t[out10], 1)[0]
    s["ts_nustar"] = (ne_e / 1e19) / (te_e / 100.0) ** 2
    s["ts_pe_edge"] = ne_e * te_e * 1.602e-19 / 1e3
    s["ts_width"] = r_out - r_in
    s["ts_inout"] = n[in4].mean() / ne_e
    return s


def one_shot(shot, t_end, retries=3):
    import xarray as xr
    for attempt in range(retries):
        try:
            try:
                ds = xr.open_zarr(URL.format(shot=shot), group="thomson_scattering", consolidated=True)
            except (FileNotFoundError, KeyError):
                return None
            R = np.asarray(ds["major_radius"].values, dtype=float)
            tt = np.asarray(ds["time"].values, dtype=float)
            ne = np.asarray(ds["n_e"].transpose("time", "major_radius").values, dtype=float)
            te = np.asarray(ds["t_e"].transpose("time", "major_radius").values, dtype=float)
            ne0 = np.asarray(ds["n_e_core"].values, dtype=float)
            te0 = np.asarray(ds["t_e_core"].values, dtype=float)
            if len(tt) < 3:
                return None
            prof = pd.DataFrame([profile_stats(R, ne[i], te[i], ne0[i], te0[i]) for i in range(len(tt))])
            i = np.searchsorted(tt, t_end, side="right") - 1           # latest profile at or before the window end
            j = np.searchsorted(tt, t_end - PREV_S, side="right") - 1  # about 20 ms earlier
            cur = prof.reindex(np.where(i >= 0, i, -1)).reset_index(drop=True)
            prv = prof.reindex(np.where(j >= 0, j, -1)).reset_index(drop=True)
            out = cur.copy()
            for a, b in (("ts_dte0", "ts_te0"), ("ts_dne0", "ts_ne0"), ("ts_dtpk", "ts_tpk"), ("ts_dnu", "ts_nustar")):
                if b in cur:
                    out[a] = cur[b] - prv[b]
            out["ts_age"] = np.where(i >= 0, t_end - tt[np.maximum(i, 0)], np.nan)
            out.insert(0, "t_end", t_end)
            out.insert(0, "shot_id", shot)
            return out
        except Exception:   # network hiccups: back off and retry
            time.sleep(2 * 2 ** attempt)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaigns", default="M5,M6,M7")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    camps = [c for c in a.campaigns.split(",") if c]
    assert not any(c in LOCKED for c in camps), "M8-M9 are locked"
    from src.data import load_shot_table
    table = load_shot_table().set_index("shot_id")
    win = pd.read_parquet(os.path.join(config.PROCESSED_DIR, "windows.parquet"), columns=["shot_id", "t_end"])
    win = win[win["shot_id"].map(table["campaign"]).isin(camps)]
    jobs = [(int(s), np.sort(g["t_end"].to_numpy())) for s, g in win.groupby("shot_id")]
    os.makedirs(PART_DIR, exist_ok=True)
    done = {int(f.split(".")[0]) for f in os.listdir(PART_DIR)}
    jobs = [j for j in jobs if j[0] not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"ts features: {len(jobs)} shots to read", flush=True)
    t0, missing = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_shot, s, te): s for s, te in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            s = futs[fu]
            out = fu.result()
            if out is None:
                missing += 1
                out = pd.DataFrame({"shot_id": [s], "t_end": [np.nan]})
            out.to_parquet(os.path.join(PART_DIR, f"{s}.parquet"))
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)} shots, {missing} without Thomson, {time.time() - t0:.0f} s", flush=True)
    parts = [pd.read_parquet(os.path.join(PART_DIR, f)) for f in os.listdir(PART_DIR)]
    out = pd.concat(parts, ignore_index=True).dropna(subset=["t_end"])
    out.to_parquet(OUT)
    cols = [c for c in out.columns if c.startswith("ts_")]
    cov = out[cols].notna().groupby(out["shot_id"].map(table["campaign"])).mean().round(2)
    print(f"ts features: {out['shot_id'].nunique()} shots, {len(out)} windows -> {OUT}\ncoverage:\n{cov.T.to_string()}",
          flush=True)


if __name__ == "__main__":
    main()
