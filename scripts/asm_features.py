"""Causal window features from the FAIR-MAST level-1 saddle-coil group (asm): the n=1 locked-mode amplitude and phase.

The asm group holds the outboard saddle coils (sad_m, 0.2 ms) and the differences of toroidally opposite pairs
(sad_d01_1-7, sad_d02_2-8, sad_d03_4-10, sad_d04_5-11, sad_d05_6-12; coil 9 is missing). With coil k at toroidal angle
phi_k = (k - 1) * 30 deg, an n=1 field gives d_k = a cos(phi_k) + b sin(phi_k), so a least-squares fit of the five
differences at every sample gives the n=1 amplitude A = sqrt(a^2 + b^2) (mT) and phase theta = atan2(b, a).
The group's own ratings (hm_rating, out_nn_rating, out_theta_deviation) are not used: they come from post-shot
analysis and may look at later samples.

Per window (samples at or before the window end only):
  asm_n1          mean A over the last 5 ms
  asm_n1_20       mean A over the last 20 ms
  asm_n1_max      max A over the last 5 ms
  asm_n1_d15      change of the 5 ms mean A over the last 15 ms
  asm_n1_rel      5 ms mean A over the median of the previous 200 ms, minus 1
  asm_phvel       amplitude-weighted mean |d theta/dt| over the last 5 ms, rad/ms (a locked mode does not rotate)
  asm_lock        resultant length of exp(i theta) over the last 5 ms (1 = steady phase)
  asm_spread      mean over the last 5 ms of the spread of the eleven saddle signals, mT

Campaigns M8 and M9 are the locked test set and are refused.
Output: MAST_HOME/data/level1/asm_features.parquet (shot_id, t_end, asm_*).

Usage: MAST_HOME=... python scripts/asm_features.py [--campaigns M5,M6,M7] [--workers 24] [--limit N]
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
PAIRS = {"sad_d01_1-7": 1, "sad_d02_2-8": 2, "sad_d03_4-10": 4, "sad_d04_5-11": 5, "sad_d05_6-12": 6}
LOCKED = ("M8", "M9")
OUT = os.path.join(config.HOME_DIR, "data", "level1", "asm_features.parquet")
PART_DIR = os.path.join(config.HOME_DIR, "data", "level1", "asm_parts")
COLS = ["asm_n1", "asm_n1_20", "asm_n1_max", "asm_n1_d15", "asm_n1_rel", "asm_phvel", "asm_lock", "asm_spread"]


def n1_fit(ds):
    """time, amplitude, phase of the n=1 fit to the opposite-pair differences."""
    t = np.asarray(ds["time"].values, dtype=np.float64)
    phi = np.deg2rad([(k - 1) * 30.0 for k in PAIRS.values()])
    d = np.vstack([np.asarray(ds[v].values, dtype=np.float64) for v in PAIRS])          # (5, nt)
    m = np.column_stack([np.cos(phi), np.sin(phi)])                                       # (5, 2)
    ok = np.isfinite(d).all(axis=0)
    ab = np.full((2, d.shape[1]), np.nan)
    ab[:, ok] = np.linalg.lstsq(m, d[:, ok], rcond=None)[0]
    amp = np.hypot(ab[0], ab[1])
    th = np.arctan2(ab[1], ab[0])
    spread = np.nanstd(np.asarray(ds["sad_m"].transpose("time", ...).values, dtype=np.float64), axis=1)
    return t, amp, th, spread


def window_features(t, amp, th, spread, t_end):
    """features at each window end from samples with t <= t_end (cumulative sums; NaN-safe)."""
    dt = np.median(np.diff(t))
    good = np.isfinite(amp)
    a0 = np.where(good, amp, 0.0)
    ca, cn = np.concatenate([[0], np.cumsum(a0)]), np.concatenate([[0], np.cumsum(good)])
    s0 = np.where(np.isfinite(spread), spread, 0.0)
    cs, csn = np.concatenate([[0], np.cumsum(s0)]), np.concatenate([[0], np.cumsum(np.isfinite(spread))])
    # phase: amplitude-weighted |wrapped d theta| per ms, and the resultant of exp(i theta)
    dth = np.abs(np.angle(np.exp(1j * np.diff(th, prepend=th[:1]))))
    w = np.where(good, a0, 0.0)
    cw, cwd = np.concatenate([[0], np.cumsum(w)]), np.concatenate([[0], np.cumsum(np.where(good, w * np.nan_to_num(dth), 0))])
    ec = np.where(good, np.cos(th), 0.0)
    es = np.where(good, np.sin(th), 0.0)
    cc, csn2 = np.concatenate([[0], np.cumsum(ec)]), np.concatenate([[0], np.cumsum(es)])

    def idx(x):
        return np.searchsorted(t, x, side="right")

    hi = idx(t_end)

    def mean_over(cum, cnt, ms):
        lo = idx(t_end - ms / 1e3)
        n = cnt[hi] - cnt[lo]
        with np.errstate(all="ignore"):
            return np.where(n >= 3, (cum[hi] - cum[lo]) / n, np.nan)

    f = {}
    f["asm_n1"] = mean_over(ca, cn, 5)
    f["asm_n1_20"] = mean_over(ca, cn, 20)
    lo5 = idx(t_end - 0.005)
    f["asm_n1_max"] = np.array([np.nanmax(amp[a:b]) if b - a >= 3 and np.isfinite(amp[a:b]).any() else np.nan
                                for a, b in zip(lo5, hi)])
    hi15 = idx(t_end - 0.015)
    lo15 = idx(t_end - 0.020)
    n15 = cn[hi15] - cn[lo15]
    with np.errstate(all="ignore"):
        prev = np.where(n15 >= 3, (ca[hi15] - ca[lo15]) / n15, np.nan)
    f["asm_n1_d15"] = f["asm_n1"] - prev
    lo200 = idx(t_end - 0.200)
    med = np.array([np.nanmedian(amp[a:b]) if b - a >= 10 and np.isfinite(amp[a:b]).any() else np.nan
                    for a, b in zip(lo200, hi)])
    with np.errstate(all="ignore"):
        f["asm_n1_rel"] = f["asm_n1"] / np.maximum(med, 1e-3) - 1
        sw = cw[hi] - cw[lo5]
        f["asm_phvel"] = np.where(sw > 0, (cwd[hi] - cwd[lo5]) / sw / (dt * 1e3), np.nan)
        n5 = cn[hi] - cn[lo5]
        f["asm_lock"] = np.where(n5 >= 3, np.hypot(cc[hi] - cc[lo5], csn2[hi] - csn2[lo5]) / n5, np.nan)
    f["asm_spread"] = mean_over(cs, csn, 5)
    return f


def one_shot(shot, t_end, retries=3):
    import xarray as xr
    for attempt in range(retries):
        try:
            try:
                ds = xr.open_zarr(URL.format(shot=shot), group="asm", consolidated=True)
            except (FileNotFoundError, KeyError):
                return None
            if not all(v in ds.data_vars for v in PAIRS) or "sad_m" not in ds.data_vars:
                return None
            t, amp, th, spread = n1_fit(ds)
            if len(t) < 50:
                return None
            f = window_features(t, amp, th, spread, t_end)
            return pd.DataFrame({"shot_id": shot, "t_end": t_end, **f})
        except Exception:   # network hiccups: back off and retry
            time.sleep(2 * 2 ** attempt)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaigns", default="M5,M6,M7")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="first N shots only (a quick check)")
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
    print(f"asm features: {len(jobs)} shots to read", flush=True)
    t0, missing = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_shot, s, te): s for s, te in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            s = futs[fu]
            out = fu.result()
            if out is None:
                missing += 1
                out = pd.DataFrame({"shot_id": [s], "t_end": [np.nan], **{c: [np.nan] for c in COLS}})
            out.to_parquet(os.path.join(PART_DIR, f"{s}.parquet"))
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} shots, {missing} without asm, {time.time() - t0:.0f} s", flush=True)
    parts = [pd.read_parquet(os.path.join(PART_DIR, f)) for f in os.listdir(PART_DIR)]
    out = pd.concat(parts, ignore_index=True).dropna(subset=["t_end"])
    out.to_parquet(OUT)
    cov = out[COLS].notna().groupby(out["shot_id"].map(table["campaign"])).mean().round(2)
    print(f"asm features: {out['shot_id'].nunique()} shots, {len(out)} windows -> {OUT}\ncoverage:\n{cov.to_string()}",
          flush=True)


if __name__ == "__main__":
    main()
