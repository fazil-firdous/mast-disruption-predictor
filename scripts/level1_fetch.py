"""Download FAIR-MAST level-1 sources that the level-2 pipeline does not carry, before level 1 is retired.

    python scripts/level1_fetch.py --sources abm xdc            # every level-2 shot, raw arrays, cropped in time
    python scripts/level1_fetch.py --sources abm xdc --compact  # 1 ms tables per campaign for the repository

Raw: MAST_HOME/data/level1/<source>/<shot>.npz, every time-dependent array at its native cadence over
[T_LO, T_HI] s (MAST plasmas end well before 1 s), plus the static per-channel arrays. A shot without the source
gets an empty marker file, so reruns skip it; failures are listed in <source>/failed.csv and retried next run.

Compact: data/level1/<source>_1ms_<campaign>.parquet, one row per shot and 1 ms bin (trailing-bin mean over
(t - 1 ms, t], i.e. causal), for the arrays listed in COMPACT. Raw files stay outside the repository.

Sources so far:
  abm  multi-chord bolometers: prad_pol (W), tco_emis (10 tomographic emissivity chords, W/m3), i-bol (32 chords).
  xdc  plasma control system: ip_t_ipref, density_t_nelref, shape errors and references (shape_s_*, shape_e_*).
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

L1_URL = "https://s3.echo.stfc.ac.uk/mast/level1/shots/{shot}.zarr"
T_LO, T_HI = -0.05, 1.0
RAW_DIR = os.path.join(config.DATA_DIR, "level1")
REPO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "level1")
COMPACT = {"abm": ["prad_pol", "tco_emis"],
           "xdc": ["ip_t_ipref", "density_t_nelref", "shape_e_bverr1", "shape_s_delta_psi", "shape_s_dpsi_dr",
                   "shape_s_dpsiref", "shape_s_fluxerr1", "shape_s_fluxerr2", "shape_s_fluxerr3",
                   "shape_s_fluxerr4", "shape_s_fluxerr5", "shape_t_drref"]}


def raw_path(source, shot):
    return os.path.join(RAW_DIR, source, f"{shot}.npz")


def fetch(source, shot, retries=4):
    import xarray as xr
    path = raw_path(source, shot)
    if os.path.exists(path):
        return "cached"
    last = None
    for attempt in range(retries):
        try:
            try:
                ds = xr.open_zarr(L1_URL.format(shot=shot), group=source, consolidated=True)
            except (FileNotFoundError, KeyError):
                np.savez_compressed(path, missing=np.array(True))
                return "missing"
            out = {}
            for name, var in ds.data_vars.items():
                tdims = [d for d in var.dims if d.startswith("time")]
                if not tdims:
                    out[f"static__{name}"] = np.asarray(var.values)
                    continue
                td = tdims[0]
                t = np.asarray(ds[td].values, dtype=np.float64)
                sel = (t >= T_LO) & (t <= T_HI)
                v = var.isel({td: np.flatnonzero(sel)}).transpose(td, ...)
                out[f"t__{name}"] = t[sel]
                out[f"x__{name}"] = np.asarray(v.values, dtype=np.float32)
            tmp = path[:-4] + ".part.npz"   # write then rename, so a killed run never leaves a half file
            np.savez_compressed(tmp, **out)
            os.replace(tmp, path)
            return "ok"
        except Exception as err:   # network hiccups: back off and retry
            last = err
            time.sleep(2 * 2 ** attempt)
    raise RuntimeError(f"{source} {shot}: {last!r}")


def run_fetch(sources, shots, workers):
    for source in sources:
        os.makedirs(os.path.join(RAW_DIR, source), exist_ok=True)
    jobs = [(s, int(sh)) for s in sources for sh in shots]
    counts, failed, t0 = {}, [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch, s, sh): (s, sh) for s, sh in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            s, sh = futs[f]
            try:
                r = f.result()
                counts[(s, r)] = counts.get((s, r), 0) + 1
            except Exception as err:
                failed.append((s, sh, str(err)[:200]))
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s {counts} failed={len(failed)}", flush=True)
    for source in sources:
        rows = [f for f in failed if f[0] == source]
        pd.DataFrame(rows, columns=["source", "shot_id", "error"]).to_csv(
            os.path.join(RAW_DIR, source, "failed.csv"), index=False)
    print("done", counts, "failed", len(failed))


def bin_1ms(t, x):
    """Causal 1 ms trailing-bin means: bin k covers (k-1, k] ms; returns (t_bins_s, means)."""
    k = np.ceil(np.round(t * 1e3, 6)).astype(np.int64)
    kk, inv = np.unique(k, return_inverse=True)
    x2 = x.reshape(len(t), -1).astype(np.float64)
    ok = np.isfinite(x2)
    s = np.zeros((len(kk), x2.shape[1]))
    n = np.zeros_like(s)
    np.add.at(s, inv, np.where(ok, x2, 0.0))
    np.add.at(n, inv, ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        return kk / 1e3, s / n


def run_compact(sources, table):
    os.makedirs(REPO_DIR, exist_ok=True)
    camp = table.set_index("shot_id")["campaign"]
    for source in sources:
        frames = {}
        for fn in sorted(os.listdir(os.path.join(RAW_DIR, source))):
            if not fn.endswith(".npz"):
                continue
            shot = int(fn[:-4])
            d = np.load(os.path.join(RAW_DIR, source, fn))
            if "missing" in d:
                continue
            cols = {}
            for name in COMPACT[source]:
                if f"t__{name}" not in d:
                    continue
                tb, m = bin_1ms(d[f"t__{name}"], d[f"x__{name}"])
                s = pd.DataFrame(m, index=np.round(tb, 3)).astype(np.float32)
                s.columns = [name] if m.shape[1] == 1 else [f"{name}_{j}" for j in range(m.shape[1])]
                cols[name] = s
            if not cols:
                continue
            df = pd.concat(cols.values(), axis=1)
            df.index.name = "t"
            df = df.reset_index()
            df.insert(0, "shot_id", shot)
            frames.setdefault(camp.get(shot, "Unknown"), []).append(df)
        for c, fl in frames.items():
            out = pd.concat(fl, ignore_index=True)
            path = os.path.join(REPO_DIR, f"{source}_1ms_{c}.parquet")
            out.to_parquet(path, compression="zstd", index=False)
            print(source, c, len(fl), "shots", len(out), "rows", f"{os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from src.data import load_shot_table
    table = load_shot_table()
    if a.compact:
        run_compact(a.sources, table)
        return
    shots = sorted(table["shot_id"].astype(int))[: a.limit]
    run_fetch(a.sources, shots, a.workers)


if __name__ == "__main__":
    main()
