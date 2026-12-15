"""EXPLORATORY (v2 design). Per channel-window raw AR(2) quantities for every saved pool window, so that band, channel
and minimum-channel rules can be varied afterwards without recomputation. Output: chan.parquet."""
import os, sys, glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

ROOT = "/home/user/mast-disruption-predictor"
sys.path.insert(0, f"{ROOT}/preregistration/sensor_a/code")
import core
from core import validity_and_fill, resample, DELTA, LAGS, MAXLAG, COND_MAX

HERE = os.path.dirname(os.path.abspath(__file__))


def ar2(y):
    y = y[::-1]
    n = len(y)
    c = np.array([y[k:] @ y[:n - k] / (n - k) for k in range(MAXLAG + 1)])
    A = np.stack([c[LAGS - 1], c[LAGS - 2]], 1)
    if np.linalg.cond(A) > COND_MAX:
        return "ill", np.nan, np.nan, np.nan
    a1, a2 = np.linalg.lstsq(A, c[LAGS], rcond=None)[0]
    disc = a1 * a1 + 4 * a2
    if disc >= 0:
        return "real", np.nan, np.nan, np.nan
    z = complex(a1 / 2, np.sqrt(-disc) / 2)
    f = np.angle(z) / (2 * np.pi * DELTA)
    r = abs(z)
    s = np.log(-DELTA / np.log(r) / 1e-3) if r < 1 else np.inf
    return "pole", f, r, s


def band_frac(y):
    P = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    fr = np.fft.rfftfreq(len(y), DELTA)
    tot = P[fr >= 200].sum()
    return float(P[(fr >= 3e3) & (fr <= 34e3)].sum() / tot) if tot > 0 else np.nan


def one(fn):
    shot = int(os.path.basename(fn)[:-4])
    d = np.load(fn)
    rows = []
    for j, te0 in enumerate(d["tes"]):
        for arr in ("cc", "omv", "tor"):
            if f"{arr}_t{j}" not in d:
                continue
            t, X = d[f"{arr}_t{j}"], d[f"{arr}_x{j}"]
            for w, te in ((0, te0), (1, te0 - 0.020)):
                hi = np.searchsorted(t, te, side="right")
                for k in range(X.shape[0]):
                    tf, xf, ok, why = validity_and_fill(t[:hi], X[k, :hi], te)
                    obs_list = ("B", "dBdt") if arr != "omv" else ("V",)
                    for obs in obs_list:
                        rec = dict(shot=shot, t_e=float(te0), win=w, arr=arr, obs=obs, ch=k, data_ok=ok, why=why)
                        if ok:
                            if obs == "dBdt":
                                xs = np.diff(xf) / np.diff(tf)
                                ts = tf[1:]
                            else:
                                xs, ts = xf, tf
                            y = resample(ts, xs, te)
                            kind, f, r, s = ar2(y)
                            rec.update(kind=kind, f=f, r=r, s=s, bandfrac=band_frac(y))
                        rows.append(rec)
    return rows


def main():
    files = sorted(glob.glob(os.path.join(HERE, "win", "*.npz")))
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(one, files, chunksize=8)):
            rows += r
            if i % 200 == 0:
                print(i, flush=True)
    pd.DataFrame(rows).to_parquet(os.path.join(HERE, "chan.parquet"))
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
