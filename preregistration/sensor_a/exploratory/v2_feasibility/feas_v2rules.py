"""EXPLORATORY (v2 design, addendum). Open facts of the v2 draft that pool data can settle without any contrast:
K1 under the draft's rules (dB/dt, tau_hat < 50 us invalid, no floor, at least 2 common channels), the distribution
of valid tau_hat, the native cadence, and the broadband spectral shape of the stored signal (B or integrated dB/dt).
Uses only the saved pool windows of feas_read.py (no new reads). Prints the numbers quoted in README.md."""
import glob, io, os, sys, contextlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "code")]
with contextlib.redirect_stdout(io.StringIO()):
    import feas_agg as A
from sim import components

DELTA, CAP = 1e-5, np.log(5.0)


def v2_rules():
    ch = A.ch
    c = ch[(ch.arr == "cc") & (ch.obs == "dBdt") & (ch.win == 0)].copy()
    c["tau"] = np.where(c.r < 1, -DELTA / np.log(c.r.clip(upper=0.999999999)), np.inf)
    inb = c.data_ok & (c.kind == "pole") & (c.f >= 3e3) & (c.f <= 34e3) & (c.r <= 1.02)
    c["nores"] = inb & (c.tau < 50e-6)
    c["valid"] = inb & ~c.nores
    c["capped"] = c.valid & ((c.r >= 1) | (c.s > CAP))
    print("in-band poles with tau < 50 us:", round(c.nores.sum() / inb.sum(), 3),
          "| tau < 20 us:", round((inb & (c.tau < 20e-6)).sum() / inb.sum(), 3))
    print("valid score rate by channel:", c.groupby("ch").valid.mean().round(3).to_dict())
    print("no-resolvable share of data-valid windows by channel:", c[c.data_ok].groupby("ch").nores.mean().round(3).to_dict())
    print("K2 (capped only):", round(c.capped.sum() / c.valid.sum(), 4))
    t = c[c.valid & ~c.capped].tau * 1e6
    print("valid tau_hat (us) 5/10/25/50/75/90/95 %:", t.quantile([.05, .1, .25, .5, .75, .9, .95]).round(0).tolist())
    print("share of valid tau_hat < 200 us:", round((t < 200).mean(), 3), "| in [250, 320]:",
          round(((t >= 250) & (t <= 320)).mean(), 3), "| > 500:", round((t > 500).mean(), 3))
    key = c.set_index(["shot", "t_e", "ch"])
    d = A.score_triples(key.valid.unstack("ch"), key.s.clip(upper=CAP).unstack("ch"), 2, [0, 1, 2, 3, 4])
    for h in ("design", "check", "all"):
        mask = np.ones(len(A.pl), bool) if h == "all" else (A.pl.half == h).to_numpy()
        sc = A.pl[mask & np.isfinite(d)].copy().sort_values(["shot_id", "k1", "k2"]).reset_index(drop=True)
        sc["cs"] = components(sc)
        print(f"K1 {h}: {len(sc) / mask.sum():.3f}  components {sc.cs.nunique()}  days {sc.day.nunique()}")


def spectra(n=300, seed=0):
    files = sorted(glob.glob(os.path.join(HERE, "win", "*.npz")))
    pick = np.random.default_rng(seed).choice(len(files), n, replace=False)
    dts, P, PB = [], {k: [] for k in (2, 3, 4)}, {k: [] for k in (2, 3, 4)}
    w = np.hanning(1024)
    for i in pick:
        d = np.load(files[i])
        if "cc_t0" not in d:
            continue
        t, X, te = d["cc_t0"], d["cc_x0"], d["tes"][0]
        sel = (t > te - 10.14e-3) & (t <= te)
        t, X = t[sel], X[:, sel]
        dt = np.median(np.diff(t))
        dts.append(dt)
        if abs(dt - 2e-6) > 1e-9:
            continue
        for k in (2, 3, 4):
            x = X[k]
            if not np.isfinite(x).all():
                continue
            for arr, store in ((x, PB), (np.diff(x) / 2e-6, P)):
                seg = arr[:len(arr) // 1024 * 1024].reshape(-1, 1024)
                seg = seg - seg.mean(1, keepdims=True)
                p = (np.abs(np.fft.rfft(seg * w, axis=1)) ** 2).mean(0)
                store[k].append(p / p.sum())
    fr = np.fft.rfftfreq(1024, 2e-6)
    print("native interval (us) min/5/50/95/max %:", np.round(np.quantile(np.array(dts) * 1e6, [0, .05, .5, .95, 1]), 3))
    bands = [(1e3, 3e3), (3e3, 10e3), (10e3, 20e3), (20e3, 34e3), (34e3, 50e3), (50e3, 100e3),
             (100e3, 150e3), (150e3, 200e3), (200e3, 250e3)]
    for k in (2, 3, 4):
        m, mb = np.median(np.array(P[k]), 0), np.median(np.array(PB[k]), 0)
        print(f"channel {k} (n = {len(P[k])}): relative PSD per bin, dB/dt | B")
        for lo, hi in bands:
            s = (fr >= lo) & (fr < hi)
            print(f"   {lo / 1e3:5.0f}-{hi / 1e3:5.0f} kHz   {m[s].mean():.2e} | {mb[s].mean():.2e}")


if __name__ == "__main__":
    v2_rules()
    spectra()
