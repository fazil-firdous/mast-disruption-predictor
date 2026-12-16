"""Causal window features from FAIR-MAST level-1 bolometers (abm) and plasma control system (xdc).

Reads the raw files written by scripts/level1_fetch.py (MAST_HOME/data/level1/<source>/<shot>.npz) and, for every
window in the window table, computes features from samples at or before the window end only:

  bolometers (bol_*):
    prad          poloidal radiated power from the bolometer inversion (prad_pol), 5 ms mean, MW
    prad_d15      change of that 5 ms mean over the last 15 ms, MW
    prad_rel      5 ms mean over the shot's own median of the previous 200 ms, minus 1
    up, lo, ctr   poloidal-fan brightness (16-chord fan, upper |z|>1 m / lower / centre |z|<0.4 m), median over
                  live chords, kW/m^2
    tedge, tcore  tangential midplane brightness (type-1 chords, tangency radius > 1.2 m / < 1.05 m), median over live chords, kW/m^2
    updown        (lo - up) / (lo + up): lower (divertor/X-point) radiation share
    peak_pol      log(ctr / mean(up, lo)): core-vs-edge peaking along the poloidal fan
    peak_tan      log(tcore / tedge): core-vs-edge peaking at the midplane
    edge_rel      tedge 5 ms mean over its own previous-200 ms median, minus 1 (edge radiation rising)
    spread        max / median over the live poloidal-fan chords (a localised radiator, e.g. MARFE)
    *_d15         15 ms change of updown, peak_pol, peak_tan
  plasma control system (pcs_*):
    ferr          sqrt of the sum of squares of the five shape flux errors (5 ms mean), Wb
    ferr_rel      ferr over its previous-200 ms median, minus 1
    ferr_d15      15 ms change of ferr
    bverr         |vertical-field error| 5 ms mean; bverr_rms its 20 ms RMS; bverr_flips sign changes in 20 ms
    rerr          (delta_psi - dpsiref) / dpsi_dr: radial position error estimate, 5 ms mean
    rerr_std      its 20 ms standard deviation
    dpsi          delta_psi 5 ms mean; dpsi_std its 20 ms standard deviation
    nelref, ipref the controller's density and current references at the window end

Brightness offsets are removed with each chord's mean before t = 0 (pre-plasma), which is causal. Only chords with
channel_status == 1 are used, and the chord groups are found from each shot's own geometry, so dead or moved
chords do not break a group. Ratios floor the brightness at FLOOR (about twice the pre-plasma noise).

Campaigns M8 and M9 are the locked test set: they are refused unless --test-day is given (one run, frozen code).

Usage:
  MAST_HOME=... python scripts/l1_features.py [--windows PATH] [--out PATH] [--workers N]
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402

RAW_DIR = os.path.join(config.HOME_DIR, "data", "level1")
LOCKED = ("M8", "M9")
FLOOR = 2e3          # W/m^2
PRAD_FLOOR = 0.02    # MW
REL_MS = 200         # shot-relative reference: median of the previous 200 ms
EPS = 1e-9
DEAD_STD = 50.0      # W/m^2 over the whole record; live chords vary by kW/m^2


def _load(source, shot):
    path = os.path.join(RAW_DIR, source, f"{shot}.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    if "missing" in z.files:
        return None
    return z


def _grid(t, x):
    """1 ms trailing bins: bin k holds samples in (k-1, k] ms. Returns int ms index and bin means (NaN if empty)."""
    k = np.ceil(np.round(t * 1e3, 6)).astype(np.int64)
    lo, hi = k.min(), k.max()
    x2 = x.reshape(len(t), -1).astype(np.float64)
    ok = np.isfinite(x2)
    s = np.zeros((hi - lo + 1, x2.shape[1]))
    n = np.zeros_like(s)
    np.add.at(s, k - lo, np.where(ok, x2, 0.0))
    np.add.at(n, k - lo, ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.arange(lo, hi + 1), s / n


class Series:
    """A 1 ms series with causal trailing statistics at integer-ms window ends."""

    def __init__(self, ms, v):
        self.s = pd.Series(v, index=ms)

    def roll(self, n, how):
        r = self.s.rolling(n, min_periods=max(1, n // 2))
        return getattr(r, how)()

    def at(self, series, k):
        return series.reindex(k).to_numpy()


def _rel(s, k):
    """5 ms mean at k over the median of the 5 ms means in (k-5-REL_MS, k-5], minus 1."""
    m5 = s.roll(5, "mean")
    ref = m5.shift(5).rolling(REL_MS, min_periods=REL_MS // 4).median()
    with np.errstate(invalid="ignore", divide="ignore"):
        return m5.reindex(k).to_numpy() / np.abs(ref.reindex(k).to_numpy()) - 1


def bolometer_features(shot, k):
    z = _load("abm", shot)
    out = {}
    if z is None:
        return out
    if "t__prad_pol" in z.files:
        t, p = z["t__prad_pol"], z["x__prad_pol"].astype(np.float64)
        if np.nanstd(p) < 1e3:   # flat trace: no inversion stored for this shot
            p = np.full_like(p, np.nan)
        p = (p - np.nanmean(p[t < 0])) / 1e6 if np.any(t < 0) else p / 1e6
        ms, v = _grid(t, p)
        s = Series(ms, v[:, 0])
        m5 = s.roll(5, "mean")
        out["bol_prad"] = s.at(m5, k)
        out["bol_prad_d15"] = s.at(m5 - m5.shift(15), k)
        out["bol_prad_rel"] = _rel(Series(ms, np.maximum(v[:, 0], PRAD_FLOOR)), k)
    need = ("t__i-bol", "static__channel_status", "static__channel_type", "static__z-chords", "static__r-chords")
    if all(n in z.files for n in need):   # shot 13106 has no chord geometry
        t, x = z["t__i-bol"], z["x__i-bol"].astype(np.float64)
        if np.any(t < 0):
            x = x - np.nanmean(x[t < 0], axis=0)
        # status flag, plus a data check: a chord that never moves (flat zeros) is dead whatever its flag says
        live = (z["static__channel_status"] == 1) & (np.nanstd(x, axis=0) > DEAD_STD)
        ty, zc, rc = z["static__channel_type"], z["static__z-chords"], z["static__r-chords"]
        groups = {"up": (ty == 0) & (zc > 1.0), "lo": (ty == 0) & (zc < -1.0), "ctr": (ty == 0) & (np.abs(zc) < 0.4),
                  "tedge": (ty == 1) & (rc > 1.2), "tcore": (ty == 1) & (rc < 1.05) & (rc > 0)}
        # type -1 chords (a second, low-gain tangential set) read hundreds of kW/m^2 on some shots and tens on
        # others at similar radiated power, so they are left out; type 1 chords inside r = 0.8 m are dead on MAST
        ms, g = _grid(t, x)
        m5 = {}
        for name, sel in groups.items():
            sel = sel & live
            if sel.sum() == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m5[name] = Series(ms, np.nanmedian(g[:, sel], axis=1)).roll(5, "mean")  # median: one bad chord can't dominate
            out[f"bol_{name}"] = m5[name].reindex(k).to_numpy() / 1e3
        fl = lambda a: np.maximum(a, FLOOR)  # noqa: E731
        derived = {}
        if "up" in m5 and "lo" in m5:
            derived["updown"] = (fl(m5["lo"]) - fl(m5["up"])) / (fl(m5["lo"]) + fl(m5["up"]))
            if "ctr" in m5:
                derived["peak_pol"] = np.log(fl(m5["ctr"]) / (0.5 * (fl(m5["up"]) + fl(m5["lo"]))))
        if "tedge" in m5 and "tcore" in m5:
            derived["peak_tan"] = np.log(fl(m5["tcore"]) / fl(m5["tedge"]))
        for name, d in derived.items():
            out[f"bol_{name}"] = d.reindex(k).to_numpy()
            out[f"bol_{name}_d15"] = (d - d.shift(15)).reindex(k).to_numpy()
        if "tedge" in m5:
            ref = m5["tedge"].shift(5).rolling(REL_MS, min_periods=REL_MS // 4).median()
            out["bol_edge_rel"] = (fl(m5["tedge"]) / fl(ref) - 1).reindex(k).to_numpy()
        fan = (ty == 0) & live
        if fan.sum() >= 4:
            f5 = pd.DataFrame(g[:, fan], index=ms).rolling(5, min_periods=3).mean()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spread = np.nanmax(np.maximum(f5.to_numpy(), FLOOR), 1) / np.nanmedian(np.maximum(f5.to_numpy(), FLOOR), 1)
            out["bol_spread"] = pd.Series(spread, index=ms).reindex(k).to_numpy()
    return out


def control_features(shot, k):
    z = _load("xdc", shot)
    out = {}
    if z is None:
        return out

    def series(name):
        if f"t__{name}" not in z.files:
            return None
        ms, v = _grid(z[f"t__{name}"], z[f"x__{name}"])
        return Series(ms, v[:, 0])

    ferrs = [series(f"shape_s_fluxerr{i}") for i in range(1, 6)]
    ferrs = [f for f in ferrs if f is not None]
    if ferrs:
        idx = ferrs[0].s.index
        sq = sum(f.s.reindex(idx) ** 2 for f in ferrs)
        fe = Series(idx.to_numpy(), np.sqrt(sq.to_numpy()))
        m5 = fe.roll(5, "mean")
        out["pcs_ferr"] = fe.at(m5, k)
        out["pcs_ferr_d15"] = fe.at(m5 - m5.shift(15), k)
        out["pcs_ferr_rel"] = _rel(fe, k)
    bv = series("shape_e_bverr1")
    if bv is not None:
        a = Series(bv.s.index.to_numpy(), np.abs(bv.s.to_numpy()))
        out["pcs_bverr"] = a.at(a.roll(5, "mean"), k)
        out["pcs_bverr_rms"] = np.sqrt(Series(bv.s.index.to_numpy(), bv.s.to_numpy() ** 2).at(
            Series(bv.s.index.to_numpy(), bv.s.to_numpy() ** 2).roll(20, "mean"), k))
        sgn = np.sign(bv.s)
        flips = (sgn != sgn.shift(1)) & (sgn != 0) & (sgn.shift(1) != 0)
        out["pcs_bverr_flips"] = flips.astype(float).rolling(20, min_periods=10).sum().reindex(k).to_numpy()
    dp, ref, grad = series("shape_s_delta_psi"), series("shape_s_dpsiref"), series("shape_s_dpsi_dr")
    if dp is not None:
        out["pcs_dpsi"] = dp.at(dp.roll(5, "mean"), k)
        out["pcs_dpsi_std"] = dp.at(dp.roll(20, "std"), k)
        if ref is not None and grad is not None:
            g = grad.s.reindex(dp.s.index).to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (dp.s.to_numpy() - ref.s.reindex(dp.s.index).to_numpy()) / np.where(np.abs(g) > 1e-3, g, np.nan)
            rs = Series(dp.s.index.to_numpy(), r)
            out["pcs_rerr"] = rs.at(rs.roll(5, "mean"), k)
            out["pcs_rerr_std"] = rs.at(rs.roll(20, "std"), k)
    for name, col in [("density_t_nelref", "pcs_nelref"), ("ip_t_ipref", "pcs_ipref")]:
        s = series(name)
        if s is not None:
            out[col] = s.s.ffill().reindex(k).to_numpy()
    return out


def shot_features(args):
    shot, t_end = args
    # the 1 ms bin ending at or before t_end: everything in it is <= t_end
    k = np.floor(np.round(np.asarray(t_end) * 1e3, 6) + EPS).astype(np.int64)
    feats = {"shot_id": np.full(len(k), shot), "t_end": np.asarray(t_end)}
    feats.update(bolometer_features(shot, k))
    feats.update(control_features(shot, k))
    return pd.DataFrame(feats)


def allowed(shots_campaign, test_day):
    bad = shots_campaign[shots_campaign.isin(LOCKED)]
    if len(bad) and not test_day:
        raise SystemExit(f"refusing {len(bad)} windows-table shots from locked campaigns {LOCKED}; "
                         "drop them first or pass --test-day for the single frozen test run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", default=os.path.join(config.HOME_DIR, "data", "processed", "windows.parquet"))
    ap.add_argument("--out", default=os.path.join(config.HOME_DIR, "data", "level1", "l1_features_dev.parquet"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test-day", action="store_true")
    a = ap.parse_args()
    from src.data import load_shot_table
    camp = load_shot_table().set_index("shot_id")["campaign"]
    win = pd.read_parquet(a.windows, columns=["shot_id", "t_end"])
    win_camp = win["shot_id"].map(camp)
    if not a.test_day:
        win = win[~win_camp.isin(LOCKED)]
    allowed(win["shot_id"].map(camp), a.test_day)
    jobs = [(int(s), g["t_end"].to_numpy()) for s, g in win.groupby("shot_id")]
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(shot_features, jobs, chunksize=16))
    out = pd.concat(parts, ignore_index=True)
    for c in out.columns:
        if c not in ("shot_id", "t_end"):
            out[c] = out[c].astype(np.float32)
    out.to_parquet(a.out, index=False)
    cov = out.drop(columns=["shot_id", "t_end"]).notna().groupby(out["shot_id"].map(camp)).mean().round(2)
    print(len(jobs), "shots", len(out), "windows ->", a.out)
    print(cov.T.to_string())


if __name__ == "__main__":
    main()
