"""Automatic internal-reconnection-event (IRE) detector from the plasma current, checked against operator times.

An IRE flattens the current profile; flux conservation then gives a short positive spike in |Ip|. On the 1 ms
level-2 current:
  dI(t)  = |Ip|(t) - median |Ip| over [t-6, t-1] ms
  flag t when dI / that median >= THETA, the rise from t-1 to t is at least RISE_SHARE of dI (a fast step, not a
  programmed ramp), |Ip| >= MIN_IP, and, if the 1 ms Mirnov high-band RMS (extras 'mirnov_hf') is available, it is
  at least MIRNOV_X times its 20 ms running median within +-1 ms.
Flags closer than MERGE_MS are one event, timed at its first flag. Only samples up to t are used to flag t, and the
event is reported at t, so a feature built from "events so far" is causal.

Only flags in the programmed flat-top are kept (ramp-up current steps look the same); flags in the last TQ_MS before
the quench are marked tq_spike (the thermal-quench spike itself).

Check: recall of operator-timed flat-top IREs (comments parsed by scripts/mast_events.py) within +-TOL_MS, and the flag rate
on shots whose comments never mention an IRE. Development campaigns only (M5-M7).

Usage: MAST_HOME=... python scripts/ire_detect.py [--theta 0.01] [--no-mirnov] [--out PATH]
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, data, extras  # noqa: E402
from scripts import mast_events  # noqa: E402

DEV = ("M5", "M6", "M7")
MIN_IP = 100e3
RISE_SHARE = 0.6
MIRNOV_X = 5.0
MERGE_MS = 5
TOL_MS = 10
TQ_MS = 4
# shot labels with t_quench: the built dataset's shot table, else a separate label file (dataset.label_shots)
LABELS = next((p for p in (os.path.join(config.PROCESSED_DIR, "shots.parquet"),
                           os.path.join(config.HOME_DIR, "labels_m5m7.parquet")) if os.path.exists(p)),
              os.path.join(config.HOME_DIR, "labels_m5m7.parquet"))


def detect(t, ip, mir=None, theta=0.01):
    a = np.abs(np.asarray(ip, float))
    s = pd.Series(a)
    ref = s.shift(1).rolling(5, min_periods=4).median().to_numpy()   # samples t-5..t-1 (1 ms grid)
    prev = s.shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        d = a - ref
        ok = (d / ref >= theta) & (a - prev >= RISE_SHARE * d) & (a >= MIN_IP)
        if mir is not None and np.isfinite(mir).sum() > 50:
            m = pd.Series(mir)
            base = m.shift(2).rolling(20, min_periods=10).median()
            burst = (m / base >= MIRNOV_X).to_numpy()
            near = burst | np.r_[burst[1:], False] | np.r_[False, burst[:-1]]
            ok &= near
    idx = np.flatnonzero(ok)
    events, last = [], -np.inf
    for i in idx:
        if t[i] - last > MERGE_MS / 1e3:
            events.append((t[i], d[i] / ref[i]))
        last = t[i]
    return events


def operator_ires(table):
    rows = []
    for r in table.itertuples():
        for col in mast_events.comment_columns(table):
            for name, tt, _ in mast_events.events_in(getattr(r, col)):
                if name == "IRE":
                    rows.append((int(r.shot_id), tt))
    ev = pd.DataFrame(rows, columns=["shot_id", "time_s"]).drop_duplicates()
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theta", type=float, default=0.01)
    ap.add_argument("--no-mirnov", action="store_true")
    ap.add_argument("--out", default=os.path.join(config.HOME_DIR, "dev_l1", "ire_events.parquet"))
    a = ap.parse_args()
    table = data.load_shot_table()
    table = table[table["campaign"].isin(DEV)]
    ops = operator_ires(table)
    mentioned = set(ops["shot_id"])
    rows = []
    for sid in table["shot_id"].astype(int):
        if not data.is_cached(sid):
            continue
        shot = data.load_shot(sid)
        mir = None
        if not a.no_mirnov and os.path.exists(extras.cache_path(sid)):
            ex = pd.read_parquet(extras.cache_path(sid))
            if "mirnov_hf" in ex:
                mir = np.interp(shot["time"], ex["time"], ex["mirnov_hf"], left=np.nan, right=np.nan)
        for te, size in detect(shot["time"].to_numpy(), shot["ip"].to_numpy(), mir, a.theta):
            rows.append({"shot_id": sid, "t_ire": te, "size": size, "mirnov_checked": mir is not None})
    det = pd.DataFrame(rows, columns=["shot_id", "t_ire", "size", "mirnov_checked"])
    # ramp-up current steps look like IREs, so only the programmed flat-top counts (start from the shot table);
    # flags in the last TQ_MS before the detector's quench are the thermal-quench spike itself, kept but marked
    ft0 = table.set_index("shot_id")["plasma_flat_top_start_time"]
    det = det[det["t_ire"] >= det["shot_id"].map(ft0)].reset_index(drop=True)
    if os.path.exists(LABELS):
        tq = pd.read_parquet(LABELS).set_index("shot_id")["t_quench"]
        gap = det["shot_id"].map(tq) - det["t_ire"]
        det["tq_spike"] = (gap > -0.001) & (gap < TQ_MS / 1e3)
        det = det[~(gap <= -0.001)].reset_index(drop=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    det.to_parquet(a.out, index=False)
    timed = ops.dropna()
    timed = timed[timed["time_s"] >= timed["shot_id"].map(ft0)]
    hits = 0
    for r in timed.itertuples():
        d = det.loc[det["shot_id"] == r.shot_id, "t_ire"].to_numpy()
        hits += bool(len(d) and np.min(np.abs(d - r.time_s)) <= TOL_MS / 1e3)
    n_shots = table["shot_id"].astype(int).map(data.is_cached).sum()
    quiet = [s for s in table["shot_id"].astype(int) if s not in mentioned]
    rate_quiet = det[det["shot_id"].isin(quiet)].groupby("shot_id").size().reindex(quiet, fill_value=0)
    print(f"theta {a.theta} mirnov {'off' if a.no_mirnov else 'on (where cached)'}: {len(det)} events in "
          f"{det['shot_id'].nunique()} of {n_shots} shots")
    print(f"recall of {len(timed)} operator-timed flat-top IREs within +-{TOL_MS} ms: {hits / max(len(timed), 1):.3f}")
    print(f"shots never mentioning an IRE: mean {rate_quiet.mean():.2f} events/shot, "
          f"{(rate_quiet > 0).mean():.3f} with any")


if __name__ == "__main__":
    main()
