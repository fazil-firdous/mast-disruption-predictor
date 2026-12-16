"""Evaluation Rule v1: programme times, protected window and class of every development shot (docs/evaluation_rule_v1.md).

Per shot (M5-M7 only; M8-M9 are never read): t_FT0, t_RD, t_FX, t_q, t_d, t_PE, the protected window
W = [t_FT0 + 20 ms, t_PE) (ends at t_d for a LOSS) and the class LOSS / END / SMOOTH / EARLY / UNKNOWN.
Programmed current and solenoid current come from the level-2 extras cache (1 ms); t_q and t_d from the built shot
table. Writes MAST_HOME/rule_v1/shot_classes.parquet and prints class counts by campaign and against the old labels.

Usage: MAST_HOME=... python scripts/rule_v1.py [--ft 0.9] [--r-sol 0.25] [--arm-ms 20] [--tag NAME]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, extras  # noqa: E402
from src.data import load_shot_table  # noqa: E402

DEV = ("M5", "M6", "M7")
OUT_DIR = os.path.join(config.HOME_DIR, "rule_v1")
SOL_W_S = 0.020     # solenoid rate window
FX_START_S = 0.050  # earliest flux-exhaustion flag after t_FT0 (30 ms of rate history + the 20 ms window)


def rule_times(t, ip_ref, sol, t_q, t_d, ft=0.9, r_sol=0.25, arm=0.020):
    """The rule-v1 times and class for one shot (see the module docstring)."""
    ok = np.isfinite(t) & np.isfinite(ip_ref)
    out = {"cls": "UNKNOWN", "t_ft0": np.nan, "t_rd": np.nan, "t_fx": np.nan, "t_pe": np.nan,
           "w_start": np.nan, "w_end": np.nan}
    if ok.sum() < 50 or not np.isfinite(sol).any() or np.nanmax(np.abs(ip_ref)) <= 0:
        return out
    t, ref, sol = t[ok], np.abs(ip_ref[ok]), sol[ok]
    top = np.nanmax(ref)
    i0 = np.flatnonzero(ref >= ft * top)
    t_ft0 = t[i0[0]]
    after = np.flatnonzero((t > t_ft0) & (ref < ft * top))
    t_rd = t[after[0]] if len(after) else np.inf
    dt = np.median(np.diff(t))
    k = max(1, int(round(SOL_W_S / dt)))
    j0 = i0[0]
    t_fx = np.inf
    for i in np.flatnonzero(t >= t_ft0 + FX_START_S):
        if i - k <= j0 or not np.isfinite(sol[[i, i - k, j0]]).all():
            continue
        rate_ref = (sol[i - k] - sol[j0]) / (t[i - k] - t[j0])
        rate_last = (sol[i] - sol[i - k]) / (t[i] - t[i - k])
        if rate_ref != 0 and rate_last / rate_ref < r_sol:
            t_fx = t[i]
            break
    tq = t_q if np.isfinite(t_q) else np.inf
    t_pe = min(t_rd, t_fx, tq, t[-1])
    if not np.isfinite(t_q):
        cls = "SMOOTH"
    elif t_q < t_ft0 + arm:
        cls = "EARLY"
    elif t_q < min(t_rd, t_fx):
        cls = "LOSS"
    else:
        cls = "END"
    td = t_d if np.isfinite(t_d) else t_q
    w_end = td if cls == "LOSS" else t_pe
    out.update(cls=cls, t_ft0=t_ft0, t_rd=t_rd, t_fx=t_fx, t_pe=t_pe, w_start=t_ft0 + arm, w_end=w_end)
    return out


def classify_all(ft=0.9, r_sol=0.25, arm=0.020, workers=8):
    table = load_shot_table().set_index("shot_id")
    shots = pd.read_parquet(os.path.join(config.PROCESSED_DIR, "shots.parquet"))
    shots["campaign"] = shots["shot_id"].map(table["campaign"])
    shots = shots[shots["campaign"].isin(DEV)].reset_index(drop=True)

    def one(row):
        sid = int(row.shot_id)
        t_q = float(row.t_quench) if np.isfinite(row.t_quench) else np.nan
        t_d = float(row.t_disrupt_physics) if np.isfinite(row.t_disrupt_physics) else t_q
        p = extras.cache_path(sid)
        base = {"shot_id": sid, "campaign": row.campaign, "t_q": t_q, "t_d": t_d, "note": bool(row.note),
                "status_both": row.status_both, "termination_old": row.termination}
        if not os.path.exists(p):
            return {**base, **rule_times(np.array([np.nan]), np.array([np.nan]), np.array([np.nan]), t_q, t_d)}
        ex = pd.read_parquet(p, columns=["time", "ip_ref", "sol_current"])
        r = rule_times(ex["time"].to_numpy(float), ex["ip_ref"].to_numpy(float), ex["sol_current"].to_numpy(float),
                       t_q, t_d, ft, r_sol, arm)
        return {**base, **r}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, shots.itertuples()))
    out = pd.DataFrame(rows)
    # times copied to plain names used downstream
    out["t_d"] = np.where(out["cls"] == "LOSS", out["t_d"], np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ft", type=float, default=0.9)
    ap.add_argument("--r-sol", type=float, default=0.25)
    ap.add_argument("--arm-ms", type=float, default=20)
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    out = classify_all(a.ft, a.r_sol, a.arm_ms / 1e3)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"shot_classes_{a.tag}.parquet")
    out.to_parquet(path, index=False)
    print(f"rule {a.tag}: ft {a.ft}, r_sol {a.r_sol}, arm {a.arm_ms} ms -> {path}")
    print(pd.crosstab(out["campaign"], out["cls"], margins=True).to_string())
    print("\nrule-v1 class vs the old 'both' label:")
    print(pd.crosstab(out["cls"], out["status_both"], margins=True).to_string())
    print("\nrule-v1 class vs the old termination class:")
    print(pd.crosstab(out["cls"], out["termination_old"]).to_string())
    loss = out[out["cls"] == "LOSS"]
    hist = (loss["t_d"] - loss["t_ft0"]) * 1e3
    print(f"\nLOSS: flat-top history before t_d (ms): median {hist.median():.0f}; share >= 100 ms "
          f"{(hist >= 100).mean():.2f}, >= 200 ms {(hist >= 200).mean():.2f}, >= 300 ms {(hist >= 300).mean():.2f}; "
          f"with a disruption note {loss['note'].mean():.2f}")


if __name__ == "__main__":
    main()
