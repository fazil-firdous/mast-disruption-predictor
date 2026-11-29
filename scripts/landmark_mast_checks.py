"""Landmark MAST, amendment 2 (docs/preregistration_landmark_mast.md; specified before computing; descriptive, no new
model): checks on the saved rolling and chronological predictions, and the label table from the programmed current.

    python scripts/landmark_mast_checks.py

Needs RESULTS_DIR/landmark_mast/rolling_predictions.parquet (scripts/landmark_mast_rolling.py --predictions-only).
Writes RESULTS_DIR/landmark_mast/checks.txt. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import audit as au
from src import config, notify

RAMP = 0.95


def murphy(p, y, bins=10):
    """(reliability, resolution, uncertainty) of the Brier loss over equal-count bins of p."""
    order = np.argsort(p, kind="stable")
    parts = np.array_split(order, bins)
    n, o = len(y), y.mean()
    rel = sum(len(b) * (p[b].mean() - y[b].mean()) ** 2 for b in parts if len(b)) / n
    res = sum(len(b) * (y[b].mean() - o) ** 2 for b in parts if len(b)) / n
    return rel, res, o * (1 - o)


def gain(a, b, y, shot):
    """Brier gain of arm b over arm a, with a record-bootstrap interval."""
    return au.cluster_gain((a - y) ** 2 - (b - y) ** 2, shot)


def fmt(g):
    return f"{g[0]:+.5f} ({g[1]:+.5f} to {g[2]:+.5f})"


def prediction_checks(pred):
    lines = []
    for step, g in pred.groupby("step", sort=False):
        y, shot = g["y"].to_numpy(), g["shot_id"].to_numpy()
        lines.append(f"== {step}: fit {g['fit'].iloc[0]}, stop on {g['stop'].iloc[0]}; {g['shot_id'].nunique():,} "
                     f"discharges, {len(g):,} decisions")
        lines.append(f"  F_ns over F: {fmt(gain(g['p_F'].to_numpy(), g['p_F_ns'].to_numpy(), y, shot))}")
        for arm in ("M", "F", "F_ns"):
            rel, res, unc = murphy(g[f"p_{arm}"].to_numpy(), y)
            lines.append(f"  {arm}: Brier {np.mean((g[f'p_{arm}'] - y) ** 2):.5f} = reliability {rel:.5f} - resolution "
                         f"{res:.5f} + uncertainty {unc:.5f}")
        for kind in ("recorded", "candidate"):
            k = g[g["kind"] == kind]
            if len(k):
                gg = gain(k["p_M"].to_numpy(), k["p_F"].to_numpy(), k["y"].to_numpy(), k["shot_id"].to_numpy())
                lines.append(f"  {kind}: {k['shot_id'].nunique():,} discharges, {len(k):,} decisions "
                             f"({len(k) / len(g):.0%}); F over M {fmt(gg)}")
    return lines


def programme_onset(t, ref):
    """(onset of the programmed ramp-down, usable): first time after the programme first reaches RAMP of its peak at
    which it falls below RAMP of its peak (protocol, amendment 2 as corrected)."""
    ok = np.isfinite(t) & np.isfinite(ref)
    if ok.sum() < 3:
        return np.nan, False
    t, r = t[ok], np.abs(ref[ok])
    peak = r.max()
    if peak <= 0:
        return np.nan, False
    start = np.argmax(r >= RAMP * peak)
    after = np.where(r[start:] < RAMP * peak)[0]
    return (float(t[start + after[0]]) if len(after) else np.inf), True


def label_table(shots):
    from src import extras
    lost = shots[(shots["disrupted"] | shots["candidate"]) & np.isfinite(shots["t_quench"].astype(float))]
    rows = []
    for r in lost.itertuples():
        e = extras.load_extras(int(r.shot_id), allow_download=False)
        if e is None or "ip_ref" not in e:
            onset, usable = np.nan, False
        else:
            onset, usable = programme_onset(e["time"].to_numpy(dtype=float), e["ip_ref"].to_numpy(dtype=float))
        rows.append({"campaign": r.campaign, "kind": "recorded" if r.disrupted else "candidate", "usable": usable,
                     "after": usable and float(r.t_quench) >= onset})
    f = pd.DataFrame(rows)
    lines = ["Label table (programmed current only): campaign, kind: discharges; share at or after the programmed "
             "ramp-down onset (of those with a usable programme); share without a usable programme; share recorded"]
    for camp, g in f.groupby("campaign"):
        rec = (g["kind"] == "recorded").mean()
        for kind, k in g.groupby("kind"):
            u = k[k["usable"]]
            lines.append(f"  {camp} {kind}: {len(k):,}; after onset {u['after'].mean() if len(u) else np.nan:.1%}; "
                         f"no programme {1 - k['usable'].mean():.1%}; campaign share recorded {rec:.1%}")
    return lines


def main():
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    pred = pd.read_parquet(os.path.join(folder, "rolling_predictions.parquet"))
    lines = ["Landmark MAST, amendment 2 checks (descriptive; saved predictions; no new model).", ""]
    lines += prediction_checks(pred) + [""]
    from scripts import saddle_correction as sc
    _, shots = sc.load_tables()
    lines += label_table(shots)
    out = "\n".join(lines)
    with open(os.path.join(folder, "checks.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Landmark MAST checks ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
