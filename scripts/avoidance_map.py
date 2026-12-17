"""Operating-space hazard map: how often a flat-top plasma loss follows within the next 100 ms, by plasma state.

Uses the rule-v1 classes (scripts/rule_v1.py) and the window table. Windows inside the protected window W of
LOSS / END / SMOOTH shots, one every 20 ms, with physical equilibrium values (0 <= fGW <= 1.5, 0 <= betaN <= 7,
2 <= q95 <= 20, 0.3 <= li <= 3). A window is an event when the shot is a LOSS and the loss comes within 100 ms.

Prints, per campaign (M5-M7 only; M8-M9 stay locked):
  - the event share by betaN, q95, li and the fGW x betaN grid
  - a state-only model (HGB on fGW, betaN, q95, li, kappa, Ip, NBI power) trained on two campaigns and checked on the
    third: window AUC, calibration by decile, and the share of pre-loss windows in the lowest-risk half of the time
Writes MAST_HOME/avoidance/avoid_windows.parquet and hazard tables as CSV.

Usage: MAST_HOME=... python scripts/avoidance_map.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402

LOCKED = ("M8", "M9")
OUT = os.path.join(config.HOME_DIR, "avoidance")
STATE = ["fgw_mean", "betan_mean", "q95_mean", "li_mean", "kappa_mean", "ip_abs_mean", "pnbi_mean"]
HORIZON_S = 0.100
FOLDS = ((("M5", "M6"), ("M7",)), (("M5",), ("M6",)), (("M6", "M7"), ("M5",)))


def load():
    cls = pd.read_parquet(os.path.join(config.HOME_DIR, "rule_v1", "shot_classes_v1.parquet")).set_index("shot_id")
    cls = cls[~cls["campaign"].isin(LOCKED)]
    w = pd.read_parquet(os.path.join(config.PROCESSED_DIR, "windows.parquet"), columns=["shot_id", "t_end"] + STATE)
    w = w[w["shot_id"].isin(cls.index)].join(cls[["campaign", "cls", "w_start", "w_end", "t_d"]], on="shot_id")
    w = w[w["cls"].isin(["LOSS", "END", "SMOOTH"]) & (w["t_end"] >= w["w_start"]) & (w["t_end"] < w["w_end"])]
    w = w.sort_values(["shot_id", "t_end"])
    w = w[w.groupby("shot_id").cumcount() % 4 == 0]
    ok = (w["fgw_mean"].between(0, 1.5) & w["betan_mean"].between(0, 7) & w["q95_mean"].between(2, 20)
          & w["li_mean"].between(0.3, 3))
    print(f"windows {len(w)}, with physical equilibrium {ok.mean():.3f}")
    w = w[ok].copy()
    lead = w["t_d"] - w["t_end"]
    w["ev"] = ((w["cls"] == "LOSS") & (lead > 0) & (lead <= HORIZON_S)).astype(int)
    return w


def tables(w):
    out = {}
    for var, edges in (("betan_mean", [0, .5, 1, 1.5, 2, 2.5, 3, 4, 7]), ("q95_mean", [2, 4, 5, 6, 7, 8, 10, 20]),
                       ("li_mean", [.3, .8, 1.0, 1.2, 1.4, 3])):
        t = (w.groupby([pd.cut(w[var], edges), "campaign"], observed=True)["ev"].mean().unstack() * 100).round(1)
        t["n"] = w.groupby(pd.cut(w[var], edges), observed=True).size()
        print(f"\n% of windows followed by a loss within 100 ms, by {var}:\n{t.to_string()}")
        out[var] = t
    grid = w.assign(fgw=pd.cut(w["fgw_mean"], [0, .3, .4, .5, .6, 1.5]).astype(str),
                    bn=pd.cut(w["betan_mean"], [0, .75, 1.25, 1.75, 2.5, 7]).astype(str))
    for c, g in grid.groupby("campaign"):
        t = (g.pivot_table(index="fgw", columns="bn", values="ev", aggfunc="mean") * 100).round(1)
        print(f"\n{c}: fGW (rows) x betaN (columns), % followed by a loss within 100 ms:\n{t.to_string()}")
        out[f"grid_{c}"] = t
    return out


def state_model(w):
    for tr, te in FOLDS:
        a, b = w[w["campaign"].isin(tr)], w[w["campaign"].isin(te)]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                           random_state=0).fit(a[STATE], a["ev"])
        p = m.predict_proba(b[STATE])[:, 1]
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        rel = pd.DataFrame({"pred": p, "obs": b["ev"].to_numpy(), "q": q}).groupby("q").mean() * 100
        low, high = p <= np.quantile(p, 0.5), p >= np.quantile(p, 0.9)
        print(f"\nstate model {'+'.join(tr)} -> {'+'.join(te)}: window AUC {roc_auc_score(b['ev'], p):.3f}; "
              f"lowest-risk half of the time holds {b['ev'][low].sum() / b['ev'].sum():.1%} of pre-loss windows, "
              f"highest-risk tenth holds {b['ev'][high].sum() / b['ev'].sum():.1%}")
        print("  deciles predicted / observed %: "
              + ", ".join(f"{r.pred:.1f}/{r.obs:.1f}" for r in rel.itertuples()))


def main():
    w = load()
    os.makedirs(OUT, exist_ok=True)
    w.to_parquet(os.path.join(OUT, "avoid_windows.parquet"))
    for name, t in tables(w).items():
        t.to_csv(os.path.join(OUT, f"hazard_{name}.csv"))
    state_model(w)


if __name__ == "__main__":
    main()
