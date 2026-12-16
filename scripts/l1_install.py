"""Install the shipped level-1 feature table on a server that cannot reach the STFC data servers.

results/level1/l1_features_m5m7.parquet holds the bolometer and plasma-control features (scripts/l1_features.py) for
the development campaigns M5-M7 only, made where the level-1 data could be downloaded. This copies it to
MAST_HOME/data/level1/l1_features_dev.parquet, re-keyed onto this server's own window times: each feature row is
matched to the window of the same shot whose t_end is within 0.1 ms, so a dataset built by a slightly different
commit still lines up. It prints the share of M5-M7 windows that found a feature row.

Usage: MAST_HOME=... python scripts/l1_install.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402

SHIPPED = os.path.join(config.REPO_DIR, "results", "level1", "l1_features_m5m7.parquet")
OUT = os.path.join(config.HOME_DIR, "data", "level1", "l1_features_dev.parquet")
TOL_S = 1e-4


def main():
    feats = pd.read_parquet(SHIPPED)
    windows = pd.read_parquet(os.path.join(config.PROCESSED_DIR, "windows.parquet"), columns=["shot_id", "t_end"])
    windows = windows[windows["shot_id"].isin(feats["shot_id"].unique())]
    left = windows.sort_values("t_end").reset_index(drop=True)
    right = feats.rename(columns={"t_end": "t_feat"}).sort_values("t_feat").reset_index(drop=True)
    out = pd.merge_asof(left, right, left_on="t_end", right_on="t_feat", by="shot_id", direction="nearest",
                        tolerance=TOL_S)
    matched = out["t_feat"].notna()
    out = out[matched].drop(columns="t_feat").sort_values(["shot_id", "t_end"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT[:-8] + ".part.parquet"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, OUT)
    print(f"shipped rows {len(feats)}; windows of those shots here {len(windows)}; matched {matched.mean():.3f}; "
          f"shots {out['shot_id'].nunique()} -> {OUT}")


if __name__ == "__main__":
    main()
