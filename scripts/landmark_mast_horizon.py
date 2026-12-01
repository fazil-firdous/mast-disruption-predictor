"""Information horizon on MAST (docs/preregistration_information_horizon.md, fixed before any statistic): for each lead
band, the Brier gain over the machine-side inputs of adding one diagnostic group, on random splits grouped by
repeat-programme cluster.

    python scripts/landmark_mast_horizon.py

Writes RESULTS_DIR/landmark_mast/horizon.txt and horizon.csv. Outside every stamp.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import landmark_mast as lm, landmark_mast_rolling as lr
from src import config, dataset, features, notify

BANDS_MS = ((10, 50), (50, 100), (100, 200), (200, 400))
GROUPS = {"magnetics": ("lm", "mirnov", "mir_lf", "mir_tm", "mir_mf", "mir_hf"), "density": ("ne", "fgw"),
          "radiation": ("prad",), "heating": ("pnbi", "neutrons"), "equilibrium": ("q95", "li", "betan", "kappa", "zmag"),
          "current": ("ip_abs",)}
SEEDS = (1, 2, 3)
TRAIN_SHARE = 0.75
EPS = 1e-9


def band_frame(win, a_ms, b_ms):
    """Lost discharges' windows for lead band (a, b]: y = 1 if a < T - t <= b, 0 if T - t > b; others dropped."""
    lost = (win["disrupted"] | win["candidate"]) & np.isfinite(win["t_quench"].astype(float))
    out = win[lost].copy()
    to_go = out["t_quench"].astype(float).to_numpy() - out["t_end"].to_numpy(dtype=float)
    keep = to_go > a_ms / 1000 + EPS
    out, to_go = out[keep], to_go[keep]
    out["y"] = (to_go <= b_ms / 1000 + EPS).astype(int)
    return out.reset_index(drop=True)


def arm_columns(full, machine):
    """{arm: columns}: M, M + each group, F."""
    out = {"M": list(machine)}
    for name, signals in GROUPS.items():
        extra = [c for c in full if any(features.uses_signal(c, s) for s in signals)]
        out[f"M+{name}"] = list(dict.fromkeys(list(machine) + extra))
    out["F"] = list(full)
    return out


def grouped_split(shot_ids, groups, seed):
    uniq = np.array(sorted(set(groups[s] for s in shot_ids)))
    rng = np.random.default_rng(seed)
    test = set(rng.choice(uniq, int(round((1 - TRAIN_SHARE) * len(uniq))), replace=False).tolist())
    return {s: ("test" if groups[s] in test else "train") for s in shot_ids}


def gains_for(frame, part, arms):
    train, test = frame[part == "train"], frame[part == "test"]
    y = test["y"].to_numpy()
    preds = {a: lm.fit_predict(train, test, [c for c in cols if c in train and train[c].notna().any()])[0]
             for a, cols in arms.items()}
    return {a: float(np.mean((preds["M"] - y) ** 2 - (p - y) ** 2)) for a, p in preds.items() if a != "M"}, \
        {"decisions": len(y), "positive": int(y.sum())}


def summary(table):
    lines = ["Information horizon on MAST lost discharges (grouped random splits, seeds 1-3): Brier gain over the "
             "machine-side inputs, mean (min to max over seeds); * = positive in all three seeds.", ""]
    arms = [a for a in table["arm"].unique()]
    header = "arm           | " + " | ".join(f"{a}-{b} ms" for a, b in BANDS_MS)
    lines.append(header)
    for arm in arms:
        cells = []
        for a, b in BANDS_MS:
            g = table[(table["arm"] == arm) & (table["band"] == f"{a}-{b}")]["gain"]
            star = "*" if len(g) == len(SEEDS) and (g > 0).all() else " "
            cells.append(f"{g.mean():+.4f}{star} ({g.min():+.4f} to {g.max():+.4f})")
        lines.append(f"{arm:<13} | " + " | ".join(cells))
    lines += ["", "Descriptive: where information beyond the machine-side inputs appears, not why; groups overlap "
              "physically; within seen campaigns only."]
    return "\n".join(lines)


def main():
    from scripts import saddle_correction as sc
    windows, shots = sc.load_tables()
    win = dataset.labelled_windows(windows, shots)
    cols = lm.model_columns()
    arms = arm_columns(cols["F"], cols["M"])
    rows = []
    folder = os.path.join(config.RESULTS_DIR, "landmark_mast")
    os.makedirs(folder, exist_ok=True)
    for a, b in BANDS_MS:
        frame = band_frame(win, a, b)
        groups = lr.twin_groups(frame["shot_id"].unique())
        for seed in SEEDS:
            split = grouped_split(frame["shot_id"].unique(), groups, seed)
            part = frame["shot_id"].map(split).to_numpy()
            gains, counts = gains_for(frame, part, arms)
            for arm, g in gains.items():
                rows.append({"band": f"{a}-{b}", "seed": seed, "arm": arm, "gain": g, **counts})
            pd.DataFrame(rows).to_csv(os.path.join(folder, "horizon.csv"), index=False)
            print(f"band {a}-{b} seed {seed} done", flush=True)
    out = summary(pd.DataFrame(rows))
    with open(os.path.join(folder, "horizon.txt"), "w") as f:
        f.write(out + "\n")
    print(out)
    for i in range(0, len(out), 3400):
        notify.send(f"Information horizon ({i // 3400 + 1})\n\n" + out[i:i + 3400])


if __name__ == "__main__":
    main()
