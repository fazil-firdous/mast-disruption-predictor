"""Twin divergence: main figure of the primary map (Figure 1; drawing only, no statistic computed here).

    python scripts/twin_figure.py

Reads RESULTS_DIR/twin_divergence/{departures.csv, t_main_case.csv, t_main_placebo.csv, robustness.csv, mast.txt}
and writes figure_map.png and figure_map.pdf next to them. Two panels on one colour scale: (a) case L - K1 and
(b) placebo K1 - K2, signals by lead before the loss, colour = T / critical |T| of the panel's own max-T
(|value| > 1 is a significant cell, outlined). Panel (a) marks each interpreted first detectable departure (filled
circle, bar = cluster-bootstrap interval) and, at the right, the support from each secondary map (C cell-matched,
G gap-matched, B beam-matched; filled square = supports, open = does not, x = not evaluable) and the robustness
class. Departures not attributable to the loss are open circles with a letter (F far lead, P placebo, S skewed
signal with the sign test not agreeing, U unmatched input imbalanced). A hatched mark left of a row = low power
(skewed placebo). Grey cells = not evaluable (fewer than 30 clusters or zero scale).
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config, notify

BLUE, RED, MID, NA, INK, MUTED = "#257de0", "#ec4647", "#efefef", "#d9d9d9", "#1f1f1f", "#6b6b6b"
SECONDARIES = (("C", "cell-matched"), ("G", "gap-matched"), ("B", "beam-matched"))
LIMIT = 2.0  # colour scale: T / critical |T| clipped to +-2


def critical_values(text):
    """(case, placebo) critical |T| of the primary map from mast.txt."""
    m = re.search(r"all campaigns \(primary\).*?critical \|T\| main ([0-9.]+) \(placebo ([0-9.]+)\)", text)
    if not m:
        raise ValueError("primary critical values not found in mast.txt")
    return float(m.group(1)), float(m.group(2))


def letter(verdict):
    """Letter for a departure not attributable to the loss, or '' for anything else."""
    for key, code in (("far-lead", "F"), ("placebo", "P"), ("skewed", "S"), ("unmatched input", "U")):
        if "not attributable" in verdict and key in verdict or (code == "U" and verdict.startswith(key)):
            return code
    return ""


def support_mark(value):
    return {"yes": ("s", True), "no": ("s", False)}.get(value, ("x", True))


def draw(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    dep = pd.read_csv(os.path.join(folder, "departures.csv")).set_index("signal")
    t = {arm: pd.read_csv(os.path.join(folder, f"t_main_{arm}.csv"), index_col=0) for arm in ("case", "placebo")}
    rob_path = os.path.join(folder, "robustness.csv")
    rob = pd.read_csv(rob_path).set_index("signal") if os.path.exists(rob_path) else pd.DataFrame()
    with open(os.path.join(folder, "mast.txt")) as f:
        crit = dict(zip(("case", "placebo"), critical_values(f.read())))
    names = list(t["case"].index)
    leads = np.array([int(c) for c in t["case"].columns])
    order = np.argsort(-leads)  # time runs left to right, towards the loss
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])
    cmap.set_bad(NA)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.55})
    n, m = len(names), len(leads)
    for ax, arm, title in zip(axes, ("case", "placebo"), ("(a) case L - K1", "(b) placebo K1 - K2")):
        z = t[arm].to_numpy(dtype=float)[:, order] / crit[arm]
        im = ax.imshow(np.ma.masked_invalid(np.clip(z, -LIMIT, LIMIT)), cmap=cmap, vmin=-LIMIT, vmax=LIMIT,
                       aspect="auto", interpolation="nearest")
        for i, j in zip(*np.where(np.abs(z) > 1)):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
        ticks = [k for k, h in enumerate(leads[order]) if h % 50 == 0 or h == 10]
        ax.set_xticks(ticks, [str(leads[order][k]) for k in ticks])
        ax.set_yticks(range(n), names if arm == "case" else [])
        ax.set_xlabel("lead before the loss (ms)")
        ax.set_title(f"{title}   (critical |T| {crit[arm]:.2f})", loc="left", fontsize=10, color=INK)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        for i, name in enumerate(names if arm == "case" else []):  # low-power mark
            if name in dep.index and isinstance(dep.at[name, "power_note"], str) and dep.at[name, "power_note"]:
                ax.add_patch(Rectangle((-1.9, i - 0.4), 0.8, 0.8, fill=False, hatch="////", ec=MUTED, lw=0.6,
                                       clip_on=False))
    ax = axes[0]
    col = {h: k for k, h in enumerate(leads[order])}
    for i, name in enumerate(names):
        if name not in dep.index or not np.isfinite(dep.at[name, "departure_ms"]):
            continue
        r = dep.loc[name]
        x = col.get(int(r["departure_ms"]))
        if bool(r["interpreted"]):
            lo, hi = r.get("boot_lo", np.nan), r.get("boot_hi", np.nan)
            if np.isfinite(lo) and np.isfinite(hi):
                xs = [col.get(int(round(v / 10) * 10), x) for v in (max(lo, leads.min()), min(hi, leads.max()))]
                ax.plot(xs, [i, i], color=INK, lw=2, solid_capstyle="round")
            ax.plot(x, i, "o", ms=8, mfc=INK, mec="white", mew=1.5)
            if name in rob.index:
                for k, (code, lab) in enumerate(SECONDARIES):
                    shape, filled = support_mark(rob.at[name, lab] if lab in rob.columns else "not evaluable")
                    ax.plot(m + 0.6 + 1.1 * k, i, shape, ms=7, mfc=INK if filled else "white", mec=INK,
                            clip_on=False)
                ax.text(m + 4.0, i, rob.at[name, "robustness"], va="center", fontsize=8, color=INK)
        else:
            ax.plot(x, i, "o", ms=9, mfc="white", mec=INK)
            ax.text(x, i, letter(str(r["verdict"])), ha="center", va="center", fontsize=6, color=INK)
    for k, (code, _) in enumerate(SECONDARIES):
        ax.text(m + 0.6 + 1.1 * k, -1.0, code, ha="center", fontsize=8, color=MUTED)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("T / critical |T| (clipped at +-2; L above K1 > 0)", fontsize=8, color=INK)
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    fig.text(0.01, 0.01, "Outlined: significant cell under the panel's max-T. Filled circle: interpreted first "
             "detectable departure (bar: cluster-bootstrap interval). C/G/B: cell-, gap-, beam-matched map; filled "
             "square supports, open does not, x not evaluable. Hatched mark: low power (skewed). Grey: not evaluable.",
             fontsize=7, color=MUTED, wrap=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"figure_map.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    draw(folder)
    path = os.path.join(folder, "figure_map.png")
    print("wrote", path)
    notify.send_file(path, "Twin divergence, Figure 1 (primary map)")


if __name__ == "__main__":
    main()
