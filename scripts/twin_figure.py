"""Twin divergence: main figure of the primary map (Figure 1; drawing only, no statistic computed here).

    python scripts/twin_figure.py

Reads RESULTS_DIR/twin_divergence/{departures.csv, t_main_case.csv, t_main_placebo.csv, robustness.csv, mast.txt}
and writes figure_map.png, figure_map.pdf and figure_map_caption.txt next to them. The caption (CAPTION) defines
every mark. Departures not attributable to the loss would be open circles with a letter (F far lead, P placebo, S
skewed signal with the sign test not agreeing, U unmatched input imbalanced); none occurred on MAST.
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
DISPLAY = {  # row labels with units, for readers who do not know the code names
    "ip_abs": "plasma current (A)", "prad": "radiated power (W)", "neutrons": "neutron rate (1/s)",
    "pnbi": "beam power (W)", "lm": "locked mode, n=1 (T)", "mirnov": "Mirnov RMS (T)",
    "sol": "solenoid current (A)", "mir_lf": "Mirnov 1-5 kHz (T)", "mir_tm": "Mirnov 5-20 kHz (T)",
    "mir_mf": "Mirnov 20-50 kHz (T)", "mir_hf": "Mirnov 50-250 kHz (T)", "ne": "line density (1/m3)",
    "fgw": "Greenwald fraction", "q95": "q95", "li": "internal inductance l_i", "betan": "normalised beta",
    "kappa": "elongation", "zmag": "axis height (m)", "ref": "programmed current (A)"}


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


def anchored_cells(dep, names, leads):
    """Boolean (signals, leads) in the given lead order: cells inside each signal's anchored run (10 ms to its
    departure lead), whether interpreted or not."""
    out = np.zeros((len(names), len(leads)), dtype=bool)
    for i, name in enumerate(names):
        if name in dep.index and np.isfinite(dep.at[name, "departure_ms"]):
            out[i] = leads <= dep.at[name, "departure_ms"]
    return out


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
    run = anchored_cells(dep, names, leads[order])
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])
    cmap.set_bad(NA)
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(2, 1, figsize=(11, 15), gridspec_kw={"hspace": 0.28})
    fig.subplots_adjust(left=0.24, right=0.80)
    n, m = len(names), len(leads)
    titles = ("(a) case: lost L minus kept K1", "(b) placebo: kept K1 minus kept K2")
    for ax, arm, title in zip(axes, ("case", "placebo"), titles):
        z = t[arm].to_numpy(dtype=float)[:, order] / crit[arm]
        im = ax.imshow(np.ma.masked_invalid(np.clip(z, -LIMIT, LIMIT)), cmap=cmap, vmin=-LIMIT, vmax=LIMIT,
                       aspect="auto", interpolation="nearest")
        for i, j in zip(*np.where(np.abs(z) > 1)):
            inside = arm == "case" and run[i, j]
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.8 if inside else 1.3,
                                   ls="-" if inside else (0, (2, 1.5))))
        ticks = [k for k, h in enumerate(leads[order]) if h % 50 == 0 or h == 10]
        ax.set_xticks(ticks, [str(leads[order][k]) for k in ticks])
        ax.set_yticks(range(n), [DISPLAY.get(x, x) for x in names])
        ax.set_xlabel("lead before the loss (ms)")
        ax.set_title(f"{title}   (own critical |T| {crit[arm]:.2f})", loc="left", fontsize=13, color=INK)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=12)
        for s in ax.spines.values():
            s.set_visible(False)
        for i, name in enumerate(names):  # low-power mark, dark hatch so that it survives greyscale print
            if name in dep.index and isinstance(dep.at[name, "power_note"], str) and dep.at[name, "power_note"]:
                ax.add_patch(Rectangle((-2.9, i - 0.42), 1.5, 0.84, fill=False, hatch="xxx", ec=INK, lw=1.0))
        ax.set_xlim(-3.2, m - 0.5)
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
                ax.plot(xs, [i, i], color=INK, lw=2.5, solid_capstyle="round")
            ax.plot(x, i, "o", ms=11, mfc=INK, mec="white", mew=1.8)
            if name in rob.index:
                for k, (code, lab) in enumerate(SECONDARIES):
                    shape, filled = support_mark(rob.at[name, lab] if lab in rob.columns else "not evaluable")
                    ax.plot(m + 0.8 + 1.4 * k, i, shape, ms=10, mfc=INK if filled else "white", mec=INK, mew=1.5,
                            clip_on=False)
        else:
            ax.plot(x, i, "o", ms=12, mfc="white", mec=INK)
            ax.text(x, i, letter(str(r["verdict"])), ha="center", va="center", fontsize=8, color=INK)
    for k, (code, _) in enumerate(SECONDARIES):
        ax.text(m + 0.8 + 1.4 * k, -1.0, code, ha="center", fontsize=12, color=INK)
    cb = fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.02, 0.4]))
    cb.set_label("T / critical |T| of the panel, clipped at +-2 (red: the later shot is higher)", color=INK)
    cb.ax.tick_params(colors=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"figure_map.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


CAPTION = (
    "Figure 1. Twin divergence map of MAST, primary analysis (3,165 triplets in 933 programme clusters). Rows: "
    "signals; columns: lead before the loss, 300 ms on the left to 10 ms on the right. (a) Case, lost discharge L "
    "minus its nearest earlier kept repeat K1; (b) placebo, K1 minus the next earlier kept repeat K2, at the same "
    "times. Colour: T divided by the panel's own critical value (3.30 for the case, 3.21 for the placebo; each from "
    "its own max-T over the 540 evaluable cells, 18 signals x 30 leads, 2,000 whole-cluster sign flips), clipped at "
    "+-2; red means the later shot is higher (L above K1 in a, K1 above K2 in b). Only outlined cells are significant "
    "at the family-wise 5% level; shading inside the band -1 to +1 is below the panel's critical value and is not "
    "significance, and because each panel is scaled by its own critical value, equal colours in (a) and (b) are equal "
    "fractions of different critical values. "
    "Solid outline: inside an anchored run, the consecutive significant leads of one sign starting at 10 ms; no gap "
    "is allowed. Dashed outline: significant outside an anchored run; not a departure under the protocol and not "
    "interpreted (this class was added after the map was seen). Filled circle: first detectable departure, the "
    "longest lead of the anchored run (an approximate lower bound on the onset only on the tested synthetic data, "
    "4.6); bar: 95% cluster-"
    "bootstrap range. Squares right of panel (a): support from the cell-matched (C), gap-matched (G) and beam-matched "
    "(B) secondary maps; filled = supports (rejects at the primary lead with the same sign), open = does not support, "
    "x = not evaluable; the resulting class is given in the table of 4.4. Cross-hatched box left of a row, in both panels: low "
    "power (absolute placebo skewness above 1, as in 3.5; 11 signals), where absence of a departure is uninformative. Grey cells: not "
    "evaluable; the whole grey row is the programmed plasma current, the matching variable, whose difference is "
    "exactly zero in most clusters (zero scale at every lead). Signal definitions and units: Table S1.")


def main():
    folder = os.path.join(config.RESULTS_DIR, "twin_divergence")
    draw(folder)
    with open(os.path.join(folder, "figure_map_caption.txt"), "w") as f:
        f.write(CAPTION + "\n")
    path = os.path.join(folder, "figure_map.png")
    print("wrote", path)
    notify.send_file(path, "Twin divergence, Figure 1 (primary map)")


if __name__ == "__main__":
    main()
