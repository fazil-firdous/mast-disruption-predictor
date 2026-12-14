"""Stage 1 synthetic gate (FREEZE_SHEET_A.md 0.12) and positive control (0.14) from the per-rep JSONL files.

    python aggregate_stage1.py runs/stage1 > stage1_tables.md

Evaluable rep: >= 50 components on >= 20 days and nonzero flip variance. A cell passes iff R_e >= 1900, the one-sided
95 % Clopper-Pearson upper bound of the rejection rate (p < 0.05) among evaluable reps is <= 0.08, and
mean(z) + 1.645 SD(z)/sqrt(R_e) <= 0.24 with z = T / SD(T_b). KKK gates (0.10, 0.13) are evaluated separately.
"""
import glob, json, os, sys

import numpy as np
from scipy.stats import beta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GATED, REPORTED   # noqa: E402

R_FULL, R_MIN, CP_MAX, Z_MAX, ALPHA = 2000, 1900, 0.08, 0.24, 0.05


def load(root):
    reps = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "reps_*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line)
                reps.setdefault(r["cell"], {})[r["rep"]] = r          # duplicates (resumed chunks) collapse
    return reps


def cp_upper(x, n):
    return 1.0 if x == n else float(beta.ppf(0.95, x + 1, n - x))


def cell_stats(rows, key, n_planned):
    T, sd, p, ev = [], [], [], []
    shift = []
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        e = v["n_comp"] >= 50 and v["n_days"] >= 20 and v["sd_Tb"] > 0
        ev.append(e)
        if e:
            T.append(v["T"]); sd.append(v["sd_Tb"]); p.append(v["p"])
        a, u = r.get(key + "|mean_s_affL"), r.get(key + "|mean_s_unaffL")
        if a is not None and u is not None:
            shift.append(a - u)
    T, sd, p = map(np.asarray, (T, sd, p))
    Re = int(len(T))
    rej = int((p < ALPHA).sum())
    z = T / sd if Re else np.array([])
    zb = float(z.mean() + 1.645 * z.std(ddof=1) / np.sqrt(Re)) if Re > 1 else np.nan
    return dict(done=len(ev), planned=n_planned, Re=Re, rej=rej, rate_ev=rej / Re if Re else np.nan,
                rate_all=rej / n_planned, cp=cp_upper(rej, Re) if Re else 1.0, zbound=zb,
                zmean=float(z.mean()) if Re else np.nan, shift=float(np.mean(shift)) if shift else np.nan)


def gate(s):
    fails = []
    if s["done"] < s["planned"]:
        fails.append("incomplete")
    if s["Re"] < R_MIN:
        fails.append("R_e < 1900")
    if s["cp"] > CP_MAX:
        fails.append("CP upper > 0.08")
    if not s["zbound"] <= Z_MAX:
        fails.append("z bound > 0.24")
    return fails


def main(root):
    reps = load(root)
    out = ["| Cell | Observable | Reps done | R_e | Rejections | Rate (evaluable) | Rate (all) | CP upper | "
           "z̄ + 1.645 s_z/√R_e | Mean shift of s, affected − unaffected L | Result |", "|" + "---|" * 11]
    all_pass, complete = True, True
    for cell in GATED:
        rows = [reps.get(cell, {})[k] for k in sorted(reps.get(cell, {}))]
        for obs in ("B", "dBdt"):
            s = cell_stats(rows, f"CA|{obs}", R_FULL)
            f = gate(s)
            complete &= "incomplete" not in f
            all_pass &= not f
            out.append(f"| {cell} | {obs} | {s['done']} | {s['Re']} | {s['rej']} | {s['rate_ev']:.4f} | "
                       f"{s['rate_all']:.4f} | {s['cp']:.4f} | {s['zbound']:.3f} | {s['shift']:+.3f} | "
                       f"{'PASS' if not f else 'FAIL: ' + ', '.join(f)} |")
    rows = [reps.get("N3", {})[k] for k in sorted(reps.get("N3", {}))]
    s = cell_stats(rows, "R0|B", R_FULL)
    r0_fails_n3 = s["done"] == R_FULL and s["Re"] >= R_MIN and (s["cp"] > CP_MAX or s["zbound"] > Z_MAX)
    out += ["", "**Positive control (0.14), R0 on N3, observable B:** "
            f"R_e = {s['Re']}, rejections {s['rej']} ({s['rate_ev']:.4f}), CP upper {s['cp']:.4f}, "
            f"z bound {s['zbound']:.3f}, mean shift {s['shift']:+.3f} → "
            + ("R0 fails N3 through an evaluable run (required)." if r0_fails_n3 else
               "R0 does NOT fail N3 as required → STOP." if s["done"] == R_FULL else "incomplete.")]
    out += ["", "| Reported scenario | Observable | Reps | R_e | Rejection rate (evaluable) | Mean T | "
            "Mean shift of s, affected − unaffected L |", "|" + "---|" * 7]
    for cell in REPORTED:
        rows = [reps.get(cell, {})[k] for k in sorted(reps.get(cell, {}))]
        for obs in ("B", "dBdt"):
            s = cell_stats(rows, f"CA|{obs}", 400)
            T = [r[f"CA|{obs}"]["T"] for r in rows if f"CA|{obs}" in r]
            out.append(f"| {cell} | {obs} | {s['done']} | {s['Re']} | {s['rate_ev']:.3f} | "
                       f"{np.mean(T) if T else np.nan:+.3f} | {s['shift']:+.3f} |")
    secs = [r["seconds"] for c in reps.values() for r in c.values()]
    out += ["", f"Synthetic part: {'complete' if complete else 'INCOMPLETE'}; all 24 cells pass: {all_pass and complete}; "
            f"R0 fails N3 as required: {r0_fails_n3}. Compute: {len(secs)} reps, {sum(secs) / 3600:.1f} core-hours."]
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
