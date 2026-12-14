"""Stage 1 synthetic cells (FREEZE_SHEET_A.md 0.11-0.12, 0.14) on the real M6-M7 E1 graph, with checkpoint/resume.

    python stage1.py --cell N3 --reps 0:200 --out runs/stage1 [--procs 4]

Writes one JSON line per completed rep to <out>/<cell>/reps_<a>_<b>.jsonl; reps already present are skipped.
Gated cells (12 scenarios, both observables in one simulation) run 2000 reps; N3 also scores R0 on the same draws
(0.14). Reported scenarios run 400 reps.
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import one_rep, GATED, REPORTED   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH = os.path.join(HERE, "..", "inputs", "e1_graph.csv")
N_REPS = {**{c: 2000 for c in GATED}, **{c: 400 for c in REPORTED}}


def load_graph():
    g = pd.read_csv(GRAPH)
    return g[g.split == "H1"].reset_index(drop=True)          # G1 graph: the real M6-M7 E1 triplets


_G = None


def _work(args):
    global _G
    cell, rep = args
    if _G is None:
        _G = load_graph()
    t = time.time()
    res = one_rep(_G, cell, rep, stage="S1", scorers=("CA", "R0") if cell == "N3" else ("CA",))
    res.update(cell=cell, rep=rep, seconds=round(time.time() - t, 2))
    return json.dumps(res, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(N_REPS))
    ap.add_argument("--reps", required=True, help="a:b, half-open")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--done", default=os.path.join(HERE, "..", "runs", "stage1"),
                    help="folder of committed results; reps found there are skipped")
    a = ap.parse_args()
    lo, hi = map(int, a.reps.split(":"))
    hi = min(hi, N_REPS[a.cell])
    d = os.path.join(a.out, a.cell)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"reps_{lo:04d}_{hi:04d}.jsonl")
    done = set()
    for p in [path] + glob.glob(os.path.join(a.done, a.cell, "reps_*.jsonl")):
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["rep"])
                except (ValueError, KeyError):
                    pass
    todo = [(a.cell, r) for r in range(lo, hi) if r not in done]
    print(f"{a.cell} reps {lo}:{hi}: {len(done)} done, {len(todo)} to run on {a.procs} processes", flush=True)
    with Pool(a.procs) as pool, open(path, "a") as f:
        for i, line in enumerate(pool.imap_unordered(_work, todo), 1):
            f.write(line + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
