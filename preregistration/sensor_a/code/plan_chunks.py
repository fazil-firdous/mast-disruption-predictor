"""Chunks of Stage 1 reps still missing from preregistration/sensor_a/runs/stage1, as a GitHub Actions matrix.
Prints 'matrix=<json>' and 'any=true|false'. Standard library only (runs before any install)."""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs", "stage1")
GATED = ["N0", "N1", "N2", "N3", "N5", "N6", "N9", "N10", "N4", "N7", "N8", "N11"]
REPORTED = ["P1s1.2", "P1s1.5", "P1s2", "P1r1.2", "P1r1.5", "P1r2", "P2", "P3", "L1", "L2", "L3", "L4", "L5", "L6"]
CHUNK = {"N3": 150}            # N3 also scores R0, so its chunks are smaller
DEFAULT_CHUNK = 200


def done_reps(cell):
    reps = set()
    for f in glob.glob(os.path.join(RUNS, cell, "reps_*.jsonl")):
        for line in open(f):
            try:
                reps.add(json.loads(line)["rep"])
            except (ValueError, KeyError):
                pass
    return reps


inc = []
for cell, n in [(c, 2000) for c in GATED] + [(c, 400) for c in REPORTED]:
    have = done_reps(cell)
    step = CHUNK.get(cell, DEFAULT_CHUNK)
    for a in range(0, n, step):
        b = min(a + step, n)
        if any(r not in have for r in range(a, b)):
            inc.append(dict(cell=cell, reps=f"{a}:{b}", tag=f"{a:04d}"))
print("matrix=" + json.dumps(inc))
print("any=" + ("true" if inc else "false"))
