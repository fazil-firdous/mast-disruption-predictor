"""EXPLORATORY (v2 design). Stage-1 pool shots only (committed allow-list). For every placed KKK triple (frozen t_e
from runs/kkk/triples_placed.csv) read the fast magnetic arrays over (t_e - 31.2 ms, t_e] and save them per shot.
Every read is logged. No cohort, lost-shot or M8-M9 data is read: the allow-list check refuses any other shot."""
import os, sys, time, csv, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

ROOT = "/home/user/mast-disruption-predictor"
sys.path.insert(0, ROOT)
from src.data import open_group

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "win")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "read_log.csv")
ALLOW = set(pd.read_csv(f"{ROOT}/preregistration/sensor_a/inputs/kkk_allow_list.csv").shot_id)
ARRAYS = {"cc": ("b_field_pol_probe_cc_field", "b_field_pol_probe_cc_channel"),
          "omv": ("b_field_pol_probe_omv_voltage", "b_field_pol_probe_omv_channel"),
          "tor": ("b_field_tor_probe_cc_field", "b_field_tor_probe_cc_channel")}
BACK = 0.0312   # covers the windows ending at t_e and at t_e - 20 ms, plus margin
_lock = threading.Lock()


def log(shot, what):
    with _lock, open(LOG, "a") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), shot, what])


def read_shot(shot, tes):
    if shot not in ALLOW:
        raise PermissionError(shot)
    fn = os.path.join(OUT, f"{shot}.npz")
    if os.path.exists(fn):
        return
    for attempt in range(4):
        try:
            ds = open_group(shot, "magnetics")
            out = {"tes": np.array(sorted(tes))}
            for key, (var, chdim) in ARRAYS.items():
                if var not in ds:
                    log(shot, f"magnetics (no {var})")
                    continue
                v = ds[var]
                tn = [d for d in v.dims if d.startswith("time")][0]
                t = ds[tn].values.astype(float)
                for j, te in enumerate(out["tes"]):
                    lo, hi = np.searchsorted(t, te - BACK), np.searchsorted(t, te, side="right")
                    X = np.asarray(v.isel({tn: slice(lo, hi)}).transpose(chdim, tn).values, np.float64)
                    out[f"{key}_t{j}"] = t[lo:hi]
                    out[f"{key}_x{j}"] = X
                log(shot, f"magnetics/{var} window")
            np.savez_compressed(fn, **out)
            return
        except FileNotFoundError:
            log(shot, "magnetics (no group)")
            np.savez_compressed(fn, tes=np.array(sorted(tes)))
            return
        except Exception as err:
            last = err
            time.sleep(2 * 2 ** attempt)
    print("FAILED", shot, last, flush=True)


def main():
    p = pd.read_csv(f"{ROOT}/preregistration/sensor_a/runs/kkk/triples_placed.csv")
    p = p[p.status == "placed"]
    need = {}
    for r in p.itertuples():
        for s in (r.shot_id, r.k1, r.k2):
            need.setdefault(int(s), set()).add(float(r.t_e))
    print(len(need), "shots", flush=True)
    done = 0
    with ThreadPoolExecutor(12) as ex:
        for _ in ex.map(lambda kv: read_shot(*kv), need.items()):
            done += 1
            if done % 100 == 0:
                print(done, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
