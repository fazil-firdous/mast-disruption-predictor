"""Level-1 research track for the always-on server (scripts/research_server.py).

An ordered list of steps (data, features, the M5-M7 development screens). Each step has a stamp made from the code of
the scripts it depends on, its arguments, the stamp of the step before it and the dataset stamp; a step runs when its
stamp differs from the one recorded after its last run. So a step reruns only when its code or its input changed,
and a pushed fix to one script reruns that step and everything after it. A step counts as done once tried (a step
that always fails is not retried forever); it is tried again when its code changes.

Every step only reads M5-M7 for science; M8-M9 stay locked (the scripts refuse them).

Usage (by hand, outside the server):  MAST_HOME=... python scripts/l1_track.py [--status] [--run-next]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402

STATE = os.path.join(config.LOGS_DIR, "l1_track.json")
DATASET_STAMP = os.path.join(config.PROCESSED_DIR, "stamp.json")

SHIPPED_REL = "results/level1/l1_features_m5m7.parquet"
RAW_ABM = os.path.join(config.HOME_DIR, "data", "level1", "abm")
# (name, script arguments, scripts whose code the result depends on, needs the built windows table)
FETCH = ["scripts/level1_fetch.py"]
FEAT = FETCH + ["scripts/l1_features.py"]
DEV = FEAT + ["scripts/dev_l1.py", "src/dataset.py", "src/features.py", "src/models.py", "src/evaluate.py"]
STEPS = [
    ("level-1 download", ["scripts/level1_fetch.py", "--sources", "abm", "xdc", "--workers", "16"], FETCH, False),
    ("level-1 features", ["scripts/l1_features.py"], FEAT, True),
    # servers that cannot reach STFC install the shipped M5-M7 table instead of the two steps above
    ("level-1 features (shipped)", ["scripts/l1_install.py"], ["scripts/l1_install.py", SHIPPED_REL], True),
    ("dev screen", ["scripts/dev_l1.py"], DEV, True),
    ("dev screen, 5 ms delay", ["scripts/dev_l1.py", "--delay-ms", "5"], DEV, True),
    # the project's E15 default: candidates out of training, judged on clear endings
    ("dev screen, clear endings", ["scripts/dev_l1.py", "--judge", "clear"], DEV, True),
    ("dev screen, clear endings, 5 ms delay", ["scripts/dev_l1.py", "--judge", "clear", "--delay-ms", "5"], DEV, True),
    ("DiD screen", ["scripts/did_screen.py"], DEV + ["scripts/did_screen.py"], True),
    ("DiD placebo", ["scripts/did_screen.py", "--placebo"], DEV + ["scripts/did_screen.py"], True),
    ("deviation map", ["scripts/deviation_map.py"], DEV + ["scripts/deviation_map.py"], True),
    # Evaluation Rule v1 (docs/evaluation_rule_v1.md): termination classes, then the screen re-scored under it
    ("rule v1 classes", ["scripts/rule_v1.py"], ["scripts/rule_v1.py", "src/extras.py"], True),
    ("rule v1 re-score", ["scripts/dev_rule_v1.py"], DEV + ["scripts/rule_v1.py", "scripts/dev_rule_v1.py"], True),
    ("rule v1, LOSS target 200 ms", ["scripts/dev_rule_v1.py", "--target", "rule", "--horizon-ms", "200",
                                     "--sets", "baseline,+both"], DEV + ["scripts/rule_v1.py", "scripts/dev_rule_v1.py"], True),
    ("rule v1, LOSS target 300 ms, rolling threshold",
     ["scripts/dev_rule_v1.py", "--target", "rule", "--horizon-ms", "300", "--sets", "baseline", "--rolling-days", "10",
      "--fa", "0.035"],
     DEV + ["scripts/rule_v1.py", "scripts/dev_rule_v1.py"], True),
    ("IRE detector", ["scripts/ire_detect.py"], ["scripts/ire_detect.py", "src/extras.py"], True),
]
# lines of a step's log that are noise in a Telegram summary
NOISE = re.compile(r"Warning|warnings\.warn|^\s*$|^\s+\S.*= |it/s\]|s/it\]|^\s*(deltas|D\[ok\]|mads|diff_b_a)")


def _hash_files(paths):
    h = hashlib.sha256()
    for p in paths:
        full = os.path.join(config.REPO_DIR, p)
        h.update(p.encode())
        if os.path.exists(full):
            with open(full, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def stamps():
    """Stamp of every step, chained so a change upstream changes every step after it."""
    data = open(DATASET_STAMP).read() if os.path.exists(DATASET_STAMP) else "no dataset"
    out, prev = {}, ""
    for name, args, deps, needs_windows in STEPS:
        h = hashlib.sha256((prev + json.dumps(args) + _hash_files(deps)
                            + (data if needs_windows else "")).encode()).hexdigest()[:16]
        out[name] = h
        if name in ("level-1 download", "level-1 features", "level-1 features (shipped)"):
            prev = h   # later steps depend on the features; the screens do not depend on each other
    return out


def read_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_state(state):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".part"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def stfc_reachable():
    """True if the STFC level-1 store answers (the download and feature steps run here), else the shipped
    feature table is installed instead."""
    from src.data import check_connection   # the server's own check: reads one shot from the same host
    try:
        return check_connection(attempts=2)[0]
    except Exception:
        return False


def active_steps():
    """The steps for this server: download + features where STFC answers (or raw files are already here),
    otherwise the shipped table."""
    have_raw = os.path.isdir(RAW_ABM) and len(os.listdir(RAW_ABM)) > 1000
    direct = have_raw or stfc_reachable()
    drop = ("level-1 features (shipped)",) if direct else ("level-1 download", "level-1 features")
    return [s for s in STEPS if s[0] not in drop]


def next_step(windows_ready):
    """(name, command) of the first step whose stamp changed, or None. Steps that need the windows table wait
    until it exists."""
    done, now = read_state(), stamps()
    for name, args, _, needs_windows in active_steps():
        if done.get(name, {}).get("stamp") == now[name]:
            continue
        if needs_windows and not windows_ready:
            return None
        return name, [sys.executable, *args]
    return None


def record(name, code, log_path):
    """Mark a step tried with its current stamp; return a short text summary for Telegram."""
    state = read_state()
    state[name] = {"stamp": stamps()[name], "exit": code}
    write_state(state)
    return summary(name, code, log_path)


def summary(name, code, log_path, n=30):
    """The last n meaningful lines of a step's log, headed by the step and its exit code."""
    lines = []
    if log_path and os.path.exists(log_path):
        with open(log_path, errors="replace") as f:
            lines = [ln.rstrip() for ln in f.read().replace("\r", "\n").split("\n") if not NOISE.search(ln)]
    head = f"L1 track: {name} {'finished' if code == 0 else f'FAILED (exit {code})'}"
    # the screens print their ranked table first (most important rows on top), so they keep the first lines
    keep = lines[:n] if code == 0 and name.startswith("DiD") else lines[-n:]
    return head + "\n\n" + "\n".join(keep)


def status_text(windows_ready=True):
    done, now = read_state(), stamps()
    rows = []
    for name, *_ in active_steps():
        d = done.get(name)
        mark = ("done" if d and d["stamp"] == now[name] and d["exit"] == 0 else
                "failed" if d and d["stamp"] == now[name] else "to run")
        rows.append(f"{mark:7s} {name}")
    return "L1 track\n" + "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--run-next", action="store_true", help="run the next pending step here, in the foreground")
    a = ap.parse_args()
    ready = os.path.exists(os.path.join(config.PROCESSED_DIR, "windows.parquet"))
    if a.run_next:
        step = next_step(ready)
        if step is None:
            print("nothing to run")
            return
        name, cmd = step
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        log = os.path.join(config.LOGS_DIR, f"l1_{name.replace(' ', '_').replace(',', '')}.log")
        with open(log, "w") as f:
            code = subprocess.run(cmd, cwd=config.REPO_DIR, stdout=f, stderr=subprocess.STDOUT).returncode
        print(record(name, code, log))
        return
    print(status_text(ready))


if __name__ == "__main__":
    main()
