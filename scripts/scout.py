"""Literature scout on the research server: one Claude Code run per call, digest to Telegram, memory kept on disk.

Each run picks a topic by the hour (India time), gives Claude Code the prompt in deploy/scout_prompt.md plus the
project's memory (MAST_HOME/scout/memory.md, first copied from deploy/scout_memory_seed.md), and lets it search and
read papers (web tools only). The digest goes to Telegram and to MAST_HOME/scout/digests/; the lines it writes after
"=== MEMORY ===" (sources reported, verified facts) are appended to the memory, so later runs build on earlier ones
and never report the same source twice. A systemd timer (deploy/setup_scout.sh) runs it every hour.

Needs the `claude` command and CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`) in the private .env.

Usage: python scripts/scout.py [--topic N] [--dry-run]
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, notify  # noqa: E402  (config loads the private .env)

DIR = os.path.join(config.HOME_DIR, "scout")
MEMORY = os.path.join(DIR, "memory.md")
STATE = os.path.join(DIR, "state.json")
PROMPT = os.path.join(config.REPO_DIR, "deploy", "scout_prompt.md")
SEED = os.path.join(config.REPO_DIR, "deploy", "scout_memory_seed.md")
MARKER = "=== MEMORY ==="
MAX_SOURCES_IN_PROMPT = 400   # the newest reported sources shown to the model; the file keeps them all
TIMEOUT_S = 40 * 60
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

TOPICS = [
    ("Bolometry, radiative collapse, MARFE and the density limit: radiation peaking, core/edge and up/down asymmetry, "
     "radiated fraction, radiation-driven islands", "radiation and density limit"),
    ("Plasma control system errors and vertical displacement events: vertical feedback failure, shape-control "
     "errors, actuator and coil-current saturation", "control errors and VDEs"),
    ("Spherical-tokamak events: internal reconnection events (IREs), low-q limits, sawteeth on MAST, MAST-U, NSTX, "
     "Globus-M, ST40", "spherical-tokamak events"),
    ("Locked modes and tearing modes: precursor rotation slowing, locking thresholds and scalings, error fields",
     "locked and tearing modes"),
    ("Evaluation and cross-campaign transfer of disruption predictors: alarm metrics, early and late alarms, "
     "threshold recalibration, adaptive and continual learning", "evaluation and transfer"),
    ("Thermal-quench timing and disruption taxonomies: TQ/CQ definitions on spherical tokamaks, root-cause surveys, "
     "chains of events", "TQ timing and taxonomies"),
    ("MAST-specific results, theses and reports (EPS proceedings, UKAEA, PPPL, OSTI), including MAST-U operation",
     "MAST theses and reports"),
    ("Disruptivity maps and hazard models on spherical tokamaks: disruptivity versus q, beta_N, li, shaping, "
     "rotation, density (for example Gerhardt 2013, Berkery 2023, DECAF)", "disruptivity and hazard"),
    ("New arXiv work from the last 3 days in physics.plasm-ph on disruptions, density limit, radiation, vertical "
     "stability, locked modes, spherical tokamaks or tokamak machine learning", "new arXiv"),
    ("Plasma physics theory behind disruptions with a measurable precursor: density-limit theory, radiative "
     "islands, tearing stability (Delta prime), ideal limits, edge cooling; what each predicts we could measure",
     "theory with measurable precursors"),
    ("Planned plasma terminations: current ramp-down, solenoid flux exhaustion, soft landings; how other machines "
     "tell a programmed end from a disruption in their labels and alarms", "programmed ends vs disruptions"),
    ("Classic disruption-prediction papers from JET, ASDEX Upgrade, DIII-D, JT-60U, NSTX (1990s-2010s): which "
     "features gave the earliest reliable warnings, and their exact definitions", "classic predictors"),
]


def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def memory_text():
    """The memory for the prompt: everything except the oldest source lines beyond MAX_SOURCES_IN_PROMPT."""
    if not os.path.exists(MEMORY):
        shutil.copy(SEED, MEMORY)
    lines = open(MEMORY).read().splitlines()
    src = [i for i, ln in enumerate(lines) if ln.startswith("- source:")]
    drop = set(src[:-MAX_SOURCES_IN_PROMPT])
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


def pick(now, topic=None):
    """(topic index, depth offset) from the India-time hour and the day of the year."""
    h, d = now.hour, now.timetuple().tm_yday
    i = (h % len(TOPICS)) if topic is None else topic % len(TOPICS)
    return i, ((d * 2 + h // 12) % 20) * 10


def split_digest(text):
    """(digest, memory lines) from the model's answer."""
    if MARKER not in text:
        return text.strip(), []
    digest, mem = text.split(MARKER, 1)
    keep = [ln.strip() for ln in mem.splitlines() if ln.strip().startswith(("source:", "fact:"))]
    return digest.strip(), keep[:8]


def remember(lines, stamp):
    if not lines:
        return
    with open(MEMORY, "a") as f:
        for ln in lines:
            f.write(f"- {ln}  [{stamp}]\n" if ln.startswith("fact:") else f"- {ln}\n")


def send_long(text, limit=3900):
    """Telegram allows 4096 characters per message: send in parts at line breaks."""
    part = ""
    for line in text.splitlines(keepends=True):
        if len(part) + len(line) > limit and part:
            notify.send(part)
            part = ""
        part += line
    if part.strip():
        notify.send(part)


def run(topic=None, dry=False):
    os.makedirs(os.path.join(DIR, "digests"), exist_ok=True)
    os.makedirs(os.path.join(DIR, "work"), exist_ok=True)
    now = dt.datetime.now(IST)
    i, offset = pick(now, topic)
    long_t, short_t = TOPICS[i]
    prompt = open(PROMPT).read().format(topic=long_t, topic_short=short_t, offset=offset)
    prompt += "\n\nMEMORY:\n" + memory_text()
    if dry:
        print(prompt)
        return 0
    cmd = [os.environ.get("SCOUT_CLAUDE", "claude"), "-p", "--output-format", "text"]
    if os.environ.get("SCOUT_MODEL"):
        cmd += ["--model", os.environ["SCOUT_MODEL"]]
    cmd += ["--allowedTools", "WebSearch,WebFetch"]   # last: the option takes a list
    state = read_json(STATE, {"ok": 0, "failed_in_row": 0})
    try:
        res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=TIMEOUT_S,
                             cwd=os.path.join(DIR, "work"))
        out, err, code = res.stdout, res.stderr, res.returncode
    except (OSError, subprocess.TimeoutExpired) as error:
        out, err, code = "", f"{type(error).__name__}: {error}", -1
    stamp = now.strftime("%Y-%m-%d %H:%M IST")
    if code != 0 or not out.strip():
        state["failed_in_row"] += 1
        write_json(STATE, state)
        if state["failed_in_row"] in (1, 6, 24):   # tell once, then again only if it keeps failing
            notify.send(f"scout run failed ({state['failed_in_row']} in a row, exit {code}): "
                        f"{(err or out).strip()[-600:]}")
        return 1
    digest, mem = split_digest(out)
    with open(os.path.join(DIR, "digests", now.strftime("%Y%m%d_%H%M") + ".md"), "w") as f:
        f.write(f"{stamp} | topic {i + 1}: {short_t} | offset {offset}\n\n{out}")
    remember(mem, now.strftime("%Y-%m-%d"))
    state.update(ok=state["ok"] + 1, failed_in_row=0, last=stamp)
    write_json(STATE, state)
    send_long(f"[scout #{state['ok']} | {stamp}]\n{digest}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic", type=int, help="topic number 1-12 instead of the hour's")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and stop")
    a = ap.parse_args()
    os.makedirs(DIR, exist_ok=True)
    lock = open(os.path.join(DIR, "scout.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another scout run is still going")
    sys.exit(run(None if a.topic is None else a.topic - 1, a.dry_run))


if __name__ == "__main__":
    main()
