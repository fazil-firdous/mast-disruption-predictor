"""Forward the literature scout's digests to Telegram.

The scout runs as a scheduled cloud task and commits one file per run to the repository branch `scout-digests`
(`digests/*.md`, plus its growing `memory.md`). The research server calls relay() every few minutes: it fetches that
branch, sends every digest it has not sent before to Telegram and keeps a copy in MAST_HOME/scout/digests/.

Usage by hand: MAST_HOME=... python scripts/scout_relay.py
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, notify  # noqa: E402

BRANCH = "scout-digests"
REF = f"refs/remotes/origin/{BRANCH}"
DIR = os.path.join(config.HOME_DIR, "scout")
SENT = os.path.join(DIR, "relayed.json")
MAX_PER_CALL = 6   # after a long outage, catch up a few at a time


def git(*args):
    r = subprocess.run(["git", *args], cwd=config.REPO_DIR, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout


def send_long(text, limit=3900):
    part = ""
    for line in text.splitlines(keepends=True):
        if len(part) + len(line) > limit and part:
            notify.send(part)
            part = ""
        part += line
    if part.strip():
        notify.send(part)


def relay():
    """Send new digests; returns how many were sent. Never raises (a failure here must not stop the server)."""
    try:
        code, _ = git("fetch", "-q", "origin", f"+refs/heads/{BRANCH}:{REF}")
        if code != 0:
            return 0
        code, out = git("ls-tree", "--name-only", REF, "digests/")
        if code != 0:
            return 0
        names = sorted(n for n in out.split() if n.endswith(".md"))
        os.makedirs(os.path.join(DIR, "digests"), exist_ok=True)
        try:
            sent = set(json.load(open(SENT)))
        except (OSError, ValueError):
            sent = set()
        if not sent and len(names) > MAX_PER_CALL:   # first time: do not flood Telegram with the backlog
            sent = set(names[:-1])
        new = [n for n in names if n not in sent][:MAX_PER_CALL]
        for name in new:
            code, text = git("show", f"{REF}:{name}")
            if code != 0 or not text.strip():
                continue
            with open(os.path.join(DIR, "digests", os.path.basename(name)), "w") as f:
                f.write(text)
            send_long(text)
            sent.add(name)
        tmp = SENT + ".part"
        with open(tmp, "w") as f:
            json.dump(sorted(sent), f)
        os.replace(tmp, SENT)
        return len(new)
    except Exception as error:   # noqa: BLE001
        print(f"[scout_relay] {type(error).__name__}: {error}")
        return 0


if __name__ == "__main__":
    print(f"sent {relay()} new digests")
