"""Number ledger: every number in a results text, with the output file and line it comes from.

    python scripts/number_ledger.py DRAFT.md SOURCE [SOURCE ...] [--out ledger.md]

SOURCE files or folders hold the run outputs (.txt, .csv). For each number in the draft (headings and lines starting
with '<!--' are skipped), the ledger gives: 'exact' (the same number is printed in a source), 'rounded' (a source
number with more decimals rounds to it; percentages are also matched against shares, 16.8% <- 0.168), or 'NO SOURCE'.
Numbers in kW, kA or MW are matched against sources in W or A. A NO SOURCE number is either derived (write how in the text or the ledger) or an error. Exit code 1 if any number
has no source, so it can gate a draft.
"""
import argparse
import os
import re
import sys

import numpy as np

NUM = re.compile(r"(?<![\w.])[+\-−]?\d[\d,]*(?:\.\d+)?(?:e[+\-]?\d+)?%?(?![\w])", re.IGNORECASE)


def parse(token):
    """(float value, decimals, is_percent) of a number token; None if it is not a number."""
    t = token.replace("−", "-").replace(",", "").lstrip("+")
    pct = t.endswith("%")
    t = t.rstrip("%")
    try:
        value = float(t)
    except ValueError:
        return None
    m = re.match(r"-?\d+(?:\.(\d+))?", t)
    decimals = len(m.group(1)) if m and m.group(1) and "e" not in t.lower() else 0
    return value, decimals, pct


def numbers(text, skip_headings=True):
    """[(token, line number, line, text after the token, text around it)] for each number in the text."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if skip_headings and (s.startswith("#") or s.startswith("<!--")):
            continue
        for m in NUM.finditer(line):
            if parse(m.group()) is not None:
                out.append((m.group(), i, s, line[m.end():m.end() + 30], line[max(0, m.start() - 70):m.end() + 70]))
    return out


def source_numbers(paths):
    """[(value, decimals, is_percent, normalised token, file, line number)] from the source files."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.endswith((".txt", ".csv", ".md"))]
        else:
            files.append(p)
    out = []
    for f in files:
        with open(f, errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                for tok, *_ in numbers(line, skip_headings=False):
                    v, d, pct = parse(tok)
                    out.append((v, d, pct, tok.replace(",", "").lstrip("+").replace("−", "-"),
                                os.path.basename(f), i))
    return out


PREFIX = {"k": 1e3, "M": 1e6}


def match(token, sources, unit=""):
    """('exact' | 'exact, other sign' | 'rounded' | 'NO SOURCE', 'file:line' or ''). unit: the text after the number;
    a k or M prefix (kW, kA, MW) is matched against sources in the base unit."""
    v, d, pct = parse(token)
    norm = token.replace(",", "").lstrip("+").replace("−", "-")
    for sv, sd, spct, stok, f, i in sources:
        if stok == norm:
            return "exact", f"{f}:{i}"
    for sv, sd, spct, stok, f, i in sources:
        if "e" in norm.lower() and sv == v:  # 1e-6 against 1e-06
            return "exact", f"{f}:{i}"
    sig = re.match(r"-?(\d)(?:\.(\d+))?e", norm, re.IGNORECASE)
    if sig and v != 0:  # 6.46e-6 against 6.464e-06: compare at the token's significant figures
        digits = 1 + len(sig.group(2) or "")
        for sv, sd, spct, stok, f, i in sources:
            if sv != 0 and float(f"{sv:.{digits - 1}e}") == v:
                return "rounded", f"{f}:{i}"
    candidates = [(v, d)] + ([(v / 100, d + 2)] if pct else [])
    m = re.match(r"[\s\d.,+\-]*?(?:to[\s\d.,+\-]*?)?\s?([kM])[WAV]\b", unit)
    if m:
        scale = PREFIX[m.group(1)]
        candidates = [(v * scale, d - int(round(np.log10(scale))))]
    for target, dec in candidates:
        for sv, sd, spct, stok, f, i in sources:
            if (sd >= dec or dec < 0) and abs(round(sv, dec) - target) < 1e-9 * max(1.0, abs(target)):
                return "rounded", f"{f}:{i}"
            if dec == 0 and sd > 0 and pct and abs(round(sv * 100) - target) < 1e-9:
                return "rounded", f"{f}:{i}"
    for sv, sd, spct, stok, f, i in sources:  # last: a sign flip is a claim to check by hand
        if stok.lstrip("-") == norm.lstrip("-"):
            return "exact, other sign", f"{f}:{i}"
    return "NO SOURCE", ""


DIRECTION = re.compile(r"\b(above|below|higher|lower|later|earlier|late|early|larger|smaller|positive|negative|"
                       r"increase[sd]?|decrease[sd]?|rises?|falls?)\b", re.IGNORECASE)


def direction(around, token):
    """Direction words near a number, for a signed number or one described as late/early (to check by hand)."""
    signed = token[:1] in "+-\u2212"
    words = sorted({w.lower() for w in DIRECTION.findall(around)})
    return ", ".join(words) if (signed or words) else ""


def ledger(draft_text, sources):
    rows = []
    for tok, ln, line, after, around in numbers(draft_text):
        status, where = match(tok, sources, after)
        rows.append({"number": tok, "line": ln, "status": status, "source": where, "direction": direction(around, tok),
                     "context": line[:90]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    with open(args.draft) as f:
        rows = ledger(f.read(), source_numbers(args.sources))
    missing = [r for r in rows if r["status"] == "NO SOURCE"]
    lines = [f"Number ledger for {os.path.basename(args.draft)}: {len(rows)} numbers; exact "
             f"{sum(r['status'] == 'exact' for r in rows)}, rounded {sum(r['status'] == 'rounded' for r in rows)}, "
             f"NO SOURCE {len(missing)}", "", "| line | number | status | source | direction words | context |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['line']} | {r['number']} | {r['status']} | {r['source']} | {r['direction']} | "
              f"{r['context'].replace('|', '/')} |"
              for r in rows]
    text = "\n".join(lines)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text if not args.out else lines[0])
    for r in rows:
        if r["status"] == "exact, other sign":
            print(f"  CHECK SIGN line {r['line']}: {r['number']} against {r['source']} (direction: {r['direction']})")
    for r in missing:
        print(f"  NO SOURCE line {r['line']}: {r['number']}  ({r['context']})")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
