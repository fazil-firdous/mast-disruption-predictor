"""Merge per-rep JSONL files from downloaded artifacts into the runs folder: one file per cell and chunk, each rep
once (a rep already present is kept as it is). Usage: python merge_chunks.py <artifacts dir> <runs/stage1 dir>"""
import glob, json, os, sys

src, dst = sys.argv[1], sys.argv[2]
added = 0
for f in sorted(glob.glob(os.path.join(src, "**", "reps_*.jsonl"), recursive=True)):
    cell = os.path.basename(os.path.dirname(f))
    out = os.path.join(dst, cell, os.path.basename(f))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    have = set()
    for g in glob.glob(os.path.join(dst, cell, "reps_*.jsonl")):
        for line in open(g):
            try:
                have.add(json.loads(line)["rep"])
            except (ValueError, KeyError):
                pass
    with open(out, "a") as o:
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue                       # a line cut off when a job was stopped
            if r["rep"] not in have:
                o.write(json.dumps(r) + "\n")
                have.add(r["rep"])
                added += 1
print(f"merged {added} new reps")
