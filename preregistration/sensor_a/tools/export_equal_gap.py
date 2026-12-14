"""Export the equal-gap Paper B triplets of M6-M9 (shot_id, k1, k2; any gap, any day) as gzip+base64 text.
They define the Stage-1 pool (0.1): kept M6-M7 shots in no equal-gap triplet of M6-M9, in any role.
Metadata only. Usage: python3 export_equal_gap.py /root/mast-private"""
import base64, gzip, hashlib, io, sys
import pandas as pd

R = sys.argv[1].rstrip("/") + "/"
T = R + "results/twin_differences/triplets.csv"
print("triplets.csv sha256:", hashlib.sha256(open(T, "rb").read()).hexdigest())
camp = pd.read_csv(R + "results/auto_labels/per_shot.csv").set_index("shot_id").campaign.to_dict()
t = pd.read_csv(T, usecols=["shot_id", "k1", "k2"])
eq = t[(t.shot_id - t.k1) == (t.k1 - t.k2)]
eq = eq[eq.shot_id.map(camp).isin(["M6", "M7", "M8", "M9"])].sort_values(["shot_id", "k1", "k2"])
print("equal-gap M6-M9 rows:", len(eq), "shots:", len(set(eq.shot_id) | set(eq.k1) | set(eq.k2)))
buf = io.BytesIO()
with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
    z.write(eq.to_csv(index=False).encode())
b = base64.b64encode(buf.getvalue()).decode()
print("----- COPY FROM HERE -----")
for i in range(0, len(b), 100):
    print(b[i:i + 100])
print("----- TO HERE -----")
