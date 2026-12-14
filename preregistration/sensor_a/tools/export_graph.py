"""Export the E1 graph (equal-gap, g <= 10, same-day Paper B triplets, M6-M9) with loss times and flat-top
bounds, as gzip+base64 text. Metadata only: no Mirnov data is read.

    python3 export_graph.py <folder with results/ and data/extras/>
"""
import base64, glob, gzip, io, os, numpy as np, pandas as pd
import sys
R = sys.argv[1].rstrip("/") + "/"   # folder holding results/ and data/extras/ of the Paper B run
T = R + "results/twin_differences/triplets.csv"
L = R + "results/auto_labels/per_shot.csv"
EXT = R + "data/extras/"
cache = glob.glob(R + "**/shot_table.parquet", recursive=True)
URL = "https://s3.echo.stfc.ac.uk/mast/fairmast-meta/l2_shots.parquet"
st = pd.read_parquet(cache[0] if cache else URL, columns=["shot_id", "timestamp"])
day = pd.to_datetime(st.set_index("shot_id")["timestamp"]).dt.strftime("%Y-%m-%d").to_dict()
lab = pd.read_csv(L)
camp = lab.set_index("shot_id").campaign.to_dict()
tq = lab.set_index("shot_id").t_quench.astype(float).to_dict()

ft = {}
def flat_top(s):
    if s not in ft:
        ft[s] = (np.nan, np.nan)
        p = os.path.join(EXT, f"{s}.parquet")
        if os.path.exists(p):
            f = pd.read_parquet(p, columns=["time", "ip_ref"])
            t, r = f.time.to_numpy(float), np.abs(f.ip_ref.to_numpy(float))
            ok = np.isfinite(t) & np.isfinite(r)
            if ok.sum() >= 10 and r[ok].max() > 0:
                on = t[ok][r[ok] >= 0.9 * r[ok].max()]
                ft[s] = (float(on[0]), float(on[-1]))
    return ft[s]

t = pd.read_csv(T, usecols=["shot_id", "k1", "k2"])
g = t.shot_id - t.k1
e1 = t[(g == t.k1 - t.k2) & (g <= 10)].copy()
e1["campaign"] = e1.shot_id.map(camp)
e1 = e1[e1.campaign.isin(["M6", "M7", "M8", "M9"])]
for c in ("shot_id", "k1", "k2"):
    e1["d_" + c] = e1[c].map(day)
e1 = e1[(e1.d_shot_id == e1.d_k1) & (e1.d_k1 == e1.d_k2)]
rows = []
for r in e1.itertuples():
    fs = [flat_top(int(x)) for x in (r.shot_id, r.k1, r.k2)]
    rows.append(dict(shot_id=r.shot_id, k1=r.k1, k2=r.k2, day=r.d_shot_id, campaign=r.campaign,
                     split="H1" if r.campaign in ("M6", "M7") else "H2", t_loss=tq.get(r.shot_id, np.nan),
                     ft_start_L=fs[0][0], ft_end_L=fs[0][1], ft_start_K1=fs[1][0], ft_end_K1=fs[1][1],
                     ft_start_K2=fs[2][0], ft_end_K2=fs[2][1]))
out = pd.DataFrame(rows)
print("E1 rows:", len(out), out.split.value_counts().to_dict(), "missing flat-top:", int(out.ft_start_L.isna().sum()))
buf = io.BytesIO()
with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
    z.write(out.to_csv(index=False, float_format="%.6f").encode())
b = base64.b64encode(buf.getvalue()).decode()
print("----- COPY FROM HERE -----")
for i in range(0, len(b), 100):
    print(b[i:i + 100])
print("----- TO HERE -----")
