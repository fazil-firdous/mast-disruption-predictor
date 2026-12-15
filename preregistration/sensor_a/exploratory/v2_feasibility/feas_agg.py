"""EXPLORATORY (v2 design). Feasibility of score variants on placed KKK triples (frozen t_e), split by day into a
design half and a check half (sha256 of the day string, even = design)."""
import hashlib, itertools, sys
import numpy as np, pandas as pd

ROOT = "/home/user/mast-disruption-predictor"
import os; HERE = os.path.dirname(os.path.abspath(__file__))
S_CAP, S_FLOOR = np.log(5.0), np.log(0.02)

ch = pd.read_parquet(f"{HERE}/chan.parquet")
pl = pd.read_csv(f"{ROOT}/preregistration/sensor_a/runs/kkk/triples_placed.csv")
pl = pl[pl.status == "placed"].copy()
pl["half"] = ["design" if int(hashlib.sha256(d.encode()).hexdigest(), 16) % 2 == 0 else "check" for d in pl.day]


def variant(arr, obs, chans, min_ch, flo=3e3, fhi=34e3, win=0):
    c = ch[(ch.arr == arr) & (ch.obs == obs) & (ch.win == win) & ch.ch.isin(chans)].copy()
    c["valid"] = c.data_ok & (c.kind == "pole") & (c.f >= flo) & (c.f <= fhi) & (c.r <= 1.02)
    c["sc"] = np.clip(c.s, S_FLOOR, S_CAP)
    c["cf"] = c.valid & ((c.s >= S_CAP) | (c.s <= S_FLOOR))
    key = c.set_index(["shot", "t_e", "ch"])
    V = key.valid.unstack("ch")
    S = key.sc.unstack("ch")
    return V, S, c


def score_triples(V, S, min_ch, chans):
    out = []
    for r in pl.itertuples():
        idx = [(s, r.t_e) for s in (r.shot_id, r.k1, r.k2)]
        try:
            v = np.array([V.loc[i].reindex(chans).fillna(False).to_numpy(bool) for i in idx])
            s = np.array([S.loc[i].reindex(chans).to_numpy(float) for i in idx])
        except KeyError:
            out.append(np.nan)
            continue
        C = v.all(0)
        if C.sum() < min_ch:
            out.append(np.nan)
            continue
        m = np.median(s[:, C], 1)
        out.append(m[0] - 2 * m[1] + m[2])
    return np.array(out)


def summarise(d, mask):
    q = pl[mask]
    dd = d[mask]
    ok = np.isfinite(dd)
    comps = q[ok].comp.nunique()
    days = q[ok].day.nunique()
    return dict(placed=len(q), scored=int(ok.sum()), K1=ok.mean(), comps=comps, days=days)


ARRS = {"cc": [0, 1, 2, 3, 4], "omv": [0, 1, 2], "tor": [0, 1, 2]}
rows = []
cands = [("cc", "B"), ("cc", "dBdt"), ("omv", "V"), ("tor", "B"), ("tor", "dBdt")]
subsets = {"cc": [[0, 1, 2, 3, 4], [2, 3, 4], [2, 3]], "omv": [[0, 1, 2]], "tor": [[0, 1, 2]]}
for (arr, obs) in cands:
    for chans in subsets[arr]:
        V, S, c = variant(arr, obs, chans, 1)
        for min_ch in (1, 2, 3):
            if min_ch > len(chans):
                continue
            d = score_triples(V, S, min_ch, chans)
            base = dict(arr=arr, obs=obs, chans="".join(map(str, chans)), min_ch=min_ch,
                        ch_valid=c.valid.mean(), K2=c.cf.sum() / max(c.valid.sum(), 1))
            for h in ("design", "check"):
                rows.append(dict(base, half=h, **summarise(d, (pl.half == h).to_numpy())))
            rows.append(dict(base, half="all", **summarise(d, np.ones(len(pl), bool))))
res = pd.DataFrame(rows)
res.to_csv(f"{HERE}/feas_table.csv", index=False)
pd.set_option("display.width", 250)
print(res[res.half != "all"].pivot_table(index=["arr", "obs", "chans", "min_ch", "ch_valid", "K2"], columns="half",
                                         values=["K1", "comps", "days"]).round(3).to_string())
print(res[res.half == "all"][["arr", "obs", "chans", "min_ch", "K1", "comps", "days"]].round(3).to_string())
print("days per half:", pl.groupby("half").day.nunique().to_dict(), "comps:", pl.groupby("half").comp.nunique().to_dict())
