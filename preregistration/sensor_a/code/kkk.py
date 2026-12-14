"""Stage 1 kept-shot part (FREEZE_SHEET_A.md 0.10, 0.13): KKK triples from the Stage-1 pool, pseudo-loss placement
with E2-E4, scoring (E5), gates K1-K3 and the reported statistics. Reads FAIR-MAST level 2 over HTTPS.

    python kkk.py pool     <work>   # Stage-1 pool from labels and the equal-gap triplets (metadata only)
    python kkk.py meta     <work>   # programmed current, summary ip and time grid of pool shots
    python kkk.py triples  <work>   # metadata-eligible triples (nearest match) and the Mirnov allow-list
    python kkk.py place    <work>   # E2-E4 placement with redraws, then E5 scores (Mirnov of allow-listed shots only)
    python kkk.py gates    <work>   # K1-K3, KKK minimum, reported statistics -> <work>/kkk_tables.md, kkk_summary.json

Blinding (0.1): Mirnov data and summary ip are read only for Stage-1 pool shots; Mirnov only for shots on the
committed allow-list (inputs/kkk_allow_list.csv), and every read is logged (<work>/read_log.csv).
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "scripts")]
from core import rng, validity_and_fill, resample, score_ca, MIN_CH, SPAN, B_FLIPS   # noqa: E402

INPUTS = os.path.join(HERE, "..", "inputs")
LABELS = os.path.join(ROOT, "results", "auto_labels", "per_shot.csv")
SHOT_TABLE = "https://s3.echo.stfc.ac.uk/mast/fairmast-meta/l2_shots.parquet"
KEPT = {"flux_exhausted", "programmed_rampdown", "smooth_end"}
LEAD = 0.050
MAX_REDRAW = 20
E2_TOL, E3_TOL, GRID = 0.10, 0.05, 1e-4
WORKERS = 16


# ------------------------------------------------------------------ helpers
def labels():
    lab = pd.read_csv(LABELS)
    q = np.isfinite(lab.t_quench.astype(float))
    note = lab.note.astype(str).str.lower().eq("true")
    lab["group"] = np.where(note & q, "recorded", np.where(~q, "smooth_end", np.where(
        lab.termination == "flat_top_drop", "candidate", np.where(
            lab.termination.isin(["flux_exhausted", "programmed_rampdown"]), lab.termination, "other"))))
    return lab


def interp_strict(tq, t, x):
    """Linear interpolation; NaN outside the data or where a bracketing sample is non-finite."""
    tq = np.asarray(tq, float)
    i = np.searchsorted(t, tq, side="right") - 1
    out = np.full(len(tq), np.nan)
    exact = (i >= 0) & (i < len(t)) & (t[np.clip(i, 0, len(t) - 1)] == tq)
    out[exact] = x[i[exact]]
    ok = (i >= 0) & (i < len(t) - 1) & ~exact
    j = i[ok]
    w = (tq[ok] - t[j]) / (t[j + 1] - t[j])
    out[ok] = x[j] + w * (x[j + 1] - x[j])
    return out


def e_grid(t_e):
    """0.1 ms grid over I = (t_e - 10.14 ms, t_e], both ends included."""
    return np.append(np.arange(t_e - SPAN, t_e - 1e-12, GRID), t_e)


_log_lock = threading.Lock()


def log_read(work, shot, what):
    with _log_lock, open(os.path.join(work, "read_log.csv"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{shot},{what}\n")


# ------------------------------------------------------------------ step 1: pool
def step_pool(work):
    lab = labels()
    eq = pd.read_csv(os.path.join(INPUTS, "equal_gap_M6-M9.csv"))
    cohort = set(eq.shot_id) | set(eq.k1) | set(eq.k2)
    pool = sorted(int(s) for s, g, c in zip(lab.shot_id, lab.group, lab.campaign)
                  if g in KEPT and c in ("M6", "M7") and s not in cohort)
    e1 = pd.read_csv(os.path.join(INPUTS, "e1_graph.csv"))
    assert not (set(pool) & (set(e1.shot_id) | set(e1.k1) | set(e1.k2))), "pool overlaps the cohort"
    pd.DataFrame({"shot_id": pool}).to_csv(os.path.join(work, "pool.csv"), index=False)
    print("Stage-1 pool:", len(pool), "shots")


# ------------------------------------------------------------------ step 2: programme and measured current
def _meta_one(shot, work):
    from src.data import open_group
    from src.extras import hold_last
    out = os.path.join(work, "meta", f"{shot}.parquet")
    if os.path.exists(out):
        return
    for attempt in range(4):
        try:
            sm = open_group(shot, "summary")
            tg = sm["time"].values.astype(float)
            ip = sm["ip"].values.astype(float) if "ip" in sm else np.full(len(tg), np.nan)
            try:
                ps = open_group(shot, "pulse_schedule")
                ref = np.abs(hold_last(ps["time"].values, np.asarray(ps["i_plasma"].values, float), tg))
            except Exception:
                ref = np.full(len(tg), np.nan)
            log_read(work, shot, "summary/time,summary/ip,pulse_schedule/i_plasma")
            pd.DataFrame({"time": tg, "ip": ip, "ip_ref": ref}).to_parquet(out)
            return
        except FileNotFoundError:
            pd.DataFrame({"time": [], "ip": [], "ip_ref": []}).to_parquet(out)
            return
        except Exception:
            time.sleep(2 * 2 ** attempt)
    print("meta failed:", shot, flush=True)


def step_meta(work):
    pool = pd.read_csv(os.path.join(work, "pool.csv")).shot_id.tolist()
    os.makedirs(os.path.join(work, "meta"), exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(lambda s: _meta_one(s, work), pool), 1):
            if i % 200 == 0:
                print(f"  meta {i}/{len(pool)}", flush=True)


def load_meta(work, shot):
    p = os.path.join(work, "meta", f"{shot}.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else None


def flat_top(m):
    """FT_start, FT_end = first / last time |ip_ref| >= 0.9 max |ip_ref| (0.2(b)); NaN if unknown."""
    if m is None or len(m) == 0:
        return np.nan, np.nan
    t, r = m.time.to_numpy(float), np.abs(m.ip_ref.to_numpy(float))
    ok = np.isfinite(t) & np.isfinite(r)
    if ok.sum() < 10 or r[ok].max() <= 0:
        return np.nan, np.nan
    on = t[ok][r[ok] >= 0.9 * r[ok].max()]
    return float(on[0]), float(on[-1])


# ------------------------------------------------------------------ step 3: metadata-eligible triples
def step_triples(work):
    import twin_check
    lab = labels()
    camp = lab.set_index("shot_id").campaign.to_dict()
    quench = lab.set_index("shot_id").t_quench.astype(float).to_dict()
    st = pd.read_parquet(SHOT_TABLE, columns=["shot_id", "timestamp"])
    day = pd.to_datetime(st.set_index("shot_id")["timestamp"]).dt.strftime("%Y-%m-%d").to_dict()
    pool = pd.read_csv(os.path.join(work, "pool.csv")).shot_id.tolist()
    poolset = set(pool)
    prog = {}

    def programme(s):
        if s not in prog:
            m = load_meta(work, s)
            prog[s] = None if m is None or len(m) == 0 else twin_check.programme(m)
        return prog[s]

    def same(a, b):
        if camp.get(a) != camp.get(b):
            return False
        stop = np.nanmin([quench.get(a, np.nan), quench.get(b, np.nan), np.inf])
        c = twin_check.compare(programme(a), programme(b), stop)
        return c is not None and c["rms"] < twin_check.SAME_RMS and c["peak_ratio"] > twin_check.SAME_PEAK

    rows = []
    for P in pool:
        for g in range(1, 11):                              # nearest match: the smallest g that qualifies
            Q1, Q2 = P - g, P - 2 * g
            if Q1 in poolset and Q2 in poolset and day.get(P) is not None and day.get(P) == day.get(Q1) == day.get(Q2):
                if same(P, Q1) and same(P, Q2):
                    rows.append((P, Q1, Q2, g, day[P], camp[P]))
                    break
    k = pd.DataFrame(rows, columns=["shot_id", "k1", "k2", "g", "day", "campaign"])
    from sim import components
    k["comp"] = components(k)
    k.to_csv(os.path.join(work, "triples_metadata.csv"), index=False)
    allow = sorted(set(k.shot_id) | set(k.k1) | set(k.k2))
    print(f"KKK metadata-eligible (nearest match): {len(k)} triples, {k.comp.nunique()} components, "
          f"{k.day.nunique()} days; allow-list {len(allow)} shots (pool with programme: "
          f"{sum(programme(s) is not None for s in pool)})")
    pd.DataFrame({"shot_id": allow}).to_csv(os.path.join(work, "allow_list.csv"), index=False)


# ------------------------------------------------------------------ step 4: placement and scoring
_ALLOW = None


def mirnov(work, shot):
    """(t, X[5, n]) of the stored five-channel array, for an allow-listed shot only."""
    global _ALLOW
    if _ALLOW is None:
        _ALLOW = set(pd.read_csv(os.environ.get("KKK_ALLOW", os.path.join(INPUTS, "kkk_allow_list.csv"))).shot_id)
    if shot not in _ALLOW:
        raise PermissionError(f"shot {shot} is not on the committed allow-list")
    from src.data import open_group
    for attempt in range(4):
        try:
            ds = open_group(shot, "magnetics")
            if "b_field_pol_probe_cc_field" not in ds:
                log_read(work, shot, "magnetics (no b_field_pol_probe_cc_field)")
                return None
            v = ds["b_field_pol_probe_cc_field"]
            tn = [d for d in v.dims if d.startswith("time")][0]
            t = ds[tn].values.astype(float)
            X = np.asarray(v.transpose("b_field_pol_probe_cc_channel", tn).values, float)
            log_read(work, shot, "magnetics/b_field_pol_probe_cc_field")
            return t, X
        except FileNotFoundError:
            log_read(work, shot, "magnetics (no group)")
            return None
        except Exception as err:
            last = err
            time.sleep(2 * 2 ** attempt)
    raise last


def channel_window(tX, t_e):
    """Per channel: (data_valid, s, flag, f*) at window end t_e (0.4-0.8). No stored array: all invalid."""
    t, X = tX if tX is not None else (None, None)
    if X is None:
        return [(False, np.nan, "data: no stored array", np.nan)] * 5
    lo = np.searchsorted(t, t_e - SPAN - 1e-3)
    hi = np.searchsorted(t, t_e, side="right")
    res = []
    for k in range(X.shape[0]):
        tf, xf, valid, why = validity_and_fill(t[lo:hi], X[k, lo:hi], t_e)
        if not valid:
            res.append((False, np.nan, "data: " + why, np.nan))
            continue
        s, flag, f = score_ca(resample(tf, xf, t_e))
        res.append((True, s, flag, f))
    return res


def e2_ok(m, ft, t_e):
    if not (np.isfinite(ft[0]) and np.isfinite(ft[1]) and t_e - SPAN >= ft[0] and t_e <= ft[1]):
        return False
    g = e_grid(t_e)
    t = m.time.to_numpy(float)
    ip, ref = np.abs(interp_strict(g, t, m.ip.to_numpy(float))), np.abs(interp_strict(g, t, m.ip_ref.to_numpy(float)))
    return bool(np.all(np.isfinite(ip) & np.isfinite(ref)) and np.all(np.abs(ip - ref) <= E2_TOL * ref))


def e3_ok(mP, mK, t_e):
    g = e_grid(t_e)
    rP = np.abs(interp_strict(g, mP.time.to_numpy(float), mP.ip_ref.to_numpy(float)))
    rK = np.abs(interp_strict(g, mK.time.to_numpy(float), mK.ip_ref.to_numpy(float)))
    return bool(np.all(np.isfinite(rP) & np.isfinite(rK)) and np.all(np.abs(rK - rP) <= E3_TOL * rP))


def _place_day(args):
    work, day, rows, Dpool = args
    cache, out, chans = {}, [], []
    meta = {}
    for r in rows:
        shots = (int(r["shot_id"]), int(r["k1"]), int(r["k2"]))
        for s in shots:
            if s not in meta:
                m = load_meta(work, s)
                meta[s] = (m, flat_top(m))
        gen = rng("S1", "KKK", shots[0])
        rec = dict(r, status="dropped", t_e=np.nan, draws=0)
        for draw in range(1 + MAX_REDRAW):
            D = float(gen.choice(Dpool))
            t_e = meta[shots[0]][1][0] + D - LEAD
            rec["draws"] = draw + 1
            if not all(e2_ok(meta[s][0], meta[s][1], t_e) for s in shots):
                continue
            if not (e3_ok(meta[shots[0]][0], meta[shots[1]][0], t_e) and e3_ok(meta[shots[0]][0], meta[shots[2]][0], t_e)):
                continue
            for s in shots:
                if s not in cache:
                    cache[s] = mirnov(work, s)
            win = [channel_window(cache[s], t_e) for s in shots]
            data_ok = np.array([[w[k][0] for k in range(len(w))] for w in win])
            if data_ok.all(axis=0).sum() < MIN_CH:
                continue                                    # E4 fails: redraw
            rec.update(status="placed", t_e=t_e, D=D)
            valid = np.array([[w[k][0] and w[k][2] in ("ok", "capped", "floored") for k in range(5)] for w in win])
            C = valid.all(axis=0)
            rec["n_C"] = int(C.sum())
            if C.sum() >= MIN_CH:
                sc = [float(np.median(np.array([w[k][1] for k in range(5)])[C])) for w in win]
                rec.update(s_P=sc[0], s_Q1=sc[1], s_Q2=sc[2], d=sc[0] - 2 * sc[1] + sc[2])
            for s, w in zip(shots, win):
                w20 = channel_window(cache[s], t_e - 0.020)
                for k in range(5):
                    chans.append(dict(P=shots[0], shot=s, t_e=t_e, ch=k, data_ok=w[k][0], s=w[k][1], flag=w[k][2],
                                      f=w[k][3], s20=w20[k][1], flag20=w20[k][2]))
            break
        out.append(rec)
    return out, chans


def step_place(work):
    k = pd.read_csv(os.path.join(work, "triples_metadata.csv"))
    e1 = pd.read_csv(os.path.join(INPUTS, "e1_graph.csv"))
    h1 = e1[e1.split == "H1"]
    Dpool = np.sort((h1.t_loss - h1.ft_start_L).to_numpy(float))    # empirical t_loss - FT_start, M6-M7 L shots
    jobs = [(work, d, g.to_dict("records"), Dpool) for d, g in k.groupby("day")]
    recs, chans = [], []
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, (o, c) in enumerate(ex.map(_place_day, jobs), 1):
            recs += o
            chans += c
            if i % 20 == 0:
                print(f"  days {i}/{len(jobs)}", flush=True)
    pd.DataFrame(recs).sort_values(["shot_id"]).to_csv(os.path.join(work, "triples_placed.csv"), index=False)
    pd.DataFrame(chans).to_csv(os.path.join(work, "channels.csv"), index=False)


# ------------------------------------------------------------------ step 5: gates and report
def flips(D, days, gen, B=B_FLIPS, chunk=10_000):
    ud, inv = np.unique(days, return_inverse=True)
    ds = np.bincount(inv, weights=D)
    n, T = len(D), D.mean()
    ge = ab = 0
    tb = []
    for a in range(0, B, chunk):
        S = gen.integers(0, 2, size=(min(chunk, B - a), len(ud)), dtype=np.int8) * 2 - 1
        Tb = (S @ ds) / n
        ge += int((Tb >= T - 1e-15).sum())
        ab += int((np.abs(Tb) >= abs(T) - 1e-15).sum())
        tb.append(Tb)
    tb = np.concatenate(tb)
    return T, (1 + ge) / (1 + B), (1 + ab) / (1 + B), float(tb.std())


def step_gates(work):
    k = pd.read_csv(os.path.join(work, "triples_metadata.csv"))
    pl = pd.read_csv(os.path.join(work, "triples_placed.csv"))
    ch = pd.read_csv(os.path.join(work, "channels.csv"))
    placed = pl[pl.status == "placed"].copy()
    scored = placed.dropna(subset=["d"]).copy()
    from sim import components
    scored = scored.sort_values(["shot_id", "k1", "k2"]).reset_index(drop=True)
    scored["comp_s"] = components(scored) if len(scored) else []
    comp = scored.groupby("comp_s").agg(D=("d", "mean"), day=("day", "first"))
    n_comp, n_days = len(comp), comp.day.nunique()
    minimum = n_comp >= 100 and n_days >= 75
    K1 = len(scored) / len(placed) if len(placed) else 0.0
    vch = ch[ch.flag.isin(["ok", "capped", "floored"])]
    K2 = vch.flag.isin(["capped", "floored"]).mean() if len(vch) else 1.0
    T, p1, p2, sdT = flips(comp.D.to_numpy(), comp.day.to_numpy(), rng("S1", "flip-KKK", 0)) if n_comp else (np.nan,) * 4
    gb = rng("S1", "boot-KKK", 0)
    ud = comp.day.unique()
    by = {d: comp.D[comp.day == d].to_numpy() for d in ud}
    boot = []
    for _ in range(10_000):
        pick = gb.choice(len(ud), len(ud), replace=True)
        boot.append(np.concatenate([by[ud[i]] for i in pick]).mean())
    L, U = np.percentile(boot, [2.5, 97.5])
    w = ch.drop_duplicates(["shot", "t_e", "ch"])
    piv = w.pivot_table(index=["shot", "t_e"], columns="ch", values="s")
    rhos = [piv[[a, b]].dropna().corr(method="spearman").iloc[0, 1] for a in piv for b in piv if a < b]
    sh = w.assign(v=w.flag.isin(["ok", "capped", "floored"]) & w.flag20.isin(["ok", "capped", "floored"]))
    sh = sh[sh.v].groupby(["shot", "t_e"]).agg(s=("s", "median"), s20=("s20", "median"), n=("s", "size"))
    sh = sh[sh.n >= MIN_CH]
    r20 = float(np.corrcoef(sh.s, sh.s20)[0, 1]) if len(sh) > 2 else np.nan
    gbar = float(scored.assign(g2=scored.g ** 2).groupby("comp_s").g2.mean().mean()) if len(scored) else np.nan
    K3 = (p1 >= 0.05) if minimum else None
    res = dict(metadata_triples=len(k), metadata_components=int(k.comp.nunique()), metadata_days=int(k.day.nunique()),
               placed_triples=len(placed), placed_components=int(len(set(components(placed.sort_values(["shot_id", "k1", "k2"]))))) if len(placed) else 0,
               placed_days=int(placed.day.nunique()), dropped_triples=int((pl.status == "dropped").sum()),
               evaluable_components=n_comp, evaluable_days=int(n_days), scored_triples=len(scored),
               minimum_holds=bool(minimum), K1_fraction=float(K1), K1_pass=bool(K1 >= 0.80),
               K2_fraction=float(K2), K2_pass=bool(K2 <= 0.10), T_KKK=float(T), p_one_sided=float(p1),
               p_two_sided=float(p2), SE_flip=sdT, K3_pass=K3, CI95=[float(L), float(U)], U_KKK=float(U),
               SD_Dc=float(comp.D.std(ddof=1)) if n_comp > 1 else np.nan,
               channel_invalid_rate=float(1 - len(vch) / len(ch)) if len(ch) else np.nan,
               median_channel_spearman=float(np.median(rhos)) if rhos else np.nan, corr_s_te_te20=r20,
               mean_g2_over_components=gbar,
               f_star_quantiles=dict(zip(["5", "25", "50", "75", "95"], np.nanpercentile(vch.f, [5, 25, 50, 75, 95]).round(1).tolist())) if len(vch) else {},
               s_quantiles=dict(zip(["5", "25", "50", "75", "95"], np.nanpercentile(vch.s, [5, 25, 50, 75, 95]).round(3).tolist())) if len(vch) else {},
               invalid_reasons=ch[~ch.flag.isin(["ok", "capped", "floored"])].flag.value_counts().to_dict(),
               mean_redraws=float(pl.draws.mean()))
    json.dump(res, open(os.path.join(work, "kkk_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    step, work = sys.argv[1], sys.argv[2]
    os.makedirs(work, exist_ok=True)
    dict(pool=step_pool, meta=step_meta, triples=step_triples, place=step_place, gates=step_gates)[step](work)
