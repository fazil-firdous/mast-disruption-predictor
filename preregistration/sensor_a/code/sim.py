"""Synthetic generators G1 (FREEZE_SHEET_A.md 0.11) and G2 (2.1), and one replication of the section 1 test.

A graph is a DataFrame of triplets with columns shot_id (L), k1, k2, day, t_loss and, for H3 windows, ft_start_L.
Each shot is simulated once per rep, continuously, from 250 ms before its earliest window end to its latest window
end; K shots are read at L's window times. Shots are drawn in increasing shot number; every parameter of a shot is a
function of its shot number and component only (shared-shot rule), so triplet order changes nothing.

Seed streams (rule G, 2.3): base draws (stage, "base", rep); scenario draws (S1, <scenario>, rep) or
(S2, "<hyp>|<variant>", rep); flips (stage, "flip|<cell>|<observable>|<window>", rep).
"""
import numpy as np
from scipy.signal import lfilter, lfiltic

from core import rng, channel_score, triplet_d, day_flip_test, SPAN

NCH = 5
DELTA_NATIVE = 2e-6
LEAD = 0.050
PRE = 0.250
G0, F0 = 2000.0, 1e4
AFFECT_FROM = 0.200
PIECE = 1e-3            # ramps in gamma or f are piecewise constant on 1 ms pieces from their start; steps are exact

INVARIANCE = ["N0", "N1", "N2", "N3", "N5", "N6", "N9", "N10"]
SPECIFICITY = ["N4", "N7", "N8", "N11"]
GATED = INVARIANCE + SPECIFICITY
REPORTED = ["P1s1.2", "P1s1.5", "P1s2", "P1r1.2", "P1r1.5", "P1r2", "P2", "P3",
            "L1", "L2", "L3", "L4", "L5", "L6"]
AFFECTED_FRACTION = {s: 0.3 for s in REPORTED if s[0] == "P"}


def components(tr):
    """Connected components of triplets via shared shots -> component index per triplet, numbered by smallest shot."""
    p = {}

    def f(a):
        p.setdefault(a, a)
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a
    for r in tr.itertuples():
        for o in (r.k1, r.k2):
            a, b = f(int(r.shot_id)), f(int(o))
            if a != b:
                p[a] = b
    roots = [f(int(s)) for s in tr.shot_id]
    low = {}
    for r, row in zip(roots, tr.itertuples()):
        low[r] = min(low.get(r, np.inf), row.shot_id, row.k1, row.k2)
    order = {r: i for i, r in enumerate(sorted(low, key=low.get))}
    return np.array([order[r] for r in roots])


def _ar2_coefs(gam, f, d):
    r = np.exp(-gam * d)
    return 2 * r * np.cos(2 * np.pi * f * d), -r * r


def _ar2_var(a1, a2):
    """Stationary variance of an AR(2) driven by unit white noise."""
    return (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 * a1))


def _stationary_sd(g, f, sd, d, deriv=False):
    a1, a2 = _ar2_coefs(g, f, d)
    var = sd * sd * _ar2_var(a1, a2)
    if deriv:
        rho1 = a1 / (1 - a2)
        return np.sqrt(2 * var * (1 - rho1)) / d
    return np.sqrt(var)


def _resonator(e, g, f, d):
    """White noise through an AR(2) resonator (poles exp(-g d +- 2 pi i f d)), normalised to unit variance."""
    a1, a2 = _ar2_coefs(g, f, d)
    return lfilter([1.0 / np.sqrt(_ar2_var(a1, a2))], [1.0, -a1, -a2], e)


def _simulate_mode(t, gam, frq, sd, e, z0):
    """AR(2) mode at the cadence of t: y_n = a1 y_{n-1} + a2 y_{n-2} + sd_n e_n, with per-sample arrays gam and frq
    (piecewise constant: blocks of equal parameters are filtered in one call, state carried exactly), stationary
    start at the first sample's parameters drawn from the two normals z0."""
    d = t[1] - t[0]
    u = sd * e
    change = np.flatnonzero((np.diff(gam) != 0) | (np.diff(frq) != 0)) + 1
    edges = np.concatenate([[0], change, [len(t)]])
    out = np.empty(len(t))
    a1, a2 = _ar2_coefs(gam[0], frq[0], d)
    var = _ar2_var(a1, a2) * sd[0] ** 2
    rho1 = a1 / (1 - a2)
    y2 = z0[0] * np.sqrt(var)
    y1 = rho1 * y2 + np.sqrt(var * (1 - rho1 ** 2)) * z0[1]
    for s, stop in zip(edges[:-1], edges[1:]):
        a1, a2 = _ar2_coefs(gam[s], frq[s], d)
        zi = lfiltic([1.0], [1.0, -a1, -a2], [y1, y2])
        seg, _ = lfilter([1.0], [1.0, -a1, -a2], u[s:stop], zi=zi)
        out[s:stop] = seg
        y1 = seg[-1]
        y2 = seg[-2] if len(seg) > 1 else out[s - 1] if s > 0 else y1
    return out


def _quantised_ramp(t, t_on, t_end, v_end):
    """Multiplier going linearly from 1 at t_on to v_end at t_end, piecewise constant on 1 ms pieces from t_on
    (value at each piece's midpoint), held after t_end; 1 before t_on."""
    k = np.floor((t - t_on) / PIECE)
    mid = t_on + (k + 0.5) * PIECE
    frac = np.clip((mid - t_on) / (t_end - t_on), 0, 1)
    return np.where(t >= t_on, 1 + (v_end - 1) * frac, 1.0)


def _scenario(name, aff, tl, gen):
    """Changes for one shot: dict of per-sample functions of t (multipliers of gamma, f, forcing SD), a forcing
    replacement, an additive signal, and measurement changes. Only affected L shots change. Scenario random draws
    come from gen (the scenario stream) in increasing shot number."""
    m = dict(g=None, f=None, sd=None, forcing=None, add=None, noise=1.0, qstep=1.0, dnat=DELTA_NATIVE,
             drop=0, t_true=tl)
    if not aff or name == "N0":
        return m
    t_on = tl - AFFECT_FROM
    step = lambda ts, v: (lambda t: np.where(t >= ts, v, 1.0))
    mul = lambda a, b: b if a is None else (lambda t: a(t) * b(t))
    parts = ["N1", "N3", "N5", "N6", "N7"] if name == "N11" else [name]
    for p in parts:
        if p == "N1":
            m["sd"] = mul(m["sd"], step(t_on, 2.0))
        elif p == "N2":
            m["sd"] = mul(m["sd"], step(t_on, 0.5))
        elif p == "N3":
            m["f"] = mul(m["f"], step(t_on, 0.7))
        elif p == "N5":
            ts = tl - gen.uniform(0.040, 0.100)
            m["sd"] = mul(m["sd"], step(ts, 1.5))
        elif p == "N6":
            m["noise"], m["qstep"] = 1.5, 2.0
        elif p == "N9":
            m["dnat"] = 5e-6
        elif p == "N10":
            m["drop"] = 2
        elif p == "N4":
            m["forcing"] = ("lowpass", t_on, 1e3)
        elif p == "N7":
            ph = gen.uniform(0, 2 * np.pi)
            # linear ramp of 3 mode-SD across the 10.14 ms span (slope 3 SD / SPAN), from t_on on, plus a 300 Hz
            # sinusoid of 1 mode-SD (amplitude sqrt 2); both added to the field B before the observables are formed
            m["add"] = lambda t, sd, ph=ph, t_on=t_on: sd * (t >= t_on) * (
                3 * (t - t_on) / SPAN + np.sqrt(2) * np.sin(2 * np.pi * 300 * t + ph))
        elif p == "N8":
            c, tt = [], t_on
            while True:
                tt += gen.exponential(1 / 500)
                if tt > tl:
                    break
                c.append(tt)
            m["add"] = ("bursts", np.array(c))
        elif p[0] == "P" or p[:2] in ("L1", "L2", "L3", "L4", "L5", "L6"):
            _reported(p, m, tl, t_on, gen, step, mul)
    return m


def _reported(p, m, tl, t_on, gen, step, mul):
    if p.startswith("P1s"):
        m["g"] = step(t_on, 1 / float(p[3:]))                   # tau x k as a step
    elif p.startswith("P1r"):
        k = float(p[3:])                                         # tau ramps linearly to x k over the last 200 ms
        m["g"] = lambda t: 1 / _quantised_ramp(t, t_on, tl, k)
    elif p == "P2":
        m["g"] = lambda t: _quantised_ramp(t, t_on, tl, 0.03)    # gamma ramps linearly to 3 %
    elif p == "P3":
        m["g"] = step(tl - gen.uniform(0.050, 0.100), 0.5)       # gamma / 2 stepping in [t_loss-100, t_loss-50] ms
    elif p == "L1":
        m["forcing"] = ("resonator", t_on, 2.3)
    elif p == "L2":
        m["forcing"] = ("resonator", t_on, 0.56)
    elif p == "L3":
        m["g"] = step(t_on, 0.01)
    elif p == "L4":
        m["add"] = ("mode2", t_on)
    elif p == "L5":
        m["f"] = lambda t: _quantised_ramp(t, t_on, tl, 0.7)
    elif p == "L6":
        t_true = tl + gen.uniform(-0.005, 0.005)                 # recorded t_loss is off by U(-5, 5) ms
        m["g"], m["t_true"] = step(t_true - AFFECT_FROM, 1 / 1.5), t_true


def _forcing(e, t, spec, g, f, gen):
    """Replace the white forcing from t_on on by a coloured one of the same variance."""
    kind, t_on, par = spec
    d = t[1] - t[0]
    if kind == "lowpass":
        a = np.exp(-2 * np.pi * par * d)
        ec = lfilter([np.sqrt(1 - a * a)], [1, -a], e)
    else:
        ec = _resonator(e, par * g, f, d)
    return np.where(t >= t_on, ec, e)


def _add_signal(spec, t, sd, g, f, gen):
    if callable(spec):
        return spec(t, sd)
    out = np.zeros(len(t))
    d = t[1] - t[0]
    if spec[0] == "bursts":                     # Gaussian-envelope 20 kHz tone bursts, peak 3 mode-SD
        for c in spec[1]:
            a, b = np.searchsorted(t, [c - 300e-6, c + 300e-6])
            u = t[a:b] - c
            out[a:b] += 3 * sd * np.exp(-0.5 * (u / 50e-6) ** 2) * np.sin(2 * np.pi * 2e4 * u)
    elif spec[0] == "mode2":                    # second mode at 1.5 f, damping g/2, SD 0.5 mode-SD, from t_on
        x = _resonator(gen.standard_normal(len(t)), g / 2, 1.5 * f, d)
        out = 0.5 * sd * x * (t >= spec[1])
    return out


def _missing(t, x, te, gen):
    """G1 missing data: NaN runs of U{1..10} samples at uniform positions in I (never at its start) to 0.5 %."""
    inI = np.flatnonzero(t > te - SPAN)
    if len(inI) < 20:
        return x
    x = x.copy()
    target = int(0.005 * len(inI))
    done = 0
    while done < target:
        L = int(gen.integers(1, 11))
        a = int(gen.integers(inI[0] + 1, inI[-1] - L))
        x[a:a + L] = np.nan
        done += L
    return x


def _variant_shifts(variant, tr, shots, nmin, gs, kappa_v8):
    """G2 variants (2.1) as per-shot shifts of ln(gamma), from shot number and component only.
    Returns (shift dict, drift(c) function, heavy-tail flag)."""
    comp_shots = {}
    for s, d in sorted(shots.items()):
        comp_shots.setdefault(d["comp"], []).append(s)
    shift, slope, t3 = {}, {}, False
    drift = lambda c: 0.01
    if variant == "V1":
        for c in sorted(comp_shots):
            slope[c] = gs.normal(0, 0.02)
        drift = lambda c: 0.05 + slope[c]
    elif variant == "V2":
        for c in sorted(comp_shots):
            k = gs.normal(0, 0.001)
            mc = (min(comp_shots[c]) + max(comp_shots[c])) / 2
            for s in comp_shots[c]:
                shift[s] = k * (s - mc) ** 2
    elif variant == "V3":
        steps = {}
        for r in tr.itertuples():                  # canonical triplet order
            if gs.uniform() < 0.3:
                steps.setdefault(r.comp, []).append((int(r.shot_id), gs.normal(0, 0.1)))
        for c in sorted(comp_shots):
            n0, n1 = nmin[c], max(comp_shots[c])
            W = np.cumsum(np.concatenate([[0.0], gs.normal(0, 0.02, n1 - n0)]))
            for s in comp_shots[c]:
                shift[s] = W[s - n0] + sum(v for nl, v in steps.get(c, []) if nl <= s)
    elif variant == "V4":
        t3 = True
    elif variant in ("V8", "V9"):
        days = {}
        for s, d in shots.items():
            days.setdefault(d["day"], []).append(s)
        for dd in sorted(days, key=lambda x: min(days[x])):
            ss = days[dd]
            n0, n1 = min(ss), max(ss)
            if variant == "V8":
                md = (n0 + n1) / 2
                for s in ss:
                    shift[s] = -kappa_v8 * (s - md) ** 2
            else:
                W = np.cumsum(np.concatenate([[0.0], gs.normal(0, 0.05, n1 - n0)]))
                for s in ss:
                    shift[s] = W[s - n0]
    return shift, drift, t3


def one_rep(graph, scenario, rep, stage="S1", scorers=("CA",), variant="V0", hyp="H1", windows=("lead",),
            inv_rate=0.0, kappa_v8=0.0):
    """One replication. Returns dict with, for each scorer and observable, the section 1 test on the lead window
    (key f"{scorer}|{obs}") and, with 't0' in windows, the H3 within-shot test (key f"{scorer}|{obs}|H3"),
    plus per-rep diagnostics."""
    gb = rng(stage, "base" if stage == "S1" else f"base|{hyp}", rep)
    stream = scenario if stage == "S1" else f"{hyp}|{variant}"
    gs = rng(stage, stream, rep)
    tr = graph.sort_values(["shot_id", "k1", "k2"]).reset_index(drop=True).copy()   # canonical order
    tr["comp"] = components(tr)
    ncomp = int(tr.comp.max()) + 1
    Zc, Zf, Zs = gb.standard_normal(ncomp), gb.standard_normal(ncomp), gb.standard_normal(ncomp)
    gain = np.exp(0.3 * gb.standard_normal((ncomp, NCH)))
    u_aff = gb.uniform(size=ncomp)
    eff = "N11" if variant == "V5" else scenario
    affected_c = u_aff < AFFECTED_FRACTION.get(eff, 0.5)
    shots = {}
    for r in tr.itertuples():
        te = r.t_loss - LEAD
        for role, s in (("L", r.shot_id), ("K1", r.k1), ("K2", r.k2)):
            d = shots.setdefault(int(s), dict(comp=int(r.comp), day=r.day, ends=set(), roles=set(), t_loss=None))
            d["ends"].add(round(te, 9))
            if "t0" in windows:
                d["ends"].add(round(r.ft_start_L + 0.030, 9))
            d["roles"].add(role)
            if role == "L":
                d["t_loss"] = r.t_loss
    nmin = {}
    for s, d in shots.items():
        nmin[d["comp"]] = min(nmin.get(d["comp"], s), s)
    vshift, drift, jitter_t3 = _variant_shifts(variant, tr, shots, nmin, gs, kappa_v8)
    sel_L = {}
    if variant in ("V6", "V7"):
        for s in sorted(shots):
            if "L" in shots[s]["roles"]:
                sel_L[s] = gs.uniform() < (0.2 if variant == "V6" else 0.5)
    scores, flags, affL, unaffL = {}, {}, [], []
    for s, d in sorted(shots.items()):
        c = d["comp"]
        isL = "L" in d["roles"]
        aff = isL and affected_c[c] and variant in ("V0", "V5")
        zn = gb.standard_normal()
        if jitter_t3:
            zn = gs.standard_t(3) / np.sqrt(3)
        lg = 0.3 * Zc[c] + 0.1 * zn + drift(c) * (s - nmin[c]) + vshift.get(s, 0.0)
        if variant == "V7" and isL and sel_L[s]:
            lg += np.log(0.7)
        g_base, f_base, sd_base = G0 * np.exp(lg), F0 * np.exp(0.1 * Zf[c]), np.exp(0.3 * Zs[c])
        mult = _scenario(eff, aff, d["t_loss"] if isL else np.inf, gs)
        dnat = mult["dnat"]
        t_lo, t_hi = min(d["ends"]) - PRE, max(d["ends"])
        t = t_lo + np.arange(int(round((t_hi - t_lo) / dnat)) + 1) * dnat
        z0 = gb.standard_normal(2)
        e = gb.standard_normal(len(t))
        if mult["forcing"] is not None:
            e = _forcing(e, t, mult["forcing"], g_base, f_base, gs)
        ones = np.ones(len(t))
        gam = g_base * (mult["g"](t) if mult["g"] else ones)
        frq = f_base * (mult["f"](t) if mult["f"] else ones)
        sdv = sd_base * (mult["sd"](t) if mult["sd"] else ones)
        m = _simulate_mode(t, gam, frq, sdv, e, z0)
        mode_sd = _stationary_sd(G0 * np.exp(0.3 * Zc[c]), f_base, sd_base, dnat)
        if mult["add"] is not None:
            m = m + _add_signal(mult["add"], t, mode_sd, g_base, f_base, gs)
        for obs in ("B", "dBdt"):
            sig = m if obs == "B" else np.concatenate([[0.0], np.diff(m)]) / dnat
            base_sd = _stationary_sd(G0 * np.exp(0.3 * Zc[c]), f_base, sd_base, dnat, deriv=(obs == "dBdt"))
            for te in sorted(d["ends"]):
                ch = {sc: np.full(NCH, np.nan) for sc in scorers}
                sel = (t > te - SPAN - 6e-3) & (t <= te + 1e-12)
                tw, mw = t[sel], sig[sel]
                for k in range(NCH):
                    if k < mult["drop"]:
                        continue
                    if variant == "V6" and isL and sel_L[s] and k < 2:
                        continue
                    rate = min(0.6, 2 * inv_rate) if (variant == "V6" and isL) else inv_rate
                    if rate > 0 and gs.uniform() < rate:
                        continue
                    noise_sd = 0.3 * base_sd * gain[c, k] * mult["noise"]
                    x = mw * gain[c, k] + noise_sd * gb.standard_normal(len(mw))
                    q = 0.5 * noise_sd * mult["qstep"]
                    off = gb.uniform(0, q)
                    x = np.round((x - off) / q) * q + off
                    x = _missing(tw, x, te, gb)
                    for sc in scorers:
                        v, fl = channel_score(tw, x, te, sc)
                        ch[sc][k] = v
                        key = (sc, obs, "L" if isL else "K", fl if fl in ("ok", "capped", "floored") else "invalid")
                        flags[key] = flags.get(key, 0) + 1
                for sc in scorers:
                    scores[(sc, s, te, obs)] = ch[sc]
        if isL:
            (affL if aff else unaffL).append(s)
    out = dict(flags={"|".join(k): v for k, v in sorted(flags.items())})
    for sc in scorers:
        for obs in ("B", "dBdt"):
            for name, group in (("affL", affL), ("unaffL", unaffL)):   # shot score = median of its valid channels
                v = [scores[(sc, s, round(shots[s]["t_loss"] - LEAD, 9), obs)] for s in group]
                v = [np.median(x[np.isfinite(x)]) for x in v if np.isfinite(x).sum() >= 3]
                out[f"{sc}|{obs}|mean_s_{name}"] = float(np.mean(v)) if v else None
                out[f"{sc}|{obs}|n_{name}"] = len(v)
            for key in (("lead", "H3") if "t0" in windows else ("lead",)):
                dv = []
                for r in tr.itertuples():
                    te = round(r.t_loss - LEAD, 9)
                    sc_ = {ro: scores[(sc, int(sh), te, obs)] for ro, sh in (("L", r.shot_id), ("K1", r.k1), ("K2", r.k2))}
                    if key == "lead":
                        dv.append(triplet_d(sc_))
                    else:
                        t0 = round(r.ft_start_L + 0.030, 9)
                        s0 = {ro: scores[(sc, int(sh), t0, obs)] for ro, sh in (("L", r.shot_id), ("K1", r.k1), ("K2", r.k2))}
                        dv.append(triplet_d({k: sc_[k] - s0[k] for k in sc_}))
                tr["d"] = dv
                ok = tr.dropna(subset=["d"])
                comp = ok.groupby("comp").agg(D=("d", "mean"), day=("day", "first"))
                cell = scenario if stage == "S1" else f"{hyp}|{variant}"
                res = day_flip_test(comp.D.to_numpy(), comp.day.to_numpy(),
                                    rng(stage, f"flip|{cell}|{sc}|{obs}|{key}", rep))
                res["n_trip"] = int(len(ok))
                out[f"{sc}|{obs}" + ("" if key == "lead" else "|H3")] = res
    return out
