"""Sensor A, frozen pipeline (FREEZE_SHEET_A.md, H0): seeds (2.3), channel validity and causal gap filling (0.4),
FIR resampling and detrend (0.5), score C-A (0.6-0.8), shot score (0.9), R0 control (0.6), day-flip test (section 1).

Every number here is a frozen rule of the sheet; changing one is a protocol deviation.
"""
import hashlib

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.special import i0

DELTA = 10e-6          # output grid step (s)
NGRID = 1000           # grid points t_j = t_e - j*DELTA, j = 0..999
SPAN = 10.14e-3        # input span I = (t_e - SPAN, t_e]
TH = 150e-6            # FIR support
FC = 50e3              # FIR cutoff
BETA = 5.653           # Kaiser beta
MAXLAG = 80
LAGS = np.arange(17, MAXLAG + 1)      # equations k = 17..80 (every lag used >= 15)
COND_MAX = 1e10
F_LO, F_HI = 3e3, 34e3                # valid pole band
S_CAP, S_FLOOR = np.log(5.0), np.log(0.02)
MAX_DELTA_NATIVE = 5e-6
MISS_FRAC, MISS_RUN = 0.01, 50e-6
FLAT_RUN = 100e-6
TOL = 1e-6              # relative tolerance for time comparisons: timestamps are floats (5 us must not read as > 5 us)
MIN_CH = 3
B_FLIPS = 100_000


# ---------------------------------------------------------------- seeds (2.3)
def rng(stage, stream, rep):
    """Seed rule G: PCG64 generator for (stage, stream, rep)."""
    h = int(hashlib.sha256(f"SensorA-v2|{stage}|{stream}|{rep}".encode()).hexdigest(), 16) % 2 ** 128
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(h)))


# ---------------------------------------------------------------- 0.4 validity and gap filling
def validity_and_fill(t, x, t_e):
    """Channel data on the input span I. Returns (t_filled, x_filled, valid, reason).
    t, x: native timestamps (s) and raw values of one channel covering at least I (may include earlier samples)."""
    lo = t_e - SPAN
    sel = (t > lo) & (t <= t_e)
    t, x = t[sel], x[sel]
    if len(t) < 10:
        return t, x, False, "too few samples"
    dt = np.diff(t)
    if np.any(dt <= 0):
        return t, x, False, "timestamps not increasing"
    delta = float(np.median(dt))
    if delta > MAX_DELTA_NATIVE * (1 + TOL):
        return t, x, False, "native interval > 5 us"
    gap = dt > 1.5 * delta
    m = np.where(gap, np.round(dt / delta).astype(int) - 1, 0)
    bad = ~np.isfinite(x)
    n_missing = int(bad.sum() + m.sum())
    if n_missing > MISS_FRAC * SPAN / delta:
        return t, x, False, "missing > 1%"
    first = int(np.argmax(~bad)) if (~bad).any() else len(x)
    if first == len(x) or t[first] - lo > 1.5 * delta:
        return t, x, False, "first valid sample late"
    if first > 0:   # samples before the first valid one cannot be filled causally; the span starts there
        t, x, dt, gap, m, bad = t[first:], x[first:], dt[first:], gap[first:], m[first:], bad[first:]
    # missing runs: NaN runs and timestamp gaps, measured in time
    runs = _runs(bad)
    lim = MISS_RUN * (1 + TOL)
    if any((b - a) * delta > lim for a, b in runs) or np.any(np.where(gap, dt - delta, 0) > lim):
        return t, x, False, "missing run > 50 us"
    # flat: identical consecutive raw values lasting >= 100 us
    same = np.concatenate([[False], (x[1:] == x[:-1]) & np.isfinite(x[1:])])
    for a, b in _runs(same):
        if t[b - 1] - t[a - 1] >= FLAT_RUN * (1 - TOL):
            return t, x, False, "flat run"
    # causal fill: insert samples in timestamp gaps, then zero-order hold for every missing value
    if m.any():
        pieces_t, pieces_x = [t[:1]], [x[:1]]
        for i in range(len(dt)):
            if m[i]:
                ins = t[i] + np.arange(1, m[i] + 1) * dt[i] / (m[i] + 1)
                pieces_t.append(ins)
                pieces_x.append(np.full(m[i], np.nan))
            pieces_t.append(t[i + 1:i + 2])
            pieces_x.append(x[i + 1:i + 2])
        t, x = np.concatenate(pieces_t), np.concatenate(pieces_x)
    if np.any(~np.isfinite(x)):
        x = _ffill(x)
    return t, x, True, ""


def _ffill(x):
    idx = np.where(np.isfinite(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


def _runs(mask):
    """[(start, stop)) index runs where mask is True."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ---------------------------------------------------------------- 0.5 filter, resample, detrend
def kernel(u):
    v = (u - TH / 2) / (TH / 2)
    return np.sinc(2 * FC * (u - TH / 2)) * i0(BETA * np.sqrt(np.clip(1 - v * v, 0, None))) / i0(BETA)


_DETREND = None


def resample(t, x, t_e):
    """y_j, j = 0..999 (index 0 = t_e), causal windowed-sinc on native samples, quadratic detrend."""
    global _DETREND
    tj = t_e - np.arange(NGRID) * DELTA
    hi = np.searchsorted(t, tj + 1e-12, side="right")          # samples with t_n <= t_j
    lo = np.searchsorted(t, tj - TH + 1e-12, side="right")     # samples with t_n > t_j - TH
    width = int((hi - lo).max())
    idx = lo[:, None] + np.arange(width)[None, :]
    ok = idx < hi[:, None]
    idx = np.minimum(idx, len(t) - 1)
    u = tj[:, None] - t[idx]
    if ok.all() and np.allclose(u, u[:1], rtol=0, atol=1e-12):   # same offsets on every row (regular cadence)
        w = np.broadcast_to(kernel(u[0]), u.shape)
    else:
        w = kernel(u) * ok
    y = (w * x[idx]).sum(1) / w.sum(1)
    if _DETREND is None:
        j = np.arange(NGRID, dtype=float)
        A = np.vstack([np.ones(NGRID), j, j * j]).T
        _DETREND = A @ np.linalg.pinv(A)
    return y - _DETREND @ y


# ---------------------------------------------------------------- 0.6-0.8 score C-A
def score_ca(y):
    """(s, flag, f_star) for one channel-window. flag: 'ok', 'capped', 'floored' or an invalid reason."""
    y = y[::-1]   # time order (irrelevant for autocovariance, kept for clarity)
    n = len(y)
    c = np.array([y[k:] @ y[:n - k] / (n - k) for k in range(MAXLAG + 1)])
    A = np.stack([c[LAGS - 1], c[LAGS - 2]], 1)
    if np.linalg.cond(A) > COND_MAX:
        return np.nan, "ill-conditioned", np.nan
    a1, a2 = np.linalg.lstsq(A, c[LAGS], rcond=None)[0]
    disc = a1 * a1 + 4 * a2
    if disc >= 0:
        return np.nan, "real roots", np.nan
    z = complex(a1 / 2, np.sqrt(-disc) / 2)
    f = np.angle(z) / (2 * np.pi * DELTA)
    r = abs(z)
    if f < F_LO or f > F_HI:
        return np.nan, "pole out of band", f
    if r > 1.02:
        return np.nan, "|z| > 1.02", f
    if r >= 1:
        return S_CAP, "capped", f
    s = np.log(-DELTA / np.log(r) / 1e-3)
    if s > S_CAP:
        return S_CAP, "capped", f
    if s < S_FLOOR:
        return S_FLOOR, "floored", f
    return s, "ok", f


def channel_score(t, x, t_e, scorer="CA"):
    """Full pipeline for one channel-window: (s, flag)."""
    if scorer == "R0":
        return score_r0(t, x, t_e)
    tf, xf, valid, why = validity_and_fill(t, x, t_e)
    if not valid:
        return np.nan, "data: " + why
    s, flag, _ = score_ca(resample(tf, xf, t_e))
    return s, flag


# ---------------------------------------------------------------- R0 (positive control, never a score)
_R0 = {}


def score_r0(t, x, t_e):
    """Draft 1: causal Butterworth HP 4th 1 kHz + LP 8th 40 kHz at native rate, 5 ms warm-up, decimate to DELTA,
    HOYW AR(2) on lags 3-12, r = sqrt(-a2)."""
    sel = (t > t_e - SPAN - 5e-3) & (t <= t_e)
    t, x = t[sel], x[sel]
    if len(t) < 100 or not np.isfinite(x[0]):
        return np.nan, "data"
    x = _ffill(x)
    d = float(np.median(np.diff(t)))
    fs = 1 / d
    key = round(fs)
    if key not in _R0:
        _R0[key] = (butter(4, 1e3, "hp", fs=fs, output="sos"), butter(8, 40e3, "lp", fs=fs, output="sos"))
    hp, lp = _R0[key]
    z = sosfilt(lp, sosfilt(hp, x))
    tj = t_e - np.arange(NGRID)[::-1] * DELTA
    y = np.interp(tj, t, z)
    y = y - y.mean()
    n = len(y)
    c = np.array([y[k:] @ y[:n - k] / n for k in range(13)])
    A = np.stack([c[2:12], c[1:11]], 1)
    a1, a2 = np.linalg.lstsq(A, c[3:13], rcond=None)[0]
    r = np.sqrt(np.clip(-a2, 1e-12, 1 - 1e-12))
    s = np.log(-DELTA / np.log(r) / 1e-3)
    return float(np.clip(s, S_FLOOR, S_CAP)), "ok"


# ---------------------------------------------------------------- 0.9 shot scores for a triplet
def triplet_d(scores):
    """scores: dict role -> array (5,) of channel scores (NaN = invalid). Returns d or NaN (abstain)."""
    C = np.isfinite(scores["L"]) & np.isfinite(scores["K1"]) & np.isfinite(scores["K2"])
    if C.sum() < MIN_CH:
        return np.nan
    m = {r: np.median(scores[r][C]) for r in ("L", "K1", "K2")}
    return m["L"] - 2 * m["K1"] + m["K2"]


# ---------------------------------------------------------------- section 1 test: mean of D_c, one sign per day
def day_flip_test(D_c, days, gen, B=B_FLIPS, chunk=10_000):
    """T = mean of component means D_c; one-sided sign flip with one sign per day.
    Returns dict(T, p, sd_Tb, n_comp, n_days)."""
    D_c = np.asarray(D_c, float)
    keep = np.isfinite(D_c)
    D_c, days = D_c[keep], np.asarray(days)[keep]
    n = len(D_c)
    if n == 0:
        return dict(T=np.nan, p=1.0, sd_Tb=0.0, n_comp=0, n_days=0)
    ud, inv = np.unique(days, return_inverse=True)
    day_sum = np.bincount(inv, weights=D_c)
    T = D_c.mean()
    if np.all(D_c == 0):
        return dict(T=T, p=1.0, sd_Tb=0.0, n_comp=n, n_days=len(ud))
    ge, s1, s2, done = 0, 0.0, 0.0, 0
    while done < B:
        k = min(chunk, B - done)
        S = gen.integers(0, 2, size=(k, len(ud)), dtype=np.int8) * 2 - 1
        Tb = (S @ day_sum) / n
        ge += int((Tb >= T - 1e-15).sum())
        s1 += Tb.sum()
        s2 += (Tb * Tb).sum()
        done += k
    sd = np.sqrt(max(s2 / B - (s1 / B) ** 2, 0.0))
    return dict(T=T, p=(1 + ge) / (1 + B), sd_Tb=sd, n_comp=n, n_days=len(ud))
