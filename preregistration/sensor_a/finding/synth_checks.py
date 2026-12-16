"""Synthetic checks cited in FINDING_A.md, reproduced with the committed pipeline (code/core.py: Kaiser-sinc filter,
10 us grid, quadratic detrend; AR(2) on autocovariance lags 15-80 via equations k = 17..80). No real data.

The signal is simulated directly as dB/dt at 2 us. Under the integrated-coil model the stored signal is its running
integral and the pipeline's first difference returns it exactly, so the integral is skipped.

Components:
  floor  : white noise.
  excess : white noise through a 4th-order Butterworth band-pass, 9-40 kHz, scaled so that its PSD in 10-34 kHz is
           EXCESS x the floor PSD (median pool spectrum: total 2.5-4.5 x floor).
  mode   : AR(2) at 2 us, poles exp(-dt/tau +- 2 pi i f dt), f = 23 kHz, with variance = share/(1-share) x excess var.

Checks:
  1 floor only                          -> tau_hat distribution and f*
  2 mode only (no noise), tau 50..1000  -> resolution
  3 floor + excess, no mode             -> share of fits below 50 us
  4 floor + excess + 500 us mode, share 0.09 / 0.17 / 0.29 (and 1000 us at 0.17) -> median tau_hat
Seeds: numpy SeedSequence from sha256("SensorA-finding|<check>|<case>"), PCG64.
"""
import hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from core import resample, DELTA, LAGS, MAXLAG, COND_MAX, SPAN   # noqa: E402

DT, FS = 2e-6, 5e5
N = int(round((SPAN + 2e-3) / DT))          # window plus 2 ms margin
T = np.arange(N) * DT
TE = T[-1]
SOS = signal.butter(4, [9e3, 40e3], "bandpass", fs=FS, output="sos")
F0 = 23e3


def gen(check, case):
    h = int(hashlib.sha256(f"SensorA-finding|{check}|{case}".encode()).hexdigest(), 16) % 2 ** 128
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(h)))


def ar2_fit(y):
    y = y[::-1]
    n = len(y)
    c = np.array([y[k:] @ y[:n - k] / (n - k) for k in range(MAXLAG + 1)])
    A = np.stack([c[LAGS - 1], c[LAGS - 2]], 1)
    if np.linalg.cond(A) > COND_MAX:
        return np.nan, np.nan
    a1, a2 = np.linalg.lstsq(A, c[LAGS], rcond=None)[0]
    disc = a1 * a1 + 4 * a2
    if disc >= 0:
        return np.nan, np.nan                     # real roots
    z = complex(a1 / 2, np.sqrt(-disc) / 2)
    f = np.angle(z) / (2 * np.pi * DELTA)
    r = abs(z)
    return (-DELTA / np.log(r) if r < 1 else np.inf), f


def mode(g, tau, n):
    r = np.exp(-DT / tau)
    a1, a2 = 2 * r * np.cos(2 * np.pi * F0 * DT), -r * r
    burn = int(10 * tau / DT) + 1000
    x = signal.lfilter([1.0], [1.0, -a1, -a2], g.standard_normal(n + burn))[burn:]
    return x / x.std()


# excess scale: band-pass of unit white noise has PSD gain |H|^2; scale so mean PSD over 10-34 kHz = EXCESS x floor
_w, _H = signal.sosfreqz(SOS, worN=8192, fs=FS)
_band = (_w >= 10e3) & (_w <= 34e3)
_GAIN = np.mean(np.abs(_H[_band]) ** 2)


def window(g, excess=0.0, tau=None, share=0.0, floor=True):
    x = np.zeros(N)
    if floor:
        x += g.standard_normal(N)
    ev = 0.0
    if excess > 0:
        e = signal.sosfilt(SOS, g.standard_normal(N + 5000))[5000:] * np.sqrt(excess / _GAIN)
        ev = e.var()
        x += e
    if tau is not None:
        mv = ev * share / (1 - share) if excess > 0 else 1.0
        x += mode(g, tau, N) * np.sqrt(mv)
    return resample(T, x, TE)


def run_case(args):
    check, case, n, kw = args
    g = gen(check, case)
    out = np.array([ar2_fit(window(g, **kw)) for _ in range(n)])
    return check, case, kw, out


def summarise(check, case, out):
    tau, f = out[:, 0] * 1e6, out[:, 1]
    real = np.isnan(tau).mean()
    t = tau[np.isfinite(tau)]
    fi = f[np.isfinite(f)]
    q = lambda a, p: np.round(np.percentile(a, p), 1) if len(a) else np.nan
    return (f"{check:>2} {case:<28} n={len(out):4d} real roots {real:.2f} | tau_hat us: median {q(t, 50)}, "
            f"p5 {q(t, 5)}, p95 {q(t, 95)}, max {np.round(t.max(), 1) if len(t) else np.nan}, "
            f"share < 50 us {np.mean(t < 50):.2f} | f* kHz median {q(fi / 1e3, 50)} (p5 {q(fi / 1e3, 5)}, p95 {q(fi / 1e3, 95)})")


def main(n=2000):
    cases = [(1, "floor only", n, dict())]
    for tau in (50e-6, 75e-6, 100e-6, 200e-6, 500e-6, 1000e-6):
        cases.append((2, f"mode only tau={tau * 1e6:.0f}us", n // 4, dict(floor=False, tau=tau)))
    for ex in (2.5, 3.5, 4.5):
        cases.append((3, f"floor+excess {ex}x", n, dict(excess=ex)))
    for ex in (2.5, 3.5, 4.5):
        for sh in (0.09, 0.17, 0.29):
            cases.append((4, f"ex {ex}x +500us share {sh}", n // 2, dict(excess=ex, tau=500e-6, share=sh)))
        cases.append((4, f"ex {ex}x +1000us share 0.17", n // 2, dict(excess=ex, tau=1000e-6, share=0.17)))
    with ProcessPoolExecutor(4) as ex_:
        res = list(ex_.map(run_case, cases))
    lines = [summarise(c, k, o) for c, k, _, o in res]
    # s sensitivity: doubling mode variance vs doubling tau at ex 3.5
    med = {k: np.nanmedian(o[:, 0]) for c, k, _, o in res}
    a, b, c2 = med["ex 3.5x +500us share 0.09"], med["ex 3.5x +500us share 0.17"], med["ex 3.5x +1000us share 0.17"]
    lines.append(f"ex 3.5x: ln(median tau_hat) change, share 0.09->0.17 (variance ~x2): {np.log(b / a):.2f}; "
                 f"tau 500->1000 us at share 0.17: {np.log(c2 / b):.2f}; ln 2 = 0.69")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
