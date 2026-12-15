# EXPLORATORY: feasibility of score variants for a Sensor A protocol version 2

This folder is **exploratory**. It is not part of protocol version 1 (FREEZE_SHEET_A.md, H0), which ended at NO SCORE in H1_STAGE1.md. Its purpose is to inform the design of a new protocol version. Any later protocol that uses these findings must state that its design was informed by this analysis of the Stage-1 pool.

## Data and blinding

All data come from the **Stage-1 pool** only: kept M6–M7 shots that are in no equal-gap triplet of M6–M9.

**Shots read.** 1586 shots, all on the committed allow-list `inputs/kkk_allow_list.csv`. These are the shots of the 985 placed KKK triples. Each read is logged in `read_log.csv`; no shot outside the allow-list was read. No cohort (E1) shot, lost shot or M8–M9 shot was read.

**Arrays read.** Fast magnetic arrays over (t_e − 31.2 ms, t_e], at the frozen KKK window ends t_e from `runs/kkk/triples_placed.csv`:

| Array | Channels | Cadence | Availability |
|---|---|---|---|
| `b_field_pol_probe_cc_field` (centre column) | 5 | 2 µs | all 1586 shots |
| `b_field_pol_probe_omv_voltage` (outboard, voltage, i.e. dB/dt) | 3 | 2 µs | all 1586 shots |
| `b_field_tor_probe_cc_field` | 3 | 2 µs | 627 of 1586 shots |

**Arrays not used.** `ccbv`, `obv` and `obr` are stored at about 0.2 ms cadence, so they cannot resolve 3–34 kHz.

**No contrast was computed for any variant.** No T, p or interval was computed. Only counts, validity rates and score distributions were computed, so that the choice of variant cannot be steered by the KKK contrast.

## Method

Each channel-window goes through the frozen pipeline: 0.4 validity and fill, the windowed-sinc FIR resampled to 10 µs, the quadratic detrend, and the least-squares AR(2) fit on lags 17–80. The raw pole (f\*, |z|, s) is stored in `chan.parquet`. Band, channel-set and minimum-channel rules are applied afterwards in `feas_agg.py`.

**dB/dt.** It is the first difference of the filled native samples divided by the time step. It is formed before the FIR. This is the same construction as the synthetic suite's dB/dt observable.

**Shot score and K1.** A shot score is the median s over the channels valid in all three shots of the triple; at least `min_ch` such channels are required. K1 is the share of placed triples with three valid shot scores.

**Components.** Components are recomputed among the scored triples, as in `code/kkk.py`.

**Halves.** The days are split by the parity of sha256(day): even days form the design half (114 days), odd days the check half (89 days).

**Check of the code.** With the frozen variant (centre column, B, all 5 channels, `min_ch` = 3), this code reproduces H1 exactly: K1 = 0.065, 46 components on 37 days, K2 = 0.094.

## Main results

The full table is in `feas_table.csv`.

| Variant (centre column) | Half | K1 | Components | Days | K2 (capped or floored) |
|---|---|---|---|---|---|
| B, all channels, min 3 (frozen v1) | all | 0.065 | 46 | 37 | 0.094 |
| dB/dt, all channels, min 2 | design | 0.782 | 148 | 102 | 0.124 (all) |
| dB/dt, all channels, min 2 | check | 0.834 | 110 | 80 | |
| dB/dt, all channels, min 2 | all | 0.803 | 258 | 182 | |
| dB/dt, all channels, min 1 | design | 0.949 | 150 | 111 | 0.124 (all) |
| dB/dt, all channels, min 1 | check | 0.972 | 113 | 87 | |
| dB/dt, channels 2–3, min 2 | all | 0.737 | 251 | 177 | 0.116 |
| dB/dt, channels 2–4, min 2 | all | 0.766 | 257 | 181 | 0.133 |

The other arrays do much worse:

| Variant | Best K1 (all) | Components | Days |
|---|---|---|---|
| Outboard voltage, min 1 | 0.151 | 81 | 69 |
| Toroidal B, min 1 | 0.223 | 80 | 59 |
| Toroidal dB/dt, min 1 | 0.322 | 97 | 67 |

### Per channel, centre column, window ending at t_e

| Channel | Data valid | B: valid score | dB/dt: valid score | dB/dt: floored among valid |
|---|---|---|---|---|
| 0 | 0.40 | 0.04 | 0.28 | 0.05 |
| 1 | 0.27 | 0.14 | 0.12 | 0.11 |
| 2 | 1.00 | 0.50 | 0.90 | 0.18 |
| 3 | 1.00 | 0.74 | 0.95 | 0.06 |
| 4 | 1.00 | 0.18 | 0.47 | 0.19 |

### f\* quantiles, channels 2–3, all complex poles

| Observable | 5 % | 25 % | 50 % | 75 % | 95 % (Hz) |
|---|---|---|---|---|---|
| B | 1182 | 4396 | 8642 | 13269 | 18889 |
| dB/dt | 9857 | 17305 | 22919 | 26795 | 32551 |

## Reading

1. **The v1 failure is mainly a band problem.** On B the AR(2) pole often sits below 3 kHz or the fit has real roots, because power below 3 kHz dominates. Channels 0 and 1 are also missing in about 60 % of windows.

2. **dB/dt fixes feasibility.** Differencing suppresses the low-frequency power. With `min_ch` = 2, K1 is about 0.80, and the KKK minimum (100 components on 75 days) is met with a wide margin on the full pool. Both halves agree within sampling noise.

3. **dB/dt measures a different feature.** The pole moves from a median of about 9 kHz (B) to about 23 kHz (dB/dt).

4. **K2 would fail as frozen.** The floored fraction rises: 12 % of valid dB/dt channel scores are capped or floored, against the 10 % limit, mostly floored on channels 2 and 4 (τ ≤ 20 µs). A short τ near 20–30 kHz may be broadband or noise-like content rather than a damped mode.

5. **The synthetic base model may not be representative.** G1 uses f = 10 kHz. The real-data f\* on dB/dt (about 23 kHz) is far from that. A version 2 should take its generator frequencies and damping from the pool distribution.

6. **Persistence is only moderately reproducible.** Between windows ending at t_e and t_e − 20 ms, the per-channel correlation of s is 0.53 for dB/dt and 0.57 for B. The median pairwise channel Spearman ρ is low: 0.3–0.4 among channels 2–4.

7. **L4 is unresolved.** In H1, the frozen score fell when a second, less-damped mode was added. A version 2 needs to decide what the score should do in that case, independently of this feasibility table.

## Not settled here

These choices are left to the version-2 protocol and its review:

- the observable;
- the channel rule and `min_ch`;
- whether K2 or the floor changes;
- the AR order or band;
- the generator parameters.

Nothing here selects a variant by its contrast.
