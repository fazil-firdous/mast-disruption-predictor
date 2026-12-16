# Sensor A — methodological finding (record beside H1), draft 1

**About this record.**
- It is a methodological finding appended beside H1. It is not a protocol and binds no analysis.
- It is based on:
  - FREEZE_SHEET_A.md (H0, commit fee89a1);
  - H1 (commit 40894e9);
  - the exploratory feasibility analysis (commit 5aae866);
  - synthetic checks (2.3; `finding/synth_checks.py`).
- No contrast has been computed on any data. The Mirnov data of cohort shots, lost shots and M8–M9 have never been read.
- Commit of this record: the commit that adds this file to the repository (see the git history).

## 1. Finding

The finding concerns MAST M6–M7 Stage-1 pool shots, the centre-column Mirnov array (`magnetics/b_field_pol_probe_cc_field`), and the 10 ms ending 50 ms before loss. There, Sensor A's persistence score is not a usable measure of persistence in most windows.

That score is the decay time of the AR(2) pole fitted to the autocovariance at lags ≥ 150 µs. Its problems in this regime:
- The in-band signal is a broad excess over a white dB/dt floor.
- In about half of the in-band fits, the decay time is below 50 µs: no fluctuation is resolved.
- Where the decay time is longer, it mostly lies below the ~200 µs the fit can resolve.
- It also depends on how much of the in-band variance a long-lived component carries, at least as much as on that component's damping (2.3, item 4).

Sensor A, as specified in v1 and in the v2 draft, therefore cannot test its claim on this array at this lead.

## 2. Evidence (pool data only, no contrast)

**2.1 v1 Stage 1** (H1, observable B):
- K1 was 0.065.
- 46 evaluable components on 37 days, against a minimum of 100 on 75, so Stage 1 stopped.
- 0.68 of channel-windows were invalid: data missing 3552, pole out of band 3301, real roots 2850, flat run 371.
- On B, content below 3 kHz dominates.

**2.2 dB/dt** (first difference of the stored signal; commit 5aae866):
- **v1's rules** (fits below 20 µs floored and counted valid): K1 was 0.80. 12.4 % of valid scores were capped or floored, mostly floored.
- **Fits below 50 µs invalid:**
  - K1 = 0.188 (design half 0.179, check half 0.202), with 112 components on 93 days.
  - 46 % of in-band poles have τ̂ < 50 µs; 12 % have τ̂ < 20 µs.
  - Valid τ̂: median 100 µs, quartiles 68 and 192 µs, 90th percentile 407 µs.
  - 76 % of valid τ̂ lie below 200 µs, and 7.5 % above 500 µs; 0.4 % are capped.
- **Spectra** (median relative PSD over 300 windows; the cadence is 2 µs in all of them):
  - On channels 2 and 3, dB/dt is flat from 50 to 250 kHz while B keeps falling. The stored signal behaves as an integrated coil signal with a white dB/dt floor.
  - In 10–34 kHz there is a broad excess 2.5–4.5 times the floor, with no narrow line in the median.
  - Channel 4 is noise-dominated in band.

**2.3 Synthetic checks.** No real data are used. A single channel is simulated as dB/dt at 2 µs and run through the committed pipeline. Under the integrated-coil model the pipeline's first difference returns dB/dt exactly, so the pipeline is: the 150 µs Kaiser-sinc filter (`code/core.py`), the 10 µs grid, the quadratic detrend, and AR(2) on the autocovariance at lags 15–80 (equations k = 17…80).

Script `finding/synth_checks.py`, output `finding/synth_checks_output.txt`. There are 500–2000 windows per case, with fixed seeds.

The model has three parts:
- a white floor;
- an in-band excess: white noise through a 4th-order Butterworth band-pass at 9–40 kHz, scaled to 2.5, 3.5 or 4.5 times the floor's PSD in 10–34 kHz, which brackets the pool's median spectrum;
- a 23 kHz mode, present in checks 2 and 4 only.

1. **White floor alone.** τ̂ has a median of 10.8 µs and a maximum of 35 µs. f\* lies in 15–28 kHz (5–95 %), and 22 % of fits have real roots. This is the signature of the pool's floored windows.
2. **Resolution.** This is the mode alone, without noise. The fit does not resolve decay times below about 200 µs.

   | True τ (µs) | 50 | 75 | 100 | 200 | 500 | 1000 |
   |---|---|---|---|---|---|---|
   | Median τ̂ (µs) | 225 | 301 | 264 | 279 | 525 | 1020 |

3. **Excess alone.** With the floor plus the excess and no mode, 97–99 % of fits fall below 50 µs. The median τ̂ is 26–29 µs.
4. **Excess plus a mode.** A 500 µs mode was added beneath the excess. Its variance share of the above-floor variance was 9 %, 17 % or 29 %. Median τ̂ (µs):

   | Excess (× floor) | 9 % | 17 % | 29 % |
   |---|---|---|---|
   | 2.5 | 39 | 72 | 166 |
   | 3.5 | 45 | 83 | 188 |
   | 4.5 | 47 | 91 | 196 |

   - At an excess of 3.5, going from a 9 % to a 17 % share (about double the variance) moves ln τ̂ by 0.61.
   - Doubling the mode's decay time (500 → 1000 µs at a 17 % share) moves ln τ̂ by 0.49.
   - A 1000 µs mode at a 17 % share is fitted at a median of 112–153 µs.
   - An independent implementation used while drafting gave the same pattern: 71 / 100 / 199 µs at the three shares. Its scripts are not in the repository.
5. **Noise without an excess.** With noise comparable to the fluctuation, s also falls as the fluctuation's amplitude falls. This is errors-in-variables attenuation of the long-lag regression. It was found in the drafting checks (FREEZE_SHEET_A_v2_PARKED.md, 3b.4) and is not re-run here.

## 3. Interpretation

- **The fitted decay time is not a decay-time measurement here.** It responds to the variance share of any long-lived component, and to the noise and excess levels, at least as strongly as to damping.
  - A positive Sensor A contrast could therefore come from a mode growing in L with no change in damping. The score cannot tell the two apart.
  - The v2 draft's generator (a single mode on a white floor) would not have tested this.
- **The pool's τ̂ distribution fits two kinds of window.** It lies within the range spanned by windows dominated by the excess and by windows in which a long-lived component carries a minority of the excess variance. It does not show which windows contain damped modes.
- **No threshold change fixes it.** Relaxing K1 or the 50 µs rule would only admit more windows from this regime.

## 4. What this does not show

- **That damped modes are absent.**
  - A median spectrum hides lines whose frequency varies between windows.
  - A 500 µs mode beneath the excess is fitted at a median of 39–196 µs, depending on its variance share and the excess level (2.3, item 4).
- **That persistence does not change before loss.**
- **Anything about the cohort, lost shots or M8–M9.** Their Mirnov data were never read.
- **Anything about other arrays, leads or diagnostics.**
  - Of the other magnetics arrays checked, `omv` reached K1 ≤ 0.15 and toroidal `cc` was absent in 959 of 1586 shots.
  - `ccbv`, `obv` and `obr` sample at about 0.2 ms, too slowly for 3–34 kHz.
  - Other leads were not examined.

## 5. Consequences

- **v2 is parked.** FREEZE_SHEET_A_v2 (draft 1a, `FREEZE_SHEET_A_v2_PARKED.md`) will not be frozen.
- **Sensor A is closed** as an AR(2) decay-time score on this array at this lead. No contrast has been computed under it.
- **The two-stage design did its job.** Stage 1 stopped before any cohort data were read, and the feasibility analysis found the cause without computing a contrast.
- **Any further persistence analysis of these data would be a new sensor** with its own protocol and hypothesis, not a revision of Sensor A. Neither of the options below is proposed here.
  - Measures of the broad excess itself (its width, a lag-1 autocorrelation, its band variance) do not measure a mode's damping.
  - A line-width estimator with an explicit background model would keep Sensor A's estimand. But it would restrict the population to windows with a detectable line, which selects on amplitude. Also, a spectral-fit score failed specificity in v1's pre-H0 checks: C-B moved +1.62 under broad resonant forcing (v1 3b.1).

## 6. Records and files

- FREEZE_SHEET_A.md: H0, commit fee89a1. H1: commit 40894e9.
- Exploratory feasibility: `preregistration/sensor_a/exploratory/v2_feasibility/`, commit 5aae866.

| File | SHA-256 | Content |
|---|---|---|
| README.md | 4ea809590f51a36d0777078e689cd075f9390d6538efd6800d1fe2b0b9712b77 | Method, results, addendum |
| feas_read.py | 53c8dedfab065a0bf70f8fd67de6651ec3a5c3c0aec2c61103d43ecd550e94a4 | Pool window reader (allow-list, logged) |
| feas_score.py | 8520dfdf79de0728183b9c646d9f43cc73675df43f90f644de280d1557aa603b | Raw AR(2) poles per channel-window |
| feas_agg.py | f21092cf5dcedf892517ef40b97e0f3928cd061e0126a5d2f8e1edde61eade8a | Variant table, design/check halves |
| feas_v2rules.py | 3777eedf303dfcc3edd2ce36395ab5aaf2f5f29c8fcd6a22515cd580d3d02f8a | Open facts of v2 draft 1 |
| feas_v2rules_output.txt | 8c6d3634df79299a91026eec2b52a22c22f80551280a62e80f27f23e3d2d352a | Its output |
| feas_table.csv | dad976890056f821824b1918088e9ef97c2078ae1075d8aa1d045dfc4dfc7bfd | Variant table |
| chan.parquet | e6e962bdb0fb3cb9af7822ac3912fe8a81348114bbdc1f6e97f4d2fc4cc65490 | Per channel-window poles |
| read_log.csv | fdaf25887ce6796e0a10dacd0d7bc5378b88e9e020b1c0ddf45138da85de49cd | 4758 reads, 1586 pool shots, all on the allow-list |

- The saved raw windows (about 0.9 GB) are not committed; `feas_read.py` reproduces them.
- FREEZE_SHEET_A_v2_PARKED.md (draft 1a, parked): the v2 design that was considered.
- Synthetic checks (2.3): `finding/synth_checks.py` and `finding/synth_checks_output.txt` (SHA-256 below).

| File (in `preregistration/sensor_a/`) | SHA-256 |
|---|---|
| finding/synth_checks.py | e7cb88db5d94780ed9492e5d0627763d3d0f751e310aec7e97c734298fc50302 |
| finding/synth_checks_output.txt | 0bdcd2e25f1cdaaf88bf5ff310f776a6e0eaf0dc977a952cd8059d7c5abc7634 |
| FREEZE_SHEET_A_v2_PARKED.md | 383f2a87f5ce75482b3ba955cafbe0244a8d17e865394edc06d34b8694541f2d |
