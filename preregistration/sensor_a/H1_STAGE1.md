# Sensor A — Record H1 (Stage 1)

Appended under FREEZE_SHEET_A.md (H0, commit fee89a1, SHA-256 of the sheet `2c7d31b6c10ac4f0c7fb7cc2b603219363d22a511f4c0cbf8236344931c3855f`). This record is not edited after it is committed. It contains the items listed in 0.16.

## Verdict

**NO SCORE** (0.15). Stage 1 stops here. No confirmatory score is opened under this protocol version, and no other candidate, order, filter, band or threshold is tried under it.

Failing criteria:

1. **0.10 KKK minimum.** Only 46 evaluable components on 37 evaluable days were found; at least 100 components on 75 days are required. Under 0.10 this means STOP and log, so K3 is not a gate (0.13).
2. **K1.** Only 64 of 985 placed KKK triples have three valid shot scores (6.5 %); at least 80 % are required.

Criteria that hold:

- **0.12:** all 24 synthetic cells pass.
- **0.14:** R0 fails N3 (observable B) through an evaluable run, as required.
- **K2:** 9.4 % of valid channel scores are capped or floored; the limit is 10 %.

The synthetic part (0.12, 0.14) was completed in full and is recorded below for completeness. It does not change the verdict.

## KKK statistics (0.10, 0.13)

Data: real Stage-1-pool data only. The pool is kept M6–M7 shots that are in no equal-gap triplet of M6–M9. The code reads files in `runs/kkk/`, with the summary in `kkk_summary.json`.

| Level | Triples | Components | Days |
|---|---|---|---|
| Metadata-eligible | 1083 | 285 | 214 |
| Placed (E2–E4, up to 20 redraws of D) | 985 (98 dropped) | 267 | 203 |
| Evaluable (after E5) | 64 scored | 46 | 37 |

The metadata-eligible counts match the pre-H0 count in §5 exactly. Placement needed on average 3.85 draws of D.

| Quantity | Value |
|---|---|
| K1 fraction (placed triples with three valid shot scores) | 0.065 → fail |
| K2 fraction (valid channel scores capped or floored) | 0.094 → pass |
| T_KKK (mean D_c, 46 components) | −0.133 |
| SE_flip | 0.237 |
| One-sided day-flip p (B = 100,000) | 0.704 (not a gate: minimum not met) |
| Two-sided p | 0.591 |
| 95 % day-bootstrap percentile interval [L_KKK, U_KKK] | [−0.575, 0.363] |
| SD(D_c) | 1.69 |
| Mean over components of triplet mean g² | 5.29 |
| Channel-invalid rate | 0.682 |
| Median pairwise channel Spearman ρ | 0.145 |
| Correlation of s, windows ending at t_e and t_e − 20 ms | 0.534 |

**f\* of valid channel scores (Hz).** Quantiles at 5 / 25 / 50 / 75 / 95 %: 3535 / 6290 / 10275 / 14302 / 19850.

**s of valid channel scores.** Quantiles at 5 / 25 / 50 / 75 / 95 %: −3.91 / −3.37 / −2.66 / −1.79 / −0.41.

**Invalid channel-windows by reason** (all channel-windows of placed triples, lead window): data missing > 1 % 3552; pole out of band 3301; real roots 2850; flat run 371; |z| > 1.02 1.

**By channel** (2955 shot-windows per channel; descriptive):

| Channel | ok | capped | floored | missing > 1 % | flat run | pole out of band | real roots | \|z\| > 1.02 |
|---|---|---|---|---|---|---|---|---|
| 0 | 117 | 0 | 2 | 1776 | 0 | 853 | 207 | 0 |
| 1 | 253 | 0 | 162 | 1776 | 371 | 55 | 338 | 0 |
| 2 | 1375 | 12 | 78 | 0 | 0 | 531 | 959 | 0 |
| 3 | 2035 | 6 | 143 | 0 | 0 | 171 | 599 | 1 |
| 4 | 479 | 4 | 34 | 0 | 0 | 1691 | 747 | 0 |

**Reading (descriptive, not a decision).** Two things cause K1 to fail:

- **Missing channels.** Channels 0 and 1 are missing (all NaN) in about 60 % of pool shot-windows in the stored array.
- **Pole outside the band.** On the remaining channels, the AR(2) pole often falls outside 3–34 kHz or the fit has real roots. This is most common on channel 4.

The E4 rule (≥ 3 data-valid channels in all three shots) and the requirement of three valid shot scores (|C| ≥ 3) then remove most triples.

This bears on open question 5 of the sheet. The dominant fluctuations in many pool windows do not give an in-band AR(2) pole under the frozen score.

## Synthetic gate (0.12) and positive control (0.14)

- **Execution:** GitHub Actions run 49231466828, 152 matrix jobs, all successful.
- **Code:** commit 595b8c6. The code files used by the run are unchanged up to this record.
- **Reps:** 2000 per gated cell, 400 per reported scenario; 29,600 in total.
- **Compute:** 188.6 core-hours, against a pre-H0 projection of ≈ 250 core-hours for Stage 1.

Per-rep results are in `runs/stage1/<cell>/*.jsonl`. The aggregated tables are in `runs/stage1_tables.md` and are copied here.

| Cell | Observable | R_e | Rejections | Rate (evaluable) | Rate (all) | CP upper | z̄ + 1.645 s_z/√R_e | Mean shift of s, affected − unaffected L | Result |
|---|---|---|---|---|---|---|---|---|---|
| N0 | B | 2000 | 103 | 0.0515 | 0.0515 | 0.0604 | 0.034 | −0.000 | PASS |
| N0 | dB/dt | 2000 | 105 | 0.0525 | 0.0525 | 0.0615 | 0.033 | −0.000 | PASS |
| N1 | B | 2000 | 104 | 0.0520 | 0.0520 | 0.0609 | 0.042 | +0.001 | PASS |
| N1 | dB/dt | 2000 | 108 | 0.0540 | 0.0540 | 0.0631 | 0.052 | +0.002 | PASS |
| N2 | B | 2000 | 85 | 0.0425 | 0.0425 | 0.0507 | −0.074 | −0.012 | PASS |
| N2 | dB/dt | 2000 | 79 | 0.0395 | 0.0395 | 0.0474 | −0.118 | −0.016 | PASS |
| N3 | B | 2000 | 106 | 0.0530 | 0.0530 | 0.0620 | 0.089 | +0.006 | PASS |
| N3 | dB/dt | 2000 | 82 | 0.0410 | 0.0410 | 0.0491 | −0.023 | −0.006 | PASS |
| N5 | B | 2000 | 100 | 0.0500 | 0.0500 | 0.0588 | 0.017 | −0.002 | PASS |
| N5 | dB/dt | 2000 | 102 | 0.0510 | 0.0510 | 0.0598 | 0.022 | −0.001 | PASS |
| N6 | B | 2000 | 99 | 0.0495 | 0.0495 | 0.0582 | −0.001 | −0.004 | PASS |
| N6 | dB/dt | 2000 | 97 | 0.0485 | 0.0485 | 0.0572 | −0.022 | −0.006 | PASS |
| N9 | B | 2000 | 84 | 0.0420 | 0.0420 | 0.0501 | −0.026 | −0.004 | PASS |
| N9 | dB/dt | 2000 | 73 | 0.0365 | 0.0365 | 0.0442 | −0.051 | −0.007 | PASS |
| N10 | B | 2000 | 93 | 0.0465 | 0.0465 | 0.0550 | 0.053 | +0.001 | PASS |
| N10 | dB/dt | 2000 | 102 | 0.0510 | 0.0510 | 0.0598 | 0.054 | +0.001 | PASS |
| N4 | B | 2000 | 9 | 0.0045 | 0.0045 | 0.0078 | −1.134 | −0.132 | PASS |
| N4 | dB/dt | 2000 | 102 | 0.0510 | 0.0510 | 0.0598 | 0.020 | −0.001 | PASS |
| N7 | B | 2000 | 0 | 0.0000 | 0.0000 | 0.0015 | −7.117 | −1.515 | PASS |
| N7 | dB/dt | 2000 | 107 | 0.0535 | 0.0535 | 0.0625 | 0.052 | +0.002 | PASS |
| N8 | B | 2000 | 13 | 0.0065 | 0.0065 | 0.0103 | −0.817 | −0.093 | PASS |
| N8 | dB/dt | 2000 | 0 | 0.0000 | 0.0000 | 0.0015 | −5.080 | −0.701 | PASS |
| N11 | B | 2000 | 0 | 0.0000 | 0.0000 | 0.0015 | −1.769 | −0.197 | PASS |
| N11 | dB/dt | 2000 | 85 | 0.0425 | 0.0425 | 0.0507 | −0.014 | −0.005 | PASS |

All 24 cells pass.

Some specificity cells shift s strongly negative: N4 B, N7 B, N8 (both observables) and N11 B. The test is one-sided, so these shifts do not cause rejections. They do show that these scenarios move the score, in the direction opposite to the hypothesis.

**R0 on N3, observable B (0.14):** R_e = 2000; 603 rejections (0.3015); CP upper bound 0.3188; z bound 1.147; mean shift +0.075. R0 fails criteria (ii) and (iii) through an evaluable run, as required: the suite reproduces the frequency-drift problem.

### Reported scenarios (not gated)

The affected fraction is 30 % of L shots for the P cells.

| Scenario | Observable | Reps | R_e | Rejection rate | Mean T | Mean shift of s, affected − unaffected L |
|---|---|---|---|---|---|---|
| P1s1.2 | B | 400 | 400 | 0.228 | +0.046 | +0.156 |
| P1s1.2 | dB/dt | 400 | 400 | 0.223 | +0.046 | +0.158 |
| P1s1.5 | B | 400 | 400 | 0.610 | +0.106 | +0.355 |
| P1s1.5 | dB/dt | 400 | 400 | 0.605 | +0.107 | +0.358 |
| P1s2 | B | 400 | 400 | 0.935 | +0.185 | +0.618 |
| P1s2 | dB/dt | 400 | 400 | 0.927 | +0.186 | +0.621 |
| P1r1.2 | B | 400 | 400 | 0.163 | +0.034 | +0.115 |
| P1r1.2 | dB/dt | 400 | 400 | 0.168 | +0.034 | +0.116 |
| P1r1.5 | B | 400 | 400 | 0.440 | +0.080 | +0.268 |
| P1r1.5 | dB/dt | 400 | 400 | 0.438 | +0.080 | +0.270 |
| P1r2 | B | 400 | 400 | 0.828 | +0.144 | +0.481 |
| P1r2 | dB/dt | 400 | 400 | 0.820 | +0.145 | +0.483 |
| P2 | B | 400 | 400 | 1.000 | +0.324 | +1.079 |
| P2 | dB/dt | 400 | 400 | 1.000 | +0.325 | +1.082 |
| P3 | B | 400 | 400 | 0.897 | +0.167 | +0.559 |
| P3 | dB/dt | 400 | 400 | 0.905 | +0.168 | +0.561 |
| L1 | B | 400 | 400 | 0.880 | +0.157 | +0.313 |
| L1 | dB/dt | 400 | 400 | 0.882 | +0.160 | +0.319 |
| L2 | B | 400 | 400 | 1.000 | +0.595 | +1.189 |
| L2 | dB/dt | 400 | 400 | 1.000 | +0.598 | +1.194 |
| L3 | B | 400 | 400 | 1.000 | +1.095 | +2.189 |
| L3 | dB/dt | 400 | 400 | 1.000 | +1.096 | +2.191 |
| L4 | B | 400 | 400 | 0.000 | −0.193 | −0.387 |
| L4 | dB/dt | 400 | 400 | 0.000 | −0.224 | −0.449 |
| L5 | B | 400 | 400 | 0.060 | −0.004 | −0.008 |
| L5 | dB/dt | 400 | 400 | 0.050 | −0.006 | −0.012 |
| L6 | B | 400 | 400 | 0.927 | +0.177 | +0.352 |
| L6 | dB/dt | 400 | 400 | 0.920 | +0.178 | +0.354 |

**L4.** The sheet (3b.2) expects a second, less-damped mode to raise s. Under the frozen score it lowers s instead: by 0.39 (B) and 0.45 (dB/dt). The test does not reject in any rep. The frozen score does not respond to a new, less-damped mode in the direction the sheet describes.

**Power on the full synthetic graph.** P1s1.5 rejects in 61 % of reps on the full G1 graph, where all 330 components stay evaluable. This is below the planning figure of about 80 % at a τ factor of ≈ 1.6 (power paragraph). The step factor with 80 % power lies between 1.5 and 2.

## Seeds

All randomness uses rule G (§2.3): `SeedSequence(int(sha256("SensorA-v2|{stage}|{stream}|{rep}"), 16) % 2**128)` with PCG64. The streams used in Stage 1:

| Use | Stage | Stream | Rep |
|---|---|---|---|
| Synthetic base | S1 | base | rep |
| Synthetic scenario | S1 | scenario name | rep |
| Day flips | S1 | `flip\|{cell}\|{scorer}\|{observable}\|{key}` | rep |
| Pseudo-loss D | S1 | KKK | P's shot number |
| KKK flips | S1 | flip-KKK | 0 |
| KKK bootstrap | S1 | boot-KKK | 0 |

IMPLEMENTATION_NOTES.md gives the details.

## Code and inputs (SHA-256)

| File | SHA-256 |
|---|---|
| code/core.py | e07e7cfb02302af28c92d43b4f7f45ef5ab5201ff4b038be21995cc60d57fc1f |
| code/sim.py | 732b6122b166a16776afdfcf34f5b847691f314466b36e415146363acba55b44 |
| code/stage1.py | ff6d4ba8b92880d98e23017e09ad64b8d90027a46822fc9f9d2e5e4201394db7 |
| code/kkk.py | b39a2e53df2b9e2dcd2ebfc6a49a7e456f97d90729a06d71b4bdcdf83897a45e |
| code/aggregate_stage1.py | 79d53306bfcf73de5ef013018f603cf71bcc40550db343d72dbb04a7fe9c00eb |
| code/merge_chunks.py | 932288c543034f487399d53a52f39bc54887ce6c564a41b021b8189052384049 |
| code/plan_chunks.py | d307fc2800c51c792f13fed8d29803175774ff3b730f494ed55eec5e96268193 |
| code/check_shared.py | daa59c8e42f93a5326aa1dd2a2139d5bb17a209cea3f8135081885e3d5417864 |
| inputs/e1_graph.csv | 83743b42f64e42afa4f10ee5a28267533b70b3dac9078eceb8ec15d1f502a787 |
| inputs/equal_gap_M6-M9.csv | 1de740b5a7c2276c99695e61281fb9e17ce82005ad38a6bc18e07f449e9af1b9 |
| inputs/kkk_allow_list.csv | 15170806868ca52467d210c4797dc63ca914ec92a7122495ef7dc3d757f7632d |

**Commits.**

- Synthetic runs used commit 595b8c6.
- KKK code: 669e9dc.
- The pool, metadata-eligible triples and Mirnov allow-list were committed in a2f6059, before any Mirnov read.
- KKK results: 67b0d5e.

## Read log

The read log is `runs/kkk/read_log.csv`, 4570 lines. It contains two kinds of read.

**Metadata reads** (`summary/time`, `summary/ip`, `pulse_schedule/i_plasma`): 2907 reads, all on Stage-1-pool shots.

**Mirnov reads** (`magnetics/b_field_pol_probe_cc_field`): 1663 reads of 1653 distinct shots. In 20 of these reads the variable was absent and the shot was treated as having no valid channels.

Checks on the Mirnov reads:

- Every one of the 1653 shots is in `inputs/kkk_allow_list.csv`, and every one is a Stage-1-pool shot.
- No Mirnov data of any cohort shot (any E1 triplet role), of any lost shot, or of any M8–M9 shot was read.
- The reader refuses any shot that is not on the allow-list.

## Consequence

Under 0.15 this protocol version ends at NO SCORE. The blinded audit (H2), validation (H3) and confirmatory run under this sheet are not carried out.

Any further analysis needs a new protocol version. Analyses of the Stage-1 pool done to design that version are exploratory and are labelled as such. Cohort and lost-shot Mirnov data remain unread.
