# Information horizon follow-up: equilibrium values or reconstruction schedule? (protocol)

Written 2026-12-07, after the information-horizon result (docs/preregistration_information_horizon.md; NOTES.md
2026-12-07) and before any statistic of this study was computed. The git commit that adds this file is its timestamp.
Changes after the first result go at the bottom with their date.

## Why

In the information-horizon map the equilibrium group (q95, li, beta_N, elongation, magnetic-axis height) gave the
largest Brier gain over the machine-side inputs in every lead band, and it was the only single group positive in all
seeds at 200-400 ms. The equilibrium inputs are level-2 values held from each reconstruction (plus EFIT_DELAY_MS) to the
next, so a window carries two kinds of information: the reconstructed values, and when reconstructions exist (has_*
flags, missing values before the first slice, values that stay frozen when slices are missing). The native level-1
schedule was modestly denser and fresher in lost discharges near the loss (NOTES.md 2026-11-14, T = 0.529 for SE1 at
30 ms). This study separates the two.

## Data

- Cohort, windows, inputs, lead bands and learner exactly as in the information-horizon protocol (lost discharges; 20 ms
  windows every 5 ms; corrected inputs; bands 10-50, 50-100, 100-200, 200-400 ms; boosting with early stopping on 10%
  of training discharges).
- Level-1 `efm` reconstruction times already collected for the source-level audit (DATA_DIR/efit_times/efm_times.parquet,
  `scripts/mast_source_audit.py`), each taken as available at its time + EFIT_DELAY_MS, as in that audit.

## Schedule features (S), computed at each decision time t from the level-1 times only

- S1: converged reconstructions available in the window (t - 20 ms, t].
- S2: age at t of the latest available converged reconstruction (missing before the first one).
- S3: median gap between converged reconstructions available in (t - 100 ms, t] (missing with fewer than two).
- S4: attempted reconstructions in the window that did not converge.
- the five has_* flags of the equilibrium signals.

Discharges without a level-1 `efm` group have S1-S4 missing; the learner handles missing values as in every other arm.
No reconstructed value enters S.

## Arms (all with the machine-side inputs M)

- M; M+E (M plus the equilibrium group, as in the horizon map); M+S (schedule only); M+S+E.

## Splits

Random splits grouped by repeat-programme cluster, 75% of groups train and 25% test, seeds 1-5 (seeds 1-3 are the
horizon map's splits).

## Primary

Per band, the Brier gain of M+S+E over M+S: what the reconstructed values add beyond the machine-side inputs and the
measured reconstruction schedule. Mean over the five seeds, with the range of the five.

## Reading (fixed now)

- Primary positive in all five seeds at a band: the equilibrium values carry information beyond the machine-side inputs
  and the measured schedule at that band.
- Primary not positive in all five seeds at a band where M+E over M is: the equilibrium gain at that band is not shown
  to need the values; it may come from the schedule.
- Secondary, read the same way (positive in all five seeds): M+S over M (the schedule alone carries information beyond
  the machine-side inputs); M+E over M (repeat of the horizon map on five seeds).
- Key band: 200-400 ms, the only band where the equilibrium group alone stood out.
- Not claimed in any case: that a schedule effect is an artefact of the archive rather than of plasma operation (the
  reconstruction code may converge or be run differently in unusual plasmas), real-time availability, warning time,
  or anything about later campaigns. Values can still encode staleness that S does not capture exactly; S2 is the
  direct measure of it.

## Changes after the first result

### Result (2026-12-07)

Primary (M+S+E over M+S) positive in all five seeds in every band: +0.0047, +0.0056, +0.0097, +0.0035 (200-400 ms,
+0.0017 to +0.0047). Schedule alone over M positive in all seeds only at 100-200 ms (+0.0014). By the fixed reading the
equilibrium values carry information beyond the machine-side inputs and the measured schedule at every band. Table and
caveats in NOTES.md 2026-12-07.

### Amendment 1 (2026-12-07, after the primary result and an outside review, before any of this was computed)

Sensitivity of the primary result; descriptive, it does not change the primary reading above.
`scripts/landmark_mast_eq_sensitivity.py`.

- **Intervals on the grouped splits.** For each band and seed, the Brier gain of M+S+E over M+S and of M+S over M
  with a 95% interval from 1,000 resamples of repeat-programme clusters of the test set (`audit.cluster_gain` with the
  cluster as the unit).
- **Size.** The same gains as a share of the M+S Brier (relative gain), and the Brier of a constant prediction at the
  training positive share, so the gain can be read against the baseline it improves on.
- **Resolution or reliability.** Murphy decomposition (10 equal-count bins) of M+S and M+S+E per band, pooled over the
  five seeds' test sets: does the gain come from resolution (ranking) or reliability (calibration)?
- **Rolling origin by campaign**, the steps of `scripts/landmark_mast_rolling.py` (fit M5, stop M6, test M7; fit
  M5-M6, stop M7, test M8; fit M5-M7, stop M8, test M9), per band, M+S+E over M+S and M+S over M, with 95%
  discharge-bootstrap intervals (1,000).
- **Reading (fixed now).** Grouped splits: a band whose five intervals all exclude zero is "values add beyond machine
  and schedule, with intervals"; otherwise "positive in all seeds, not resolved by intervals in every seed". Rolling
  origin: a band whose gain is positive at all three steps with intervals excluding zero is "values add forward in
  time at that band"; any step with a negative gain, or mixed signs, is "not shown to transfer to later campaigns"
  (the horizon map's own rolling-origin results did not transfer either, NOTES.md 2026-11-29). No claim about later
  campaigns is made otherwise.
- Not claimed: independence from the twin divergence map (both use the same lost discharges), a warning time or
  real-time availability.
