# Landmark comparison on MAST lost discharges: do the diagnostics add next-100 ms risk beyond what the machine knows? (protocol)

Written 2026-11-28, before any statistic of this study was computed. The git commit that adds this file is its
timestamp. It applies the landmark primary validated on planted shortcuts (docs/preregistration_landmark_v3.md,
PASSED) to MAST. Changes after the first result go at the bottom.

## What this is

Conditional on a discharge being lost (a recorded disruption, or a candidate: a detected current quench in the
flat-top with flux available and no operator note), at each 20 ms window ending every 5 ms, is the current quench
10-100 ms ahead? MAST level-2 data are on a common time grid for every discharge, so the recording-schedule shortcut of
the public multi-machine files does not apply; the clock and the programme still can. The question: what do the
diagnostics add over a model that knows only elapsed time, the programmed current and the solenoid current? It
complements the twin test (a different estimand on the same archive); it is retrospective and says nothing about
deployment.

## Data and labels (fixed now)

The v3 window table with the corrected saddle-array features (`scripts/saddle_correction.load_tables`, all gates
passed), labelled with `src/dataset.labelled_windows`. Lost discharges: `disrupted` or `candidate`, with a finite
detected current quench T = `t_quench`. For each window ending at t: positive if 10 ms < T - t <= 100 ms; negative if
T - t > 100 ms; left out if T - t <= 10 ms (too late) or t >= T. Non-lost discharges are not used.

## Models (same learner for all: histogram gradient boosting, 200 iterations, learning rate 0.1, early stopping on
## 10% of the training discharges held out by discharge, keeping the iteration with the lowest held-out log loss)

- C: elapsed time since plasma start (`t_since_start`).
- P: programmed-current features and elapsed time (the twin paper's programme-and-time inputs).
- M: machine-side inputs (programmed current, solenoid current, elapsed time).
- F: every input of the corrected full model (133 columns).

## Splits

The twin paper's random splits by discharge, seeds 1 to 20 (`src/dataset.random_split`; training and test parts;
validation discharges unused), and its chronological split (M5-M7 train, M8-M9 test) as a secondary.

## Primary

Brier gain of F over M, G = mean over held-out decisions of (p_M - Y)^2 - (p_F - Y)^2 (equal weight per decision),
averaged over the 20 random splits with the corrected range over splits (Nadeau-Bengio, `src/stats.corrected_interval`).
Reading: range above 0: the diagnostics improve next-100 ms risk among lost discharges beyond the machine-side inputs.
Otherwise: no improvement shown (not shown absent).

## Secondary and reported with it

Gains of M over P, P over C and F over C (same construction); pooled decision AUC and absolute Brier loss of each
model and of a constant at the training positive share; counts (discharges, decisions, positives, too-late); the
chronological split's gains with a 95% interval from 1,000 resamples of test discharges; the primary separately for
recorded disruptions and for candidates.
Power reference: the synthetic study (NOTES.md 2026-11-23).

## Changes after the first result

### Result (2026-11-29)

Primary: G (F over M) +0.0114 (+0.0097 to +0.0130 over 20 splits): improves. Chronological split (secondary):
-0.0067 (-0.0112 to -0.0018). Full output in NOTES.md 2026-11-29.

### Amendment 1 (2026-11-29, after the result; specified before any of it is computed)

The chronological gain was negative while the random-split gain was positive. Chosen after seeing both, and stated as
such: **for any claim about later campaigns, the primary is a rolling-origin evaluation by campaign**; the registered
random-split result stays as registered and is reported as the within-campaign estimate.

(1) Rolling origin (`scripts/landmark_mast_rolling.py`). Steps: train M5-M6, test M7; train M5-M7, test M8; train
M5-M8, test M9. In each step the last training campaign is the validation block for early stopping (the learner is
fitted on the earlier training campaigns, the iteration with the lowest log loss on the validation block is kept), and
the test campaign is scored once. Arms: M; F; F_ns = F without the saddle-array (lm) columns. Primary: F - M Brier
gain per step, 95% interval from 1,000 resamples of test discharges; no pooled interval across steps. Decision rules,
fixed now: (a) F - M negative at the later steps with F_ns - M equally negative: drift or campaign-specific input
behaviour, not the saddle correction; (b) negative only where the saddle period (24782-30473) straddles training and
test, with F_ns recovering: the saddle correction; (c) mixed signs or positive in some steps: the M8-M9 result is not
general, and no claim about campaigns is made; (d) negative in every step, F_ns also negative, while the random-split
gain is positive: consistent with near-repeat leakage in random splits, checked by (3).
(2) Descriptive, no decision: for the registered chronological split refitted with the registered settings and for
each rolling step, the positive share and constant Brier per period, pooled AUC and calibration intercept and slope
of F and M, F - M by label type (recorded, candidate) and by test campaign, counts of recorded and candidate
discharges per campaign, and each campaign's shot range against the saddle period.
(3) Random splits grouped by repeat-programme cluster (connected components of the twin-pair graph; unpaired
discharges are their own group), 75% of groups train and 25% test, seeds 1-5, same learner and early stopping as the
registered run: F - M per seed, descriptive.

Amendment 1 result (2026-11-29): rolling F over M +0.0040 (M7), -0.0036 (M8), -0.0047 (M9); F_ns over M +0.0076,
-0.0004, -0.0016. Mixed signs: rule (c), no general campaign claim; the negative steps coincide with the saddle period
straddling training and test and largely disappear without the saddle columns (rule (b) pattern, confounded with
campaign). Grouped random splits +0.0069 to +0.0114: rule (d) not supported. Details in NOTES.md 2026-11-29.

### Amendment 2 (2026-11-29, after amendment 1's result; specified before computing; descriptive, no new model)

The rolling and chronological fits are rerun with their decision-level predictions saved (same code, data and seeds;
deterministic), and from the saved predictions (`scripts/landmark_mast_checks.py`): (1) paired record bootstrap of
F_ns - F per rolling step (1,000 resamples); (2) Murphy decomposition of the Brier loss (reliability, resolution,
uncertainty; ten equal-count bins of the prediction) per arm on the chronological split and per rolling step;
(3) recorded and candidate counts (discharges, decisions) by campaign, and F - M with a record-bootstrap interval for
each stratum at each step; (4) the training and stopping blocks of each fit, stated. Label table (no model): for every
lost discharge, from the programmed current only: peak = maximum of |programmed current|; ramp-down onset = first time
after the programme first reaches 90% of its peak at which it falls below 95% of its peak; tabulated by campaign and
label type: discharges, share recorded, share of detected current quenches at or after the ramp-down onset, share
without a usable programme. Reading, fixed now: candidate share at or after onset rising in M8-M9 above both M5-M7
candidates and M8-M9 recorded -> more terminations in the candidate label; candidate distribution unchanged but the
recorded share falling in M8-M9 -> logging practice; neither -> label type is not the explanation.
Correction to amendment 2, same day, before anything was computed: as written, "after the programme first reaches
90% of its peak" lets a programme still rising between 90% and 95% count as falling. The onset is instead the first
time, after the programme first reaches 95% of its peak, at which it falls below 95% of its peak (found by the unit
test on a synthetic programme).

Amendment 2 result (2026-11-30): F_ns over F positive at every step (about +0.003); F has higher resolution and worse
reliability than M at every step, so the negative transport gains are calibration, not ranking; recorded stratum
positive and candidate stratum negative into M8-M9 with intervals; label table supports neither label explanation.
Details in NOTES.md 2026-11-30.

### Amendment 3 (2026-12-01; specified before computing): is the later-campaign loss recoverable by recalibration?

Same rolling steps, arms M and F, same fits (deterministic rerun), with the stopping-block predictions kept.
Recalibration: a two-parameter logistic map p -> sigmoid(a + b logit p), fitted per arm.
- (A) No new-campaign data: the map is fitted on the stopping block and applied to the test campaign.
- (B) Early data of the new campaign: the first 20% of the test campaign's discharges by shot number fit the map;
  every comparison is then made on the remaining 80% (uncalibrated arms reported on the same 80% for reference).
Reported per step: F over M before and after (A) and (B), with 1,000-resample record-bootstrap intervals, and the
Murphy terms after recalibration. Reading, fixed now: if after (B) F over M is positive with its interval above 0 in
both M8 and M9, the later-campaign loss is recoverable with recalibration on early discharges of the new campaign; if
after (A), recoverable without new-campaign data; otherwise recoverability is not shown. A recalibration is monotone
and leaves ranking unchanged, so any recovery is a calibration effect by construction.

Amendment 3 result (2026-12-07): recoverability not shown (neither (A) nor (B) gives F over M above 0 in both M8 and
M9); (A) brings F to parity with M in M8 and M9; (B) worsens M8. Details in NOTES.md 2026-12-07.
