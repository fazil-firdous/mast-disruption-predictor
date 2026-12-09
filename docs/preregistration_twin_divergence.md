# Calibrated twin divergence map: how early does a lost MAST discharge depart from its kept repeat? (protocol)

Written 2026-12-07, before any statistic of this study was computed on MAST data. The git commit that adds this file
is its timestamp. Changes after the first result go at the bottom with their date.

## Why

The exploratory twin differences (`scripts/twin_differences.py`; Paper 2, supplement S2) described, per signal and
lead, how often a lost discharge L is further from its nearest kept same-programme repeat K1 than two kept repeats (K1,
K2) are from each other, and stated that no calibrated null was claimed. This study is the calibrated version: a
model-free map of when each measured signal of a lost discharge departs from its kept repeat, with family-wise error
control over signals and leads, a placebo on kept-kept repeats, a far-lead matching check, and a synthetic validation
of the departure estimator run before any MAST statistic. Precursor onset times and superposed-epoch analyses are
classical in disruption studies; what is new here is the programme-matched design with a placebo calibration, not the
idea of an earliest departure time.

## Data (fixed now)

- Triplets L, K1, K2 of `scripts/twin_differences.py` (RESULTS_DIR/twin_differences/triplets.csv): L lost in the
  flat-top; K1 and K2 the two nearest earlier kept discharges of the same campaign with a matching recorded current
  programme (K1 nearer, so later in shot order than K2).
- Values: the 20 ms window means of the 19 signals of that script, from the window table with the documented
  saddle-sign correction (`scripts/saddle_correction.py`, `load_tables`). Windows of the three discharges on their
  common time bins (`twin_differences.series`), at or after L's flat-top start and before L's loss time T.
- Case difference L - K1; placebo difference K1 - K2 (the later minus the earlier kept repeat, the same order rule as
  the case), both at the same absolute time, the alignment of the twin test.
- Leads: the main family uses h = 10, 20, ..., 300 ms; the far family h = 500, 750, 1000 ms. At lead h a triplet
  contributes its common bin with T - t in [h, h + 5 ms), if there is one.
- Unit: programme cluster, the connected components of the graph joining L, K1 and K2 of every triplet. A cell's
  cluster value is the mean of its triplets' differences in that cluster.

## Statistic

For signal s and lead h, with cluster values d_c over the n clusters that have one:
T(s, h) = sqrt(n) median(d_c) / (1.4826 median|d_c|); undefined with fewer than 30 clusters.

## Null and multiplicity

- Sign flips of whole clusters, the same flip applied to every cell (2,000 draws, seed 42): under no difference the
  case and its twin are exchangeable at matched time.
- Westfall-Young max-T: a cell is significant if |T| exceeds the 95th percentile of the per-draw maximum |T| over its
  family (main: 19 signals x 30 leads; far: 19 x 3). This controls the family-wise error rate at 5% under the
  sign-flip null.
- The sign-flip null can be miscalibrated because the case is always the later shot and is chosen by its outcome.
  The placebo (K1 - K2) shows what the same procedure finds when nothing is lost; it is computed identically.

## Departure lead

For each signal, the departure lead is the largest h such that every main-family lead from 10 ms to h is significant
with the same sign (a persistent run anchored at the loss); none if 10 ms is not significant. Interval: 400 cluster
bootstrap resamples, each thresholded at the critical value of the original max-T null, 2.5-97.5 percentiles.

## Reading (fixed now)

- A signal departs before the loss by h if its departure lead is h, its far family has no significant cell, and its
  placebo departure lead is none. Then L differs from its kept repeat in that signal from h onward, beyond what two
  kept repeats show.
- If the far family has a significant cell for a signal, the matching is not good enough for that signal and its
  departure is not interpreted as a loss precursor.
- If the placebo departs for a signal, the case departure for that signal is reported but not interpreted.
- The programmed current (ref) is a matching check: a departure there means the twins are not matched on what they
  were matched on, and every departure is then read with that caveat.
- Not claimed: a warning time, a cause, real-time availability, or that a model would use the signal.

## Synthetic validation (run first, on its own seeds)

`scripts/twin_divergence.py --synthetic`: clusters of triplets on a 5 ms grid, each signal a shared programme
trajectory plus a smooth shot-level noise process; families, 20 runs each on fixed seeds:
- N: no difference;
- P: one signal in L carries a precursor growing linearly from zero at an onset 120 ms before T;
- D: one signal drifts with shot order (each later shot higher by a fixed step), no precursor;
- PD: P and D on different signals.

Pass rules: N, no signal departs in at least 18 of 20 runs; P, the precursor signal departs in at least 18 of 20 runs
and its departure lead is never above the true onset plus 10 ms (no early bias beyond one step), and no other signal
departs in at least 18 of 20 runs; D, the drifting signal is flagged by the far family or the placebo in at least 18
of 20 runs; PD, both of the above. The bias of the departure lead (estimated minus true onset) is reported. If a rule
fails, the failure is recorded, the generator or estimator is changed and documented here, and the validation is run
again on new seeds before any MAST run.

## Secondary (reported, not read as confirmatory)

The same map per campaign (M5-M9) on that campaign's triplets; the sign test (share of clusters with d_c > 0) at each
cell; the map with the original (uncorrected) saddle feature.

## Changes after the first result

### Amendment 1 (2026-12-07, after an outside review of the design and the synthetic validation; before any MAST statistic)

The synthetic validation had passed (all four families, 20/20; departure late by 20-40 ms, never early). A first MAST
run was started and stopped during its synthetic stage, before any MAST statistic was computed. Changes:

- **Far family on a fixed cohort.** The far family uses only triplets whose common bins cover all of 500, 750 and
  1000 ms, so a cohort that changes with lead cannot create a far-lead difference. It remains its own max-T family;
  any significant far cell marks that signal as below. The number of clusters per cell is reported.
- **Wording, fixed now.** A signal that departs and passes the far and placebo checks: "first detectable departure h
  ms". A signal that departs but is flagged by the far family or the placebo: "departure not attributable to the loss"
  (with which check flagged it); it stays in the table and figure with a distinct marker and is not used for any
  horizon claim. A signal without departure: "no departure shown".
- **What the departure lead is.** It is a first detectable departure, a conservative lower bound on how early the
  difference is detectable, not an onset estimate. The validation bias is reported and never subtracted.
- **Cluster summary and weighting.** A cluster's value at a cell is the unweighted mean of its triplets' differences
  there; every cluster with a value counts once in the median, whatever its size.
- **Bias grid (descriptive, synthetic).** `--bias-grid`: onset 60/120/240 ms x amplitude 0.5/1/2 x shape (linear ramp,
  step) x noise persistence 0.90/0.95, five runs each; the bias range is reported, no pass rule. If it is not within
  about 20-40 ms, the departure lead is described as a detectability limit only.
- **Secondary, EFIT signals.** The map for q95, li, beta_N, elongation and axis height restricted to cells where both
  shots of the difference had a converged level-1 reconstruction available in the 20 ms window (level-1 times of the
  source audit), to separate reconstruction schedule from values. Not confirmatory.

### Amendment 2 (2026-12-07, after a second outside review; before any MAST statistic)

- **Placebo times.** Already as required: each placebo pair (K1 - K2) is evaluated on the common bins of its own
  triplet, at the real lost shot's loss time, so placebo and case share absolute times, lead grid and cluster. By the
  twin construction the lost shot is always the later shot of its pair, as K1 is of the placebo pair, so the placebo's
  order rule matches the case exactly and an order-stratified split does not exist here. The shot-number gaps L - K1
  and K1 - K2 are reported.
- **Two synthetic families added to the validation** (same seeds, same 20 runs, pass rule as before):
  L, a late-time order drift on one signal (each later shot higher by the drift step, ramping in only after 0.25 s of
  absolute time; loss times 0.35-0.80 s), with no precursor: pass if that signal is flagged by the far family or the
  placebo in at least 18 of 20 runs and no other signal departs in at least 18 of 20;
  S, skewed bursts with zero median (exp(N(0,1)) - 1 per sample, scaled 0, 0.5, 1 for K2, K1, L) on two signals, with
  no precursor: pass if no signal has a "first detectable departure" in at least 18 of 20 runs; the raw case
  departures on the bursty signals, before the checks, are reported as the calibration of the flip null under skew.
- **No transform.** Signals are differenced as stored (several can be negative or near zero); no log transform.
- **Reading under skew.** A departure means the cluster summaries of L - K1 are not centred at zero at that lead; with
  bursty signals this can come from a change in shape (burst frequency) as well as in level. The paper says so.
- **Zero scale.** A cell whose median |d_c| is zero is not evaluable (no T, never in the maximum).
- **Sensitivity: block flips.** The max-T threshold recomputed with blocks of ten consecutive clusters (ordered by
  their earliest shot) flipped together; departures at that threshold reported. Not confirmatory.
- **Counts.** Clusters per signal x lead saved for case and placebo.
- **Bias grid:** 20 runs per condition instead of five.
- **EFIT secondary:** the share of triplets with a reconstruction in the window for L, K1 and K2 at 10, 100, 200 and
  300 ms, and the same map on a fixed cohort of triplets with both-reconstructed cells at every main lead.
- **Far family scope.** On its fixed cohort of long shots it tests early absolute times in long, late-loss shots only;
  it does not test late-time drift in the rest of the cohort (that is the placebo's job). The paper says so.

### Amendment 3 (2026-12-07, after a third outside review; before any MAST statistic; a MAST run started after amendment 2 was stopped in its synthetic stage)

- **Order.** By the twin construction (K1 and K2 are searched among earlier shots only) no lost shot has a later kept
  twin, so a reversed-order stratum does not exist; the placebo carries the whole check for order drift. Reported:
  the shot-number gap distributions of L - K1 and K1 - K2; the placebo's departures at the case family's critical
  value (signals departing out of 19, with a Clopper-Pearson interval; significant cells out of evaluable cells; the
  number of placebo triplets and clusters). Secondary: the map on gap-matched triplets (each gap within a factor of
  two of the other).
- **What a departure means.** The test rejects a null that is symmetric about zero; a rejection can come from a change
  in shape (for example burst frequency) as well as in level. The paper defines it so.
- **Skewed signals (decision rule, fixed now).** For each signal, the skewness of its placebo cluster values over the
  main leads, each lead standardised by its MAD. If |skewness| > 1, a departure is interpreted only if the exact
  two-sided sign test on the cluster values (5%, per cell) agrees in direction at every lead of the run; otherwise it
  is "departure not attributable to the loss (skewed signal; sign test does not agree)".
- **Validation of the decision rule, not the raw test.** Counts now use the final classification ("interpreted" =
  first detectable departure after the far, placebo and skew checks). Precursor-free families (N, D, L, S): at most 2
  of 20 runs with an interpreted departure on any signal other than the planted drift, and the planted drift flagged
  in at least 18 of 20 (D, L). Precursor families (P, PD): the precursor interpreted in at least 18 of 20, never more
  than 10 ms earlier than its onset. New family SP (bursts as in S plus the precursor on a bursty signal):
  descriptive, the raw and interpreted detection rates are reported as the power cost of skew; its other signals
  follow the precursor-free rule.
- **Zero scale.** The number of cells removed per signal is reported.

### Amendment 4 (2026-12-07, after a fourth outside review of the validation and the draft introduction; before any MAST statistic was seen; reporting only, no rule changed)

- **SP result kept as found.** In the validation a precursor on a bursty signal was detected by the raw test in 20 of
  20 runs and interpreted in 6 of 20. The skew rule is not changed after seeing this; the paper reports it as a
  limitation.
- **Low-power label.** Every signal whose placebo skewness exceeds 1 in absolute value carries the label "low power
  (skewed)" in the table and figure, whatever its verdict. For those signals the absence of an interpreted departure
  is uninformative and is not read as evidence of absence. The label is a function of the saved `placebo_skew`
  column, so for a run already in progress it is added from the saved table without recomputing anything.
- **Sign convention for the bias.** Bias = estimated departure lead minus planted onset; -30 ms means the estimated
  lead is shorter (later, closer to the loss) than the planted onset by about 30 ms. "Never early" means: in the
  synthetic validation an interpreted departure was never earlier than the planted onset by more than 10 ms, for the
  shapes tested (linear ramp; in the bias grid also a step).

### Amendment 5 (2026-12-07, after a fifth outside review of the draft introduction; before any MAST statistic was seen; reporting only)

- **Population table** (`scripts/twin_population.py`, descriptive): the 4,794 discharges lost in the flat-top
  (recorded or candidate; 4,676 in M5-M9 and 118 with campaign unknown, which is why the landmark and horizon studies
  report 4,676) split into those with two earlier kept repeats (the map's triplets), one only, and none; per group the
  count, campaign shares, recorded share, loss time and programmed-current peak (quartiles); for the triplets the
  shot-gap distributions L - K1 and K1 - K2 and the share within a factor of two. The paper states that the map uses
  the triplets only and gives this table in the supplement.
- **Skew label on every verdict.** The "low power (skewed)" label of amendment 4 applies to the signal in every
  table where it appears (main map, far family, placebo, secondaries), not only to the primary verdict.
- **Far check scope, restated for the paper.** The far family is run on the triplets long enough to cover 500, 750
  and 1000 ms before the loss, which in many of them are early absolute times; late-time drift is the placebo's check.

### Amendment 6 (2026-12-07, after a sixth outside review of the draft introduction; before any MAST statistic was seen)

- **Matching rule, stated for the paper.** A kept repeat is an earlier discharge of the same campaign, not lost,
  whose programmed current differs from L's by less than 10% of the larger peak (RMS over their common time up to the
  earlier loss, on a 1 ms grid, at least 50 ms of overlap) and whose peak is within 10% (`scripts/twin_check.py`).
  The look-back of 30 shots was fixed in the twin test's protocol (docs/preregistration_v3.md) before any twin score
  was computed. (Wording corrected the same day, before any MAST statistic: an earlier version added an unsupported
  reason for the value 30.)
- **Sensitivity to the look-back** (`scripts/twin_divergence_reach.py`, not confirmatory): the same map with the
  look-back at 15 and 60 shots. The search is nearest first, so one search at 60 gives all three windows (a triplet
  is in window w if L - K2 <= w); window 30 must reproduce the primary triplets, and the check is reported. Readings
  and labels as in the primary map; a signal whose verdict changes between windows is reported as window-dependent.
- **Order of commits.** The paper's data statement lists the commits of this protocol and amendments 1-6 with their
  dates, and the commit of the first MAST run, so the order can be checked.
- **Label definitions.** The definitions of recorded and candidate discharges are restated in the paper's
  supplement, so the paper does not depend on the label paper's outcome.

### Amendment 7 (2026-12-07, after a seventh outside review; before any MAST statistic was seen; outputs and a label only, no change to the decision rule)

- **Interval of the programme match.** The RMS of the matching rule is computed over the whole common time of the
  two programmes, from the later first sample (not before t = 0) to the earlier loss time (`twin_check.compare`), so
  it covers every main and far lead at which both programmes exist. The thresholds (RMS under 10% of the larger
  peak, peaks within 10%) were fixed in the twin test's protocol (docs/preregistration_v3.md, `twin_check.py` at
  61737cb) before any twin score was computed; amendment 6 only restates them.
- **Programme mismatch per cell.** For each triplet and lead bin, the relative mismatch of the programmed current
  |ref_L - ref_K1| / max(peak ref_L, peak ref_K1) (window means on the triplet's common bins; peaks over those bins),
  and the same for K1 - K2. Reported per lead (main and far): the share of triplets above 0.10, case and placebo.
  Secondary map: only cells where both the case and the placebo mismatch are at most 0.10 ("cell-matched"); not
  confirmatory.
- **What is not matched, and balance.** The triplets are matched on the programmed plasma current, the campaign and
  the shot order only. Not matched: toroidal field coil current, shape coil currents (P2, P4, P5), requested density,
  requested height, gas valve requests, beam power. Balance table (`scripts/twin_balance.py`, descriptive): for case
  pairs (L, K1) and placebo pairs (K1, K2), both up to L's loss, per variable: the share of pairs where both shots
  have it, the median relative RMS difference and the shares under 1% and 10% (as in `programme_signals.py`), and the
  standardised difference of the per-shot mean over the common time (mean of the pair differences over the standard
  deviation of the per-shot means). Beam power from the 20 ms window means. A case-placebo contrast in balance is
  reported, not corrected.
- **Window sensitivity, reading.** Report the clusters at each window and the departure lead with its cluster-bootstrap
  interval (400 resamples) at each window. A signal is "window-dependent" only if it departs at two windows and the
  lead at window 15 or 60 lies outside the window-30 interval. A departure present at one window and absent at
  another is reported with both cluster counts as "not shown at window w", not as window-dependence (the windows are
  nested cohorts, so power differs).
- **Paper wording.** "Matched on the programmed plasma current"; the unmatched variables are listed, with the
  balance table.

### Amendment 8 (2026-12-07, after an eighth outside review; before any MAST statistic was seen; the MAST run started after amendment 3 may already be computing, but none of its output had been looked at)

- **Primary and secondaries (reading rule, fixed now).** Only the primary map (window 30, all cells) can produce an
  interpreted departure ("first detectable departure h ms"). A secondary can only qualify it, never create one: an
  interpreted departure is "robust" if the same signal also departs with the same sign in both the cell-matched map
  (amendment 7) and the gap-matched map (amendment 3), "not robust" if it does not depart with that sign in either
  of them, and "robustness not evaluable" if a secondary has too few clusters at the leads of the run. No secondary
  upgrades a signal that is not interpreted in the primary map, and no family-wise control is claimed across maps.
  Windows 15 and 60, per-campaign and EFIT maps are reported with their own readings (amendments 1, 6, 7) and do not
  change the primary classification.
- **Placebo first, for every map.** For each map (primary and every secondary): the placebo's signals departing at
  that map's case critical value, out of 19, with a Clopper-Pearson interval, and significant cells out of evaluable
  cells. Reported before the map. A signal whose placebo departs is not interpreted in that map (as before).
- **Gap split (descriptive).** The map on triplets with both gaps at most 2 shots against the rest; departure leads
  with bootstrap intervals, cluster counts. It shows whether a departure depends on distance in shot order; it does
  not change the classification.
- **Population wording.** The three groups are described as "similar on these variables", not "representative";
  loss-time quartiles by group and a rank-sum comparison (map group against the rest) are reported, with the note
  that matching over a long common time can favour programmes with later losses. With median gaps of 2 shots most
  triplets are adjacent or near-adjacent shots, which limits shot-order drift; stated as such.
- **Matching interval, one statement for the paper.** The programme RMS runs over the whole common time of the two
  programmes up to the earlier loss time (normally L's, since kept shots end without a loss); 50 ms is only the
  minimum common time required. Both K1 and K2 are matched to L this way, and the placebo K1 - K2 is evaluated on
  L's loss time.
- **Record of the run.** The results entry lists the commit of the first MAST run, the seeds, and the SHA-256 of
  every output file, and keeps the cluster-level differences.
- **A null result is a result.** On signals without the "low power (skewed)" label a map without interpreted
  departures is informative (the precursor family was interpreted in 20 of 20 validation runs); on labelled
  signals it is not (6 of 20). The results section is written so that either outcome reads correctly.

### Amendment 9 (2026-12-07, after a ninth outside review and after the balance table of amendment 7 was seen; before any statistic of the map was seen)

- **"Robust", in numbers.** A secondary map supports a primary departure at lead h if, under the secondary's own
  max-T, its case cell at lead h rejects with the same sign; the secondary's own first detectable lead is reported
  beside it. A secondary is "not evaluable" for that signal if it has fewer than 30 clusters (MIN_CLUSTERS) at any
  main lead from 10 ms to h. Robust = supported in both the cell-matched and the gap-matched maps; not robust = not
  supported in at least one with enough clusters; otherwise robustness not evaluable.
- **Run record.** The MAST stage now prints and keeps its start time (UTC) and the code commit as the first line of
  its output (`run_stamp`). The run on the server was started at the code of amendment 3 and pulls happened while its
  synthetic stage ran; its MAST stage reads the code on disk when it starts, and the stamp records which commit that
  was. The data statement states it.
- **Looking at outputs.** The readings are applied by the scripts (`twin_divergence.py` writes the classification,
  `twin_robustness.py` the robustness and the placebo rates). The raw cell tables (t, n, cluster values) are opened
  only after both classification tables exist; anything opened earlier (for example to debug) is noted with the
  reason in the results entry. Reporting order: placebo false-departure rates for every map (signals out of 19,
  Clopper-Pearson interval, cells), then the primary map, then the secondaries and the gap split.
- **Beam power (decision fixed after seeing the balance table, before any map statistic).** Over the common time up
  to L's loss, lost discharges had higher mean beam power than their kept repeat (standardised difference +0.32 for
  L - K1 against +0.06 for K1 - K2; 2,973 and 2,938 pairs). Beam power is an unmatched input. A departure of pnbi is
  therefore reported as "departure in an unmatched input with a pre-existing imbalance" and is not interpreted as a
  departure attributable to the loss, whatever its checks; the other balance results are reported as found.

### Amendment 10 (2026-12-07, after a tenth outside review; before any statistic of the map was seen)

- **Beam-matched secondary.** Triplets whose beam power (20 ms window means on the triplet's common bins up to L's
  loss) differs by an RMS of at most 10% of the larger peak between L and K1 and between K1 and K2, the rule used
  for the programmed current; two shots without beam power count as matched. Reported: triplets and clusters, the
  standardised differences of beam power for L - K1 and K1 - K2 after the restriction, the placebo rate, and the
  map. It enters the robustness rule as a third secondary: robust = supported (amendment 9) in the cell-matched,
  gap-matched and beam-matched maps; not robust = not supported in at least one with enough clusters; otherwise
  robustness not evaluable. The primary map and the beam-matched map answer different questions (beam power can be
  part of the path to the loss); neither is called the true one.
- **Label for unmatched inputs, by a fixed rule.** Unmatched inputs among the map's signals: beam power (pnbi) and
  solenoid current (sol). An unmatched input whose L - K1 standardised difference exceeds 0.10 in absolute value
  carries the label "unmatched input imbalanced over the whole common time"; its departure is not interpreted as
  attributable to the loss. The K1 - K2 value is reported beside it. The rule reads the balance table, so it applies
  to sol only if sol meets it. Wording replaces "pre-existing imbalance" of amendment 9.
- **Standardised difference, defined.** Mean of the paired differences of per-shot means over the pooled standard
  deviation of the per-shot means of both shots, with a 95% interval from 400 resamples of programme clusters. The
  balance table reports every variable it has: toroidal field and P2, P4, P5 coil currents, requested density and
  height, gas valve requests, beam power and solenoid current.
- **Run stamp.** The stamp adds whether the working tree was clean and the SHA-256 of the analysis scripts; the
  data statement shows that the loaded commit is at or after this amendment's code.
- **Paper wording.** "Matched on the programmed plasma current" replaces "the kept repeat of the same programme" and
  "programme-matched map" in the title, introduction and contributions.

### Amendment 11 (2026-12-07; reporting only, no change to any rule; the protocol is frozen after this, except for bug fixes, which will be labelled)

Written after the balance table was seen and while the MAST stage of the server run may have started, before any
statistic of the map was seen.
- **Beam-matched map.** If its L - K1 beam-power standardised difference after the restriction still exceeds 0.10 in
  absolute value, the map is labelled "imbalance not removed"; the robustness rule is unchanged. Its campaign mix and
  loss-time quartiles are reported beside the primary's ("similar on these variables" style).
- **Per-secondary support.** Each interpreted departure gets three columns (cell-matched, gap-matched,
  beam-matched: supported / not supported / not evaluable), each with the smallest cluster count over the leads of
  the run, so "not evaluable" and "not supported" can be told apart. A departure supported in the cell- and
  gap-matched maps but not the beam-matched one is described as "not robust to beam matching".
- **Label rule.** The label for unmatched inputs reads the point estimate of the balance table, not its interval;
  at this sample size a difference of 0.10 is detectable, so the label is expected to fire, by design. Solenoid
  current, if it meets the rule, gets the label only, not a matched secondary (it is driven by the current control
  and responds to the plasma, so matching on it would condition on a response).
- **Standardised difference.** Same definition as the values reported before (+0.32 and +0.06 were computed this
  way); the final intervals use 2,000 programme-cluster resamples.
- **Reproduction check.** The robustness script recomputes the primary map with the current code and compares, by
  SHA-256, the decision columns (departure lead, sign, far flag, placebo departure, placebo skewness, sign test)
  with the saved primary output; equality shows that amendments 7-10 did not change the primary decision path.
- **Paper.** The data statement gives the order with commits: balance table seen, amendments 7-11 written, then
  the map.

Bug fix to amendment 11 (2026-12-07, before any statistic of the map was seen): the reproduction check hashed rounded
floating-point values, which can differ in the last bit without any change in a decision. It now hashes only the
categorical decision columns (departure leads on the 10 ms grid, signs, far flag, sign-test flag) and compares the
placebo skewness with a stated tolerance of 1e-6; the seed (42) is the same. The MAST stage of the server run started
at commit 76377fc (amendment 9 code), so the check is informative.

## Deviations found after the first MAST result (2026-12-07; labelled, no rule changed)

- **Far-lead check not evaluable on MAST.** The far family (500, 750, 1000 ms on a fixed cohort, amendment 1) had 0
  triplets: MAST discharges are lost at a median 0.33 s, so no triplet has common flat-top bins 500 ms or more before
  the loss. Its critical value is undefined and no far cell exists; the output printed "far ok" for every signal,
  which is wrong wording (output bug, fixed: "far not evaluable"). The synthetic validation placed losses at
  0.35-0.80 s on a grid reaching 1,100 ms before the loss, so the far check worked there but not on MAST; this was
  not checked before the run. Consequence, fixed now: on MAST the check for shot-order drift rests on the placebo
  alone, and the paper says so. Reported as a post-hoc synthetic fact (labelled): how often the placebo alone flagged
  the drifting signal in families D, PD and L.
- **Post-hoc checks after the primary map was seen** (`scripts/twin_posthoc.py`; labelled, change no class, outside
  every stamp, reported as exploratory after the confirmatory results): (1) the flow from 3,211 triplets to the 3,165
  analysed, with the reason each one drops out and the campaign and loss time of the dropped ones; (2) the size of the
  null for the informative nulls only (no departure, no low-power label, non-zero scale): the median cluster difference
  the primary test rejects about 50% of the time, critical |T| x 1.4826 median|d_c| / sqrt(n clusters), and about 80%
  (critical |T| + 0.84 x 1.2533 in place of critical |T|), from the placebo scale and, to show how optimistic that is,
  from the case scale; beam power's whole-common-time imbalance in the same unit beside it; (3) a check of that
  formula on the synthetic precursor (family P, linear, onset 120 ms, amplitudes 0.5, 1, 2; 10 runs each): predicted
  and found leads agreed within 10 ms (medians 70/60, 90/90, 100/100 ms); (4) the plasma-current tracking-error map
  (own max-T; no claim across maps) and the plasma-current effect at 160 ms on all triplets against those whose
  programmed current matches within 1% for both pairs, as effect sizes with cluster-bootstrap intervals and cluster
  counts; (5) the effect size of each interpreted departure at its primary lead in the primary, gap-matched,
  beam-matched and near/far gap sets, to read a secondary's "no" as a smaller effect or as less power.
- **Bias of the first detectable departure, wording.** The MAST output header says "late by 20-40 ms in the
  validation"; that described the validation families only. The bias grid (amendment 1, 720 runs, 0 detected more than
  10 ms early) gives 10 ms late for a step and 10-115 ms (median by condition) for a linear ramp, later for slower and
  smaller ramps; the paper reports the grid. No decision depends on this wording.
- **A reporting class added after the map was seen: significant cells outside an anchored run.** The protocol defines
  departures only as anchored runs from 10 ms. The map had family-wise significant case cells outside such runs
  (solenoid current, beta_N, l_i, and single cells of plasma current and radiated power); the placebo had none. They
  are reported in a fixed separate line ("not departures under the protocol; not interpreted"), with a dashed outline
  in Figure 1. No class of any signal changes.
- **Second post-hoc set** (`scripts/twin_posthoc.py --beam-checks`, after the outside review of the first): rank
  correlations across clusters at 160 ms of the plasma-current tracking-error difference with the beam-power and
  solenoid-current differences; the plasma current outside the beam-matched set; beam-power quantiles and the share of
  clusters above the detectable size; case-side skewness beside the placebo's. Bias grid below amplitude 0.5
  (`--bias-low`). Exploratory; reported either way.
- **Placebo-rate denominator.** The outputs give the placebo rate as "0 of 19 signals (95% 0.00-0.18)". The
  programmed current has zero scale at every lead, so 18 signals (540 cells) are evaluable: the paper reports 0 of 18
  (95% 0.00-0.19). No decision depends on it.
- **Third post-hoc item** (`--ref-check`, after the outside review of the draft): the programmed-current difference
  per lead (mean and median with intervals), to show how much of the plasma-current difference the programme can
  carry; a 1% programme tolerance (about 7 kA) cannot exclude a residual of 0.9 kA.
- **Fourth post-hoc item** (`--beam-placebo`): the rank correlations of the second set computed for the placebo
  K1 - K2 beside the case at 10, 50, 100, 160 and 200 ms, so that the association of the plasma-current tracking
  error with beam power is read against kept pairs, as every other result here is.
- **Fifth post-hoc item** (`--zero-programme`, after the third): the plasma-current difference in clusters whose
  programmed-current difference is exactly zero at the lead, against the rest, case and placebo (median and mean with
  cluster-bootstrap intervals). The programme is fixed before the shot, so the split does not condition on the outcome.
- **Matching check not evaluable.** The programmed current, mapped as the matching check, has zero scale at every cell
  (most matched pairs have identical programmes), so the check could not run, like the far-lead check. The matching
  evidence on MAST is the per-cell mismatch table and the third and fifth post-hoc items.
- **Order of the map run and amendments 10-11 (recorded exactly).** The map run started at 13:42 UTC at commit
  76377fc, whose code holds amendments 1-9. Amendment 10 (c8e3fd0, code 7a2e034) and amendment 11 (ddfc718, code
  5b24ab9, bug fix eddc6f9) were committed while it ran, before its first map output was read at 14:46 UTC. They act
  on the secondary maps, the labels and the reporting, which were computed afterwards from the saved map; the
  reproduction check reran the map at the later commit and reproduced every categorical decision. The 2026-12-07
  NOTES entry's "amendments 1-11, frozen before the run" should read "frozen before any map output was read".
- **Sixth post-hoc item** (`--tail`, after the outside review of post hoc 3-5): means of the programmed residual,
  tracking error and measured plasma current for case and placebo with the paired case-minus-placebo difference
  (means are additive); the exact sign test on the plasma-current cells; plasma-current quantiles and the share beyond
  +-5 kA; post hoc 5 with a strict per-triplet zero definition; the tracking-error vs beam-power correlation by
  campaign and pooled within campaign. A tail-sensitive map is a natural follow-up and is not part of this protocol.
- **Run stamp content.** The stamp of the map run (code at 76377fc) holds the start time and commit only. The working
  tree status and script hashes were added to the stamp by amendment 10's code (7a2e034) and appear only in outputs
  of later runs. The primary-path difference between 76377fc and d08306c (the checkout of the robustness and
  reproduction chain, to be confirmed from its stamp) is in scripts/twin_divergence.py only (45 lines added, 14
  removed): the unmatched-input label read from the balance table, the far-check wording and the fuller stamp; the
  functions that compute cells, cluster values, T, the max-T null, the departure and its bootstrap are unchanged.
- **Seventh post-hoc item** (`--closeness`, after the outside review of post hoc 6 and Figure 1): for every map
  (primary, cell-, gap- and beam-matched), case and placebo, the largest |T|, its cell and the global p (share of
  sign-flip draws with a maximum at least as large); the exact sign test at every cell of the plasma-current run, as
  the skew rule would have applied had the label used the case; case against placebo tracking error within tertiles
  of the beam-power difference; shot gaps of the programme-zero set.
- **Evidence for the order of reading.** File times on the server: synthetic.txt 13:42:06, departures.csv and the T
  tables 13:49:23, mast.txt 14:18:34 UTC (7 Dec). At 76377fc the map run sends its output to the notification
  channel only after writing mast.txt, so no map output could be read before 14:18:34; amendment 11 (14:00) and its
  bug fix (14:08) precede it. robustness.txt was written at 15:18:38; main had no merge between d08306c (14:50) and
  the next on 8 Dec, so the robustness and reproduction chain ran on d08306c. No class changed between 76377fc and
  d08306c (beam power has no departure, so the label rule had nothing to act on).
- **Figure 1, revised after the outside review:** row labels with units, a larger low-power mark in both panels, and
  a caption that defines every mark and says that shading below the critical value is not significance.
- **Eighth post-hoc item** (`--referee`, after the outside review of post hoc 6; questions a referee is likely to
  ask): the shift function of the plasma-current cluster difference (case minus placebo quantiles, paired cluster
  bootstrap) and Kelly skewness per arm; the solenoid-current difference at the flat-top start and in its rate of
  change at 160 ms, with the kept shot's own level and slope; beam on/off states at 160 ms with the plasma-current
  difference per state; the lost and kept shots' own plasma-current change from 30 to 10 ms; the largest clusters
  with shot numbers and the lost shot's post-shot comment, to be read by eye. Descriptive; no class changes.
- **Figure 1** (`scripts/twin_figure.py`) draws the saved tables only; it computes no statistic.
- **Ninth post-hoc item** (`--summary-flags`; its rules were fixed and committed on 8 Dec before the output of
  post hoc 8 was read, after an outside review asked for them in advance). The median stays the effect size. The one
  extra summary is the 10% trimmed mean of the plasma-current cluster difference (case, placebo and case minus
  placebo, paired cluster bootstrap); it will be reported in the text only if the shift function of post hoc 8 shows a
  near-constant shift, otherwise in the supplement. Beam states at 160 ms at three thresholds (0.05, 0.1 and 0.2 MW).
  Sign convention for the pre-loss change: window ending 10 ms minus window ending 30 ms before L's loss, positive
  means the current rose towards the loss; reported for L, K1 and K2. Post-shot comment flags: experiment words
  (deliberate, intentional, vde, perturb, kick) and technical words (test, ramp, trip, fault, reported only); if at
  least 3 of the 20 largest clusters at 160 ms or at 10 ms carry an experiment word, the primary map is rerun without
  every experiment-flagged triplet, as a labelled sensitivity. Descriptive; no class changes.
- **Tenth post-hoc item** (`--kelly-beam`, after post hoc 7 and 8 and an outside review of the combined draft were
  read): Kelly skewness of the plasma-current cluster difference at 10, 50, 100, 160, 200 and 300 ms with the paired
  case-minus-placebo difference, and the case-minus-placebo difference in the sign-test share; among beam-discordant
  triplets, the share in which the later shot has the beam, case against placebo, at 0.05, 0.1 and 0.2 MW; the
  case-minus-placebo plasma-current median before and after reweighting the case to the placebo's beam-state mix,
  and per state; and the plasma-current levels (measured, programmed, highest, last window) of L, K1 and K2 for the
  largest clusters of post hoc 8. Prompted by post hoc 8: of the beam-discordant triplets at 160 ms, 327 of 381 in
  the case had the beam on in L only, against 298 of 482 in the placebo with it on in K1 only, and the "both on"
  medians were -121 A (case) and -8 A (placebo). Descriptive; no class changes.
- **Figure S1** (`--shift-figure`): the shift function of post hoc 8 drawn at 10, 50, 100, 160 and 200 ms (quantiles
  evenly spaced; each panel has its own scale), with the values saved to shift_function.csv. Draws only.
- **Reading rules for post hoc 10, fixed before its output was read** (after the outside review of v10; reporting
  only). (1) The beam-standardised case-minus-placebo median at 160 ms is called "not detectable once the beam-state
  mix is made equal" only if its 95% interval includes zero and its point estimate is under half of the plain
  case-minus-placebo median of the same analysis; the interval's width is reported beside it. Otherwise it is
  reported as "present after reweighting". In either case the text will not say that the beam mix accounts for the
  difference: beam state at 160 ms may be an outcome as well as a choice. (2) The shift function at 160 ms was read
  as not near-constant (outside review): differences from +0.6 to +4.5 kA, a factor of about seven, with two of
  seven pointwise intervals excluding zero. The criterion, stated after the function was seen: near-constant would
  need every pointwise interval from the 10th to the 90th percentile to exclude zero and the point differences there
  to lie within a factor of two. The 10% trimmed mean therefore goes to the supplement, not the text.
- **Eleventh post-hoc item, the last** (`--final-checks`, after the outside review of post hoc 7-8 and v10): a
  data-quality sensitivity with its rule fixed before use (drop cells where K1 or K2 ran below 80% of its own
  programmed current at the lead; the kept shots only) and a rerun of the primary map; which of L, K1 and K2 carries
  the largest |measured - programmed| in the largest clusters; the case-placebo correlation across triplets; the
  beam-discordant share by lead, at the first common window and by campaign; trips (beam earlier in the flat-top in
  the shot without it); the neutron rate as a manipulation check; four beam-state tables of the plasma current, the
  solenoid rate and beta_N; the effective sample size of post hoc 10's reweighting. After this the analyses of the
  map are frozen; the frozen replication plan on the one-repeat sample is docs/preregistration_one_repeat_replication.md.
- **Replication plan, amendment 1** (after an outside review of the frozen plan, before its run): see
  docs/preregistration_one_repeat_replication.md.
- **Post hoc 9 and 10 did not run when first queued** (8 Dec): the server commands that queued them began with
  `git log` in a background job, whose pager stopped the job; the stopped jobs ended when the session closed, and no
  log or output of either exists. Their rules (post hoc 9 at 12:18 UTC, the reading rule of post hoc 10 at 13:03
  UTC) were committed before any output of them existed. They are rerun unchanged; post hoc 11 and the replication
  ran first.
- **Timing of post hoc 9, corrected.** Post hoc 8's output reached the notification channel at about 12:15 UTC; post
  hoc 9's rules were committed at 12:18 UTC. The rules had been drafted before that output was available to the
  drafting, but the commit followed its arrival by three minutes, so they are labelled "drafted before, committed
  just after post hoc 8's output arrived".
- **Disclosures for the rerun of post hoc 9 and 10.** Post hoc 11 was read before post hoc 10 ran, and its four-cell
  medians largely anticipate the reweighting; the committed reading rule still decides the wording, but the reading
  is no longer independent of that information. The comment-flag rule's outcome was already visible in post hoc 8
  (no experiment word among the largest clusters), so its rerun is a formal confirmation, not a test. Background jobs
  on the server now start without a pager and write to a log.
- **Twelfth post-hoc item, the last** (`--last-diagnostics`, after the outside review of post hoc 11; no new rule):
  Kelly skewness by lead and the shift function on the set of post hoc 11's data-quality rule, next to the full set;
  for the removed cells, which kept shot was low, its last window against L's loss time and its ending group; the
  plasma-current median at 160 ms by campaign, case and placebo. The map's analyses are frozen after this.

- **After post hoc 12 (the map's analyses frozen)**, two items requested by the outside review of post hoc 10-12,
  neither of which is an analysis of the map's outcomes: (1) `twin_posthoc.py --ramp-share`, descriptive of the
  design only (no difference of any outcome computed): at 10, 100, 160 and 200 ms, the time since L's flat-top
  start (programmed current first at 90% of its peak), the share of cells where K1 or K2 is still before its own
  flat-top start, and the share where the programmes of L and K1 (K1 and K2) differ by more than 5% and 10% at that
  instant; (2) the replication post hoc, recorded in docs/preregistration_one_repeat_replication.md.
- **Post hoc 12 addendum, the last item** (`--addendum-12`; requested by the outside review of post hoc 12; written
  down here before it ran; changes no class): (a) the paired case-minus-placebo Kelly difference with its paired
  cluster bootstrap interval on the 80%-rule set (post hoc 12 gave each arm only); (b) one leave-one-campaign-out
  line, not five: the plasma-current case-minus-placebo median cluster difference at 160 ms without M7 (243 of 762
  clusters; the only campaign whose interval excluded zero), the statistic of post hoc 12 (c), 2,000 paired cluster
  draws. Reading: if its 95% interval includes zero, "not resolved without M7" (not "carried by M7"); otherwise
  "present without M7". Nothing further is run on the map after this.
  Run once at the merged commit 364bd7d (8 Dec, after the replication post hoc and ramp share, which ran at 4386665
  from 14:41:40 UTC, tree clean). The without-M7 set is every cluster not in M7 (519 of 762), including the 24 of
  unknown campaign; same paired case-minus-placebo contrast and paired cluster bootstrap. Result: all campaigns +867 A
  (+242 to +1,506; the check), without M7 +552 A (-233 to +1,506) -> not resolved without M7. The map's analyses end
  here.
- **Campaign mix of the replication** (after the outside review of v12; counts only, no difference computed;
  `twin_replication.py --campaign-mix`): the campaigns of the replication pairs with a window at 160 ms next to the
  map's triplets with a window at 160 ms, to set beside the placebo's campaign spread when H1 is read against zero.
- **Correction (9 Dec):** an earlier statement to the outside reviewer, that posthoc8.txt kept only the flag summary of
  its item (e), was wrong: the file holds all 40 rows with the comment starts (SHA-256 fe64e923fae90e94...). Table S7a
  is pasted from that file without a rebuild.
  Checked on 9 Dec: posthoc8.txt is 12,483 bytes with file time 12:15:17 UTC on 8 Dec, unchanged, so the 40 rows are
  the original output, not a rebuild. The earlier belief was found to be wrong on 9 Dec, when the code and the file
  were read. The minute of that reading was not recorded; it came before commit 8f5a0da (06:29:58 UTC, 9 Dec), which
  first logged the correction.

