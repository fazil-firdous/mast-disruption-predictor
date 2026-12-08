# Frozen replication plan: the one-repeat sample (8 Dec 2026)

Status: frozen when committed. Code: `scripts/twin_replication.py`, committed with this file and before any
difference of this sample was computed. Run once; every outcome is reported in the paper whatever it is.

## Why
The twin-divergence map (docs/preregistration_twin_divergence.md) found a plasma-current departure at 160 ms that
is not robust, and the post-hoc analyses after it (post hoc 1-11) are leads, not results. Two of them are worth a
test in data they did not touch: the lost discharge's plasma current was above its kept repeat's, and among
triplets with exactly one beam on at 160 ms, the lost discharge had the beam far more often than the later kept
shot did in the placebo.

## Sample
Lost discharges (ending group recorded or candidate) with exactly one earlier kept repeat of the same programme
within 30 shots in the same campaign: the programme twins of `scripts/twin_check.py` (events/programme_twins.csv)
whose lost shot is not in the map's triplet list. The population table counted 691. Each gives a pair: L and its
kept repeat K1 (the twin). The windows are the map's: 20 ms window means on a 5 ms grid, the bins both shots have
from L's flat-top start to the loss, and the lead of 160 ms is the last bin whose lead lies in [160, 165) ms.

What has been seen of this sample: only the population table (count, campaign mix, recorded share 17.2%, loss-time
and programmed-peak quartiles). No difference between L and K1 has been computed for it.

## Unit
Programme clusters: connected components over the union of the map's triplets (L, K1, K2) and the replication
pairs (L, K1), so that a kept discharge shared with the map does not make two clusters look independent. A cluster's
value is the mean of its replication pairs' differences. Only replication pairs enter the tests.

## Hypotheses and decisions (fixed now)
- **H1.** The median cluster difference L - K1 of the plasma current (magnitude, A) at 160 ms is positive.
  Test: one-sided whole-cluster sign flips of the median (2,000 flips, seed 42); p is the share of flipped medians
  at least as large as the observed one. Effect: the median with a 2,000-draw cluster bootstrap 95% interval.
  Outcome: **replicated** if p < 0.05; **not replicated** if p >= 0.05 and the interval's upper end is below the
  main set's +923 A; **inconclusive** otherwise; **not evaluable** below 30 clusters.
- **H2.** Among pairs with exactly one beam on at 160 ms (window mean at least 0.1 MW), the share in which L has
  the beam exceeds 0.618 (298 of 482 in the main set's placebo). Test: the 5th percentile of a 2,000-draw
  whole-cluster bootstrap of the share. Outcome: **replicated** if it is above 0.618; **contradicted** if the 95th
  percentile is below 0.618; **inconclusive** otherwise; **not evaluable** below 30 discordant pairs. The exact
  binomial p against 0.618 is reported beside it and ignores clustering.
- The two hypotheses are reported separately; no family-wise control is claimed across them.

## Sensitivity and description (reported, not decisions)
- The same two tests on the pairs whose kept shot is not in the map.
- Descriptive: the median plasma-current difference at 10, 100 and 200 ms; the tracking-error difference at 160 ms;
  the beam share at 0.05 and 0.2 MW; the counts of the four beam states and of pairs without a beam value.

## Limits fixed in advance
- There is no placebo in this sample (one repeat only); H1 compares with zero. In the main set the placebo median
  at 160 ms was +56 A, so shot-order drift alone gave about zero there; it is not checked here.
- This sample differs from the map's: the lost discharge had one repeat, not two. A failure may reflect the sample
  as well as the effect.
- H2's reference 0.618 comes from the main set's placebo, a different set of shots.
- No other analysis of this sample will be run for the paper. Anything else is labelled post hoc.

## Amendment 1 (8 Dec 2026, after an outside review of the plan; before the run and before any difference of the sample was computed)
Changes to the decisions:
- **H1 reference.** Comparing with zero is justified at 160 ms only: the main placebo there had a median of +56 A and
  a share of 0.505 (p 0.8); nearer the loss its shares were 0.53, showing shot-order drift. The two-sided sign-flip p
  is reported beside the one-sided one.
- **H1 size flag and "not replicated".** The reference is the main set's case-minus-placebo median at 160 ms,
  +867 A (less selected than the L - K1 median of +923 A; the case-minus-placebo medians over 100-200 ms are about
  +0.8 to +1.1 kA). "Not replicated" now needs p >= 0.05 and the 95% interval's upper end below +867 A. A second flag
  is reported with every outcome: "consistent in size" if the interval's upper end is at least +867 A, "smaller than
  in the main set" otherwise.
- **H2 in two-sample form.** The 0.618 is an estimate (298 of 482). The test is the new share minus the main
  placebo share, each bootstrapped by its own clusters (2,000 draws; seeds 42 and 43), each pooled over the pairs or
  triplets inside the resampled clusters: replicated if the 5th percentile of the difference is above zero,
  contradicted if the 95th is below zero, inconclusive otherwise. H2 is a low-risk test (the main case share was
  0.858); a pass of H2 lends no weight to H1.
- **Gap sensitivity.** The same tests on pairs with an L - K1 gap of at most 6 shots (the main set's upper
  quartile), reported whatever the gap distribution turns out to be.

Counts and power, before the run (`--counts`; no difference computed): number of pairs and clusters, the L - K1 gap
quartiles, pairs sharing a kept shot with the map, and the approximate power of H1 with SE = 1.2533 x 6.2 kA /
sqrt(clusters) (main-set scale from T 4.14 with 762 clusters). With 300-450 clusters the power is about 67-81% for
+923 A, 38-50% for +600 A and 23-29% for +400 A, and the main-set effect is probably an overestimate, since its lead
was found after the map was seen; "inconclusive" is therefore a likely outcome. The counts are added below before the
run. If the no-share or gap subset has fewer than 30 clusters, it is not evaluable, and that is stated before the run.

Primary and robustness. The full sample is primary; the no-share and gap subsets are robustness statements and
never upgrade an outcome. This is an internal replication in a held-out sample of lost discharges: the lost shots
are new, but some kept shots are shared with the map and all come from the same campaigns, programme families and
operators, so it cannot rule out an operator or campaign effect. An external replication needs other campaigns or
another machine.

Run once. If the code fails or a data error is found, a rerun is allowed only as a logged bug fix with the same
rules and seed, and both outputs are reported.

Reporting rules. H1 and H2 are separate statements and are never combined into one claim. The descriptive lines (10,
100 and 200 ms, tracking error, the 0.05 and 0.2 MW shares) are labelled descriptive and are not used to qualify an
inconclusive H1. Pairs without a beam value are counted and compared with the main set's missing share.

Sentences for the paper, fixed now (numbers filled in from the output):
- H1 replicated: "In a held-out sample of N lost discharges with one earlier repeat (C clusters), the median plasma
  current of the lost discharge at 160 ms was above its repeat's by X A (interval; one-sided p, two-sided p); the size
  was [consistent with / smaller than] the main set's. This is an internal replication: the campaigns and some kept
  discharges are shared."
- H1 inconclusive: "In the held-out sample the median difference was X A (interval; p); the test had about P% power
  for the main-set size, so the sample can neither confirm nor exclude an effect of that size."
- H1 not replicated: "In the held-out sample the median difference was X A, with an interval below the main set's
  case-minus-placebo median (+867 A), and the one-sided test did not reject zero (p); the main-set difference did not
  replicate at its size."
- H2: "Among held-out pairs with exactly one beam on at 160 ms, the lost discharge had the beam in K of D (share S);
  the difference from the main-set placebo share was Y (90% interval, joint bootstrap): [replicated / contradicted /
  inconclusive].
  This test was expected to pass and says nothing about H1."

## Amendment 2 (8 Dec 2026, after a further outside review; before the run and before any difference of the sample was computed)
- **H2 joint bootstrap.** Amendment 1's independent bootstrap of the two shares omits their covariance: some kept
  shots are in both arms, a shot's beam state can differ between the two analysis windows, discordance decides which
  units enter each denominator, and a component can hold several units, so the sign and size of the covariance are
  not known. The test is now: resample the connected components of the union of the replication pairs and the
  map's triplets with replacement (one seed, 42; 2,000 draws), with the same component multiplicities for both arms.
  In each draw, pool the eligible discordant counts separately within the replication arm and the placebo arm
  (a component with no eligible unit in an arm adds zero to that arm), compute each share, and subtract the placebo
  share from the replication share. The decision rule is unchanged: replicated if the 5th percentile of the
  difference is above zero, contradicted if the 95th is below zero, inconclusive otherwise. The observed shares are
  unchanged; only the uncertainty changes.
- **Zero denominators and evaluability.** A draw with a zero denominator in either arm is undefined and left out; if
  more than 1% of the draws (20 of 2,000) are undefined, H2 is not evaluable. H2 is evaluable only with at least 30
  discordant replication pairs and at least 30 distinct components contributing a discordant unit in each arm.
- **H1 size flag.** +867 A is a fixed descriptive benchmark, not a between-sample comparison. The flag reads
  "interval reaches the main-set benchmark" or "interval below the main-set benchmark"; the paper will not present it
  as a test of a smaller effect. "Not replicated" keeps its definition (p >= 0.05 and the interval's upper end below
  the benchmark), described as a classification against a benchmark.
- Unchanged: H1's test against zero, the full sample primary, the no-share and gap subsets as robustness only (each
  with its own union components and the full map), the counts step before the run, and the reporting rules. The
  counts output is added to this file and committed before the run.

## Counts before the run (8 Dec 2026, 14:01 UTC; `--counts`, no difference and no beam share computed or printed)
- One-repeat pairs: 691; with a common window at 160 ms after L's flat-top start: 437 pairs in 218 clusters.
- L - K1 shot gap: median 4 (quartiles 1-10), larger than the main set's 2 (1-6); gap at most 6 shots: 285 pairs in
  156 clusters.
- Kept shot also in the map: 174 pairs; not: 263 pairs in 130 clusters.
- Approximate power of H1 (one-sided 5%; SE = 1.2533 x 6.2 kA / sqrt(clusters)): all, 218 clusters, SE 526 A: 54% for
  +923 A, 31% for +600 A, 19% for +400 A; no shared kept shot, 130 clusters, SE 682 A: 39%, 22%, 15%; gap at most 6,
  156 clusters, SE 622 A: 44%, 25%, 16%.
- Every subset has at least 30 clusters, so the cluster condition for H1 holds in each. H2's discordant-pair and
  contributing-component conditions depend on beam states and are checked in the run.
- Reading of the counts: the sample is smaller than the 300-450 clusters assumed in amendment 1, so H1 has about
  even odds of detecting an effect of the main-set size; "inconclusive" is the most likely single outcome, and a
  null here would say little. The larger gaps mean more room for shot-order drift than in the main set.

## Amendment 3 (8 Dec 2026, after the counts and an outside review; wording and freezing only, no rule changed)
- The H1 outcome "not replicated" is renamed "smaller than the main-set benchmark": it fires only with p >= 0.05
  and the interval's upper end below +867 A, and it is a classification against a fixed benchmark, not a failure to
  find any effect. "Replicated" and "inconclusive" keep their meaning. The paper sentence for it reads: "In the
  held-out sample the median difference was X A, with an interval below the main-set benchmark (+867 A), and the
  one-sided test did not reject zero (p): smaller than the main-set benchmark."
- Freezing: with the counts committed, nothing in this plan or its code changes except a logged bug fix. If an
  evaluability condition fails in the run (for example fewer than 30 contributing components for H2 in a subset), it
  is reported as "not evaluable" and the plan is not adjusted to rescue it.
- Order: post hoc 11 of the map was started at about the same time as the counts and does not touch this sample;
  neither post hoc 10 nor 11 can change this plan.

## Amendment 4 (8 Dec 2026; reading rules only, no test changed; committed after the run was started on the server but before its output was read; the times are in the trail)
- Subsets (no shared kept shot; gap at most 6) are read against the full sample: a subset "agrees" if its point
  estimate has the same sign as the full sample's and its interval overlaps the full sample's; it "disagrees" only if
  the signs differ and its interval excludes the full sample's point estimate; otherwise it is "uninformative". A
  subset that is not significant is not a failure (power 39% and 44% at +923 A). No subset upgrades the result.
- With a standard error of about 520 A, "smaller than the main-set benchmark" can occur only when the point estimate
  is below about -160 A: in practice it means "not positive", not "positive but smaller". The paper says so, and
  does not read "inconclusive" as evidence against: the sample cannot tell +400 A from +867 A.
- Wording of the sample in the paper: 174 of the 437 pairs (40%) reuse a kept shot that is also in the map, 263
  (60%) do not; "internal replication in a held-out sample of lost discharges".
- The script differs from the one that produced the counts (at 9210f91) only in the H1 outcome label of amendment 3.

## Post hoc, after the run's output was read (labelled; changes no outcome of this plan)
Requested by the outside review of the replication. `python scripts/twin_replication.py --posthoc` writes
replication_posthoc.txt: (a) the main map's data-quality rule of its post hoc 11, unchanged (drop pairs whose kept
shot ran below 80% of its own programmed current at 160 ms), with H1's statistic (median, cluster bootstrap
interval, one- and two-sided sign-flip p) on the rest, for all pairs and the two robustness subsets; (b) the
complement of the no-share subset (pairs whose kept shot is also in the map), with and without the rule. No outcome
label is attached; the plan's outcomes stand as run.
