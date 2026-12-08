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
