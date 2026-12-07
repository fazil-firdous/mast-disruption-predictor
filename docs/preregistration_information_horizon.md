# Information horizon on MAST: how far ahead does each diagnostic carry information beyond the machine-side inputs? (protocol)

Written 2026-12-01, before any statistic of this study was computed. The git commit that adds this file is its
timestamp. It uses the landmark comparison (docs/preregistration_landmark_v3.md, validated on planted shortcuts) and
the MAST cohort of docs/preregistration_landmark_mast.md. Changes after the first result go at the bottom.

## Question

Among MAST lost discharges, for a decision at time t: does adding one diagnostic group to the machine-side inputs
(programmed current, solenoid current, elapsed time) improve the prediction that the current quench falls in a given
lead band ahead of t? The pattern over bands and groups is an information-horizon map: which measurements carry
information beyond what the machine knows, and how far ahead. Retrospective; within seen campaigns; not a warning-time
claim for an alarm.

## Design (fixed now)

- Cohort, windows and inputs as in the landmark MAST protocol (lost discharges; 20 ms windows every 5 ms; corrected
  inputs).
- Lead bands (ms): 10-50, 50-100, 100-200, 200-400. For band (a, b]: positive if a < T - t <= b; negative if
  T - t > b; decisions with T - t <= a are left out of that band's analysis.
- Arms: M (machine-side); M plus one group, for the groups magnetics (saddle-array n=1 proxy, Mirnov RMS and the four
  Mirnov bands), density (line-averaged density, Greenwald fraction), radiation (radiated power and its ratios),
  heating (beam power, neutron rate and their derived features), equilibrium (q95, li, betaN, elongation, vertical
  position), plasma current (measured current and its derived features); and F (all inputs).
- Splits: random splits grouped by repeat-programme cluster (connected components of the twin-pair graph), 75% of
  groups train and 25% test, seeds 1-3; the same learner with early stopping on 10% of training discharges.
- Statistic: Brier gain of each arm over M per band, averaged over the three seeds; the range of the three seeds
  reported (no interval is claimed from three seeds).

## Reading (fixed now)

A group "carries information beyond the machine at band B" if its gain over M is positive in all three seeds at B.
The map is descriptive: it shows where information appears, not why; groups overlap physically; no ranking of groups
is claimed beyond what all three seeds agree on. Later-campaign transfer is not addressed here (see the landmark MAST
amendments).

## Changes after the first result

### Result (2026-12-07)

All six groups positive in all three seeds at 10-50, 50-100 and 100-200 ms; at 200-400 ms only equilibrium (+0.0037)
and all inputs (+0.0017). Equilibrium largest in every band, peaking at 100-200 ms (+0.0114). Full table and caveats
(availability flags, reconstruction schedule) in NOTES.md 2026-12-07.
