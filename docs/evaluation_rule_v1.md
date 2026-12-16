# Evaluation Rule v1 (frozen before the first run)

How every flat-top loss detector is judged from 2026-12-16 on. Written and committed before any result under it was
seen. Any later change is v2, and every table then shows v1 and v2 side by side. Code: `scripts/rule_v1.py` (times
and classes), `scripts/dev_rule_v1.py` (scoring).

Why: the earlier screens counted alarms during a normal shot's own termination (ramp-down, flux run-out, unnoted
quench) as false alarms, latched alarms from the ramp-up, set thresholds on a coarse grid, judged against no chance
level and ignored refit noise. This rule fixes those.

## R1 Scope
The unit is the shot. Fold A trains on M5+M6 and tests on M7; fold B trains on M5 and tests on M6. M8 and M9 are
locked and scored once at the end, with frozen code and parameters.

## R2 Times (from the programme and real-time signals only)
- `t_FT0`: first time ip_ref >= 0.9 max(ip_ref) (programmed flat-top start).
- `t_RD`: first time after `t_FT0` with ip_ref < 0.9 max(ip_ref) (programmed end of flat-top).
- `t_FX`: first time after `t_FT0` + 50 ms with r_sol(t) < 0.25, where r_sol(t) = solenoid current rate over the last
  20 ms / mean rate over [`t_FT0`, t - 20 ms] (causal flux-exhaustion flag).
- `t_q`: the detector's fast-quench time (any fast quench). `t_d`: `t_q` moved to the thermal-quench spike
  (the physics label time `t_disrupt_physics`; `t_q` if that is missing).
- `t_PE` = min(`t_RD`, `t_FX`, `t_q`, end of data).
- Protected window W = [`t_FT0` + 20 ms, `t_PE`). For a LOSS shot W ends at `t_d`. A window is scored only if its end
  time lies in W.

## R3 Classes (one per shot)
- LOSS: a fast quench with `t_FT0` + 20 ms <= `t_q` < min(`t_RD`, `t_FX`). Operator notes are not used.
- END: a fast quench at or after min(`t_RD`, `t_FX`).
- SMOOTH: no fast quench.
- EARLY: a fast quench before `t_FT0` + 20 ms. Excluded and counted.
- UNKNOWN: ip_ref or solenoid current missing. Excluded and counted.

## R4 Positives and negatives
Positives are LOSS; negatives are END and SMOOTH, each scored only inside its own W.

## R5 Alarm
Primary: the first time inside W that K = 2 consecutive windows score >= theta (latched). Secondary, "sustained at
lead L": the first alarm is at or before `t_d` - L and the score is >= theta in at least 80% of the windows ending in
[`t_d` - L, `t_d` - 10 ms].

## R6 False alarms
A false alarm is a negative whose first alarm lies inside its W. Reported per shot and per second of W. End-phase
alarm rate (EPAR): the share of negatives with no alarm in W but one after `t_PE`; reported only, never used to set
theta, never a catch or a false alarm.

## R7 Catch at lead L (10, 30, 50, 100 ms)
A LOSS whose first alarm in W comes at or before `t_d` - L. Headline denominator: eligible losses, with
`t_d` - L >= `t_FT0` + 25 ms (the earliest time a K = 2 alarm can exist in W). The rate over all LOSS shots is also
reported.

## R8 Threshold
Headline: a carried threshold, the exact empirical quantile (method "higher") of the per-shot alarm levels inside W
of the negatives of held-out training run days (20% of training days, fixed seed; the model is fitted on the other
80%), at a 5% false-alarm rate. Its realised false-alarm rate on the test fold is reported with a day-cluster
interval. A matched threshold (set on the test negatives) is shown only as a secondary ranking of input sets.

## R9 Uncertainty
Paired day-cluster bootstrap (2,000 resamples), re-deriving the matched threshold inside each resample. Refit
variance: every input set is fitted with 5 seeds. An input set wins only if the lower end of its gain interval is above
0 and the mean gain is more than twice the seed standard deviation of the gain.

## R10 Chance floor (transplant null)
For each eligible LOSS, 200 negatives from the same run day (else the 40 nearest shot numbers) are drawn; each draw's
first-alarm time relative to its own `t_FT0` is placed on the loss's timeline, and a null catch is counted if it lands
in [`t_FT0` + 25 ms, `t_d` - L]. null(L) is the mean over draws and losses. A catch rate counts as a warning only if
the lower end of catch(L) - null(L) is above 0.

## R11 Sensitivity (reported in full, never used to choose)
Flat-top fraction 0.85 and 0.95; solenoid ratio 0.15 and 0.35; arming delay 10 and 30 ms; high-confidence positives
only (a disruption note, or current fall 90-10% within 10 ms); negatives SMOOTH only.

## R12 Primary comparisons, named in advance
1. Detector skill: catch@30 minus null@30, fold A, carried threshold, baseline inputs.
2. New families: catch@30 gain of +control (and +bolometer, +both) over baseline, fold A, carried threshold; fold B
   as replication (fold B's +control has no flux errors: M5 lacks them).
3. Long lead: catch@100 minus null@100, fold A, baseline. If its interval includes 0, the window detector's >= 100 ms
   numbers are not quoted again.

## First pass (2026-12-16)
The models are trained as in the earlier screens (label "both", 30 ms horizon, every training window), so the change
in numbers comes from the rule alone. A model trained on rule-v1 labels (three classes: near LOSS, near END, other)
is a separate, later comparison.
