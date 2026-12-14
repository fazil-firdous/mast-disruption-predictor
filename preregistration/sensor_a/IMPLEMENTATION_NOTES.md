# Sensor A — implementation notes (Stage 1 code)

These notes record how the code in `code/` reads the frozen rules of `FREEZE_SHEET_A.md` (H0) where the sheet leaves an
implementation detail open. None of them changes a rule, a threshold, a seed rule, a replication count or a decision.
They are written before any Stage 1 gate result is seen and go into H1 with the code hash.

**Inputs.** `inputs/e1_graph.csv` is the E1 graph (0.11, §1 E1 row): Paper B triplets with g1 = g0 = g ≤ 10 and all
three shots on the same day, M6–M9, with t_loss = t_quench and FT_start / FT_end of each shot (0.2(b)). It holds
metadata only (shot numbers, dates, times); it was exported with `tools/export_graph.py` from the frozen files of
0.2(e). Counts: M6–M7 355 triplets, 330 components, 205 days, 1040 distinct shots; M8–M9 130 triplets, 121
components, 89 days (as in §5). Stage 1 uses only the M6–M7 rows.

**Seed streams (rule G, 2.3).** Base draws: (S1, "base", rep). Scenario draws: (S1, <scenario>, rep), e.g. "N5",
"P1s1.5". Day flips: (S1, "flip|<scenario>|<scorer>|<observable>|lead", rep). In §2: base (S2, "base|<hyp>", rep),
variant (S2, "<hyp>|<variant>", rep). Within a stream, draws are made in increasing shot number, then window end,
observable and channel.

**Common random numbers.** C-A and R0 score the same simulated data (N3 runs both). Base-model draws of every shot
(forcing, noise, quantisation offset, missing runs) come from the base stream. N9 simulates affected L shots at 5 µs,
which uses fewer base draws, so in N9 the base stream of later shots is shifted; this affects only the pairing of
draws across cells, not any cell's validity.

**Generator details (0.11).**
- Parameters that change in time: steps are exact to the sample; ramps (P1 ramp, P2, L5) are piecewise constant on
  1 ms pieces counted from the ramp start, each piece at the ramp's value at its midpoint. The forcing SD is applied
  per sample, so the N5 step is exact.
- "Random 50 % of components": each component is affected independently with probability 0.5 (0.3 for P1–P3), from
  one uniform draw per component on the base stream, so the P1–P3 sets are subsets of the gated sets.
- "Mode SD" (N7, N8, L4) = the stationary SD of the component's base mode, AR(2) with γ = 2000 s⁻¹ · e^{0.3Z_c},
  f and forcing SD of the component.
- N4, L1, L2: the forcing of an affected L shot is replaced from t_loss − 200 ms by the coloured forcing (one-pole
  1 kHz low-pass; or white noise through an AR(2) resonator at f with damping 2.3γ or 0.56γ), normalised to the
  white forcing's variance.
- N7: the ramp has slope 3 mode-SD per 10.14 ms span and starts at t_loss − 200 ms; the 300 Hz sinusoid has SD 1
  (amplitude √2), random phase. N7 and N8 are added to the field B before the observables are formed, so dB/dt
  contains their derivatives (0.11: dB/dt = first difference / δ before noise).
- P1 ramp: τ rises linearly from 1× to k× over [t_loss − 200 ms, t_loss]. P2: γ falls linearly to 3 % of its value
  over the same interval. P3: γ halves at t_loss − U(50, 100) ms. L3: γ × 0.01 from t_loss − 200 ms. L4: an
  independent second mode (1.5f, damping γ/2, SD 0.5 mode-SD) switched on at t_loss − 200 ms. L5: f falls linearly
  to 70 % over the last 200 ms. L6: the P1 × 1.5 step happens at t_true − 200 ms with t_true = t_loss + U(−5, 5) ms,
  while windows are placed at the recorded t_loss.

**Pipeline details (0.4).**
- Time comparisons use a relative tolerance of 10⁻⁶, because timestamps are floats: δ = 5 µs must not read as
  "> 5 µs", and a 50 µs run must not read as "> 50 µs".
- If samples at the start of I are missing but the first valid sample lies within 1.5δ of the start of I, the
  span starts at that first valid sample (no earlier value exists to fill from causally).

**Reported quantities (0.12).** "Mean shift of s in affected L shots" is reported as the mean over reps of
(mean shot score of affected L) − (mean shot score of unaffected L) in the same rep, shot score = median of the
shot's valid channels (≥ 3). It is 0 in expectation when nothing changes.

**Execution (0.18).** GitHub Actions, one job per chunk of reps (200; 150 for N3), 4 processes per job, one thread
per process. Each completed rep is one JSON line; the results are committed to `runs/stage1/`, and a re-run
computes only missing reps. Gates are computed by `code/aggregate_stage1.py`. The KKK part (0.10, 0.13) reads
FAIR-MAST data of Stage-1 pool shots only and runs separately.
