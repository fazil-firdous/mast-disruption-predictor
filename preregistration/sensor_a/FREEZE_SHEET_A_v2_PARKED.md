# Sensor A — pre-registration freeze sheet, protocol version 2 (FREEZE_SHEET_A_v2), draft 1a (parked)

**Status: parked, not to be frozen.** The pool facts in §5.2b show that the AR(2) decay time is not identifiable on this array at this lead (FINDING_A.md, the record beside H1). This draft is kept as the record of the v2 design that was considered, and its thresholds are not final. It carries the committed v1 text (FREEZE_SHEET_A.md, H0 commit fee89a1) except where §3 lists a change.

Retrospective analysis of existing FAIR-MAST data (MAST M6–M9). Protocol version 1 (FREEZE_SHEET_A.md, hash H0) ended at NO SCORE in Stage 1 (record H1, commit 40894e9). This sheet revises v1. It keeps every v1 rule that the evidence does not require changing, and §3 justifies each change.

**How the design was informed.** Three sources informed it:
- v1's H1 record.
- An exploratory feasibility analysis of Stage-1 pool data (`preregistration/sensor_a/exploratory/v2_feasibility/`, commit 5aae866; files and hashes in §5.3).
- Synthetic design checks (3b).

The exploratory analysis and the synthetic checks computed no contrast. No one has read the Mirnov data of any cohort shot, of any lost shot, or of M8–M9.

**Binding and records.**
- The sheet is binding once committed (hash H0v2).
- Records H1v2 (Stage 1), H2 (blinded audit) and H3 (validation) are appended, never edited.
- Every definition, rule and threshold below is frozen at H0v2.
- Stage 1 returns only PASS, NO SCORE or INCOMPLETE (0.15, 0.18), plus the KKK statistics and rates and the G1 calibration values (0.11a).

**Notation.**
- Δ = 10 µs; ln = natural log.
- *day* = calendar date of the shot timestamp.
- *component* = connected component of triplets linked by shared shots.
- *dB/dt* = the first difference of the stored signal (0.5).
- All randomness comes from seed rule G (§2.3), whose prefix is new in v2.

## 0. Stage 1 — pass/fail check of the frozen score (outcome-blind)

0.1 **Access and blinding.**

*Readable:*
- synthetic data;
- metadata of all shots: number, campaign, date, labels, t_quench, programmed current ip_ref and the Paper B triplets;
- for the *Stage-1 pool* only, the stored five-channel Mirnov array (`magnetics/b_field_pol_probe_cc_field`) and `summary/ip`. The pool is the kept M6–M7 shots that belong to no equal-gap Paper B triplet of M6–M9, in any role.

*Blind to:*
- real lost-shot Mirnov data;
- the Mirnov data of any cohort shot (a shot of any E1 triplet);
- all M8–M9 Mirnov data.

No one has read any of these.

*Not blind to:* labels and timing metadata. Stage 1 uses them to define the pool and the pseudo-loss times (0.10).

*Seen before H0v2 (§5):*
- v1's H1 record, in full;
- the pool's Mirnov data as read under v1's allow-list;
- the exploratory analysis of those data, which covered:
  - channel availability and validity;
  - validity rates under several channel rules;
  - pole frequencies;
  - capped and floored rates;
  - window-to-window and channel-to-channel score correlations;
  - the availability of five other magnetics arrays on pool shots.

So the pool's validity rates under rules close to v2's are known in advance, and K1 and K2 are not blind. v1's H1 record has been seen in full, including any KKK contrast it reports; any such contrast was computed on B, under v1's rules and placements. No contrast has been computed on dB/dt, on v2's fresh placements or on any cohort shot, so K3 and every cohort quantity are blind.

Reads go through v1's committed shot allow-list, and the read log goes into H1v2.

0.2 **Fixed definitions.**
- (a) Session: all three shots on the same day; g ≤ 10 is an extra cap.
- (b) FT_start / FT_end = the first / last time |ip_ref| ≥ 0.9 × max |ip_ref| (FT_start as in Paper B).
- (c) t_loss = t_quench in `results/auto_labels/per_shot.csv`.
- (d) Programme matching = `scripts/twin_check.compare`: programme RMS difference < 10 % of peak, peaks within 10 %, look-back 30 shots, same campaign.
- (e) Frozen files, by SHA-256. These are the VPS copies the triplets were built from; the last two are identical to the repository copies.
  - `results/twin_differences/triplets.csv`: 749238656bf5e1709b9bb6e0b7fdf19ce43fc08d2d1c5b7184b5f711d723042c
  - `results/auto_labels/per_shot.csv`: 049d7e72f9b9018869b7f3d37237ef144b8737b9c959b650c22b29aa7c4e31cc
  - `scripts/twin_check.py`: ab5e5d8587b9253c67c2f5bf48e84512e07b96f10528a3040f9450571052bfe5
- (f) The exploratory files of §5 are fixed by SHA-256 at H0v2. They inform the design only and enter no rule.

Currents are compared as magnitudes throughout.

0.3 **Window.** The window ends at t_e. The grid is t_j = t_e − jΔ, j = 0…999. The input span is I = (t_e − 10.15 ms, t_e]. In v1 it was 10.14 ms; the extra 10 µs holds the sample just before the earliest filter input, which the first difference of 0.5 needs. Every rule applies to the whole span, and there is no other warm-up.

0.4 **Channel data validity and gap filling on I** (on the stored signal).

A channel is invalid on I if any of the following holds:
- (a) timestamps are not strictly increasing, or the median native interval δ exceeds 5 µs;
- (b) the missing samples exceed 1 % of 10.15 ms/δ, or any missing run exceeds 50 µs, or the first valid sample lies more than 1.5δ after the start of I. Missing samples are NaN/Inf values, plus round(Δt/δ) − 1 for each timestamp interval Δt > 1.5δ;
- (c) any run of identical consecutive raw values lasts ≥ 100 µs ("flat").

Gap filling is causal (zero-order hold):
- In each timestamp interval Δt > 1.5δ between consecutive samples t_a < t_b, m = round(Δt/δ) − 1 samples are inserted at t_a + iΔt/(m + 1), i = 1…m.
- Every inserted or NaN/Inf sample takes the value of the latest valid sample before it.
- No filled value comes from a later sample, so no grid point uses data from after its own time.

0.5 **Difference, filter, resample, detrend.**

1. **Difference.** After 0.4, the stored signal x is differenced: x′_n = (x_n − x_{n−1}) / (t_n − t_{n−1}), at every sample t_n of I except the first. Filled samples are included, so a filled run gives zeros followed by one step. x′ ("dB/dt") is the observable. If the stored array is a digitally integrated coil signal, x′ is the coil's own quantity (OPEN 4b-1).
2. **Filter and resample.** y(t_j) = Σ w(t_j − t_n)·x′_n / Σ w(t_j − t_n), summed over t_j − 150 µs < t_n ≤ t_j. The kernel is w(u) = sinc(2f_c(u − T_h/2)) · I₀(β√(1 − ((u − T_h/2)/(T_h/2))²)) / I₀(β), with sinc x = sin(πx)/(πx), f_c = 50 kHz, T_h = 150 µs and β = 5.653.
   - Checked over all sample alignments at δ = 2, 2.5, 4 and 5 µs: pass-band ripple ≤ 0.015 dB up to 35 kHz; stop-band ≥ 60 dB from 65 kHz up (worst 60.2 dB, at 5 µs), i.e. for everything that folds into 0–35 kHz on the Δ grid.
   - Differencing adds one native sample to the memory of white noise in the stored signal. After differencing and filtering, that noise's autocovariance at 150 µs is below 2 × 10⁻⁶ of its variance at δ = 2, 2.5, 4 and 5 µs (checked). So the lags of 0.6 stay clear of it.
3. **Detrend.** Subtract the ordinary-least-squares fit a + bj + cj².

No other filter is applied. The ~75 µs delay is common to all shots; it is reported, not corrected.

0.6 **Score C-A (the only score).**
- ĉ(k) = Σ_{j=0}^{999−k} y_j y_{j+k} / (1000 − k), for k = 0…80.
- (a₁, a₂) is the least-squares solution of ĉ(k) = a₁ĉ(k−1) + a₂ĉ(k−2), k = 17…80. Every lag used is therefore ≥ 15Δ = T_h.
- The fit is invalid if the design matrix's condition number exceeds 10¹⁰.

The long-lag fit avoids the direct autocovariance of ideal white measurement noise passed through the finite FIR under regular sampling. It does not show that detrending, gap filling, resampling or a mode moving through the passband cannot change the score; that is why the whole pipeline is in validation. Nor does it make the score independent of the noise level when noise is comparable to the fluctuation (3b.4).

**R0** is a positive control only, never a score. It applies draft 1's filters and score to the stored, undifferenced signal:
- causal Butterworth high-pass, 4th order, 1 kHz, plus low-pass, 8th order, 40 kHz, at the native rate;
- 5 ms warm-up and decimation to Δ;
- HOYW AR(2) on lags 3–12, with r = √(−a₂).

0.7 **Model order.** p = 2, fixed at H0v2. There is no order selection and no order check. No other order, p = 4 included, is tried (3b.2).

0.8 **Pole and score.**
- z\* is the root of z² − a₁z − a₂ with Im z > 0 (there is at most one); f\* = arg z\* / (2πΔ); τ̂ = −Δ / ln|z\*|; s = ln(τ̂ / 1 ms).
- **Capped:** if |z\*| ∈ [1, 1.02] or s > ln 5, then s = ln 5.
- **No resolvable fluctuation** (invalid): τ̂ < 50 µs.
- **Also invalid:** real roots; f\* < 3 kHz or f\* > 34 kHz; |z\*| > 1.02; the condition rule of 0.6.

v1's floor (s < ln 0.02 → s = ln 0.02) is removed (3b.3).

0.9 **Shot score.**
- Channels are the stored array's five channels, matched across shots by index only (OPEN 4b-2).
- For a triplet at a window, C = the channels valid (0.4 and 0.8) in all three shots.
- If |C| < 2 the triplet abstains. Otherwise each shot's score is the median over C (numpy median; with |C| = 2 this is the mean).
- The common-channel median handles missing or invalid channels. It does not handle an unknown remapping of indices to probes.

0.10 **KKK triples (empirical null).** KKK triples are counted at three levels, all recorded in H1v2.

- *Metadata-eligible.* Triples (P, Q1, Q2) of Stage-1-pool shots such that:
  - Q1 and Q2 each match P under 0.2(d), with P in L's role;
  - P − Q1 = Q1 − Q2 = g ≤ 10;
  - all three shots are on the same day.

  For each P, only the triple with the smallest g is kept (nearest match; v1 3b.14). This level was counted before v1's H0: 1083 triples, 285 components, 214 days (FREEZE_SHEET_A.md §5).
- *Placed.* The pseudo-loss time is t\* = FT_start(P) + D. D is drawn from the empirical t_loss − FT_start of the M6–M7 cohort's L shots, by rule G with v2's prefix (stage S1, stream "KKK", rep = P's shot number). These placements are therefore fresh: no v1 draw is reused.
  - Set t_e = t\* − 50 ms.
  - Apply §1 E2–E4, the waveform checks, which are known only in Stage 1.
  - Redraw D up to 20 times; if every draw fails, drop the triple. A dropped triple is not replaced by one with a larger g.
- *Evaluable.* A component is evaluable if its D_c is defined after E5. An evaluable day has at least one evaluable component.

STOP and log if there are fewer than 100 evaluable components or fewer than 75 evaluable days. There is no fallback pool.

0.11 **Synthetic generator G1.** G1 works at signal level, and every channel goes through 0.3–0.9.

*Graph:* the real M6–M7 E1 triplets (355 triplets, 330 components, 205 days; FREEZE_SHEET_A.md §5), with their real shots, gaps, days and shared shots.

For component c, shot n and channel k (Z iid N(0,1)):
- **Mode (in B):**
  - AR(2) at native cadence δ (2 µs unless stated), with poles exp(−γδ ± 2πifδ) and white Gaussian forcing of SD e^{0.3Z″_c}, as in v1.
  - (f_c, 1/γ_c) is one pair (f\*, τ̂) drawn from the pool's valid channel scores (0.11a(2)). This replaces v1's f = 10 kHz · e^{0.1Z′_c} and γ_c = 2000 s⁻¹ · e^{0.3Z_c}.
  - γ = γ_c · e^{0.1Z_n} · e^{0.01(n − n_c)} (linear log-drift, 1 %/shot), with n_c = the smallest shot number in component c, and f = f_c.
  - Scenario signals (N7, N8, the second mode of L4) are added to the mode in B, before noise. Their sizes are in units of the baseline mode SD in B ("mode-SD").
- **Channel:**
  - The channel signal is mode × gain e^{0.3Z_ck}.
  - Channel k is missing (all NaN) in every shot of a day with probability m_k, drawn once per day and channel (0.11a(1)).
  - Otherwise, NaN runs of U{1, …, 10} samples are placed at uniform positions, never at the start of I, until 0.5 % of the window's samples are missing (this exercises 0.4's filling within its limits).
- **Instrument noise.** As in v1, the noise SD is fixed per component-channel, as a ratio ρ_k times that component-channel's baseline mode SD in the domain where the noise is added. v1 used 0.3, in B, for every channel; v2 calibrates ρ_k per channel (0.11a(4)). The noise comes in two models, and every scenario is run under both (OPEN 4b-1). These replace v1's two observables, B and dB/dt.
  - (a) *Integrated coil:* white noise of SD σ = ρ_k^a × (the baseline mode SD in dB/dt) is added to the channel's dB/dt, and the stored signal is its running integral.
  - (b) *Direct:* white noise of SD σ = ρ_k^b × (the baseline mode SD in B) is added to the channel's B, which is stored.

  The stored signal is quantised with step 0.5σδ in (a) or 0.5σ in (b), with a U(0, step) offset per shot-channel.
- **Timing:** each shot is simulated once, continuously, from a stationary start 250 ms before its earliest window end. Real t_loss and t_e are used, and K shots are read at the same absolute times.
- **Shared shots (one waveform per shot per rep):** Triplets are put in canonical order (sorted by L, K1, K2), components are numbered by their smallest shot number, and every per-shot draw is made in increasing shot number. Every parameter of a shot (drift, jitter, variant shifts, scenario changes) is a function of the shot number and its component only, never of the triplet that reads it, so every triplet containing a shot reads the same waveform, and reordering the triplet rows changes nothing. A shot that is L in one triplet is never K in another (L is lost, K kept).
- **Scenarios:** unless stated, a scenario change acts on the L shots of a random 50 % of components ("affected"), from t_loss − 200 ms on. A *mirror* (suffix m) applies the same change to K1 and K2 of the affected components instead of to L.

*Gated scenarios (2000 reps each), in two groups.*

- **(i) Invariance checks.** The planted pole is fixed. A rejection is a failure to recover invariance under a fixed planted pole, not a false positive for a known zero effect on the observed score.
  - N0: no change.
  - N1: forcing SD ×2.
  - N2: forcing SD ×0.5 (coarser relative quantisation).
  - N3: f ×0.7 (filtered S6).
  - N5: forcing SD ×1.5, stepping at U[t_loss − 100, t_loss − 40] ms (S7).
  - N6: noise SD ×1.5 and quantisation step ×2.
  - N9: L at δ = 5 µs, K at 2 µs.
  - N10: 1 of L's data-valid channels removed at random (v1 removed 2 of 5).

  Why the pole is fixed in each:
  - N1, N2 and N5 change only the amplitude of white forcing. For an ideal AR(2), the recursion beyond the filter memory holds sample by sample whatever the amplitude.
  - N3: |z| = e^{−γΔ} does not depend on f.
  - N6, N9 and N10 act only on measurement (noise, cadence, channel set). 0.9 uses the same channels in all three shots.

  This ideal-AR(2) algebra does not carry over automatically to the finite-window estimator. N5 puts an amplitude step inside a window, and the score is computed after filtering, quadratic detrending, fit validity, capping and common-channel selection. That is what these gates test. At the calibrated noise levels (0.11a), N1, N2, N5 and N6 also test the estimator's dependence on amplitude (3b.4).
- **(ii) Specificity.** Physical damping is fixed, but the observed persistence can genuinely change. A rejection is a failure of specificity, not a statistical false positive; it fails the gate all the same.
  - N4: forcing through a one-pole 1 kHz low-pass, variance-matched (S3; the forcing has its own pole).
  - N7: a linear ramp of 3 mode-SD across the span, plus a 300 Hz sinusoid of 1 mode-SD (the ramp is removed by the difference and the detrend; the sinusoid is a persistent non-mode component).
  - N8: bursts — Poisson 500 s⁻¹, 20 kHz tone, Gaussian envelope SD 50 µs, peak 3 mode-SD (in-band).
  - N11: N1 + N3 + N5 + N6 + N7 (contains N7).

*Reported, not gated* (400 reps, frozen score; affected fraction 0.3 for P1–P3, 0.5 otherwise):
- P1: τ ×1.2, ×1.5 or ×2, as a step at t_loss − 200 ms or as a linear ramp in τ over [t_loss − 200 ms, t_loss].
- P2: γ ramping to 3 % over the last 200 ms (S1).
- P3: γ/2, stepping at U[t_loss − 100, t_loss − 50] ms (S5).
- L1: S3b-broad — forcing through a resonator at f, damping 2.3γ.
- L2: S3b-narrow — damping 0.56γ.
- L3: γ ×0.01.
- L4: a second mode at 1.5f (at f/1.5 if 1.5f > 34 kHz), damping γ/2, amplitude 0.5 mode-SD, L only. It is expected to lower s (3b.2).
- L5: f falling linearly by 30 % over the last 200 ms.
- L6: the P1 ×1.5 step with t_loss jittered by U(−5, +5) ms.
- Mirrors: L4m, N4m, N7m, N8m and N11m (3b.9).

*Common random numbers:* K draws and unaffected-L draws are keyed (S1, "base", rep). Scenario draws, mirrors included, are keyed (S1, scenario, rep). C-A and R0 share all draws within a configuration.

0.11a **Calibration of G1 (new).** The calibration runs in Stage 1, after 0.10 and before 0.12. It uses pool data only, and only validity flags and pole positions; it computes no contrast.

From all placed KKK windows (three roles, window ending at t_e):
1. m_k = the fraction of placed shot-windows in which channel k fails 0.4, for k = 0…4.
2. V = all valid channel scores (0.8, all channels), as pairs (f\*, τ̂); a capped score counts as τ̂ = 5 ms. Each simulated component draws one pair from V at random (stream "G1-pole").
3. q_k = the fraction of 0.4-valid windows of channel k whose score is invalid under 0.8, for any reason.
4. For each noise model and channel, the ratio ρ_k (0.11, Instrument noise) is chosen from the grid 0.05 × 2^{i/2}, i = 0…16 (0.05 to 12.8):
   - The chosen value is the one whose simulated q_k is nearest the pool's q_k. The simulation uses the base model N0, 2000 component draws, all roles, streams "cal-a" and "cal-b".
   - Ties go to the smaller ρ_k.

H1v2 records m_k, q_k with its reasons, and the ρ_k. For each channel and model it also records the simulated and pool values of: the valid, capped and no-resolvable-fluctuation rates; the median f\*; and the median τ̂. The values are then fixed for Stage 1 and §2.

0.12 **Synthetic gate** (24 cells = 12 gated scenarios × 2 noise models).

*Each rep* runs the §1 test: the mean of D_c, with a one-sided sign flip, one sign per day, B = 100,000.

*Evaluability:* a rep is evaluable if it has ≥ 50 components on ≥ 20 days and nonzero flip variance. R_e = the number of evaluable reps.

*A cell passes iff all three hold:*
- (i) R_e ≥ 1900 (0.95 × 2000); otherwise the cell FAILS.
- (ii) The rejections among the R_e evaluable reps have a one-sided 95 % Clopper–Pearson upper bound ≤ 0.08. That means ≤ 139 rejections at R_e = 2000 (139 → 0.0796; 140 → 0.0801) and ≤ 132 at R_e = 1900.
- (iii) z̄ + 1.645·s_z/√R_e ≤ 0.24, with z = T / SD(T_b) over the evaluable reps. 0.24 is the mean z-shift that gives size 0.08 for a one-sided 5 % normal test.

*Reported per cell:*
- R_e;
- the rejection rate among evaluable reps, and over all 2000 (a non-evaluable rep counts as a non-rejection);
- the mean shift of s in the affected shots.

0.13 **Kept-shot gates (KKK, real data).**
- **K1:** at least 50 % of placed KKK triples have three valid shot scores (v1: 80 %; 3b.10).
- **K2:** at most 10 % of valid channel scores are capped. The floor no longer exists; windows without a resolvable fluctuation are invalid and count against K1.
- **K3:** the one-sided day-flip test on evaluable KKK components (mean D_c, B = 100,000) gives p ≥ 0.05. It counts as a gate only if the 0.10 minimum holds. Passing K3 means "no positive KKK contrast detected", not "the empirical null is clean".

*Reported:*
- T_KKK with its 95 % day-bootstrap percentile interval [L_KKK, U_KKK] (10,000 resamples of days; stage S1, stream "boot-KKK");
- the two-sided p;
- SD(D_c);
- triples, components and days at each 0.10 level;
- by channel and role: the invalid rate and its reasons, and the share of 0.4-valid windows with no resolvable fluctuation;
- the median pairwise channel Spearman ρ;
- the correlation of s between windows ending at t_e and at t_e − 20 ms;
- the distributions of f\* and s.

0.14 **Positive control.** R0 must fail N3 on v1's base generator, run with v2's graph, seeds and gate.

v1's base generator is defined as follows:
- f = 10 kHz · e^{0.1Z′_c};
- γ = 2000 s⁻¹ · e^{0.3Z_c} · e^{0.1Z_n} · e^{0.01(n − n_c)};
- forcing SD e^{0.3Z″_c};
- gain e^{0.3Z_ck};
- white noise in B with SD 0.3 × the baseline mode SD per component-channel;
- quantisation step 0.5 × noise SD;
- NaN runs (0.5 %);
- all channels present.

This is v1's G1 and v1's observable B.

The pass condition is that R0's N3 cell has R_e ≥ 1900 and fails criterion (ii) or (iii) of 0.12. Otherwise STOP: the suite cannot show that it reproduces the frequency-drift problem. R0's N3 results under the calibrated G1, in both noise models, are reported (3b.8).

0.15 **Pass/fail rule.** Run 0.10 → 0.11a → 0.12 → 0.13 → 0.14.
- **PASS** (the score is C-A at p = 2 on dB/dt) iff all of these hold:
  - the 0.10 KKK minimum holds;
  - all 24 cells of 0.12 pass;
  - K1, K2 and K3 pass;
  - R0 fails as defined in 0.14.
- **NO SCORE** otherwise: STOP and log.
- **INCOMPLETE** if Stage 1 cannot be completed as specified (0.18).

No other candidate, observable, order, filter, band, channel rule or threshold may be tried under this protocol.

0.16 **Record H1v2.** It is committed before step 3 of 0.17 and contains:
- the outcome: PASS, NO SCORE with the failing criteria, or INCOMPLETE;
- the 0.11a calibration values and the pool-versus-simulation comparison;
- all 0.12 tables;
- the reported scenarios, mirrors included;
- the R0 results (0.14);
- the KKK statistics, rates and three-level counts (0.10, 0.13);
- seeds, the code hash and the read log.

0.17 **Order of operations.**
1. Commit this sheet (H0v2), with the 0.2(e) and §5 hashes and the 0.18 benchmark field.
2. Stage 1 → H1v2.
3. Blinded audit → H2. It evaluates E1–E4 only.
   - It reads timing metadata, ip_ref, `summary/ip`, and Mirnov timestamps and raw values, the last two only to set the 0.4 flags.
   - It computes no difference, score, spectrum, variance or amplitude of any cohort shot.
   - It outputs: counts of components, triplets and days; exclusions by rule and role; and the eligible graph at 50 ms and at t₀.
4. §2 → H3.
5. One run of the committed confirmatory code.

0.18 **Compute (benchmark in H0v2).**
- **Before H0v2:** the exact pipeline is benchmarked on synthetic data. It covers the G1 and G2 reps through 0.3–0.9 (with 0.11a and the mirrors) and the §1 test with B = 100,000. H0v2 records seconds per rep for every cell and run of Stage 1 and §2, and the projected total core-hours.
- **After H0v2,** only two kinds of change are allowed:
  - checkpoint/resume;
  - verified implementation-only speed-ups that preserve the frozen inputs, seeds, replication counts and numerical decisions.

  *Verified* means identical outputs on reps 0–19 of every gated cell, before and after the change: the same flags, p-values and decisions, with scores and T equal within 10⁻¹² relative. The check is logged.
- **If Stage 1 or §2 cannot be completed as specified,** its record (H1v2 or H3) says INCOMPLETE and no confirmatory score is opened. No cell is dropped, and R is never reduced.

## 1. Stage 2 — confirmatory freeze sheet

**Claim tested.**
- *Score:* the persistence score s of the centre-column Mirnov array's first-differenced signal. This is C-A on dB/dt: the decay time of the AR(2) pole fitted to the signal's autocovariance at lags ≥ 150 µs (0.3–0.9).
- *Window:* the 10 ms ending 50 ms before loss (t_quench), in MAST M6–M7 equal-gap, same-day programme repeats.
- *Claim:* averaged over programme components, s is higher in the lost shot L than the linear extrapolation from its two earlier kept repeats. That is, E[D] > 0, with d = s_L − 2s_K1 + s_K2 (a positive case-minus-placebo contrast).
- *Population:* triplets in which at least two common probes show a resolvable in-band fluctuation in all three shots, and in which all three shots' measured current is within 10 % of programme.
- *Replication:* the same claim in M8–M9.

**Power, up front.**
- v1's Stage 1 measured the test's power on v1's generator: 330 components, 30 % of lost shots affected, a τ step at t_loss − 200 ms. Power was 0.23 / 0.61 / 0.93 at τ ×1.2 / ×1.5 / ×2, so 80 % power is reached at about ×1.8.
- That generator had little noise (in-band noise about 2 % of the mode's variance) and almost no abstention. The calibrated generator (0.11a) will give lower power; the figure goes into H1v2 (P1) and, for the real eligible graph, into 2.4.
- This is a scenario-specific benchmark, not an exclusion limit.
- Realised N and power are reported separately for H1, H2 and the joint replication C1; H1's power does not carry over to them.
- A null result leaves smaller effects, and effects confined to fewer shots, unresolved.

**What it is not:**
- **Not a damping or stability-margin claim.** A forcing-spectrum change at the mode frequency (S3b) moves s the same way, and the score assumes the forcing is broader than the line.
- **Not a claim about mode content.** With p = 2 the score summarises the in-band long-lag autocovariance by a single pole, so a change in the number or mix of in-band modes moves s in either direction. In v1, a second, less-damped mode in L lowered s by 0.39–0.45 (L4). A mode present in the kept repeats but absent from L is therefore expected to raise d (L4m).
- **Not free of amplitude effects.** When in-band noise is comparable to the fluctuation, s falls as the fluctuation's amplitude falls (3b.4). So a larger in-band amplitude in L, or a higher noise floor in its repeats, can raise d. The invariance gates test this only at the noise levels calibrated from the pool (0.11a).
- **Not a measure of decay times below about 200 µs.** The fit does not resolve them (3b.4).
- **Not a claim about windows without a resolvable fluctuation.** Those windows abstain.
- **Not a prediction, warning-time or per-shot claim; not causal; not prospective.**
- **Not a claim that L exceeds K1,** unless the wording rule holds.
- **Not a claim about other windows, leads or signals:** windows whose measured current is more than 10 % off programme, other leads, and other signals are all outside the claim.

| Item | Rule |
|---|---|
| Status | Retrospective, two-stage, protocol version 2 (v1 ended at NO SCORE). Everything is frozen at H0v2. Stage 1 produces PASS / NO SCORE / INCOMPLETE plus the KKK statistics and rates and the G1 calibration values. §2 uses these only through frozen rules (the calibrated G1, V8). Confirmatory code = the code at H3, run once. |
| Inputs | FAIR-MAST level 2: the stored five-channel array `magnetics/b_field_pol_probe_cc_field` (the geometry arrays cc_z, cc_r and cc_phi list 40 positions; which five are stored is not given) and `summary/ip` (measured current). Also: programmed current ip_ref; t_quench from `results/auto_labels/per_shot.csv`; the Paper B triplet file `results/twin_differences/triplets.csv`; `scripts/twin_check.py` (SHA-256 in 0.2(e)). |
| Score | C-A at p = 2 on the first-differenced signal (0.3–0.9), used only after PASS (0.15). |
| Splits | H1 (confirmatory): M6–M7. H2 (replication): M8–M9. M5 is excluded (NaN during plasma; digitiser step 2.3× noise). The 87 "Unknown" triplets are excluded. A component spanning both splits is excluded from both (audit: none). Pooled M6–M9 is descriptive. |
| E1 cohort | Paper B triplets with g1 = g0 = g ≤ 10 and all three shots on the same day. |
| Lead, window | t_loss = t_quench. t_e = t_loss − 50 ms on L's clock; K1 and K2 at the same t_e on their own clocks. I = (t_e − 10.15 ms, t_e]; t_j = t_e − jΔ, j = 0…999. No other lead is ever substituted. |
| E2 at risk | For each of the three shots: I ⊂ [FT_start, FT_end]; and \|\|Ip_meas(t)\| − \|ip_ref(t)\|\| ≤ 0.10·\|ip_ref(t)\| at every t of a 0.1 ms grid over I, both ends included. Ip_meas = `summary/ip`; both signals are linearly interpolated. A missing or non-finite value at any grid point makes the triplet ineligible. |
| E3 programme | For K1 and K2: \|\|ip_ref,K(t)\| − \|ip_ref,L(t)\|\| ≤ 0.05·\|ip_ref,L(t)\| at every t of a 0.1 ms grid over I, both ends included (linear interpolation). |
| E4 data | 0.4; at least 2 channels data-valid in all three shots. |
| E5 score | 0.8–0.9. C = channels valid in all three shots, including the resolvable-fluctuation rule. If \|C\| < 2 the triplet abstains; otherwise the shot score = the median over C. |
| Contrast | d = s_L − 2s_K1 + s_K2 (ln units). |
| Components | Connected components (shared shots) of each hypothesis's triplets that are eligible after E1–E5; each lies within one day. D_c = the mean of d over the component's triplets. |
| Test | T = the plain (unweighted) mean of D_c. One-sided sign flip with one sign per day, applied to all D_c of that day, B = 100,000: p = (1 + #{T_b ≥ T}) / (1 + B). If all D_c = 0, p = 1. The mean is centred under the null, but sign flips are not exact. Equal gaps cancel a common linear trend; they do not make component contrasts sign-symmetric, nor independent within an operating day. Flipping by day removes the need for within-day independence, not for symmetry, so size is validated (§2), not assumed. Seeds: rule G, stage "conf", streams "H1", "H2", "H3" and "LK1", rep 0. |
| Minimum N | H1 ≥ 50 components, H2 ≥ 30, H3 ≥ 50, each on ≥ 20 days. Below that the hypothesis is "not testable" (also declared before the run by 2.2). H1 not testable: neither H3 nor C1 can be claimed, and any H2 result stands alone. H2 not testable: H1 runs if otherwise validated, but C1 cannot be claimed. H3 not testable: H1, H2 and C1 are unaffected. There is no substitute lead, cohort, split or statistic. |
| Decision | H1: p < 0.05 → "positive case-minus-placebo contrast at 50 ms (M6–M7)". H2: the same rule on M8–M9, run whatever H1 shows. C1 "replicated" iff H1 and H2 both have p < 0.05 (intersection–union). H3 is tested only if H1 has p < 0.05, at α = 0.05 (fixed sequence). |
| H3 within-shot | t₀ = FT_start(L) + 30 ms, the same on all three clocks. The span (t₀ − 10.15 ms, t₀] must pass E2–E4 for all three shots, and t₀ ≤ t_e − 20.15 ms. C_w = channels valid in both windows of all three shots, with \|C_w\| ≥ 2. Δs = median_{C_w} s(t_e) − median_{C_w} s(t₀); d_w = Δs_L − 2Δs_K1 + Δs_K2. Test as above (day flips) on M6–M7. A rejection → "the contrast developed within the discharge, relative to early flat-top". M8–M9 is descriptive. |
| Wording | "L more persistent than K1" is stated only if, on the H1 set, the one-sided day-flip test of the component mean of s_L − s_K1 gives p < 0.05; it then carries the caveat that it contains linear drift. *V8 caveat:* if H1's V8 rejection rate exceeds 0.08 in either noise model (2.2), a positive H1 is reported with: "The test also rejected under a prespecified curvature scenario scaled to the KKK upper interval; this analysis does not separate the observed contrast from that scenario." *Mirror caveat:* if any mirror (L4m, N4m, N7m, N8m, N11m) has a rejection rate above 0.08 in H1v2 in either noise model, a positive H1 is reported with: "The test also rejected in a prespecified scenario in which the kept repeats, not L, carried [the scenario's change]; this analysis does not separate the observed contrast from that scenario." The trigger is conservative, since G1's graph is larger than the eligible one. A C1 "replicated" headline carries any triggered caveat, because two positive splits do not rule out a bias that can act in both. K3 is stated as "no positive KKK contrast detected". |
| Report | T, SE_flip = SD(T_b), z = T/SE_flip, the 95 % day-bootstrap percentile CI (10,000 resamples of days; stage "conf", stream "boot-Hx"), and exp(T). Separately for H1, H2 and C1: realised components, triplets and days, and the power and 80 %-power τ factor from 2.4. By role, lead and campaign: the invalid, no-resolvable-fluctuation, capped and abstaining fractions, and the E2 exclusions. T_KKK with its 95 % interval, and T − T_KKK with an independent two-sample day-bootstrap CI (descriptive). |
| Descriptive | The lead map from 10 to 200 ms in 10 ms steps, each lead with its own E1–E5; leads with fewer than 20 components are not shown. Unequal-gap triplets with g1/g0 ∈ [0.5, 2], using d_r = (s_L − s_K1) − (g1/g0)(s_K1 − s_K2). The 10 % trimmed mean of D_c, if reported. Pooled M6–M9. Per campaign. All labelled descriptive and retrospective. |
| Deviations | Logged with the reason and labelled. A deviating analysis never replaces the primary. |
| Gate | 0.15 PASS, then a §2 pass, before the run. |

**What a rejection means / does not mean.**

*What a rejection of H1 means:*
- Across M6–M7 programme components, consider the triplets in which at least two common probes show a resolvable in-band fluctuation.
- In those triplets, the lost shot's centre-column dB/dt fluctuations 50 ms before loss have a longer fitted decay time than the line through its two earlier same-day, equal-gap kept repeats predicts.
- The difference is larger than day-level sign symmetry allows at α = 0.05.
- The test's size was validated in §2 at noise levels calibrated from the pool, not assumed.

*What H2 and H3 add:*
- With H2, the same holds in campaigns that fixed nothing: Stage 1 reads no M8–M9 Mirnov data, and every rule is frozen at H0v2. But two positive splits do not rule out a bias that can act in both.
- With H3, the result is not explained by an L-only offset that lasts the whole discharge.

*What a rejection does not mean:*
- lower damping or an approach to marginal stability. In v1's pre-H0 checks, broad resonant forcing alone moved the score by +0.32 in s (v1 3b.1);
- that the in-band mode content is unchanged (3b.2);
- that the difference is not a change in in-band amplitude or noise floor, beyond what the invariance gates test at the calibrated noise levels (3b.4);
- that s warns of individual losses;
- that the change lies on the causal path to loss;
- that within-day shot-order curvature is excluded. The KKK interval does not bound curvature in the loss cohort; see the V8 caveat;
- that the kept repeats did not carry something L lacked; see the mirror caveat;
- that other leads behave alike.

*A non-rejection* is reported with the power at the realised N. It is not evidence of absence, and it leaves smaller effects, and effects confined to fewer shots, unresolved.

## 2. Validation gate

2.1 **Generator G2.** G2 is G1's calibrated base model: 0.11 and 0.11a, with the pole pairs, missingness rates and noise ratios from H1v2, in both noise models. It runs on the **real eligible graph from H2**: the actual triplets, shot numbers, gaps, days, shared shots and campaigns, and each triplet's E1–E4 status at 50 ms and at t₀.

E5 invalidity arises only from the calibrated model. v1 added the KKK channel-invalid rate on top, but the calibration now contains it. The statistics are exactly as in §1, including B = 100,000 day-level flips.

Variants (no planted L effect):
- **V0:** base.
- **V1:** linear log-drift of 5 %/shot (instead of 1 %), plus a per-component slope N(0, 0.02²) per shot.
- **V2:** centred random curvature: a per-component κ_c(n − m_c)² is added to ln γ, with κ_c ~ N(0, 0.001²) and m_c = the midpoint of the smallest and largest shot numbers of component c (= n_K1 for a single equal-gap triplet).
- **V3:** a random walk in ln γ with increments N(0, 0.02²) per shot number from n_c, plus a step N(0, 0.1²) between K1 and L in 30 % of triplets. With overlapping triplets the steps combine into one trajectory per component: W_c(n) = Σ of the increments up to n + Σ of the steps of the selected triplets whose L has shot number ≤ n; each shot reads W_c(its own n). Selection and step draws are made in canonical triplet order.
- **V4:** per-shot ln γ jitter of 0.1·t₃/√3 (heavy tails) instead of normal.
- **V5:** N11 on 50 % of L (specificity).
- **V6:** L only, on top of the base model. Each L channel-window is also made data-invalid with probability m_k and score-invalid with probability q_k (0.11a), independently, which roughly doubles L's invalid rates. In addition, 1 L channel is removed in 20 % of triplets (v1: L's invalid rate ×2, max 0.6, and 2 channels removed).
- **V7** (H3 only): γ_L × 0.7 over the whole discharge in 50 % of L.
- **V8** (reported): systematic same-direction curvature in shot order. κ(n − m_d)² is subtracted from ln γ of every shot n, where m_d is the midpoint of the first and last shot numbers of n's day. κ = U_KKK / (2ḡ²), where ḡ² is the mean over KKK components of their triplets' mean g².
  - U_KKK is the nominal calibration of this stress scenario. For an ideal score −ln γ + const, every triplet's d would gain exactly +2κg², and the KKK mean would gain exactly U_KKK.
  - This does not hold for the fitted, capped score after eligibility, so the realised simulated T is reported (2.2).
  - The KKK interval is not a bound on curvature in the loss cohort.
  - V8 is not run if U_KKK ≤ 0.
- **V9:** a shared within-day disturbance. Per day, one Gaussian random walk over shot number, with increments N(0, 0.05²) (SD ≈ 0.2 across a median day), is added to ln γ of every shot of that day. A constant day offset would cancel in d; the walk is the part that does not.

2.2 **Numbers.**

*Cells:* R = 2000 reps per gated cell. The gated cells, each run under both noise models, are {H1, H2} × {V0–V6, V9} and H3 × {V0–V7, V9}: 50 cells.

*Evaluability:* a rep is evaluable if it meets the hypothesis's minimum N (components and days), not all D_c are 0, and its flip variance is nonzero.

*Feasibility first:*
- If a hypothesis's V0 evaluable fraction is below 0.95 in either noise model, that hypothesis is not testable, and this is declared before the run.
- This is a feasibility outcome, not a calibration failure. The hypothesis's cells are not gated, and the Minimum N row's consequences apply.
- Once a hypothesis clears V0 feasibility, any other gated cell of it with an evaluable fraction below 0.95 FAILS.

*Pass rule:* a cell passes iff R_e ≥ 1900, the Clopper–Pearson rule holds on the R_e evaluable reps, and z̄ + 1.645·s_z/√R_e ≤ 0.24 (all as in 0.12). A V5 rejection is a specificity failure, not a false positive; it fails the cell all the same.

*Reported per cell:* R_e, and the rejection rate among evaluable reps and over all reps.

*Gate sensitivity:* at R_e = 2000, rule (ii) passes a test of true size 0.05 / 0.06 / 0.07 / 0.08 with probability 0.99994 / 0.965 / 0.49 / 0.043.

*V8:* 400 reps, H1 and H2, both noise models. Reported: the rejection rate among evaluable reps, and the realised simulated mean of T beside its nominal value (2κ times the mean over the hypothesis's components of their triplets' mean g²). If H1's V8 rate exceeds 0.08 in either model, the V8 caveat applies (§1 Wording).

2.3 **Seed rule G.** `numpy.random.SeedSequence(int(hashlib.sha256(f"SensorA-P2|{stage}|{stream}|{rep}".encode()).hexdigest(), 16) % 2**128)`, with bit generator PCG64.
- stage ∈ {S1, S2, conf};
- stream = the scenario, variant, hypothesis or calibration name;
- rep = 0, 1, ….

v1 used the prefix "SensorA-v2|". "P2" names protocol version 2, so the new prefix cannot be confused with v1's "v2". Stage names are unchanged. The prefix alone makes every stream differ from v1's, including the KKK placements, so a separate placement stage such as "S1v2" is not needed. The rule is fixed now and never redrawn.

2.4 **Report (not gates).**

*Power:* on the base model, both noise models, 400 reps each. The planted effects are τ ×1.2, ×1.5 and ×2 in 30 % of L, as a step at t_loss − 200 ms or a ramp over the last 200 ms. Reported for H1, H2, C1, H3, and H3 given H1:
- power;
- the step τ factor with 80 % power, separately for H1, H2 and C1 (interpolated in ln factor; "> 2" if not reached);
- the median realised components, triplets and days.

*Coverage* of the 95 % day-bootstrap CI:
- Against 0 only where 0 is the target of the implemented contrast: H3 in V0–V4, V6, V7 and V9. There every shot is stationary within the discharge, so a shot's two windows have the same score distribution.
- Everywhere else, the simulated mean of T is reported separately and coverage is measured against it. This covers all H1 and H2 cells (the base shot-order drift cancels exactly only for an ideal score linear in ln γ), H3 in V5, V8, and the ×1.5 step (2000 separate reps).

2.5 **Stop rules.**
- **Any H1 or H2 cell fails:** STOP. There is no confirmatory run; H3 is recorded; any later analysis needs a new protocol version and is labelled exploratory.
- **Only H3 cells fail:** H3 is dropped ("not validated"); H1 and H2 proceed.
- **A hypothesis is not testable (2.2):** it is not run, with the consequences in the Minimum N row.
- **Validation cannot be completed:** it is recorded INCOMPLETE, and no confirmatory score is opened (0.18).
- **V8 and the mirrors** never stop anything.

Nothing is re-tuned after any gate result. A validation failure never switches the contrast, lead, cohort, score, observable, order, channel rule or flip unit.

## 3. Changes from v1

| # | Change | Where | Why (evidence) |
|---|---|---|---|
| 1 | Observable: the first difference of the stored signal (dB/dt); span 10.15 ms | 0.3–0.5; Claim; Score | v1: power below 3 kHz dominated B; K1 0.065; channel-invalid rate 0.68. Differencing moves no pole and suppresses slow content. v1's N4 and N7 shifts appeared on B, not dB/dt. Exploratory K1: 0.80 (3b.1). |
| 2 | Minimum common channels 2 (was 3), in 0.9, E4, E5 and H3 | 0.9; E4; E5; H3 | Channels 0–1 are mostly missing, and channel 4 is valid in only 0.47 of windows, so a minimum of 3 is infeasible. E4 must match E5 (3b.6). |
| 3 | τ̂ < 50 µs = no resolvable fluctuation (invalid); the floor at ln 0.02 is removed | 0.8 | Floored windows carry the signature of a white in-band spectrum; censoring turns a noise floor into a persistence value (3b.3). |
| 4 | K2 counts capped scores only | 0.13 | Follows from 3. |
| 5 | K1 ≥ 50 % (was 80 %) | 0.13 | 3b.10; open choice 4a-A. |
| 6 | L4's expected sign corrected; the claim excludes mode-content changes in either direction; L4m reported; L4's second mode at f/1.5 when 1.5f > 34 kHz | §1; 0.11 | v1: L4 lowered s by 0.39–0.45. The calibrated f reaches 33 kHz (3b.2). |
| 7 | G1 calibrated to the pool (new 0.11a): poles drawn from the pool's valid scores; channel missingness per day; a per-channel noise ratio fitted to each channel's invalid rate (v1: 0.3 for every channel) | 0.11; 0.11a; 0.15–0.17 | The pool's f\* ≈ 23 kHz, against G1's 10 kHz. The score depends on amplitude at realistic noise levels, which v1's generator could not show (3b.4, 3b.5). |
| 8 | G1 noise models (a) integrated coil and (b) direct replace the observables B and dB/dt | 0.11; 0.12; 2.1–2.2 | The pipeline now differences; OPEN 4b-1 (3b.7). |
| 9 | N10 removes 1 L channel (was 2 of 5); V6 likewise | 0.11; 2.1 | Only channels 2–4 are always recorded. With a minimum of 2 common channels, removing 2 would mostly force abstention, so the cell would test abstention instead. |
| 10 | Mirrors L4m, N4m, N7m, N8m and N11m reported; mirror caveat added | 0.11; Wording; rejection paragraph | v1's strongly negative L-only shifts imply positive d when the change sits in the repeats (3b.9). |
| 11 | R0's control runs on v1's base generator; R0 under the calibrated G1 is reported | 0.14 | R0's N3 bias depends on f and on the noise model (3b.8). |
| 12 | G2: invalidity comes from the calibrated model only; V6 restated | 2.1 | The calibration already contains the pool's invalid rates. |
| 13 | Seed prefix "SensorA-P2\|"; fresh KKK placements | 2.3; 0.10 | No v1 stream is reused (3b.12). |
| 14 | Blinding restated; exploratory analysis disclosed and hashed | Header; 0.1; 0.2(f); §5 | The v1 pool data and the feasibility analysis were seen. |
| 15 | Power paragraph: v1's measured power replaces the planning figure | §1 | H1: 0.23 / 0.61 / 0.93 → 80 % at about ×1.8. |
| 16 | Claim and exclusions: dB/dt, the resolvable-fluctuation population, and the amplitude and resolution limits | §1 | 3b.3, 3b.4. |
| 17 | Records H0v2 and H1v2; the 0.18 benchmark is redone, covering 0.11a and the mirrors | Header; 0.16–0.18 | New protocol version. |
| — | **Unchanged:** the estimand d; E1; the splits; the 50 ms lead; E2 and E3; FIR, detrend, lags 15–80, p = 2, band 3–34 kHz and cap; zero-order hold; KKK selection, counting levels and minimum (100 evaluable components on 75 days); K2's 10 % and K3; day flips with B = 100,000; the 0.12 gates and thresholds; R = 2000; the §2 variants (except V6), cells and thresholds; V8 and its caveat; the H2 audit; the H3 design; minimum N; the decision rules; the order of operations; the INCOMPLETE rule | | v1 3b; 3b.11, 3b.12 |

## 3b. Choices and why

v1's 3b (H0) stands for every unchanged choice; only new or changed choices are argued here.

*"Checked"* means the synthetic design checks made while drafting this revision. They used no real data, and ran single-channel windows at δ = 2 µs through the v2 pipeline, with 600–4000 windows per condition. The *in-band noise ratio* is the variance of the instrument noise after the filter divided by the mode's variance.

1. **dB/dt.**
   - (i) Differencing multiplies the transfer function by (1 − z⁻¹). It adds a zero at z = 1 and moves no pole, so a damped mode's decay time is the same on B and dB/dt, and the long-lag recursion of 0.6 still holds.
   - (ii) Differencing weights the spectrum by about (2πf)². This suppresses the sub-3 kHz content that dominated B in v1, by (f/3 kHz)² relative to the band. On B, 0.68 of channel-windows were invalid, mostly out of band or with real roots.
   - (iii) v1's own specificity cells shifted s strongly on B for N4 and N7, but not on dB/dt.
   - (iv) The integrated-coil noise model produces the same kind of failure on B (checked). With white noise in dB/dt at only ~5 % of the mode's in-band variance (τ = 500 µs):
     - v1's B score was valid in 50 % of windows at 15 kHz and in 9 % at 23 kHz, mostly lost to real roots;
     - the dB/dt score was valid in 100 %.
   - (v) The exploratory K1 went from 0.065 (B) to 0.80 (dB/dt, minimum 2 channels). That figure informed the choice, so it is not a test of it.
   - Other arrays are not usable (§5).
2. **L4: reword the claim and keep p = 2.**
   - A single-pole summary of two in-band modes is not the decay time of either mode. In v1 a second, less-damped mode lowered s by 0.39 (B) and 0.45 (dB/dt); in the drafting checks it lowered the v2 score by 0.47 to 1.22. v1's sentence "a new, less-damped mode also raises s" was wrong.
   - The exclusion now says a change in the number or mix of in-band modes moves s either way. L4m shows the direction that produces a positive d.
   - Tracking the least-damped in-band pole at p = 4 was checked and rejected:
     - on L4 it moved s by between −1.18 and +0.19, against a true +0.69;
     - under N8's bursts it moved s by +0.47, a positive response to L-only bursts that would fail N8;
     - this adds to v1 3b.1: p = 4 is noisier, and p = 6 picks spurious near-unit poles, which a least-damped rule would select.
   - L4 and L4m are reported, not gated. They add or remove a pole, so they are neither invariance nor fixed-damping cases.
3. **No resolvable fluctuation → invalid; the floor is removed; K2 counts the cap only.**
   - *The signature.* A flat (white) in-band spectrum gives this fit f\* of 15–28 kHz (5–95 %; median 22.7 kHz) and τ̂ of at most 35 µs (median 10.5 µs; 99th percentile 24 µs), with 22 % real roots (4000 windows, checked). That is the signature of the pool's floored dB/dt windows: f\* ≈ 23 kHz, τ̂ ≤ 20 µs, on channels 2 and 4.
   - *Why invalid, not floored.* Such a window has no in-band fluctuation above a white floor, and a weak persistent mode can sit beneath it. Its τ̂ therefore says nothing about persistence. Censoring it at ln 0.02, as v1 did, turns a noise floor into a persistence value whose share moves with the noise-to-fluctuation ratio.
   - *Why 50 µs.* The threshold sits above every white-floor fit (the maximum was 35 µs). It is also the decay time whose correlation at the first lag used (150 µs) is e⁻³ ≈ 0.05, comparable to the sampling error of a 1000-point autocorrelation. It was not chosen from the 12.4 % floored figure; the share of valid scores below 50 µs is not known (OPEN 4b-6).
   - *The top stays censored.* A fit at the cap has strong long-lag correlation, so "at least this persistent" is information.
   - *K2 and K1.* K2 now counts only the cap. The no-resolvable share is reported, and it enters K1 through validity.
4. **What the score cannot measure.**
   - (i) **Resolution.** The fit does not resolve decay times below about 200 µs. Without noise, at 23 kHz:
     - true τ of 50, 75, 100 and 200 µs gave median τ̂ of 280, 317, 268 and 266 µs;
     - true τ of 500 and 1000 µs gave 520 and 1004 µs.

     Below that range the fit follows the sampling noise of ĉ(k), so s is not monotone in τ.
   - (ii) **Amplitude.** Where in-band noise is comparable to the fluctuation, s falls with the fluctuation's amplitude. The cause is errors-in-variables attenuation of a regression on noisy autocovariances. At τ = 500 µs and 23 kHz, the mean s was:
     - −0.60 for in-band noise ratios up to 0.19;
     - −0.81 at a ratio of 0.76;
     - −1.82 at 3.0.

     At τ = 100 µs it already fell from −1.23 to −1.37 between ratios of 0.012 and 0.19. So a larger amplitude in L, or a higher noise floor in its repeats, can raise d. A sub-3 kHz background with a 1/f² tail acts the same way: after differencing, its tail becomes a white floor. A 300 Hz Lorentzian background with 10× the mode's SD in B lowered s by about 0.6 at 23 kHz (checked).
   - v1's generator (noise ratio ≈ 0.02, τ = 500 µs) sat where neither (i) nor (ii) shows. That is why its invariance gates could pass without testing them.
   - Neither limit is removed by raising the τ̂ threshold to 150 µs, which left a −0.19 shift at a ratio of 0.76, or by a coherence threshold (checked). So v2 tests these limits (3b.5) and the claim names them, rather than claiming them away.
5. **Calibration of G1 (0.11a).**
   - The invariance gates are informative only at the real noise levels (3b.4).
   - Without any contrast, the pool gives per-channel missingness, per-channel invalid rates and the pole positions of the valid scores.
   - As in v1, the noise is set relative to each component-channel's baseline mode SD. So on a given channel every component has the same signal-to-noise ratio, and only that ratio is calibrated: one ratio per channel and model, fitted to one rate, on a fixed grid, by a rule fixed now.
   - G1 plants a mode in every window, so it attributes every invalid score to noise. If some real windows have no in-band mode at all, the calibrated ratio is higher than the real one behind the valid windows. That exposes the invariance gates to more amplitude dependence, not less.
   - Planting the pool's (f\*, τ̂) as the true poles is a plug-in. Where real decays are below the resolution limit, τ̂ overstates them (4(i)), and G1 will then understate the amplitude dependence. The pool's spread of τ̂ also includes estimation noise. H1v2 shows the simulated and pool τ̂ side by side (OPEN 4b-5).
   - The constant ratio across components and the day-level missingness are assumptions carried over from v1's structure, not fitted (4a-E).
6. **Channels: all five, at least two common.**
   - Channels 0 and 1 have valid data in only 40 % and 27 % of windows (mostly all-NaN; channel 1 also has flat runs).
   - Channels 2–4 are always recorded, but channel 4 gives a valid dB/dt score in only 47 % of windows. v1's minimum of 3 would need all of channels 2–4 valid in all three shots, so it is infeasible.
   - 2 is the largest feasible minimum, and it keeps the score supported by more than one probe.
   - A minimum of 1 (K1 0.96) is rejected. With channel agreement at ρ ≈ 0.3–0.4, a single probe mostly reflects its own variation, and a probe-specific artefact would carry the shot score alone.
   - A fixed subset (channels 2–3: K1 0.74) is rejected. It discards channels 0, 1 and 4 when they are valid, and the subset would be chosen from the pool's rates. The common-channel rule already uses the same channels for all three shots.
   - E4 and H3's C_w use the same minimum, so the blinded audit cannot exclude a triplet that E5 could score.
7. **Two noise models.**
   - OPEN 4b-1 is not settled.
   - Model (a) explains the pool better: it produces both the real-root failures on B (3b.1(iv)) and the white-floor signature of the floored windows (3b.3).
   - A direct B measurement with white noise, model (b), is not excluded, and it behaves differently. Its noise is blue after differencing, so noise-only windows fall out of band (99 % above 34 kHz, checked).
   - v1 ran every gate on both observables; v2 runs every gate on both noise models.
8. **R0 on v1's base generator.**
   - R0's frequency-drift bias depends on where the mode sits relative to its Butterworth filters, and on the noise model. For f ×0.7, its mean shift was +0.05 to +0.08 at 10 kHz, but between −0.10 and +1.38 at 23 kHz (checked).
   - So, under the calibrated generator, R0 might fail to fail N3 for reasons unrelated to the suite's sensitivity.
   - The control's job is to show that the gate machinery detects a known small positive bias. It is therefore run where v1 established that bias (rejection rate 0.30, R_e = 2000).
9. **Mirrors: reported, with a caveat.**
   - A one-sided gate on an L-only change cannot fail when the change lowers s. v1's specificity cells did lower it strongly (N4, N7, N8 and N11 on B; N8 also on dB/dt), and so did L4.
   - If the same change sits in the kept repeats instead of L, d ≈ −(that shift) > 0. Examples: bursts or a second mode present in K1 and K2 and absent from L.
   - This is physically plausible, because a lost shot can leave a regime its repeats stayed in.
   - No passive single-window score separates this case, just as none separates S3b or V8. So, as with V8, the mirrors are reported, and a positive result carries a caveat when they reject. Gating them is open choice 4a-B.
10. **K1: a majority, not 80 %.**
    - K1 is not a validity gate:
      - abstention is decided per triplet by the common-channel rule, so it never removes one role's shot alone;
      - role-dependent abstention is gated through V6 and the invariance cells;
      - abstention is reported by role.
    - What K1 must still ensure is that the score is defined on most kept triples, so that the claim covers the typical triple, not a minority. "Most" means a majority.
    - The 0.80 threshold entered in an early pre-H0 draft of v1, before any pool data were read, with no stated basis.
    - The pool sat at 0.78 and 0.83 (design and check halves) under v1's floor rule. On the same placements, the no-resolvable rule of 0.8 can only lower K1. Keeping 0.80 would make Stage 1 fail on the threshold rather than on the score.
    - This choice was made knowing those figures (4a-A).
11. **Band, order and lags unchanged.**
    - Differencing moves no pole (3b.1).
    - The first lag is tied to the filter memory T_h, which is unchanged.
    - The band edges are tied to the filter's flat pass-band (34 kHz) and to excluding slow content (3 kHz).
    - In the pool, the pole moved from ~9 kHz (B) to ~23 kHz (dB/dt). For a single mode that cannot happen, so the shift reflects the spectral weighting of broad content; it is not a reason to move the band.
    - Lags 15–80 do not resolve short decays (3b.4). But the first lag cannot move below T_h, and a longer window would be a different study.
    - p = 2: see 3b.2 and v1's 3b.1.
12. **Kept KKK rules.**
    - **The minimum (100 evaluable components on 75 days).** It serves K3's precision and V8, neither of which depends on the observable. The pool gave 258 components on 182 days with a minimum of 2 channels, under v1's floor rule.
    - **Fresh placements.** These come through the new prefix. A v2 KKK that reused v1's draws would reuse windows whose validity had already been analysed.

## 4. OPEN

**4a. Open choices.** These are judgement calls the evidence cannot settle. Settle them before H0v2.

- **A. K1 threshold.** Options:
  - 0.5, as chosen (3b.10);
  - keep 0.80. Stage 1 then very likely stops on K1, because on the same placements the v2 validity rule can only lower the 0.80 measured under v1's floor rule;
  - a value in between.
- **B. Mirrors: reported with a caveat (3b.9), or gated.**
  - Gating is the stricter reading of v1's own specificity group.
  - On v1's evidence, N8m and L4m may reject. If they are gated, v2 would then stop unless the score is made robust to bursts and mode changes, which means a new score.
- **C. τ̂ threshold: 50 µs (3b.3) or 20 µs (v1's floor value).** At 20 µs, about 2 % of white-floor windows would stay valid (checked).
- **D. G1's planted decay times.**
  - The current rule is the plug-in τ̂ (3b.5).
  - The alternative adds a reported short-decay variant of N1, with every planted τ ×0.3, to show the amplitude dependence if real decays lie below the resolution limit (OPEN 4b-5).
  - The variant is not added, because it would test a regime the pool may not be in.
- **E. G1 structure that the pool's figures do not fix.**
  - Missingness of channels 0–1 is drawn per day, as a hardware state. Per-shot draws would lower the simulated co-validity.
  - The noise ratio is constant across components on a channel (v1's structure). The alternative is absolute noise per channel with amplitudes varying across components, which spreads the signal-to-noise ratio and puts some components deeper into the amplitude-dependent regime (3b.4). Choosing it would also mean fixing how the mode's amplitude is defined (innovation SD or stationary SD in B).
  - Either way, H1v2 shows simulated against pool co-validity and rates.
- **F. Positive control.** R0 is kept on v1's configuration (3b.8). The alternative is a planted bias of known size inside the calibrated generator (e.g. +0.05 in s in 50 % of L, which must fail the gate). It would test the suite's sensitivity where the suite is actually used.

**4b. Open facts.**
1. **Is the stored signal B, or a digitally integrated dB/dt?** *Settled (§5.2b):* on channels 2 and 3, dB/dt is flat from 50 to 250 kHz while B keeps falling. The stored signal behaves as an integrated coil signal with a white dB/dt floor (model a). Channel 4 is noise-dominated in band.
2. **Channel positions.** Which 5 of the 40 cc positions are stored, and is the index-to-probe mapping the same in all M6–M9 shots?
3. **Acquisition details.** *Cadence settled (§5.2b):* 2 µs in all 300 sampled windows. Still open: the acquisition anti-alias filter and the digitiser-step/noise ratio (G1 assumes 0.5; N6 tests 1.0).
4. **Measured current.** The availability and cadence of `summary/ip` in the windows, and the normal flat-top control error. Is 10 % adequate?
5. **Are the pool's real decay times above the resolution limit (~200 µs)?** *Settled (§5.2b): no.* 76 % of valid τ̂ lie below 200 µs, and only 4 % lie in 250–320 µs. The question posed here was the wrong one: in this regime the fit's output depends on the in-band variance share of any long-lived component as much as on its decay time (FINDING_A.md).
6. **K1 under v2's rules.** *Settled (§5.2b):* K1 = 0.188 (design 0.179, check 0.202), far below 0.50. The draft's relaxation of K1 (3b.10) would not have rescued v2. It would only have admitted windows where the score is not monotone in τ.
7. **Eligible counts.** The eligible components, triplets and days after E2–E4 (H2) and after E5 (confirmatory run only).
   - E1 gives 355 / 330 / 205 in M6–M7.
   - E1 gives 130 / 121 / 89 in M8–M9.
8. **The 0.18 benchmark for v2,** to be measured before H0v2.
9. **The exploratory files and their SHA-256.** *Listed in §5.3.*

## 5. Exploratory analysis and v1 record used in this design

**5.1 From v1's H1 (commit 40894e9).**

*Synthetic results:*
- All 24 gated cells passed (rejection rates 0.037–0.054; 2000 reps each).
- R0 failed N3 (0.30; R_e = 2000).
- P1 step power (30 % of L affected; 330 components): 0.23 / 0.61 / 0.93 at ×1.2 / ×1.5 / ×2.
- L4 lowered s by 0.39 (B) and 0.45 (dB/dt).
- L5: null.
- N4, N7, N8 and N11 gave strongly negative shifts on B; N8 did so on dB/dt as well.

*KKK counts and gates:*
- The metadata level gave 1083 triples, 285 components and 214 days, the same as the pre-H0 count; 985 triples were placed.
- 64 triples (6.5 %) had three valid shot scores, so K1 failed.
- That left 46 evaluable components on 37 days, so STOP.
- K2 = 0.094.

*Invalidity and other KKK figures:*
- The channel-invalid rate was 0.68. By reason:
  - data missing > 1 %: 3552 (channels 0 and 1 are all-NaN in about 60 % of windows);
  - pole out of band: 3301;
  - real roots: 2850;
  - flat run (channel 1): 371.
- Valid f\*: median 10.3 kHz.
- Correlation of s between the t_e and t_e − 20 ms windows: 0.53.
- Median channel Spearman ρ: 0.145.

**5.2 Exploratory feasibility** (`preregistration/sensor_a/exploratory/v2_feasibility/`, commit 5aae866).

*Method:*
- Pool only, with the frozen v1 pipeline and the frozen v1 KKK placements. It reproduces H1 exactly.
- Pool days were split by sha256(day) parity into a design half (114 days) and a check half (89 days).
- No contrast was computed.

*dB/dt* (the first difference of the filled native samples, before the FIR):
- All channels, minimum 2: K1 = 0.78 (design half), 0.83 (check half), 0.80 on the full pool (258 components on 182 days).
- Minimum 1: K1 = 0.96 (263 components on 198 days).
- Channels 2–3 only, minimum 2: K1 = 0.74.

*Per channel* (data valid / valid score on B / valid score on dB/dt):

| Channel | Data valid | Valid score, B | Valid score, dB/dt |
|---|---|---|---|
| 0 | 0.40 | 0.04 | 0.28 |
| 1 | 0.27 | 0.14 | 0.12 |
| 2 | 1.00 | 0.50 | 0.90 |
| 3 | 1.00 | 0.74 | 0.95 |
| 4 | 1.00 | 0.18 | 0.47 |

*Other dB/dt figures:*
- 12.4 % of valid channel scores were capped or floored. Most were floored (τ̂ ≤ 20 µs), on channels 2 and 4.
- f\* median ≈ 23 kHz (5–95 %: 10–33 kHz), against ≈ 9 kHz on B.
- Window correlation: 0.53 on dB/dt, against 0.57 on B.
- Spearman ρ among channels 2–4: 0.3–0.4.

*Other arrays:*
- Outboard `omv` (3 channels): K1 ≤ 0.15.
- Toroidal `cc`: absent in 959 of 1586 shots; K1 ≤ 0.32.
- `ccbv`, `obv` and `obr`: ~0.2 ms cadence.

The design/check split plays no role in v2. Both halves were seen, and Stage 1 v2 uses the whole pool with fresh placements.

**5.2b Addendum: open facts of draft 1** (`feas_v2rules.py`, commit 5aae866). Same windows as 5.2 (frozen v1 placements, window ending at t_e); no new reads, no contrast.

*Under draft 1's rules* (dB/dt, τ̂ < 50 µs invalid, no floor, at least 2 common channels):

| Half | K1 | Components | Days |
|---|---|---|---|
| Design | 0.179 | 58 | 49 |
| Check | 0.202 | 54 | 44 |
| All | 0.188 | 112 | 93 |

- 46 % of in-band dB/dt poles have τ̂ < 50 µs; 12 % have τ̂ < 20 µs.
- Share of data-valid windows with no resolvable fluctuation, channels 0–4: 0.21 / 0.22 / 0.51 / 0.37 / 0.22.
- Valid score rate, channels 0–4: 0.19 / 0.06 / 0.39 / 0.58 / 0.25.
- K2 (capped only) = 0.004.

*Valid τ̂ quantiles:*

| Quantile | 5 % | 10 % | 25 % | 50 % | 75 % | 90 % | 95 % |
|---|---|---|---|---|---|---|---|
| τ̂ (µs) | 53 | 56 | 68 | 100 | 192 | 407 | 656 |

76 % lie below 200 µs, 4 % in 250–320 µs and 7.5 % above 500 µs.

*Cadence:* 2 µs in all 300 sampled windows.

*Spectra* (median relative PSD at native rate, 300 windows):
- Channels 2 and 3: dB/dt is flat from 50 to 250 kHz (about 1 × 10⁻³ per bin) while B keeps falling. That is a white dB/dt floor (model a).
- In band (10–34 kHz): a broad hump 2.5–4.5 times the white level, with no narrow line in the median.
- Channel 4: dB/dt rises up to 100–150 kHz and is noise-dominated; its in-band level is at or below the white level.

| Band | ch 2 dB/dt | ch 2 B | ch 3 dB/dt | ch 3 B | ch 4 dB/dt | ch 4 B |
|---|---|---|---|---|---|---|
| 1–3 kHz | 3.0e-4 | 2.7e-2 | 1.1e-4 | 1.7e-2 | 1.9e-4 | 1.7e-2 |
| 3–10 kHz | 1.2e-3 | 1.3e-2 | 6.1e-4 | 9.1e-3 | 1.5e-4 | 1.8e-3 |
| 10–20 kHz | 2.6e-3 | 5.2e-3 | 3.4e-3 | 9.9e-3 | 2.8e-4 | 4.7e-4 |
| 20–34 kHz | 3.7e-3 | 2.5e-3 | 4.6e-3 | 4.6e-3 | 5.6e-4 | 2.8e-4 |
| 34–50 kHz | 2.0e-3 | 5.2e-4 | 1.7e-3 | 6.6e-4 | 7.4e-4 | 1.6e-4 |
| 50–100 kHz | 9.6e-4 | 8.0e-5 | 8.2e-4 | 1.1e-4 | 1.3e-3 | 1.0e-4 |
| 100–150 kHz | 9.4e-4 | 2.9e-5 | 8.4e-4 | 4.3e-5 | 1.7e-3 | 5.0e-5 |
| 150–200 kHz | 1.0e-3 | 2.0e-5 | 9.1e-4 | 2.9e-5 | 1.6e-3 | 2.9e-5 |
| 200–250 kHz | 1.2e-3 | 2.0e-5 | 1.0e-3 | 2.5e-5 | 1.4e-3 | 2.0e-5 |

**5.3 Files** (`preregistration/sensor_a/exploratory/v2_feasibility/`, commit 5aae866):

| File | SHA-256 | Content |
|---|---|---|
| README.md | 4ea809590f51a36d0777078e689cd075f9390d6538efd6800d1fe2b0b9712b77 | Method, results, addendum |
| feas_read.py | 53c8dedfab065a0bf70f8fd67de6651ec3a5c3c0aec2c61103d43ecd550e94a4 | Pool window reader (allow-list, logged) |
| feas_score.py | 8520dfdf79de0728183b9c646d9f43cc73675df43f90f644de280d1557aa603b | Raw AR(2) poles per channel-window |
| feas_agg.py | f21092cf5dcedf892517ef40b97e0f3928cd061e0126a5d2f8e1edde61eade8a | Variant table, design/check halves |
| feas_v2rules.py | 3777eedf303dfcc3edd2ce36395ab5aaf2f5f29c8fcd6a22515cd580d3d02f8a | Open facts of draft 1 |
| feas_v2rules_output.txt | 8c6d3634df79299a91026eec2b52a22c22f80551280a62e80f27f23e3d2d352a | Its output |
| feas_table.csv | dad976890056f821824b1918088e9ef97c2078ae1075d8aa1d045dfc4dfc7bfd | Variant table |
| chan.parquet | e6e962bdb0fb3cb9af7822ac3912fe8a81348114bbdc1f6e97f4d2fc4cc65490 | Per channel-window poles |
| read_log.csv | fdaf25887ce6796e0a10dacd0d7bc5378b88e9e020b1c0ddf45138da85de49cd | 4758 reads, 1586 pool shots, all on the allow-list |

The saved raw windows (about 0.9 GB) are not committed; `feas_read.py` reproduces them.

**5.4 What each informed.**
- Channel availability and per-channel rates → all five channels with a minimum of 2, and E4 (3b.6); m_k and q_k (0.11a).
- K1 and f\* on B versus dB/dt, and v1's N4 and N7 shifts → the observable (3b.1).
- The floored windows' signature → the no-resolvable rule and K2 (3b.3).
- K1 under the channel variants → K1's threshold (3b.10).
- f\* ≈ 23 kHz → G1's poles come from the pool, not from 10 kHz (0.11a).
- Other arrays → not used.
- The addendum (5.2b) → this draft parked, and FINDING_A.md.
- v1's H1:
  - L4 → the claim wording and L4m (3b.2);
  - the specificity shifts → the mirrors (3b.9);
  - R0 at 0.30 → R0 kept on v1's configuration (3b.8);
  - P1 power → the power paragraph;
  - the KKK counts → the minimum kept (3b.12).

**5.5 v1's pre-H0 count log** (FREEZE_SHEET_A.md §5: the E1 and KKK metadata counts and the file hashes) stands unchanged.
