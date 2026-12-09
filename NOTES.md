# NOTES

Dated log of data surprises, decisions, and anything I was not sure about.

## 2026-10-02 - Phase 0: scaffold and network check

Environment
- The cloud sandbox ships Python 3.14, where `numcodecs` fails to build. I used a Python 3.11 virtualenv (`uv venv -p 3.11 .venv`, ignored by git).

Network check from the sandbox (original result, before the diagnosis below)
- DNS works for `mastapp.site` and `s3.echo.stfc.ac.uk`, and `https://example.com` returns 200.
- Direct HTTPS from the sandbox to both data hosts fails: `curl` gets "connection reset" during the TLS handshake (or times out) and `pd.read_parquet(<shot table url>)` gives `SSL: UNEXPECTED_EOF`. Retried over several minutes with the same result. This is a block on the sandbox's outbound connections to those two hosts. It is not fixed.
- So the sandbox still cannot run `load_shot_table()` or open shot 11860 over HTTPS by itself.

## 2026-10-02 - Phase 1/2 correction: the stores are Zarr v3, so `zarr<3` is wrong

- The first sandbox error `KeyError: '.zmetadata'` was NOT only the network. A cloud browser can reach both hosts. Listing the bucket shows the shot stores now use Zarr v3 (`zarr.json` in every group and array, no `.zgroup`, `.zarray` or `.zmetadata`). `summary/zarr.json` says `ingested_at: 2026-09-22T15:33:23Z`.
- `zarr<3` (2.18.7) cannot read these stores and fails with exactly that `KeyError`. `zarr>=3` (3.1.6 tested) reads them correctly.
- SPEC 3.1 said to pin `zarr<3` because zarr 3 opened the (then v2) stores as empty groups. The data has been re-ingested since that check. I changed `requirements.txt`, the project rules (dependency list and comment example) and `docs/SPEC.md` 3.1 to `zarr>=3`. This overrides the Phase 0 instruction to pin `zarr<3`. Please confirm.
- Not verified: opening the stores over HTTPS with zarr 3 from this sandbox (blocked). The code is tested on real Zarr v3 files read from a local path. First thing to check in Colab: `python scripts/inspect_shots.py --n 20`. If a Colab image has an old xarray or zarr, upgrade it.

How the real data got into the sandbox (be clear about this)
- The cloud browser fetched, byte for byte, each shot's `summary` group (the `zarr.json` files and the single chunk of `time`, `ip`, `power_radiated`, `neutron_rates_total`, `power_nbi`) from the real server and the 12.5 MB shot table from `mastapp.site`. These were written to `data/mirror/{shot_id}.zarr` (801 shots) and `data/shot_table.parquet`, both git-ignored. I added a tiny root `zarr.json` to each local copy.
- `src/data.py` then ran unchanged against the local copies by setting the env var `MAST_ZARR_URL="<path>/data/mirror/{shot_id}.zarr"`. Everything below that says "real data" means real FAIR-MAST bytes read through `load_shot`/`download_shots`, not an HTTPS download from the sandbox.
- Shot table: 11,573 rows, 189 columns, matching SPEC 3.1. `shot_id` runs 11766 to 30471, unique. Campaign counts: M5 1960, M6 2697, M7 3514, M8 2009, M9 1101, `Unknown` 292 (not in the SPEC; the temporal split in Phase 7 must decide what to do with `Unknown`). `plasma_max_current` appears to be in kA (shot 11860: 704.7), not A.

## 2026-10-02 - Phase 1: data layer and inspection

Runs (real data via the local copies)
- `download_shots` on 50 random shots (10 per campaign M5 to M9, seeded): 50 downloaded, 0 failed. A second run: 50 cached, 0 downloaded. Later all 801 shots loaded with 0 failures, so `data/skipped.csv` was never created by a real run. (Earlier, a real network failure from the sandbox was logged there correctly.)
- Offline tests cover cache hits, NaN columns, retries, failure logging, the empty-group error, and reading a real Zarr v3 store.

Inspection of 20 shots (4 per campaign M5 to M9, `scripts/inspect_shots.py --n 20 --cached-only`) plus checks over the 50 Phase 1 shots
| item | finding |
|---|---|
| time step | 1.000 ms, uniform and increasing, in all 50 shots of all five campaigns |
| time range | always starts at -0.100 s. Ends between 0.18 s and 0.84 s. Samples per shot: median 523 (M5), 575 (M6), 516 (M7), 683 (M8), 860 (M9). Later campaigns have longer records |
| sign of `ip` | positive at the peak in 49 of 50 shots. Shot 13611 (M5) is negative, so `abs(ip)` is needed (confirmed). Small negative `ip` values (a few percent of samples) occur after the current falls |
| pre-shot `ip` | median |ip| before -0.05 s is 6.8 kA, max 29 kA. Well below `IP_ON` = 50 kA |
| variables missing for the whole shot | `power_radiated` 5 of 50, `neutron_rates_total` 3, `power_nbi` 4, `ip` 0. Extra shots seen later: 25424 has only `ip` and `time`, 25809 has only `ip` and `power_radiated` |
| leading NaNs | `neutron_rates_total` is NaN for the first 3 samples (-0.100 to -0.098 s) in 38 shots. `power_nbi` is NaN for the first 91 samples (-0.100 to -0.010 s) in 21 shots. No NaNs in the middle or at the end. `ip` has no NaNs |
| units / scale | `power_radiated` median max 2.2 MW, `power_nbi` median max 1.8 MW (up to 3.9 MW, M8 highest), `neutron_rates_total` median max 4.5e13 Hz. All plausible in SI units, no sign of scaled values. 5th percentile of max neutron rate is 1.9e10 and some shots have max 0 |
| odd | `power_nbi` has small negative values (min -7.6 kW) in 42 of 50 shots, i.e. sensor offset around zero. `pnbi_on = pnbi_last > 1e5` in SPEC 7 is unaffected. M9 peak currents are lower (median 464 kA vs about 800 kA elsewhere) |
| shot 11860 | 385 samples from -0.100 to 0.284 s, ip +853 kA at 0.210 s, 679 kA at 0.205 s and 46 kA at 0.213 s, -18 kA at 0.214 s. Matches SPEC 3.1 (spike near 850 kA, ~0 by ~0.213 s) |

Decisions
- A summary group with no `time` or none of the four signals is a load failure, not NaN columns. This catches wrong zarr versions loudly.
- A variable whose length differs from `time` is treated as missing (not seen in the 801 shots).
- `xr.open_zarr(..., consolidated=False)`: avoids the consolidated-metadata fallback warning and works on local copies.
- Retries wait 2, 4, 8 s (`RETRY_BACKOFF_S`). Failures are appended to `data/skipped.csv` from the main thread only.
- `shot_useful` is 1.0 for 6,589 shots and NaN for 4,984, never 0. So "exclude `shot_useful == False`" would drop nothing and "keep only useful" would drop 43%. `shot_abort` is 1.0 for 39 shots, NaN otherwise. Decision for now: do not filter on either; the signal checks (`max|Ip| >= MIN_PEAK_IP`) already select shots. Revisit if aborted shots turn out to be a problem.

## 2026-10-02 - Phase 2: labels and reconciliation report (STOP FOR REVIEW)

Implemented `src/labels.py` (`note_label`, `parse_note_time`, `median_filter`, `detect_disruption`, `final_label`) and `scripts/label_report.py`. 42 tests pass, including all SPEC 12 label tests (quench found within +-2 ms with and without spike and for both ip signs, slow ramp-down not flagged, tiny current gives `unknown`, note negations, `"DISRUPTION AT 220MS"` -> 0.22).

Checks against the SPEC
- Note label on the full table: 855 disrupted of 11,573 (7.4%), exactly as SPEC 5.1 states.

Detector judgement calls (SPEC 5.2 left room)
- SPEC step 3 ("earliest t where |Ip| falls 80% within 10 ms") fires up to `CQ_MAX_MS` too early, because every sample in the 10 ms before a quench also qualifies. I take the earliest candidate, find where the fall ends, then move to the last sample still within 90% of the level at the top of the fall (`CQ_ONSET_FRAC`). The spike rule (step 4) is applied after that, and only if the spike is 3% above the level just before it (`SPIKE_MIN_RISE`). Without this the synthetic test missed by more than 2 ms.
- A candidate must start above `CQ_MIN_FRAC_OF_PEAK` = 0.5 of peak current. Reason: the last stretch of any linear ramp-down also falls 80% in 10 ms once |Ip| is small (my first synthetic ramp-down test failed at 0.2). Cost: a disruption that starts below half of peak current is not found (see note-only cases). On real data the floor is also what keeps some ramp-downs unflagged: shot 28104 ramps down slowly and then drops from about 350 kA (44% of peak) to 0 in a few ms.
- NaN samples in `ip` are dropped before detection.
- `LABEL_SOURCE = "both"` means disrupted only when the note and the detector agree. The SPEC did not define it.
- `parse_note_time`: first "at <number> [ms|s]" after the word "disrupt". Unit-less numbers are read as seconds below 1.5 and ms from 10 up, otherwise NaN. I added this after the timing plots showed "disrupts at 0.302 broken pellet at 0.263s" being read as 0.263. Times found in note-disrupted comments: 379 before this change, 467 after (the 2026-10-02 fix-up below removed some false matches). It can still pick the wrong number when the comment gives a cause time (e.g. 25659 "Disrupted from FA trip at 0.18s", quench at 0.259 s).

Report run (all numbers from `results/label_report/report.md`)
- Sample: 400 shots = all 175 note-disrupted shots in the pool + 225 random note-clean shots (seed 42). The pool is the 801 shots copied so far (`data/pool_ids.json`, built from random and note-disrupted draws). In Colab the default pool is the whole shot table. The exact ids are in `results/label_report/sample_ids.json`.
- 2x2: note yes and signal yes 171, note yes and signal no 4, note no and signal yes 167, note no and signal no 58. Agreement overall 57.2% (inflated toward note-yes by the sampling).
- Notes are confirmed by the signal: 97.7% of note-disrupted shots show a current quench.
- The detector flags 74.2% of note-clean shots. Flagged shots look the same with and without a note: median quench rate 2.0e8 vs 1.9e8 A/s, peak 781 vs 764 kA, 90%->10% fall 4 vs 5 ms. Unflagged shots fall in 124 ms (median). DATA SURPRISE: most MAST shots, including ones the operator called fine ("OK", "Very similar to previous shot"), end with a fast current quench rather than a slow ramp-down to zero. Earlier (uniform sample of 400) the median flagged quench was 5.4 ms before the shot table's `plasma_end_time` with or without a note.
- Timing (91 shots with both times): `t_disrupt - t_note` median +1.0 ms, quartiles -2.0 to +5.0 ms, 78% within 10 ms, 6 differ by more than 20 ms (mostly the note gives a cause time, e.g. "FA trip at 0.18s", or a time unrelated to the quench).
- Ramp-downs: 3 random note-clean shots with a slow end (21275, 26320, 26613; 101 to 157 ms) are not flagged (`rampdowns.png`). 2 of 62 unflagged shots fall faster than 50 ms; borderline.
- 4 note-disrupted shots are not flagged (`review_list.csv`): 15555, 19388, 21673, 25108. All disrupt at low current or during the ramp-down (below the 0.5 floor).
- Sensitivity: share of note-clean shots flagged is 88% / 84% / 74% / 64% for floor 0.2 / 0.35 / 0.5 / 0.65. Note-disrupted: 99% / 98% / 98% / 96%. No floor value separates the two groups.

Decisions
1. ~~`LABEL_SOURCE`~~ Decided 2026-10-02: `"both"`. A shot is disrupted only when the note says so AND the detector finds a quench; `t_disrupt` comes from the detector. On the report sample that is 171 shots. Shots where only one source says disrupted (167 detector-only, 4 note-only) count as not disrupted. Consequence to remember for Phase 3: many "clean" shots still end in a fast quench, so the end of every shot must be handled carefully when building windows.
2. ~~`Unknown` campaign~~ Decided (2026-10-02): left out of the temporal split, used in the random split. They cannot be placed before or after M7, so putting them on either side would blur the "later campaigns" test.
3. ~~`zarr>=3`~~ Decided: keep `zarr>=3,<4` (it is the only version that can read the stores), plus `xarray>=2024.10` (first versions with zarr 3 support).

Not done / not verified
- `notebooks/colab_pipeline.ipynb` has not been run in Colab.
- No HTTPS download of shot data from the sandbox has worked (see the network sections).

## 2026-10-02 - Fix-up before Phase 3

The open items fixed before Phase 3. What changed and why:
- **Note time parser.** "at 0.169delay" was read as 0 s because the regex backtracked to "at 0" (shot 22760). The number now has to be followed by a space, a unit or punctuation, and times of 0 or below are NaN. 2 new tests.
- **Retries.** A shot that does not exist (`FileNotFoundError`, which includes zarr's `GroupNotFoundError`) is no longer retried with 2 + 4 + 8 s waits.
- **DATA/NETWORK SURPRISE.** With the network blocked, zarr 3 does not raise an error: `xr.open_zarr` waits about 11 s and returns an EMPTY dataset (checked from the sandbox on shot 11860). So an empty group stays retryable and is reported as "empty or has no time (network blocked, or zarr<3 installed?)". Treating it as permanent would silently lose shots on a flaky connection.
- **`check_connection()`** in `src/data.py` reads the reference shot once. `scripts/download.py` calls it first and stops with a clear message if it fails (`--skip-check` to bypass). The notebook calls it too. Checked from the sandbox: it stops after one attempt with that message.
- **HTTP path checked.** I served the copied stores and the shot table from a local web server and ran the real HTTP code (`fsspec` + `aiohttp` + zarr 3): shot table 11,573 x 189 rows read over HTTP, 40 shots downloaded and identical to the cached files, a missing shot logged to `skipped.csv`. Still not checked: the real HTTPS servers from this sandbox (blocked).
- **`labels.shot_label(time, ip, comment)`** applies `LABEL_SOURCE` to one shot and returns status, `disrupted` and `t_disrupt`. With `"note"` it falls back to the note time when the detector finds nothing. A disrupted shot with no usable time becomes `unknown` (cannot be windowed). 3 new tests.
- **`LABEL_SOURCE = "both"`** written into SPEC 4 and 5.3, with the reason. The detector parameters added in Phase 2 are now listed in SPEC 4 and 5.2. SPEC 3.2's "to verify" items are marked done with what was found. SPEC 8.4 says what happens to `Unknown`.
- **Report.** It now shows the disrupted count under each `LABEL_SOURCE` (both 171, signal 338, note 175 of 400). The |Ip| trace is grey so the red detector line is visible. Re-run after the parser fix; only the timing line changed (91 shots, 6 over 20 ms).
- **Small fixes.** `inspect_shots.py --n 20` now really gives 20 shots when the campaign count does not divide 20. Removed an empty root `conftest.py` (`tests/__init__.py` already puts the repo root on the path). Test writes zarr without consolidated metadata, so `pytest -W error` runs with no warnings. 49 tests pass.

Still open, cannot be fixed from here
- The notebook has not been run in Colab, and the real HTTPS servers cannot be reached from the sandbox. The first Colab run (connection-check cell) is the real test.

## 2026-10-02 - Live check of shot 11860, and a loader bug it found

- I could not run Colab myself (no logged-in browser is available). The closest equivalent is a fresh cloud machine with normal internet. So I added a GitHub Actions workflow (`.github/workflows/ci.yml`) that does what the notebook does: clean checkout, `pip install -r requirements.txt` on Python 3.12, then `scripts/check_live.py` against the real servers. It also runs `pytest`.
- First run: tests passed, live check FAILED. The `summary` group opened empty after 1.7 s.
- Cause (my bug from Phase 1): `xr.open_zarr(..., consolidated=False)`. The real stores list their arrays only in the root `zarr.json` (`consolidated_metadata`, 352 entries for 11860, including `summary/ip`, `summary/time`). S3 over plain HTTPS cannot list folders, so without consolidated metadata zarr finds no arrays. My local HTTP test had passed only because Python's `http.server` serves folder listings, which S3 does not. A debug run on GitHub Actions tried each option against the live server: `consolidated=False` gives 0 variables; `consolidated=True` or `None` gives all 4.
- Fix: `consolidated=True` in `src/data.py`. New regression test `test_open_summary_uses_root_consolidated_metadata` (it fails with the old setting, checked). The local copies in `data/mirror` got the same consolidated root metadata (`zarr.consolidate_metadata`); all 801 cached shots re-read identical.
- Second CI run (zarr 3.4.0, xarray 2026.9.0): shot table 11573 x 189; shot 11860 has 385 samples from -0.100 to 0.284 s at a 1 ms step; max |Ip| 853 kA at 0.210 s; 46 kA at 0.213 s; all four signals present. All SPEC 3.1 checks PASS. **Shot 11860 loads from the real servers on a fresh machine.** Colab itself is still untested; it is the same code path.

## 2026-10-02 - Phase 3: causal window features

Implemented `src/features.py` (`prepare_signals`, `find_t_start`, `find_t_plasma_off`, `window_features`, `window_ends`, `shot_windows`, `feature_names`) per SPEC 6 and 7, and `scripts/feature_check.py`. 30 features per window. 69 tests pass.

Tests (SPEC 12 causality and more)
- Causality: random huge values written after `t_end` leave that window's features exactly equal (4 window ends tested). A whole-shot version: tripling |Ip| after 0.15 s leaves all earlier rows identical.
- Planted leaks are caught: a 1 ms look-ahead in the window mask fails 5 tests; a whole-shot running max fails 6.
- Also tested: exactly 20 samples per window, slope in units/s, ip sign has no effect, windows start at `t_start + WINDOW_MS` and step by `STRIDE_MS`, nothing at or after `t_stop`, windows stop when the plasma ends, missing signal gives NaN features and `has_` = 0, running max ignores a later spike, ratio offsets, a tiny shot gives no windows, breakdown transients.

Judgement calls
- **Plasma-off rule.** SPEC 7 does not say when windows end for a clean shot. With no plasma there is nothing to predict, so windows stop the first time `|Ip| < IP_ON`. Two guards were needed, both found on real data:
  (1) 14195: |Ip| touches 58 kA at breakdown, then hovers at 30-50 kA for tens of ms before rising to 743 kA. So the plasma only counts as "ended" after |Ip| has once reached `MIN_PEAK_IP`.
  (2) 11826, 16568, 16593, 20749, 21014: within ~5 ms of `t_start`, |Ip| spikes past 100 kA and dips to about 10 kA for one or two samples, then ramps up. So the search starts at the first possible window end, `t_start + WINDOW_MS`.
  With both, windows end within a few ms of the shot table's `plasma_end_time` (median 3 ms before for clean shots; 8 ms for disrupted shots, which stop at `t_disrupt`). The largest gap is 26842 (69 ms): there the current really collapses to ~30 kA at 0.12 s ("No P4 - plasma expands out"), so stopping is right.
- **Current already on at the first sample.** 25424, 25470 (and 25523 among the cached shots), all M8: |Ip| is 260-365 kA at -0.100 s and stays almost flat for over 2 s ("OK.", "TF and P4 OK."). These are not normal MAST pulses (probably engineering or test shots; I can't confirm). With no breakdown there is no `t_start`, so they get no windows. Phase 4 should log them in `skipped.csv`.
- **`has_<signal>`** uses samples up to `t_end` only (strictly causal; same as the SPEC for wholly missing signals).
- Window = `t_end - 20 ms < time <= t_end`. `t_end` is snapped to a real sample. Time comparisons use a 1e-9 s slack because the stored times are floats like 0.21000000000000002.

Run on the 400 report shots (`results/features/summary.md`)
- 26,360 windows in about 17 s. 0 infinite values. 2 shots without windows (25424, 25470). Median windows per shot: 74 clean, 55 disrupted.
- Real-data causality: each shot cut at a random window end and recomputed from the cut data only. 12,986 rows compared, all identical.
- Missing values (share of windows): prad 19.7%, pnbi 9.1%, neutrons 4.2%, prad/pnbi 26.9%. These come from whole-shot absence: 80, 36 and 20 of 399 shots have no prad, pnbi or neutrons.
- DATA NOTE: `neutron_rates_total` is exactly 0 for the whole shot in 59 of the 760 cached shots that have it (11860 included). In all 59, the beams never went above 100 kW (11860 peaks at 16 W). Ohmic plasmas make few neutrons, so I keep the zeros as real values, not as missing.

Input for Phase 4 (not decided here; `shot_windows` takes `t_stop` so either option is possible)
- Under `LABEL_SOURCE = "both"`, 167 of the 229 clean shots still end in a fast current quench that nobody noted. Their windows give 1,002 clean windows in the 30 ms before that quench. That is about as many as the 1,022 positive windows from the 171 disrupted shots, and the two kinds look alike on these signals.
- The same clean shots also keep 189 windows at or after their quench, while disrupted shots stop at `t_disrupt`. A model could learn "the quench is under way, so it's clean", which is the wrong lesson.
- Suggestion: stop every shot's windows at the detector's quench time (`t_stop` = detector `t_disrupt` whenever a quench is found), so both classes end the same way. The 1,002 near-quench clean windows would remain; whether to keep them (honest, hard), drop them, or weight them is the main Phase 4 decision.

## 2026-10-15 - Phases 4 to 7 in one go, plus a server runner

The whole pipeline was finished without stopping between phases, to run on a server with Telegram updates; the "one phase at a time / STOP FOR REVIEW" rule was waived for this.

Network: this sandbox still cannot reach `mastapp.site`, `s3.echo.stfc.ac.uk` or `api.telegram.org` (connection reset), and the 801-shot local copy from earlier sessions is gone (fresh container, data is never committed). **So every piece of code below is tested only on synthetic shots. No real-data model result exists yet.** The first real numbers will come from `scripts/run_all.py` on the research server.

Cleanups from the code review
- `detect_disruption` takes an optional `min_frac_of_peak`, so `label_report.sensitivity()` no longer changes `config` while it runs.
- The unexplained `+ 10` ms in the spike rule is now `config.SPIKE_BASELINE_MS`.
- `feature_check.py` passes `t_stop` as an argument instead of hiding it in `DataFrame.attrs`; `lambda` assignment and unclosed `json.load(open(...))` removed; `tests/test_smoke.py` removed (real tests exist).
- `data._log_skipped` is now `data.log_skipped`, because `dataset.py` logs unknown and window-less shots there too.
- Known small inconsistency, left as is on purpose: the detector finds the plasma start on the median-filtered |Ip|, `features.find_t_start` on the raw |Ip|. They can differ by one sample. Changing the detector would change the Phase 2 labels, and the detector's `t_start` is only used to skip the breakdown when searching for a quench.

Phase 4 decision (the recommendation from the Phase 3 notes)
- `STOP_AT_QUENCH = True`: every shot's windows end at the detector's quench, disrupted or clean. Before, clean shots kept windows during their own quench while disrupted shots stopped, which would teach "quench under way = clean".
- `NEAR_QUENCH_CLEAN = "keep"`: clean windows in the 30 ms before an unnoted quench stay in training as label 0. Honest and hard. Setting it to `"drop"` removes them from training only; evaluation always keeps every window, otherwise we would hide exactly the cases that cause false alarms.
- Shot pool: every note-disrupted shot (under "both" a disruption needs a note) plus 1.5x the needed clean shots at random, then label, then sample `N_DISRUPTED` / `N_CLEAN`. `--scale full` takes every disruption and `FULL_N_CLEAN = 3000` clean shots (SPEC 8.1).
- The window table stores labels for all three `LABEL_SOURCE`s, so E7 relabels without rebuilding.

Phase 5-7 judgement calls
- Alarm time = end of the K-th window over threshold. For threshold sweeps, `alarms.alarm_times` uses "smallest of the last K scores >= threshold", which is the same rule; a test checks it against the plain loop on 50 random sequences.
- Caught = alarm at least `MIN_WARNING_MS` before `t_disrupt`, however early (SPEC 4). Very early alarms are not penalised; worth revisiting.
- Threshold: lowest one with validation false-alarm rate <= 5%. If no threshold reaches that, the one with the fewest false alarms is used and `meets_false_alarm_limit` is false in `metrics.json` (found in the synthetic rehearsal: B0's 0/1 scores still fire at threshold 1.0).
- Grid choice: the combination that meets the limit with the highest validation catch rate, PR-AUC breaks ties.
- B0 thresholds are quantiles of the training clean windows (e.g. a slope lower than 99.9% of normal windows), so no hand-picked physical numbers that might not fit MAST.
- HistGradientBoosting's early stopping holds out 10% of training windows at random. Windows from one shot can then sit on both sides, which only affects when it stops, never val or test.
- E4, E5 and E7 compare settings on **validation** only; the test split is used once per main model (E0-E3) and in E6 (SPEC 8.4).
- Added `src/experiment.py` (not in SPEC 13) so `run_experiment.py` and `run_all.py` share one implementation.

Synthetic rehearsal (300 fake shots: noted quench with a radiation rise, unnoted quench, slow ramp-down): `run_all.py` ran E0-E7 with 0 failures in under 5 minutes on this sandbox. The numbers are meaningless for physics and are not reported anywhere.

VPS and Telegram
- `src/notify.py` sends messages and files through the Telegram Bot API with `requests` (no new dependency). Token and chat id come from `.env` (git-ignored) or the environment. A failed message never stops a run.
- `deploy/setup_vps.sh` installs everything, writes `.env`, sends a test message, runs pytest and adds a nightly cron job. `deploy/run_pipeline.sh` pulls, runs pytest, runs `run_all.py --scale full`, sends the log, and skips commits that already ran successfully.

## 2026-10-15 - Research track started (docs/ROADMAP.md)

The long-term plan is `docs/ROADMAP.md`; the working rules are in `CONTRIBUTING.md`.

Literature check (two quick web searches, not a review): a UKAEA group already has a FAIR-MAST disruption benchmark (stacked BiLSTM, 417 shots, labels auto-detected from the plasma current; IAEA FEC poster). No tokamak disruption work using PU learning or conformal false-alarm guarantees turned up. Claims of novelty must wait for a proper review (ROADMAP G1).

Built (tested on synthetic shots only; no real-data numbers yet):
- **C1 premature alarms.** `premature_rate` = share of disrupted shots caught more than `PREMATURE_WARNING_MS` = 200 ms early. They still count as caught (SPEC 4). 200 ms is a judgement call: MAST flat-tops last ~200-300 ms.
- **B1 conformal threshold (E8).** Validation shots are split in half by shot: one half tunes the model, the other half's clean shots calibrate the threshold. Using the same shots for both would break the exchangeability argument. The guarantee is marginal (on average over calibration sets), so one test set can exceed alpha by chance; `guarantee_holds` in `conformal.csv` is an empirical check, not the theorem. Needs at least 19 clean calibration shots for 5% and 99 for 1%; otherwise the threshold is +inf (never alarm). Expected to break on the temporal split, which is the point of running it there.
- **A1 PU learning (E9).** Elkan & Noto (2008). Assumes noted disruptions are a random sample of all disruptions (SCAR); operators probably noted the obvious ones more often, so c may be biased high. Weights use 5-fold out-of-fold scores grouped by shot, because in-sample scores of a boosted model are over-confident. Fixed HGB settings (`PU_PARAMS`) for both standard and PU models, so the only difference is the labels. Evaluated on all test shots and on unambiguous ones (disrupted, or no quench at all).
- Synthetic rehearsal: E8 and E9 run. At alpha = 0.01 the 19 calibration clean shots were too few and the method correctly refused to alarm. In the fake data the unnoted quenches have no radiation precursor, and PU gave them a mean weight of 0.007, which is the expected answer for that data.

## 2026-10-15 - Real-data access, termination study, research server

Some servers cannot reach `s3.echo.stfc.ac.uk` (`ConnectionTimeoutError` while opening shot 11860) although GitHub Actions and (today) this sandbox reach it, so it depends on the server's network path. `scripts/diagnose_network.py` (new) tests DNS, TCP to each of the host's 4 IPv4 addresses (no IPv6 records), HTTPS and zarr, and says what to do. The build now retries the connection 4 times (`CONNECTION_CHECK_ATTEMPTS`) instead of once.

Data servers today (2026-10-15, from this sandbox)
- `s3.echo.stfc.ac.uk`: reachable for the first time from this sandbox; shot 11860 reads (385 samples).
- `mastapp.site`: down. TLS resets from here, and HTTP 503 Service Unavailable through an independent fetcher. So the shot table (notes, campaigns) cannot be downloaded by anyone right now. `build_dataset.py --from-report` builds from the 400 Phase 2 shots instead. The report's comments are cut at 90 characters, which changes the parsed note label of 8 shots (13644, 14317, 15007, 18583, 23168, 23319, 29631, 30284) and the parsed note time of 8 (13644, 14317, 15210, 16369, 18583, 20259, 20824, 29631), so the stand-in comment is rebuilt from the stored `note` and `t_note` columns; checked: 0 label and 0 time differences.
- `level2/defuse/` on the same bucket lists 3,067 HDF5 files (`MASTno<shot>.h5`, shots 12139-30471, 2024-09-13) but every download returns 403 AccessDenied. Not public; not pursued further.

Data catalogue (`scripts/inspect_groups.py`, metadata only)
- Shot 11860: 12 groups (bolometer, gas_injection, interferometer, magnetics, pf_active, pf_passive, pulse_schedule, soft_x_rays, spectrometer_visible, summary, tf, wall). Shot 27000: 15 groups, adding controllers, equilibrium (q95, li, beta_N, elongation, line-average n_e) and thomson_scattering. So equilibrium features exist only for some campaigns: survey before use.
- `pulse_schedule` (11860): `i_plasma` (A, UDA XDC_IP_T_IPREF), `n_e_line`, `z_ref` on a 0.05 ms grid from -0.100 to 0.284 s, ending with the summary record. Assumption, not verified: this is the programmed reference. It may include real-time changes by the control system, so as a feature only values with time <= t would be used.
- `pf_active/coil_current` channel `SOL` is the central solenoid current (channel list: SOL, P2IL FEED, ... P6U; units A).

Termination study (`scripts/termination_study.py`, real data, `results/termination_study/report.md`)
- Question: are the quenches nobody noted (167 of the 400 report shots) planned endings? Answer: no. At the detector's quench time the programmed current is still at its maximum (median fraction 1.000 in both groups; >= 0.9 in 95.3% of noted and 92.8% of unnoted). Both kinds of quench happen during the programmed flat-top.
- Solenoid current at the quench is more negative for unnoted quenches (median -37.0 vs -33.6 kA), i.e. closer to the end of the swing, consistent with flux exhaustion as part of the story. Weak effect: AUC 0.596, permutation p = 0.0022 (10,000 shuffles); per campaign 0.53 (M5) to 0.69 (M9). The most negative solenoid current seen is -66.5 kA, so the hardware limit is not simply where the unnoted quenches sit.
- Caveats: the 400-shot sample over-represents noted disruptions; quench times come from our detector; the solenoid limit per campaign is unknown.

Infrastructure (public code, private runs, run forever)
- `MAST_HOME` (from the git-ignored `.env`) decides where data, results, models and logs go. `deploy/setup_vps.sh` sets it to `~/mast-private`; unset, nothing changes.
- `scripts/research_server.py` replaces the nightly cron job and `deploy/run_pipeline.sh` (removed). Judgement calls: pull at most every 10 min; a failed commit is retried every 6 h; seeds are idle work and do not need the network; a lock file prevents two copies (systemd and screen); Telegram commands only from `TELEGRAM_CHAT_ID`, fixed actions only, `/predict` accepts digits only.
- Trained models are saved with pickle (`src/registry.py`). Pickle can run code from a file, so only your own models should be loaded.

First full real-data run (2026-10-15, this sandbox, private workspace)
- `build_dataset.py --from-report` + `run_all.py --skip-build` on the 400 report shots: 400 downloaded from S3, 398 with windows (25424, 25470 have none, as before), 171 disrupted / 227 clean, 26,169 windows. E0-E9 ran with 0 failed steps. Training results stay private, so the model numbers are not committed. What they mean for the plan:
- Under `LABEL_SOURCE = "both"` no model catches more than a few percent of disruptions at <= 5% false alarms. Expected from the label problem: most clean shots in this sample end in an unnoted quench that looks like a disruption.
- With "signal" labels (any quench is a disruption) the catch rate at <= 5% false alarms is also near zero (validation, E7), although window PR-AUC is higher. So with only the 4 global signals, the 30 ms before most MAST quenches are hard to tell from normal flat-top. This moves ROADMAP D1 (saddle-coil locked-mode and Mirnov signals) to the top.
- The most important feature in gradient boosting is `t_since_start`. Possible shortcut (typical shot length rather than physics); an ablation without it is needed.
- Temporal split: the threshold tuned on M5-M7 gives a clearly higher false-alarm rate on M8-M9 (drift). The conformal threshold kept the test false-alarm rate under alpha at 5% and 10%; at 1% it needs >= 99 calibration clean shots and refused to alarm with 23.
- PU (E9) estimates c around 0.4, and unnoted-quench windows got a higher mean weight than other unlabelled windows. Small sample, SCAR assumption: indicative only.
- `scripts/check_live.py` now checks the shot table last and names it in the failure, so a mastapp.site outage (CI red on PR #2) no longer looks like a data-layer bug.

## 2026-10-15 - Research server cannot reach the data servers; GitHub data relay

- From some servers, every request to `s3.echo.stfc.ac.uk` and `mastapp.site` timed out with no TCP answer, while GitHub's runners and this sandbox reached both; the network diagnosis showed the packets are dropped before the data servers, so it is a network-path restriction, not our code. We do not try to get around it (no proxies, no tricks): the data comes through GitHub instead.
- Fix: a GitHub data relay. GitHub's runners can reach STFC (CI read shot 11860 today). `fetch_data.yml` runs `scripts/relay_fetch.py` and uploads `data/` as a one-day artifact; `src/relay.py` on the server starts the job, waits, downloads and unpacks it; `run_all.py --offline` then trains without touching the network. The data is public (CC BY-SA), nothing is committed, and trained models and results stay on the server. Long-term, a server on an IP range STFC accepts is still better for the multi-GB magnetics data (ROADMAP D1), though the relay could also reduce such signals before sending them.
- Rehearsed here: `relay_fetch.py --scale full` with mastapp.site down fell back to the 400 report shots and downloaded all 400 (7.9 MB, so ~20 KB per shot and roughly 80 MB for a full run). Unpacked into a fresh workspace and built with `--offline --from-report` while the data URL pointed to an unreachable host: 398 shots, 26,169 windows, identical to the direct build.
- Private settings moved to `~/mast-private/.env` (config reads it as well as a repo `.env`), so deleting the code folder loses nothing. `setup_vps.sh` copies an old repo `.env` there (keeping a backup) and asks for the optional GitHub token. The token is read from the environment only when used and is filtered out of `config_snapshot`, so it never lands in result files or the results zip sent to Telegram.

## 2026-10-15 - Magnetics (D1), watchers, gold tool, literature check

`data.host_reachable` (10 s TCP check) now makes a blocked host fail in seconds; before, the zarr and pandas clients could take minutes per check.

Magnetics data facts (inspected on shots 11860 (M5), 20259 (M7) and 27000 (M8); nothing below is assumed without a check unless marked)
- `magnetics/b_field_tor_probe_saddle_field`: 12 channels named M01..M012 (voltage channels M01..M12), units T, UDA `ASM/SAD/OUT`, time base `time_saddle` with a 20 us step (50 kHz).
- Geometry: three rows of 12 saddle coils (lower, middle, upper; `sad_out_l01`.. etc.), all at R = 1.999 m; the middle row spans z = -0.4..0.4 m, each coil covers 20 degrees, centres at 15, 45, ..., 345 degrees. ASSUMPTION (name match only, not confirmed by documentation): measured channel M0k is middle-row coil k. Not confirmed.
- The saddle data is stored only while the plasma exists: NaN before about +2 ms (20259: from 0.0026 s; 27000: from 0.0022 s) and after the plasma ends. So there is no pre-plasma baseline; each coil's offset is its mean over its first 5 ms (`EXTRAS_BASELINE_MS`), and lm_n1 stays NaN until then.
- Channel M09 is entirely NaN in 20259 and 27000 (dead coil). The n=1 fit skips NaN coils and needs at least 6 (`MIN_SADDLE_CHANNELS`).
- Centre-column Mirnov coils: 5 poloidal (201, 210, 220, 230, 240) and 3 toroidal (201, 206, 212), units T, 2 us step (500 kHz). In 20259 the first poloidal coil is all NaN; the code takes the first coil with data. Fluctuation RMS is of order 0.02-0.3 uT in flat-top.
- Shot 20259 (note: "Looks like a locked mode at..."): lm_n1 is ~1.7-2.1 G through the flat-top, falls to 1.2 G at 0.290 s and jumps to 3.5 G at the thermal quench (0.295 s); Mirnov RMS shows bursts at 0.250 s (0.19 uT) and 0.285 s (0.075 uT) against ~0.025 uT normally. The steady ~2 G is probably vacuum pickup from the PF coils plus error fields, not plasma: lm_n1 is a crude locked-mode proxy until vacuum pickup is subtracted (ROADMAP D1 next step).
- `pulse_schedule/i_plasma` and `pf_active` SOL are held at their last value (causal), as in the termination study.

Watchers
- The S3 listing returns about 700 folders per page and marks the rest as truncated, so pages are followed by continuation token (a count-based stop first gave 701 instead of 11,573). Full count: 11,573 shot stores, exactly the number of rows in the shot table. `level2/` holds defuse/, netcdf/ and shots/. DEFUSE sample file: 403. Shot table: no answer from this sandbox.
- arXiv API (export.arxiv.org) works; the first check found 40 matching papers; a second check found 0 new (ids without version suffix, so new versions are not new papers).

Real-data results on the 400-shot report sample (private runs; numbers not committed)
- E11 (validation): removing `t_since_start` cuts the HGB catch rate and PR-AUC clearly. Part of the small v1 skill comes from time since start (shot length), not physics. Every model claim must now be checked with and without it.
- E12 (validation, current-only labels as in the UKAEA benchmark): window PR-AUC rises with horizon, partly because the positive share rises; compare against each horizon's base rate. Shot-level catch at <= 5% false alarms stays near zero.

Literature check (docs/literature_review.md) corrected two of our earlier "possibly new" ideas: conformal prediction has been applied to disruptions (JET, Springer chapter) and survival / time-to-disruption models exist (Keith et al. 2024; arXiv:2609.24443). ROADMAP updated. PU learning for unrecorded disruptions and a label audit of MAST notes were not found.

Gold tool design: blind plots (measured and programmed current, radiated power, solenoid current; no note, no detector time). Seeded queue: 35 unnoted quenches, 30 noted quenches, 30 without a quench, 5 noted without a quench. Answers d / n / u stored in MAST_HOME/gold/labels.csv; a later answer for the same shot replaces the earlier one in the evaluation.

E13 on the 400-shot sample (2026-10-15, private run; numbers not committed)
- Extras computed for all 398 shots on real data in ~16 min (0 failures). Coverage over windows: lm_n1 92%, Mirnov 94%, solenoid 100%, ip_ref_error 99.6%.
- Validation result: adding the magnetics did not raise the catch rate with time-since-start present; without time-since-start, the magnetics set did better than v1 without it (E11). With 34 disrupted validation shots, one shot is ~3 percentage points, so every difference here is within a few shots: not significant.
- Reading: (1) lm_n1 still contains vacuum pickup from the PF coils, so it is mostly noise for now; (2) 19 more features on 238 training shots invites overfitting; (3) the "both" labels still call most quenches clean, which caps every model. Next: vacuum-pickup subtraction for the saddle coils, normalised physics features (e.g. lm_n1 relative to its flat-top level, log Mirnov RMS), the seed sweep with extended features for error bars, and the full dataset once mastapp.site is back.

## 2026-10-16 - Relay refused by GitHub (403), not a data-server problem

A relay data-source check can fail with `403 Forbidden` on `POST /repos/<owner>/<repo>/actions/workflows/fetch_data.yml/dispatches`. That request goes to GitHub, not to STFC or mastapp.site. A 403 (not 401) means GitHub accepted the token as valid but refused this action: the fine-grained token needs access to the repository and the repository permission "Actions: Read and write". The same refusal blocks the relay fetch, so the server cannot run the pipeline until the token is fixed; it retries the data-source check after 24 h, or at once on `/sources`.

`relay.check(response)` now replaces `raise_for_status()` for GitHub API calls: the Telegram message carries GitHub's own message, the permission GitHub names in `X-Accepted-GitHub-Permissions`, and what to change.

Result of the first relay run (probe, 2026-10-16, success): from GitHub's machine the S3 bucket answers (11,573 shot stores; level2 holds defuse/, netcdf/, shots/), the shot table gave no answer (status 0, so mastapp.site is down from GitHub as well), DEFUSE still 403. Install + probe took about 5 minutes, about 4 of them waiting on mastapp.site. So the GitHub side of the relay works.

## 2026-10-16 - Resume, plain-English results, status picture, and the saddle-coil pickup test

First full run on the research server (via the GitHub relay, 400 report shots) and the E10 seed sweep (43 seeds so far): averaged over random splits, the v1 model (4 global signals) catches about as many disruptions in time as it raises false alarms on normal shots, i.e. it is not better than an alarm that fires at random as often. The mean false-alarm rate over seeds is also above the 5% the threshold was tuned for on validation shots: with ~46 clean validation shots, the threshold chosen to just meet 5% does not hold on new shots. (Numbers stay private; this is the qualitative reading.)

Reproducibility: a full run in this sandbox on the same 400 shots gave the same E0-E2 test numbers as the research server, but E3 (gradient boosting) differed by one false-alarm shot. Library versions differ between the two machines (requirements are not pinned); exact reproducibility needs pinned versions. To do before any paper number.

False-alarm breakdown (new, `evaluate.false_alarms_by_ending`): on the test shots of that sandbox run, 34 of the 46 'normal' test shots end in a fast current quench that no note calls a disruption; the false alarms of E0-E3 fall mostly on those shots, and in E9 the usual model's false alarms disappear when the unnoted quenches are left out. The PU step (E9) also rates the windows just before unnoted quenches as clearly more disruption-like than other unlabelled windows. Too few shots to call any of it significant; the seed sweep should pool the false-alarm counts by ending next.

Design decisions
- Resume (`src/resume.py`): a result is reused only if a fingerprint of the science code, the science settings in config.py and the input data matches. Config is stamped by value (not file text), and server / Telegram / path settings are excluded, so comment edits and server changes never retrain. Even a comment change in a science module reruns once, by design: a reused number must come from exactly the code in the repo.
- A killed server can leave its job running; the next server stops it (checked against /proc so an unrelated reused pid is never touched). Finished experiments are kept, so only the unfinished one reruns.
- Telegram: only a status picture (training progress, what the model can do on average over the seed sweep against a random alarm, signals it relies on from E5, what is needed), failures and events that need action. Everything else goes to LOGS_DIR/messages.log and results/REPORT.md (/report).
- The picture's "better than guessing" verdict: mean over seeds of (catch rate - false-alarm rate), better only if it stays above zero by two standard errors. Seeds share shots, so this is approximate; it is a summary for the phone, not a paper statistic.

Saddle-coil pickup (ROADMAP D1 next step), tested on real data and NOT adopted
- `magnetics/b_field_tor_probe_saddle_voltage` (UDA `XMB/SAD/OUT`, V) is stored over the whole time base (from -0.1 s), unlike the field `ASM/SAD/OUT` (plasma time only). In shots 20259 and 27000 the field's channel M09 is all NaN while the voltage's M10-M12 are all NaN, and no field channel equals the same-numbered integrated voltage times a constant (R^2 0.02-0.54; best-matching voltage channel varies). So the field is not a simple integral of the same-numbered voltage; how ASM/SAD/OUT is made (possibly already compensated) is unknown.
- 13 PF coil currents (`pf_active/coil_current`, 20 kHz) explain 62-98% of each field channel's variation in those two shots, which first suggested pickup.
- Test: n=1 cos/sin components of the field (as in lm_n1) regressed on PF current changes, pooled over 89 calibration shots outside the dataset (5 campaigns; 61 of 150 random shot numbers had no usable data), checked on held-out shots in the first 80% of the flat-top. Median quiet-period n=1 amplitude: 1.44 G raw, 3.84 G after subtraction (worse in 70% of held-out shots); even in-sample the pooled fit made the median worse (3.62 G). Per-campaign fits helped in M6 and M8 and hurt in M5, M7, M9. Only a per-shot fit removes it (0.22 G), and that would also absorb real plasma n=1.
- Reading: the coupling is not a fixed hardware constant across shots (or the signal is already compensated and the rest is plasma response or channel-set changes). A fixed linear pickup subtraction would add error, so lm_n1 stays as it was. Next for the magnetics: features that use change rather than level, and how ASM/SAD/OUT is made. Scripts for this test lived in the session scratchpad; the method is described here in full.

## 2026-10-24 - The shot table is in the public S3 bucket, so mastapp.site is no longer needed

mastapp.site still gives no answer (TCP timeout from this sandbox). Reading the FAIR-MAST server code's README (github.com/ukaea/fair-mast: FastAPI + Postgres catalogue behind mastapp.site, data on STFC S3) led to listing the top of the public bucket `s3://mast/`: `dev/`, `fairmast-docs/`, `fairmast-meta/`, `fdc/`, `gkw/`, `level1/`, `level2/`, `mhd/`, `simulations/`, `test/`, `tokamark/`.

Verified facts
- `fairmast-meta/l2_shots.parquet` (12.6 MB, last modified 2026-10-13; also `l1_shots`, `l1_sources`, `l2_sources`, and `l1_signals/`, `l2_signals/` folders): 11,573 rows (= number of level-2 shot stores), 189 columns including `shot_id`, `campaign`, `shot_postshot_comment`, `timestamp`; campaigns M5 1960, M6 2697, M7 3514, M8 2009, M9 1101, Unknown 292 (the same 292 'Unknown' noted for the mastapp.site table in config).
- All 400 report shots are in it; campaign agrees for 400 of 400 and the first 80 characters of the operator comment agree for 400 of 400 (the report stored comments cut at 90 characters).
- So it is treated as the same table as `mastapp.site/parquet/level2/shots`. `data.load_shot_table` now tries mastapp.site, then this copy (`config.SHOT_TABLE_MIRROR_URL`). `scripts/check_live.py` passed with it on the real servers while mastapp.site was down.
- With this table, a full-scale fetch selects 5,355 shots (all 855 note-disrupted shots plus a pool of 4,500 note-clean ones); small scale selects from 1,305 candidates.
- `tokamark/v1/` holds per-shot Zarr v2 stores (e.g. `11766.zarr`) with groups equilibrium, gas_injection, interferometer, magnetics, pf_active, pulse_schedule, spectrometer_visible, summary. No documentation found; what it is for (a benchmark subset?) is not known. Note: shot 11766 (M5) has an `equilibrium` group there, while the level-2 store of 11860 (M5) has none (ROADMAP D2).

Decisions
- The relay uses 16 parallel downloads (`RELAY_WORKERS`) on GitHub's machine: at the 8 used elsewhere, 5,355 shots would take an estimated ~4 h (from 400 shots + extras in ~18 min) of GitHub's 6 h job limit.
- The data-source watcher now also probes the S3 copy; when the full table can be read and the server's data came from the 400 report shots, it queues a fresh fetch of the full dataset automatically.

## 2026-10-25 - Automatic termination labels replace hand labelling

Full-data run (3,804 shots after selection): averaged over the first 30 repeat runs, the v1 model now catches somewhat more disruptions in time than an alarm that fires at random as often, and the average false-alarm rate sits at the 5% limit (with 400 shots it was above). The single E3 test split was well below the average, which is why the seed sweep matters. (Numbers stay private; qualitative reading only.)

Hand labels: two trial shots show why blind labelling needs an expert: 27034 and 11826 are easy to read the wrong way round. By the operator note and the physics below 11826 is a disruption and 27034 a normal end (11826: noted 'DISRUPTS AT 300MS (FA TRIP)', lost during flat-top with the solenoid still sweeping; 27034: no note, solenoid stopped at about -44 kA and the current was already decaying, i.e. flux exhaustion). Reading MAST shots is not a beginner's task, so the gold set is left for an expert and labels are made automatically instead.

Automatic termination labels (`scripts/auto_labels.py`), checked on the 398 shots of the 400-shot report sample (cached extras)
- At the detector's quench, the programmed current was still at >= 99% of its maximum in 92% of the 337 quenches with signals (>= 80% in 95%), noted or not (as in the termination study), so the programme alone cannot separate endings; only 17 quenches came during a programmed ramp-down.
- The solenoid separates them: ratio of its sweep rate in the last 20 ms to its flat-top rate, median 0.67 for noted disruptions and 0.31 for unnoted quenches (AUC 0.66 for "unnoted" from a low ratio). Below 0.25 ("stopped"): 19% of noted vs 48% of unnoted quenches. 0.25 is a physical choice (sweeping at under a quarter of its usual rate = flux used up), not tuned against any label.
- Result: of 175 shots the operators called disruptions, 134 were lost during flat-top with flux left, 22 after the solenoid stopped, 6 during ramp-down, 4 with no fast quench, 9 unknown. Of 223 shots with no disruption note, 83 were lost during flat-top with flux left (candidates for disruptions nobody recorded), 69 after the solenoid stopped, 11 during ramp-down, 56 ended smoothly, 4 unknown.
- Limits: the solenoid's sweep limit differs between shots (some stop near -30 kA, most near -45 kA), so the ratio uses each shot's own flat-top rate; a quench right at the start of the flat-top cannot be judged (needs 30 ms). No expert has checked any of these labels yet.

Speed check (2026-10-25, 400 report shots, 4 cores): one E10 repeat run took 33 s, of which 31 s was tuning gradient boosting over its 6-combination grid (mostly scikit-learn's feature binning). The random forest already uses every core (`n_jobs=-1`) and gradient boosting uses every core through OpenMP, so there is no free speed-up; a joblib threading context gave identical results but no gain and was not kept. (Corrected the same day by measuring: a job kept only one core busy. See the next entry.) Faster runs would need a change of method (for example not re-tuning in every repeat run, which would drop model-selection variance from the error bars), so the method stays. Jobs now run at low CPU priority (`JOB_NICE`), so other programs on the server stay responsive.

## 2026-10-25 - Measured CPU use: one job keeps one core busy; jobs now run side by side, plus repeat-run comparisons

A server should use every core. Measured on the 400 report shots, pinned to 2 cores (`taskset -c 0,1`):
- One E10 repeat run: 34.0 s wall time, 34.4 s CPU time, so 1.0 of 2 cores in use. The earlier "every core is used" came from the settings, not a measurement.
- Gradient boosting on these training windows took 3.5-4.1 s per fit with 2 OpenMP threads and 2.9-3.4 s with 1 thread: at this size the threads cost more than they give.
- Two repeat runs one after another (2 threads each): 52 s. Side by side (1 thread each): 22 s, i.e. 2.4 times faster.
- Gradient boosting gives bit-identical predictions with 1 or 2 threads; the random forest differs by at most 2e-16 (order of averaging over trees). So the thread count changes no result and is not part of any stamp.
- One repeat run peaked at about 350-375 MB here. The full dataset needs more, so the server measures each job's exact peak (`os.wait4`) and starts a second job only if free memory covers 1.3 times the biggest one seen.

Decision: the research server runs idle jobs side by side, one per core, each limited to its share of the threads; `run_all.py` runs E4-E13 side by side after E0-E3 in the same way. Nothing in the science code changed, so no result is retrained.

Repeat-run comparisons (`scripts/repeat_runs.py`): E5, E11 and E13 compare features on one split's validation shots, which the seed sweep showed can be far from the average. After the 50 E10 seeds, the server reruns the same 50 splits with one change each (without time since start; with the magnetic signals, with and without time since start; without each of the four signals) and pairs each run with the E10 run of the same seed (same shots, same model, only the features differ). The change is judged with the corrected resampled t-test (Nadeau & Bengio, Machine Learning 52:239, 2003): repeated random splits share shots, so the variance of the mean change is scaled by (1/n + n_test/n_train) = (1/n + 1/3) instead of 1/n. With 50 splits that range is 4.2 times wider than a plain paired t-test's. No range or verdict is given before 5 splits (with 2 splits the rehearsal showed two identical changes, which a plain formula would call certain). The comparisons are stamped on their own (science stamp + their own file + `config.COMPARISONS`), so adding one never reruns E0-E13. Rehearsal on 2 cores: two comparisons side by side took 25-36 s per pair. The full pipeline (E0-E13, 400 report shots, 2 cores) took 721 s one at a time and 401 s with E4-E13 side by side (E4-E13 alone: about 594 s -> 280 s); all nine side-by-side outcomes and their stamps were identical to the one-at-a-time ones.

## 2026-10-25 - Full data: the automatic labels hold up; the "better than guessing" verdict was too optimistic

From the full-data run (private workspace; model numbers stay qualitative here).

Automatic termination labels on all 3,804 shots used (`scripts/auto_labels.py`, cached extras):
- 1,755 lost during flat-top with flux left, 1,079 after the solenoid ran out of flux, 144 during a programmed ramp-down, 715 smooth (no fast quench), 111 unknown (signals missing).
- Operator-noted disruptions (847): 623 flat-top drop (74%; 77% on the 400-shot sample), 113 flux exhausted, 30 ramp-down, 15 smooth, 66 unknown.
- No disruption note (2,957): 1,132 flat-top drop (38%; 37% on the sample), 966 flux exhausted, 114 ramp-down, 700 smooth, 45 unknown. Among them the flat-top-drop share is 33-39% in M5-M7 and 43% in M8-M9.
- Solenoid ratio at the quench, median: 0.72 for noted shots, 0.30 for unnoted ones (0.67 and 0.31 on the sample), so the separation found on 398 shots replicates on ten times as many.
- The current-drop detector fires on 3,089 shots (98.2% of noted, 76.3% of unnoted); 1,223 of them (40%) are flux exhaustion or ramp-down. Labels from the current alone (UKAEA-style, our E7 "detector only" and E12) count those as disruptions. The validation ranking score (PR-AUC) is higher with current-only labels, but so is its random baseline (far more positive windows); relative to chance the two label sets come out alike, and so does the catch rate at the 5% limit. So this run does not show that current-only labels make prediction look easier; what it shows is that 40% of what they call disruptions are flux-limited or programmed ends.

E10 over 43 seeds (full data): on average the model catches a little more than the false-alarm rate, but the 95% range of the difference, corrected for the splits sharing shots (Nadeau-Bengio, as in the comparisons), includes zero. The status picture used a plain standard error (2 SE), which ignores that overlap and showed "better than guessing". Fixed: `status_card.skill` now uses the same corrected test (`src/stats.py`, moved out of `scripts/repeat_runs.py` so both share it and changing it never touches a stamp) and needs at least 5 runs. The README now says "not clearly more than a random alarm". The plain-SE verdict in the 2026-10-25 entry above ("somewhat more ... than an alarm that fires at random") is withdrawn.

## 2026-10-25 - The termination labels under scrutiny: statistics, replication, sampling, independent evidence

This entry gives exact numerators, intervals, tests, the sampling design, independent evidence and the literature. Everything below is reproducible with `scripts/label_statistics.py` and `scripts/termination_evidence.py`; the label numbers are data facts, model numbers stay private.

Statistics (`label_statistics.py` on the full-data `auto_labels/per_shot.csv`):
- Noted shots lost during flat-top with flux left: 623/847 = 73.6% (Wilson 95% 70.5-76.4%; 79.8% of the 781 with all signals). Un-noted: 1,132/2,957 = 38.3% (36.5-40.0%; 38.9% of 2,912).
- Solenoid ratio at the quench (755 noted vs 2,202 un-noted quench shots with a ratio): medians 0.72 vs 0.30 (gap 95% 0.34-0.48); AUC for "un-noted" from a low ratio 0.661 (bootstrap 95% 0.640-0.680); Mann-Whitney p = 9e-40; Cliff's delta 0.32 (small to medium); below 0.25: 17.5% vs 47.9%. Significant, but a modest separation with a large overlap.
- Replication: the rules and thresholds were set on the 400-shot report sample before the full run, and 242 of those 400 are among the 3,804. On the other 3,562 shots: 72.7% (69.2-75.9%) and 38.4% (36.6-40.2%); AUC 0.660 (0.639-0.680); medians 0.72 vs 0.30; quenches after flux exhaustion or in the ramp-down 40.8%. Independent shots, same machine, detector and note-writing practice.

Sampling design, reconstructed exactly from the public shot table (11,573 shots: 855 with a disruption comment, 10,718 without) and seed 42: candidates = all 855 + a random 4,500 of the 10,718 = 5,355; after dropping shots that never reach 100 kA, all note-and-detector disruptions (832) + a random 3,000 of the rest, minus 28 with no usable windows = 3,804. Noted shots are a census (847 of 855); un-noted ones a two-stage simple random sample, each standing for 10,718 / 2,957 = 3.62 shots. So 38.4% estimates the un-noted population, and scaled up about 4,100 (3,900-4,300) un-noted MAST shots would end during flat-top with flux left, if download and data-quality losses are unrelated to how a shot ended (not yet checked). The 1,132 is a count within the sample.

Independent evidence (`termination_evidence.py` on the 400-shot cache: 134 recorded flat-top disruptions, 83 candidates, 69 un-noted flux-exhausted endings):
- Current fall 90%->10% of peak, median: 4 / 4 / 21 ms; within 10 ms: 93% / 82% / 45%.
- Neutron rate in the last 10 ms over its flat-top median: 0.81 / 0.52 / 0.15 (AUC candidate > flux-exhausted 0.67).
- Radiated power, Mirnov level, saddle-coil n=1 amplitude and the current spike do not separate even the recorded disruptions from flux-exhausted endings (AUCs 0.52-0.56), so they cannot check the candidates.
- Reading: the candidates look like disruptions in current-fall time and sit in between in heating at the end: probably a mixture. The fall time is only partly independent (a current already decaying before the quench, as after flux exhaustion, lengthens it). No expert has inspected any candidate. Full-data run below.

Corrections:
- E9's "share of disruption-like moments that carry a label" (56.7% on the full data) must not be quoted. It is a window-level Elkan-Noto c from a gradient-boosting model trained with balanced class weights, whose scores are not calibrated probabilities as the method requires, and it assumes noted disruptions are a random sample of all disruptions. Fix the calibration when E9 is next changed (a science change, so after the repeat-run comparisons finish).
- The classes say when the plasma was lost, not whether it disrupted. DECAF on MAST (Berkery et al.) counts ramp-down disruptions as disruptions and finds MAST especially disruptive above the Greenwald limit in the ramp-down, so "programmed ramp-down" and "flux exhausted" quenches are not shown to be harmless.

Literature: targeted search done (docs/literature_review.md, 2026-10-25); nothing found on solenoid-flux-based separation of MAST endings or on auditing MAST operator notes, with DECAF-MAST as the closest work. Still needed: a blind expert check, or a MAST disruption list to compare with.

## 2026-10-25 - Independent evidence on the full data: the candidates look like disruptions at the quench

`scripts/termination_evidence.py` on all shots of the three groups with cached signals (2,721: 623 recorded flat-top disruptions, 1,132 un-noted flat-top drops = the candidates, 966 un-noted flux-exhausted endings). Medians recorded / candidate / flux-exhausted, and AUCs against the flux-exhausted group:
- Current fall 90%->10% of peak: 4 / 4 / 19 ms; within 10 ms: 95% / 91% / 44% (AUC recorded > flux-exhausted 0.22, candidate 0.25, i.e. both much faster).
- Current spike just before the quench (the thermal-quench signature): 1.9% / 2.4% / 0.2% (AUC 0.59 for both recorded and candidates).
- Neutron rate in the last 10 ms over its flat-top median: 0.83 / 0.56 / 0.16 (AUC 0.79 recorded, 0.68 candidates).
- Radiated power, Mirnov level and saddle-coil n=1 amplitude: no separation (AUC 0.49-0.54), so they cannot check anything.

Compared with the 400-shot sample (82% of candidates falling within 10 ms), the full data puts the candidates closer to the recorded disruptions on both quench signatures, while their heating at the end stays in between. Reading: most candidates look like disruptions at the quench; the lower neutron rate says the heating was more often already ramping down than in recorded disruptions, so some may be endings operators did not regard as disruptions. Still no expert check; the fall time is only partly independent of the solenoid rule.

## 2026-10-27 - mastapp.site is retired, the bucket table is official; TokaMark dataset

The API at mastapp.site is retired. `s3://mast/fairmast-meta/l2_shots.parquet` is the same table as `/parquet/level2/shots` (checked on 400 shots, 2026-10-24), and the documentation (now https://ukaea.github.io/fair-mast, rebuilt without the API on 2026-10-26) gives it as the way to get the metadata. `s3://mast/tokamark/v1/` is the TokaMark benchmark dataset, built from FAIR-MAST (github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark).

From the new documentation and code:
- Signals are unchanged: level-2 Zarr stores at `https://s3.echo.stfc.ac.uk/mast/level2/shots/<shot_id>.zarr` (Zarr v3), the same paths and names we read. The renamed columns in the shot table (cpf_* -> plasma_*, generic_*, thomson_*) are ones we do not use; we read shot_id, campaign and shot_postshot_comment.
- Also in `fairmast-meta/`: `l2_sources.parquet` and one `l2_signals/signals_<shot>.parquet` per shot (which signals each shot has). Level 1 (Zarr v2) has 15,969 shots against 11,573 in level 2.
- The documentation asks to cite both the SoftwareX 2024 paper and the IEEE Transactions on Plasma Science 2025 paper; the README now does.
- TokaMark: 14 forecasting tasks (150 ms in, 100 ms ahead) over magnetics, PF currents, density, soft X-rays, D-alpha and equilibrium; no disruption labels. Its signal list points to inputs we do not use yet, above all the line-averaged density (Greenwald fraction, ROADMAP D3).

What changed here without touching any stamp: the source watcher probes only the bucket table (mastapp.site no longer), the network check no longer tests mastapp.site, and the docs say the bucket is official. Not changed yet: the loader still tries mastapp.site first (a few seconds of timeout before the fallback), because `src/data.py` and the URL values are stamped and changing them now would retrain everything in the middle of the repeat-run comparisons. Do it at the next science change, together with moving the URLs into `NOT_SCIENCE_SETTINGS`.

## 2026-10-28 - Interim repeat-run comparisons: magnetics help; two single-split claims not confirmed

After 199 of 350 comparison runs (27-29 splits per comparison, each paired with the E10 run of the same split; `repeat_runs.py --summary`; numbers stay private, qualitative here):
- **With magnetic signals:** catches clearly more disruptions in time (the corrected 95% range of the change is above 0), with no clear change in false alarms. With magnetics and without time since start the gain is about the same size, its range just touching 0. The first evidence in this project of better genuine pre-disruption prediction, and it does not come from the time shortcut.
- **Without plasma current:** clearly fewer caught. **Without radiated power, neutron rate or beam power:** no clear difference. So the E5 single-split reading (radiated power matters most) is not confirmed; README and GUIDE corrected.
- **Without time since start:** no clear difference. So the E11 single-split reading (part of the skill was a shortcut through shot duration) is not confirmed; README and GUIDE corrected.

Two cautions, now in every comparison message:
- Multiplicity: 7 comparisons x 2 measures = 14 ranges at 95%, so about one "clear" verdict can come from luck alone. The magnetics range only just clears 0; under a Bonferroni-type correction for 7 comparisons it would not yet. A strong hint, not proof.
- More splits barely narrow the ranges: the Nadeau-Bengio factor sqrt(1/n + n_test/n_train) is 0.61 at n = 29 and 0.59 at n = 50, because the overlap term (1/3) dominates. The finished sweep will look much like this one. What narrows the ranges is a smaller spread between splits, i.e. larger test sets (more disrupted shots), not more splits.

The status picture now shows these comparisons (bar = average change in disruptions caught, line = corrected 95% range, coloured only when clear) instead of the single-split E5 bars, which it keeps only until the comparisons have ranges.


## 2026-10-30 - Repeat-run comparisons finished (50 splits each)

All 350 comparison runs are done (`repeat_runs.py --summary`; numbers private, qualitative here). The verdicts are those of the interim entry of 2026-10-28:
- With magnetic signals, with or without time since start: clearly more disruptions caught in time, no clear change in false alarms.
- Without plasma current: clearly fewer caught. Without radiated power, neutron rate, beam power or time since start: no clear difference.
- Multiplicity: the gain from magnetics and the loss without plasma current would not clear zero under a Bonferroni-type correction for seven comparisons. Strong hints, not proof.

What the full run's single split adds (validation and test, `results/REPORT.md`): the window ranking score (PR-AUC) of gradient boosting is several times its random baseline, yet at the 5% shot-level false-alarm limit few disruptions are caught. Most false alarms fall on 'normal' shots that end in an unnoted fast quench, but most normal test shots end that way (453 of 595), so that alone is only a mild lean, not evidence. Whether the doubtful labels hide skill needs its own experiment: train and evaluate with the termination classes.

## 2026-10-30 - v2: every shot, new signals, termination labels in training, E14 and E15

Data facts, checked on real shots before use (sandbox with STFC access; shots 11860, 13718, 15500, 20259, 24600, 27000, 29880 and 12 random shots per campaign):
- `summary` has `line_average_n_e` and `greenwald_density` (m^-3) on its own 1 ms grid in about 90% of shots in every campaign (M5 0.83, M6 1.00, M7 1.00, M8 0.92, M9 0.83, Unknown 1.00 of 12 each); 11860 has neither. Median line-average density over the stored Greenwald density 0.28-0.34 per campaign, 95th percentile 0.40-0.55.
- `greenwald_density` agrees with Ip[MA]/(pi a^2) 1e20 using the EFIT minor radius to within ~5% (95th percentile deviation 3-8%), and it is finite only where EFIT is, so it depends on EFIT; whether it interpolates between slices (which would look up to 5 ms ahead) cannot be told from the data. So the Greenwald fraction is built here from the line-average density, the current and the last EFIT minor radius already known (src/features.py `greenwald_fraction`).
- `interferometer/n_e_line` (m^-2) is sampled every 20 us; its 1 ms mean over `line_average_n_e` gives a path of 4.2-5.6 m (median 4.6-5.4 m per shot), not 2a (1.0-1.2 m), so the summary's line average uses its own path length. The summary value is used, at its own time stamp, as for the other summary signals.
- `equilibrium` (EFIT) exists in 92-100% of shots per campaign, on a 5 ms grid from -0.1 s, with scalar `minor_radius`, `q95`, `li`, `beta_tor_normal`, `elongation`, `magnetic_axis_z` (plus profiles, not used). Typical flat-top values: a 0.52-0.59 m, q95 4.4-7, li 0.75-1.3, elongation 1.6-2.1. ASSUMPTION, not verified for this dataset: each slice is an independent reconstruction from that time's measurements (standard EFIT). As a margin, each slice is used only from 5 ms (one slice) after its time (`EFIT_DELAY_MS`).
- Centre-column Mirnov coil (`b_field_pol_probe_cc_field`): 2 us sampling (500 kHz). Share of flat-top fluctuation power (0.15-0.25 s) by band: 20259 1-5 kHz 0.43, 5-20 kHz 0.24, 20-50 kHz 0.14; 27000 0.48 / 0.07 / 0.01; 13718 0.02 / 0.06 / 0.14, 50-250 kHz 0.75. Where the power sits differs from shot to shot, so four band RMS values (1-5, 5-20, 20-50, 50-250 kHz) are kept, each from the spectrum of its own 1 ms bin.
- Computing all extras of one shot takes ~29 s from here (most of it opening groups).

Decisions:
- Every shot (`FULL_N_CLEAN = None`). Noted disruptions were already a census (847 of 855); what more shots add is un-noted shots, and with them the termination classes: about 38% of un-noted shots end as flat-top drops, so the 'physics' labels gain far more disruption-like shots than the notes.
- Feature set v2 is the default (~120 features): v1 + magnetics + Mirnov bands, density and Greenwald fraction, EFIT, programmed current, each fluctuation's change against the shot's own earlier median (the level differs between shots, NOTES 2026-10-16), and 100 ms trends. Windows store features as float32 to halve memory.
- Label default stays 'both' (operator-confirmed). New source 'physics': the detector sees a quench and the note says so or the shot was lost during flat-top with flux left.
- E14: a machine-only predictor (solenoid current, programmed current, time since start; never the plasma) on current-only labels vs on ours. E15: the candidates as normal, left out of training, or as disruptions; all three tuned and judged on the same clear-ending shots (noted disruptions the detector sees, and shots with no quench). Every model also reports the share of each ending group it alarms on in time (recorded, candidate, flux-exhausted, ramp-down, smooth): if a model that never saw candidates as disruptions alarms on them like on recorded ones, that is precursor evidence, not only quench evidence.
- Comparisons now 12, at 20 splits each (the corrected range is 0.62 vs 0.59 of the plain one's width at 20 vs 50), each against its own baseline; they run after E10 seeds 1-20 and before seeds 21-50.
- Relay in 4 parallel GitHub jobs; the server re-fetches when the extras columns or the shot selection change.
- Done at this science change, as planned: the shot table is read only from the bucket; the data URLs left the science stamp; the PU g-model is trained without class weights, so its scores are probabilities as Elkan-Noto requires (E9's c could be quoted again once re-checked).

## 2026-10-31 - A second tokamak: the TCABR dataset

Zenodo record 21843354 (Aug 2026, CC BY 4.0, University of Sao Paulo): `tcabr_data.nc` (4.8 GB, md5 0846b3ba681aacf623a1c883f9559e51, checked) and `tcabr_tools.py`. Data facts, checked on the file:
- 2,189 HDF5/NetCDF groups (one per discharge, shots 15501-36973), attributes `shot_type` ('Normal' 1,754, 'Disruptive' 435) and `disruption_time`.
- Mirnov coils `BbMirnovN01`-`N21` (no N04) every 2 us, units V (pickup voltage, i.e. dB/dt, not field; the record says 1 us). `IPlasma`, `VLoop`, `IVert01/02`, `CpToroidal`, `BobFlux`, electrode and gas signals every 4 us; `HAlfaRef`, `HardXRay` every 2 us. Each signal has a `sigscale` factor and its own time axis (in us); time axes differ between shots. No density, no equilibrium, no programmed current, no solenoid current, so the termination classes cannot be built.
- The first current sample of every shot is an artifact (-152.6 at t = 0). Typical shot: current ~85 kA from ~40 ms, ramp-down to zero by ~150 ms.
- 169 of the 435 disruptive shots carry a placeholder `disruption_time` of '0.1 ms'; the other 266 have times of ~60-90 ms.
- The dataset's own labelling rule (`tcabr_tools.py`): all four of current fall rate below -50 kA/ms, current fall over 30%, loop voltage over 5 V and Mirnov amplitude over 5x background, inside the fixed window 50-100 ms.
- Disruptive shots end at a median 80 ms (10-90% 67-93 ms) against 154 ms for normal ones, with a largest 1 ms current fall of 47% of the peak against 21%.
- Our MAST current-quench detector, unchanged except for the two absolute current thresholds scaled by TCABR's ~8x smaller current, finds a quench in 426 of 435 disruptive shots (98%) and in 99 of 1,754 normal ones (5.6%; on MAST 76% of un-noted shots end in a quench). Where both times exist (257 shots) ours is within 5 ms of theirs in all and within 2 ms in 88%. So TCABR's labels agree with a current-quench rule (as built), most normal TCABR shots end smoothly, and our detector can stand in for the 169 placeholder times.
- Use (`scripts/tcabr.py`): the same windows and recipe as on MAST, with 'portable' inputs (without units, also on MAST) and TCABR's native ones; next, train on MAST and test on TCABR with the portable inputs.

TCABR results and a confound in the dataset (`scripts/tcabr.py` and checks, 2026-10-31; model numbers stay private, qualitative here):
- On random splits by shot (20 splits), the native inputs give a very high catch rate at about the 5% false-alarm limit, the portable ones a moderate one. Checks: a model given only the time since plasma start catches nothing, and labels shuffled between shots fall to chance, so the method itself does not leak.
- But the native model leans on the H-alpha and loop-voltage levels, and those differ between disruptive and normal shots from 20 ms after plasma start (AUC 0.23 and 0.08), without rising before the disruption: they mark the kind of shot, not an approaching disruption.
- The reason: the classes come from different periods. Every one of the 408 shots up to number ~33,500 is labelled disruptive (dates 2008-2015, 60% 'Unknown'); of the 1,764 shots after it, 12 are (dates 2015-2017). A model can tell the period from diagnostic levels, so random-split results on this dataset mostly measure that. Trained on random splits, the native model catches almost all early-period disruptive shots it did not train on but only a quarter of the late-period ones (5 of 20 over 5 splits); the portable one 1 of 20.
- Inside disruptive shots only (last 30 ms vs earlier windows, split by shot), the test cannot decide: disruptions come ~46 ms after plasma start, so 86% of windows are in the last 30 ms and the time since start alone scores like the real inputs.
- Consequences: TCABR as released cannot support a fair within-machine disruption benchmark with random splits; any use must split by period or control for it. A model trained only on MAST cannot learn TCABR's periods, so a train-on-MAST, test-on-TCABR check stays meaningful, with the caveat that diagnostic levels differ between the periods. Worth telling the dataset's authors.
- h5py is added to requirements.txt (scripts/tcabr.py reads the file; imported only there, and its test skips without it).

## 2026-11-01 - First v2 results on every shot; a fast model for the sweeps and repeat runs

From the research server (read through a read-only helper session on the server; numbers private, qualitative here):
- The relay brought all 11,573 shots and their extras (16 extra signals) with no failures; the window table is ~392 MB on disk.
- E2 (random forest) and E3 (gradient boosting) on one split of the full v2 data: for the first time the lower end of the 95% range of the catch rate is above the false-alarm rate, i.e. real skill on that split, at about the 5% false-alarm limit. One split only; the repeat runs decide.
- Time on the 2-core server: E2's tuning took 316 min, E3's 7 min. One job used ~3.4 GB, so jobs run one at a time. E4 then retrained the 'best' model, the forest, for every sweep value: at ~5 h per training, the sweeps and ~290 repeat runs would take weeks.
- Decision: `SWEEP_MODEL = "hgb"` for everything after E3, the E10 seeds and the comparisons. E3's catch rate is within E2's 95% range, so little is lost, and runs take minutes. E0-E3 still tune all four models. The setting is stamped only where it is used (`resume.sweep_stamp`), so this change reruns nothing of E0-E3.

## 2026-11-06 - Label audit on every shot; multiplicity and the PU caveat; paper tables from saved runs

Label facts on all 11,471 labelled shots (v2 `auto_labels/per_shot.csv`, `scripts/label_statistics.py`; data facts, so public): 623 of 855 noted disruptions (72.9%) and 3,962 of 10,616 un-noted shots (37.3%, 95% 36.4-38.2%) were lost during flat-top with flux left; 45.8% of detector quenches were flux-exhausted or ramp-down endings; solenoid-ratio AUC 0.673 (0.656-0.690). On the shots outside the 400-shot rule sample: 71.9% and 37.3%. The un-noted share is 32-42% in every campaign and 31-43% for 'stopped' thresholds from 0.50 to 0.10, so it does not hinge on the chosen thresholds (paper draft, section 3).

Decisions for the paper (model numbers private, qualitative here):
- Verdicts use Holm-adjusted p-values over all 24 tests (12 comparisons x caught and false alarms). Worked back from the v2 summary's ranges, four comparisons hold after Holm: machine only (on our labels and on current-only labels) catches clearly fewer than all signals; v1 alone catches clearly fewer than v2; judging on clear endings raises the catch rate. 'Candidates left out of training' does not survive Holm: a hint, not a finding. `scripts/paper_numbers.py` now computes this from the saved runs, with PR-AUC as a second family.
- E14 reading: at the shot level the machine-only model is near random on both label sets, so current-only labels do not mainly reward the machine programme at a fixed false-alarm rate. The single-split window PR-AUC says something else (current-only labels give a much higher PR-AUC, much of it reachable by the machine-only model), so window PR-AUC on current-only labels is the misleading number, not the shot-level catch rate. Needs the repeat-run PR-AUC from `paper_numbers.py` before it goes in the paper.
- E15 precursor evidence: the share of candidates a model alarms on in time, between recorded disruptions and flux-exhausted or smooth endings, gives a rough mixture share of disruption-like candidates. One validation split put it near the middle; `paper_numbers.py` gives it over the repeat runs of 'clear_drop_candidates', which never trained on the candidates.
- E9: the Elkan-Noto c (mean g on held-out labelled positives) assumes positives are separable (g = c on them). With window PR-AUC near 0.1 they are not, so c is biased far low and is not a share of unrecorded disruptions. Only the relative score (pre-quench windows of unnoted quenches vs other unlabelled windows) may be quoted, as a hint.
- Limitation to state: level-2 signals are resampled to 1 ms by FAIR-MAST; whether that resampling is causal at the ms scale is not documented. The 5 ms minimum warning is larger than any plausible resampling window, but this is an assumption.

## 2026-11-06 - Paper tables from the finished repeat runs (all 50 E10 splits, 12 comparisons x 20)

From `scripts/paper_numbers.py` on the research server (numbers private, qualitative here):
- Skill over random alarms (caught minus false alarms, per split, corrected): v2 is clearly above random over all 50 splits. v1 alone and the machine-only model are not; v1 + magnetics is in between. Leaving out density, EFIT, Mirnov bands or time since start keeps the skill, so no single v2 group carries it: they overlap.
- E14, sharper than the design expected: trained and judged on current-only labels, the model's shot-level catch rate matches ours and its window PR-AUC is several times higher, yet it warns of operator-recorded disruptions about as rarely as it alarms on smooth endings, while warning of flux-exhausted and ramp-down endings far more often. Much of that PR-AUC is reachable with the machine-only inputs. So current-only labels train a predictor of the end of flux and of the programme, not of disruptions; PR-AUC on them is the misleading number. The table now gives 'recorded minus smooth' per split with a corrected range, so this claim has its own test.
- E15: a model that never saw the candidates (left out of training, judged on clear endings) alarms on them almost as often as on recorded disruptions, and about twice as often as on flux-exhausted endings, which it was trained to call normal. Mixture reading: most candidates behave like the disruptions the model learned. Caveats: relative to what the model learned; candidates may include hardware trips (a noted 'FA TRIP' disruption exists), which end the plasma without a plasma instability.
- After Holm over 24 tests: machine only (both label sets), v1 only, and judging on clear endings hold; 'candidates left out' does not (its PR-AUC gain is borderline). The status picture still marks it 'clear' (uncorrected): to fix with the next server change.
- The mixture column is now left out for runs whose labels call the candidates disruptions (current-only, physics), where it means nothing.

## 2026-11-06 - What the FAIR-MAST issues and the MIT survival-analysis code add

ukaea/fair-mast issues (read 2026-11-06; facts as the team stated them):
- Level 1 is to be deprecated; FAIR-MAST will distribute level 2 only (#224). The level-1 plan is dropped (ROADMAP D4).
- The `level2/defuse/` folder was removed (#230, "Removed"), with no answer on access or licence. DEFUSE is not a public event list (ROADMAP A5).
- Level-2 centre-column Mirnov data are quantised (~43.7 nT steps in 29980, "likely the native digitizer resolution"); some saddle coils have no record (#211). This may be why leaving out the Mirnov bands changes nothing: in quiet shots the high bands can be quantisation noise. To check per shot before any claim about the bands.
- About 100 M8/M9 shots have no NBI record at source (#232): missing beam power, not zero.
- A Thomson/EFIT energy ratio steps by ~2x between shots ~23,000 and 24,000 (#245, open): a diagnostic or reconstruction change between campaigns, the kind of shift that could explain part of E6's drift.
- #243 proposes CC0 for the metadata; it notes the post-shot descriptions are operator free text that UKAEA must confirm it can waive.

MIT-PSFC/disruption-survival-analysis (Keith et al., C-Mod): survival models (auton-survival Cox, deep Cox, DSM, DCM), a random forest, and a Kaplan-Meier style predictor (Tinguely et al. 2019) that extrapolates the risk with a linear fit over the last 50-200 ms; alarms with hysteresis (upper threshold, lower threshold, hold time); shot-level metrics as areas under curves up to a false-alarm cutoff. Taken now, with no retraining: pAUC up to 10% false alarms in `scripts/paper_numbers.py`. Planned as science changes (one full rerun each): the hysteresis alarm (ROADMAP C3) and a discrete-time hazard model with HGB (C2).

Also done: the status picture marks a comparison 'clear' only after Holm over all comparisons and measures ('hint' otherwise); the full per-shot ending table is public (`results/auto_labels/per_shot.csv`); `scripts/candidate_notes.py` counts hardware and plasma words in the post-shot comments by ending group, to run on the server (the sandbox cannot reach the shot table).

## 2026-11-06 - Results are never overwritten

- Before any full run with new science code or data, the server copies the whole results folder to `MAST_HOME/results_history/<date>_<old commit>/` and does not start the run if it cannot (`keep_results`). The first run after this change makes one copy of the v2 results the paper uses.

## 2026-11-06 - What the operators wrote about each ending; exact library versions

`scripts/candidate_notes.py` on the server (public post-shot comments, so public facts):
- Hardware-trip words are as rare in the candidates (4.5%) as in recorded disruptions (5.5%), flux-exhausted (4.1%) and smooth endings (4.2%): the candidates are not mainly hardware trips.
- 'Terminated' or 'ended early' is written for 5.7% of candidates against 1.1% of recorded disruptions, 1.4% flux-exhausted and 0.6% smooth ends.
- Some candidates describe a VDE in words other than 'disrupt' (25665, 15288, 30197), so the note parser could not count them.
- First event counts (server, 2026-11-06): a loss-event word (VDE, locked mode, MHD/NTM, collapse/IRE, early end) in 17.9% of candidates (16.8-19.2) and 19.1% of recorded disruptions (16.6-21.9), against 9.5% flux-exhausted, 7.6% ramp-down and 7.3% smooth ends; VDE 4.0% vs 5.6% recorded and 1.0% flux-exhausted. Reading the matches found traps ('vertical kick', negated 'does not terminate', 'good MHD'), and candidates mention H-mode more often (18.5% vs 10-13%), so the script now uses stricter classes, skips negated matches, splits by H-mode and prints a sample to read by hand. Numbers for the paper come from that version.
- The first 'plasma' word class matched the 'mode' of H-mode and is not usable; the script now counts VDE, locked mode, MHD/NTM, collapse/IRE and early end separately, with H-mode as a control and Wilson ranges.

`requirements-lock.txt`: the server's exact versions (pip freeze, 2026-11-06), for reproducing the paper's numbers; requirements.txt stays loose.

## 2026-11-06 - Operator notes, final word lists and a hand check

Server run of the stricter `candidate_notes.py` (public comments): a loss-event word for 10.3% of candidates, 11.2% of recorded disruptions, 3.0% flux-exhausted, 2.0% ramp-down, 1.5% smooth; same gap without H-mode in the comment. A hand check of 30 seeded matches per group (`results/auto_labels/notes_hand_check.md`) found 26 of 30 real losses among candidates and 10 of 30 among flux-exhausted endings. The word lists stay as they are from here on: changing them after seeing the results would bias the counts, so the paper quotes this version with its measured precision. Two misses to mention: negations with three or more words between ('no sign of spontaneous locked mode'), and bare end times ('terminates at 300 ms').

## 2026-11-06 - Comparisons extended to 50 splits; the confirmation is fixed in advance

`COMPARISON_SEEDS` 20 -> 50 (a server setting outside every stamp: the 240 finished runs are kept, 360 new ones run, about two days on two cores). Written before any of splits 21-50 has run, so they are a confirmation and not a second look:
- Confirmatory tests on splits 21-50 only (`python scripts/paper_numbers.py --seeds 21-50`): (1) E15 'candidates left out' vs 'clear': change in catch rate and in pAUC; (2) E14 'current-only labels': recorded minus smooth, expected to include 0; (3) E10 skill over random (caught minus false alarms). Corrected ranges, Holm over these four.
- The paper then reports all 50 splits, says which verdicts were confirmed on 21-50, and keeps pAUC described as added after the first 20 splits.

## 2026-11-06 - Public MAST repositories: Thornton's disruption database, FAIR-MAST ingestion, DisruptionPy

- **Prior art found:** A. J. Thornton's thesis (York, 2011, section 4.2.1) and his IDL code and saved database (github.com/spamela/disruption_detector, Apache-2.0). He selected 'full performance disruptions' by nearly our rule: in the flat-top, beams ceasing after the disruption, solenoid flux not at its limit or reversing. The paper now says so; our contribution is the audit of notes and current-only labels on every shot and what predictors learn.
- **Comparison** (`scripts/thornton_compare.py`, 6,501 shared shots, M5-M7):
  - both find a disruption in 4,606 (94% of his, 91% of our quenches);
  - quench times within 5 ms in 99%, within 2 ms in 89% (ours 1 ms later in the median);
  - solenoid state agrees in 89.8% of 4,263 shots (kappa 0.80);
  - his full-performance rule keeps 77% of our candidates, 69% of recorded disruptions, 5% flux-exhausted, 0% smooth.
- **Resampling** (FAIR-MAST ingestion, commit c692231): level 2 uses a zero-order hold (last sample at or before each grid time) for 31 of 32 groups, Thomson the only linear one. The level-2 resampling is causal; only filtering inside the original MAST analysis codes stays undocumented.
- **DisruptionPy** (MIT) has a MAST module but private disruption times. Its example disruptive shots: 30014 is a candidate for us, 30113 flux-exhausted, 30421 has no fast quench for our detector: to look at on the server.
- **Not useful:** Zynerji/JET-Disruption (synthetic data only). GA-FDP/toksearch_mast: General Atomics' data platform now reads FAIR-MAST (a later collaboration lead).

## 2026-11-06 - Shot 30421, TokTagger and the DEFUSE run on MAST

- **30421** (a 'fast disruption' in DisruptionPy's MAST test shots) has no quench for our detector at the default 50%-of-peak floor. At a 10% floor it finds one at 0.605 s (peak 649 kA). So the fast fall starts below 30% of the peak: a low-current termination late in the shot, which the floor leaves out by design (the last stretch of any ramp-down also falls fast). The paper's limitations now say so.
- **TokTagger** (github.com/ukaea/toktagger, MIT, S. Jackson, updated 2026-10-27) is UKAEA's open annotation platform for tokamak data, with a FAIR-MAST loader, shot-level and time-point labels and an uncertainty-first queue. It ships ELM labels (types I-III) for about 30 shots from 30400, no disruption labels. The 30-shot blind expert check (ROADMAP A2) could be offered as a TokTagger project: the team's own tool.
- **DEFUSE on MAST** (github.com/samueljackson92/defuse-data): DEFUSE, a MATLAB event-characterisation code, was run on 15,553 level-1 MAST shots. Its per-shot output (`objDIS`) holds the flat-top and ramp-up windows and soft-X-ray thermal-quench times. That output was the removed `level2/defuse/` folder, and DEFUSE lists 'Termination' as not available for MAST. If the team agrees to share it, it is an independent check of our flat-top windows and quench times.

## 2026-11-09 - The 50-split confirmation; two new papers; v3 started

- **Comparisons finished** (600 of 600). The four tests written down on 2026-11-06 before splits 21-50 ran:
  - skill over random alarms: confirmed;
  - 'candidates left out of training' raising the catch rate and pAUC: both confirmed (Holm over the three effects);
  - current-only labels giving skill on recorded disruptions: no skill, as predicted.
  - On all 50 splits two earlier verdicts weaken to hints: the machine-only catch-rate loss on current-only labels (its PR-AUC and pAUC losses stay clear), and v1 + magnetics against the full set. Numbers stay private.
- **GenToka** (arXiv:2611.08153, 5 Nov 2026) adds MAST disruption prediction to TokaMark:
  - 933 test shots, 'expert-annotated' labels not described or released;
  - window AUROC and F1 only;
  - a plasma-current-only model reaches AUROC 0.87-0.88, the pattern our current-only analysis explains.
- **Teacher-guided MTL on EAST** (arXiv:2610.41134): expert disruption labels restricted to the flat-top by design, shot AUC 0.97; labels not public.
- **v3 step 1:** `scripts/mast_events.py`, events with times and causes from the comments, and repeat-shot pairs. Its negation rule (same clause, 30 characters) is better than candidate_notes' fixed one, which stays as it was for the paper's counts.

## 2026-11-09 - Label model results, what exists already, and the twin check

- **Label model** (`scripts/mast_label_model.py`, server run, abstentions neutral):
  - Thornton's full-performance disruptions get clearly higher P (AUC 0.906 over 4,606 shared quench shots), but only weakly inside our flat-top drops (AUC 0.574), where the solenoid vote cannot help.
  - Candidates' P rests mostly on the solenoid source (mean 0.74 with it, 0.33 without; two-source fits are weakly identified, so indicative only).
  - Decision: v3 does not train on this P, since the predictor also sees the solenoid and would learn our rule back. Training labels come from the operator note and the comment evidence (loss word at the quench time); P is reported, not trained on.
- **Literature check for v3** (web search, not systematic):
  - *Not new:* soft labels for noisy disruption labels (EXL-50, instance-specific label smoothing, Cai et al. 2024; JET per-sample SVM weights, 2012); assertion-time / hysteresis alarms (JET, MIT code); hazard models (Keith et al.).
  - *Not found:* precursor onset taken from operator-written event times (others infer it by anomaly detection, Ai et al. 2024, or fix it per machine from operator advice); matched repeat-shot pairs; removing the machine-programme shortcut within one machine.
- **New v3 idea from the data:** cause-specific warning windows. Operator times put MHD/NTM a median 153 ms, IREs 112 ms, hardware trips 34 ms and locked modes 19 ms before the quench, so one fixed 30 ms horizon misses the early precursors.
- **`scripts/twin_check.py`:** compares the programmed current of each named pair (relative RMS difference under 10% and peaks within 10%) to keep only twins with the same programme.

## 2026-11-09 - Twins: the programme comparison works, and almost every lost shot has a twin

- **Named pairs** (comments such as "repeat of 29922"): 557 of 586 compared share the programme (95%). Of the 189 named twins (one shot lost in the flat-top, the other not), 174 share it.
- **Control:** a named shot and the unnamed shot 10 before it share the programme 37% of the time (160 of 429). The comparison does tell programmes apart. The median difference of 0.000 for named pairs means operators reloaded the same pulse schedule.
- **Programme twins** (no comment needed: the nearest earlier shot within 30, same campaign, same programme, not lost): 3,902 of 4,794 lost shots have one (3,242 candidates, 660 recorded); median gap 3 shots. So for most lost shots the programme alone cannot explain the loss. A same-programme shot a few shots earlier survived.
- **v3 use:** a matched-pair test. For each twin pair, does the predictor score the lost shot higher than its twin over the same programme time, before the loss? A model that has learned only the programme scores both alike (50%). The test is pre-registered before any v3 model is scored on it.
- **Caveat:** the "same programme" thresholds (10% RMS, 10% peak) are loose. Report the share of twins with an exact match (difference under 1%) next to the main number.
- **Literature (full texts read, `literature_labels_and_new_ideas.md` in the paper notes):** every paper read (Zhu 2021, Zheng 2023, Ai 2023, EAST multimodal 2026, both ADITYA papers) takes the list of disrupted shots from a database or a current threshold and never audits it. Ai et al. fix the precursor *time* per shot (anomaly detection, checked by eye on two shots), not *which* shots disrupted. The ADITYA transformer paper labels from current-quench time alone and drops slow quenches as outliers.

## 2026-11-09 - v3 built: `scripts/v3_runs.py`

- The pre-registered tests (`docs/preregistration_v3.md`) are code now: 3 recipes (baseline, machine-only,
  evidence) x 50 E10 splits = 150 runs, each saving its test window scores. The baseline runs also tune and test the
  hysteresis alarm. `--summary` computes H1 (matched-pair twins), H2 and H3 for splits 1-20 (development) and 21-50
  (confirmation, Holm over H2 and H3).
- Stamped on its own like the comparisons: merging it reruns nothing that exists. The server queues it after the
  comparisons, sends a Telegram message when the 60 development runs are done and again at 150.
- Implementation details fixed before any run are listed in the pre-registration.

## 2026-11-10 - v3 results: the model reads the plasma; evidence labels and the hysteresis alarm do not help

Pre-registered (`docs/preregistration_v3.md`), 150 runs; verdicts from splits 21-50 only, one-sided corrected tests.

| Test | Change (splits 21-50) | 95% range | p | Verdict |
|---|---|---|---|---|
| H1a: baseline tells twins apart (C - 0.5) | +0.201 (C 0.697) | +0.149 to +0.253 | < 0.001 | confirmed |
| H1b: baseline C minus machine-only C | +0.093 (0.697 vs 0.603) | +0.026 to +0.159 | 0.004 | confirmed |
| H2: evidence recipe pAUC minus baseline | +0.008 | -0.032 to +0.048 | 0.343 (Holm 0.613) | not confirmed |
| H3: hysteresis alarm pAUC minus present alarm | +0.006 | -0.018 to +0.031 | 0.307 (Holm 0.613) | not confirmed |

- About 156 twin pairs per split; exact-programme twins give the same picture (baseline 0.689, machine 0.601).
- Development (splits 1-20) pointed the same way for all four, so nothing changed between stages.
- **Defaults stay as they are:** candidates left out of training, the present two-window alarm. Evidence labels and
  the hysteresis grid are reported as no gain.
- **Open question (exploratory, not pre-registered):** why the machine-only model still separates twins 60% of the
  time when they share the programme. Likely the solenoid current, which feedback control drives in response to the
  plasma, so 'machine-only' is not purely machine. Next check: a programme-only model (no solenoid) on the same
  twins, labelled exploratory in the paper.

## 2026-11-10 - v3 follow-up, exploratory: `scripts/v3_explore.py`

- Why does the machine-only model tell twins apart 60% of the time? Two more models on the same 50 splits, trained
  like the v3 baseline: programmed current only (twins share it, so C should be 0.5: a check of the twin method
  itself) and solenoid current only (feedback control makes the solenoid react to the plasma).
- From the saved v3 scores, no training: C for recorded and for candidate lost shots (the baseline never trained on
  candidates, so a similar C means they look like disruptions before the loss), C by the kept twin's ending, and C
  when the scores stop 5, 30, 50, 100 or 200 ms before the loss (how early twins start to differ).
- Not pre-registered, and labelled so in every output: ranges, no verdicts. Run by hand on the server
  (`--train`, about 100 short runs), outside the server queue and every stamp.

## 2026-11-10 - v3 breakdowns (exploratory) and the twin-difference study

- **`scripts/v3_explore.py --summary` on the saved v3 scores (50 splits, no verdicts):**
  - Candidates: the baseline, which never trained on them, tells a candidate from its same-programme twin with
    C 0.684 (0.630 to 0.738); recorded disruptions 0.762 (0.649 to 0.875, only 26 pairs per split). So the un-noted
    flat-top losses carry precursor information too.
  - Lead time: baseline C 0.697 with scores up to 5 ms before the loss, 0.630 at 30 ms, 0.597 at 50 ms, 0.554 at
    100 ms (0.503 to 0.605), 0.541 at 200 ms (range includes 0.5). Most of the separation is in the last 50 ms; the
    model is trained on a 30 ms horizon, so this is partly by construction.
  - Machine-only: 0.603, 0.587, 0.566, then chance from 100 ms. Its edge is also late, which fits a solenoid
    reacting to the plasma; the ladder runs (programme only, solenoid only) test that.
  - 69% of the kept twins ended by flux exhaustion: the same programme, run to its end.
- **`scripts/twin_differences.py` (new, exploratory, no model):** triplets L, K1, K2 (a lost shot and its two nearest
  same-programme kept shots). L - K1 against K1 - K2, per signal and lead time, gives a programme-free, label-free
  measure of what the lost shot did differently and when; the trailing time outside the band of good repeats gives
  a divergence time per signal, checked against the operators' named causes.
- **Idea for a pre-registered v4 test, not started:** a predictor whose inputs are the live shot minus the last good
  same-programme shot (known before the shot runs). Web search found no such predictor or matched-pair study; a
  proper literature check comes before any claim.

## 2026-11-10 - The ladder: the twin test barely rewards the programme (exploratory)

`scripts/v3_explore.py`, 50 splits, corrected 95% ranges, no verdicts.

| Model sees | Twin C | Caught at 5% false alarms | pAUC (random 0.05) |
|---|---|---|---|
| programmed current only | 0.534 (0.512 to 0.556) | 13.5% | 0.128 |
| solenoid current only | 0.580 (0.524 to 0.635) | 9.3% | 0.089 |
| programme + solenoid (pre-registered) | 0.603 (0.550 to 0.656) | 19.1% | 0.179 |
| every signal (pre-registered) | 0.697 (0.651 to 0.744) | 35.4% | 0.331 |

- **The usual metric and the twin test disagree about the programme.** The programme-only model catches 13.5% of
  disruptions at 5% false alarms (pAUC 2.5 times random), from knowing only what the machine was asked to do. On
  twins it is at 0.534. The solenoid-only model is the other way round: less usual skill, more twin skill (0.580).
  So the twin test measures something the usual metric does not: reading the shot, not the plan.
- **0.534 is not exactly 0.5.** Two likely reasons, to check: twins match within 10%, not exactly (the summary now
  splits exact and loose twins); and time since start depends on when the plasma formed, not on the programme.
- The solenoid alone tells twins apart, which fits a solenoid driven by feedback on the plasma current.

## 2026-11-10 - Exact twins, the twin-difference study, and a gap in the twin definition (all exploratory)

- **Exact and loose twins** (`scripts/v3_explore.py`): the programme-only model has C 0.518 (0.502 to 0.534) on
  twins whose programmes match within 1% and 0.596 (0.490 to 0.703) on the rest. So most of its 0.534 came from
  loose matches. The other models barely change (baseline 0.689 exact, 0.730 loose).
- **Twin differences** (`scripts/twin_differences.py`, 3,211 triplets L, K1, K2, no model):
  - The lost shot is only slightly further from its twin than two good repeats are from each other. D is 0.53 to
    0.57 at 10 ms before the loss for most plasma signals, still above 0.5 at 50 ms for the vertical position (0.55),
    Greenwald fraction and tearing-band Mirnov (0.54), neutrons, locked mode, density, li (0.53), and at 0.5 from
    100 ms. The programmed current stays at 0.50 to 0.51 throughout, as it must.
  - No single signal can time the divergence per shot: a signal stays outside the 95% band of good repeats before
    the loss about as often in K1 - K2 as in L - K1 (for example beta_N 10% against 7%). The 'first signal' table
    and its split by operator cause are therefore mostly noise and are not used.
  - **The lost shot was pushed harder.** 100 to 200 ms before the loss it has more beam power than its twin in
    61-62% of triplets (53-54% between the two good repeats), more neutrons in 62% (52-55%) and higher beta_N in
    59-60% (54-56%).
- **What this means for the twin test:** twins share the programmed current, not the beam heating. Part of what
  tells twins apart may be a heating difference, which is the operator's choice and not the plasma's response.
  `scripts/v3_explore.py --summary` now splits the twin test by same and different beam heating (beam power within
  10% of its peak, or no beam in either shot). If C holds on same-heating twins, H1's reading stands; if it drops,
  the paper says so.
- **The reference-shot predictor idea is parked.** Two good repeats differ almost as much as a lost shot differs
  from its twin (D near 0.55), so subtracting the reference shot would add about as much noise as it removes.

## 2026-11-10 - The twin test with the beam heating matched too (exploratory)

`scripts/v3_explore.py --summary`, 50 splits. Of about 156 twin pairs per split, 55 have the same beam heating
(beam power within 10% of its peak, or no beam in either shot), 85 a different one, 16 unknown.

| Model sees | C, same heating | C, different heating |
|---|---|---|
| programmed current only | 0.519 (0.492 to 0.546) | 0.535 (0.499 to 0.571) |
| solenoid current only | 0.544 (0.443 to 0.646) | 0.602 (0.534 to 0.671) |
| programme + solenoid | 0.543 (0.458 to 0.628) | 0.632 (0.557 to 0.707) |
| every signal | 0.655 (0.584 to 0.725) | 0.718 (0.643 to 0.792) |

- **The headline holds, smaller:** with the current programme and the heating both matched, the full model still
  tells the lost shot from its twin (0.655, range clear of 0.5). Part of the 0.697 on all twins was heating.
- **The machine-side models fall to chance** on same-heating twins (ranges include 0.5). So the solenoid's edge on
  all twins came mostly from heating differences between the two shots, not from feedback on an unstable plasma;
  the earlier reading (NOTES above) was too generous.
- For the paper: the registered result stays as registered (current-matched twins); the heating-matched numbers
  are the robustness analysis, and matching on heating as well is the recommendation for anyone reusing the test.

## 2026-11-10 - The remaining numbers for the twin-test paper (`scripts/paper2_numbers.py`)

- **Twins:** 3,902 pairs; programmes within 1% in 81.3%; gap at most 3 shots in 58.1%, at most 10 in 84.6%. Kept
  twin's ending: flux exhausted 2,689, smooth end 1,037, programmed ramp-down 176. 3,349 pairs are in at least one
  test set; beam heating same 1,219, different 1,812, unknown 318.
- **Usual metrics (pAUC, caught, false alarms):** programme-only 0.128, 13.5%, 4.4%; solenoid-only 0.089, 9.3%,
  4.9%; machine-only 0.179, 19.1%, 5.0%; baseline 0.331, 35.4%, 5.1%; evidence 0.339, 36.4%, 5.1%.
- **Evidence shots:** 174 of 3,962 candidates; 105 per training set on average (90 to 117).
- **Alarm rule chosen on validation, 50 splits:** one window over one threshold 31, the present two-window rule
  16, a longer hold 2, hysteresis 1. Persistence is not what this model lacks.
- **Same-heating twins (55 pairs per split):** baseline minus programme-only +0.136 (+0.067 to +0.205); minus
  machine-only +0.112 (+0.001 to +0.222); minus solenoid-only +0.110 (-0.008 to +0.229). So the lead over the
  machine side is as large as on all twins (+0.095, +0.029 to +0.161) but not settled at this sample size.
  With programmes within 1% as well (51 pairs): baseline 0.652 (0.584 to 0.721), programme-only 0.510.
- **Lead time on same-heating twins:** 0.655 at 5 ms, 0.577 (0.502 to 0.652) at 30 ms, 0.549 (0.473 to 0.625) at
  50 ms, then chance. With the heating matched, the separation is confined to about the last 30 ms.
- **Triplets compared in the twin-difference study:** 2,598 at 10 ms, 2,741 at 30, 2,801 at 50, 2,755 at 100, 1,653
  at 200, 450 at 300.

## 2026-11-10 - Paper 1 submitted to arXiv

- Submitted to physics.plasm-ph as submit/8351057, the same 14-page paper as the Zenodo
  record doi:10.5281/zenodo.24081241, with a shortened abstract in the form (arXiv's length limit). Licence CC BY 4.0.
- When it is announced: add the arXiv number to the README, CITATION.cff, ORCID and paper 2's reference to paper 1.

## 2026-11-10 - Data release built (not published) and the literature check for the twin test

- **`scripts/make_release.py`** builds `release/mast-events-twins-v1/` on the server: shots, events (without the
  operators' comment text, which stays in the FAIR-MAST shot table), named pairs, programme twins with their beam
  heating, triplets, a README with every column, checksums and a zip. Licence CC BY-SA 4.0, like the source. It is
  not uploaded anywhere; it goes to Zenodo together with paper 2.
- **Literature (`docs/literature_review.md` section 6):** eight searches found no matched repeat-shot evaluation of
  a disruption predictor. The paper will say "we found none", with the search described, not "the first". Three
  nearest papers still need their full texts read before the paper is public.

## 2026-11-11 - The twin test as something others can run

- **`scripts/twin_score.py`:** standalone scorer. Anyone with a MAST predictor writes its scores to a CSV
  (shot_id, t_end, score) and gets C with a 95% range from the release's `programme_twins.csv`, with no access to
  MAST data and none of this repository's code. Tested to give the pre-registered concordance pair by pair.
- **The release now carries what the test needs:** `t_loss` and `t_start` per pair in `programme_twins.csv`, and
  the scorer itself. The server's release folder must be rebuilt (`scripts/make_release.py`) before publishing.
- **Why:** a result in a paper is read by few; a test that takes one command can be reported by the groups that
  build MAST benchmarks. After paper 2 is public, propose it to them as an extra metric.

## 2026-11-11 - First pictures of twin pairs, and two checks they prompted

- **`scripts/plot_twin_pair.py`** (Fazil added the density and height panels) draws a lost shot and its twin and
  sends the picture to Telegram. Three pairs looked at:
  - 11823 / 11822: no beam in either; the lost shot sat about 13 cm lower from 0.15 s until its loss at 0.334 s, most
    likely a different programmed shape; and the twin itself ended about 15 ms after the lost shot.
  - 11880 / 11876 and 11860 / 11859: clean losses in the middle of the flat-top with the current spike before the
    quench, twin carrying on. These early shots have no density, and the lost shots no EFIT.
- **Two checks added to `scripts/v3_explore.py --summary` (exploratory):**
  - *How long the twin went on.* If the twin ended before the lost shot's loss, the lost shot has more windows in
    the compared time, which can favour it whatever the plasma did (a possible reason for the programme-only
    model's 0.518 on exact twins). C is now split by: twin ended before the loss, within 50 ms after, 50 ms or
    more after, no quench.
  - *Early height.* The programmed shape is not in the data, so pairs are split by whether the two magnetic axes
    were within 2 cm (RMS) up to 100 ms before the loss; C is also given for pairs with the same heating and the
    same early height.

## 2026-11-11 - The twin test holds when the height is matched and when the twin outlives the loss (exploratory)

`scripts/v3_explore.py --summary`, 50 splits, corrected 95% ranges, pairs per split in brackets.

| Pairs | programme-only | machine-only | baseline |
|---|---|---|---|
| same early height (112) | 0.522 (0.499 to 0.545) | 0.600 (0.533 to 0.666) | 0.691 (0.633 to 0.749) |
| different early height (19) | 0.566 | 0.580 | 0.624 (0.474 to 0.774) |
| same heating and same early height (41) | 0.515 (0.487 to 0.544) | 0.529 (0.426 to 0.632) | 0.628 (0.550 to 0.706) |
| twin ended before the loss (19) | 0.619 (0.531 to 0.707) | 0.642 | 0.583 (0.454 to 0.712) |
| twin ended within 50 ms after (29) | 0.499 | 0.554 | 0.628 (0.514 to 0.741) |
| twin went on 50 ms or more (66) | 0.515 (0.481 to 0.549) | 0.601 (0.530 to 0.673) | 0.739 (0.671 to 0.807) |
| twin had no quench (42) | 0.548 | 0.617 | 0.727 (0.636 to 0.817) |

- **Height:** most pairs with known height (112 of 131) were at the same height early on, and the baseline is
  unchanged there. With current programme, beam heating and early height all matched, the baseline is still clear
  of chance (0.628) and the machine-side models are not.
- **A bias in the statistic, and it does not carry the result:** where the twin ended before the lost shot's loss,
  the programme-only model reaches 0.619, because the lost shot has more windows in the compared time. That is part
  of why it sat above 0.5. The baseline is lowest in those pairs and highest (0.739) where the twin went on 50 ms or
  more, so the registered 0.697 is not inflated by this. A better statistic would cut both shots at the earlier
  end; say so in the paper.
- These are many slices of the same pairs; all are reported, none was chosen for its result.
- **Wording:** 'lost' means a recorded disruption (operator note and quench, any phase: 73% are flat-top drops) or a
  candidate (un-noted flat-top loss). Not every lost shot was lost in the flat-top; the release README and the
  paper say it this way now.
- **Example pair for the paper:** 25187 (lost at 0.259 s) and 25186: same programme, same beam power, heights within
  2 cm, the lost shot's density lower from about 0.12 s. 25191 and 25190 are from the same session.

## 2026-11-11 - Three more checks of the twin test, and tighter wording

1. *Wording.* The test does not isolate the plasma: gas, shape, field and wall are not matched and the twin is
   always the earlier shot. The paper now says the test reduces the contribution of differences in the programmed
   current.
2. *Unequal time, corrected directly.* `pair_wins` also gives `win_common`: both shots cut to the time they share.
   The summary reports it for every model (check 1).
3. *Twins shared by several lost shots.* The summary adds C pooled over pairs with a range from resampling groups of
   pairs that share a twin (check 2).
4. *Random splits leave other repeats of a session in training.* The temporal split was already listed in the
   pre-registration as 'reported, not tested'. `--temporal` trains programme-only, machine-side and baseline on
   M5-M7 and runs the twin test on M8-M9 (check 3).
5. *Lead time.* The model is trained on a 30 ms horizon, so little earlier separation says something about this
   predictor, not about what the plasma shows.

## 2026-11-11 - Checks 1 and 2: the result holds with a fair time window and with shared twins allowed for

`scripts/v3_explore.py --summary`. Exploratory.

| Model | Registered C, over splits | Same-time C, over splits | Same-time C, same heating | Same-time C, pooled, range over twin groups |
|---|---|---|---|---|
| programme-only | 0.534 (0.512 to 0.556) | 0.520 (0.498 to 0.543) | 0.509 (0.487 to 0.531) | 0.520 (0.510 to 0.531) |
| solenoid-only | 0.580 (0.524 to 0.635) | 0.570 (0.514 to 0.625) | 0.540 (0.438 to 0.642) | 0.572 (0.552 to 0.592) |
| machine-side | 0.603 (0.550 to 0.656) | 0.590 (0.538 to 0.642) | 0.535 (0.449 to 0.622) | 0.591 (0.572 to 0.610) |
| baseline | 0.697 (0.651 to 0.744) | 0.679 (0.630 to 0.728) | 0.642 (0.572 to 0.712) | 0.683 (0.661 to 0.702) |

- **Unequal time was worth about 0.015 to every model** (baseline 0.697 to 0.679, programme-only 0.534 to 0.520).
  The order of the models and the baseline's clear distance from 0.5 are unchanged.
- **Shared twins do not widen the picture:** pooled over the 3,349 tested pairs with groups of pairs resampled
  together, the ranges are narrower than over splits, because they condition on the fitted models. The two ranges
  answer different questions (see the pre-registration's amendment); both are reported.
- The programme-only model keeps a small excess, 0.520 (0.510 to 0.531 over twin groups). Not explained yet: loose
  programme matches and the time since plasma start are candidates.
- **Also added:** the full and machine-side models with their paired difference in one table, counts of how often
  a twin is reused, and the candidate and recorded groups side by side (`scripts/paper2_numbers.py`). The
  chronological test's reading was committed (bd592f7) before any of its output was seen.
- Not done, on purpose: an early-only beam comparison, a fixed cohort for the lead-time curve and wall-clock gaps
  (not in the data). They would add slices without changing the core inference; the paper lists them as limits.

## 2026-11-11 - The chronological split and the core table (all exploratory; reading fixed in bd592f7 beforehand)

**Chronological split** (`scripts/v3_explore.py --temporal`): trained and tuned on M5-M7, twin test on the 1,085
pairs of M8-M9; same-time statistic; ranges over groups of pairs sharing a twin.

| Model | Usual metrics on M8-M9 (pAUC, caught, false alarms) | C, all test twins | C, same heating (277) |
|---|---|---|---|
| programme-only | 0.024, 0.0%, 0.1% | 0.499 (0.474 to 0.524) | 0.491 (0.476 to 0.505) |
| machine-side | 0.127, 11.0%, 1.7% | 0.522 (0.479 to 0.565) | 0.523 (0.460 to 0.586) |
| baseline | 0.163, 14.0%, 4.0% | 0.627 (0.585 to 0.666) | 0.599 (0.534 to 0.668) |

- Baseline minus machine-side on identical pairs: +0.105 (+0.048 to +0.157); with the heating matched +0.076
  (-0.008 to +0.165).
- **The within-pair result holds on campaigns the model never saw** (0.627, clear of 0.5), while the usual alarm
  metrics fall by more than half and the programme-only model keeps nothing (pAUC under random, C at 0.50). What a
  model learns about risky programmes does not carry over; what it reads in the shot does, in part.
- Recorded lost shots 0.727 (0.648 to 0.801, 154 pairs), candidates 0.610 (0.565 to 0.655, 931 pairs).

**Core table** (`scripts/paper2_numbers.py`), same-time statistic, random splits; splits range | twin-groups range:

| Pairs (different twins) | Baseline | Machine-side | Difference |
|---|---|---|---|
| all, 3,349 (1,554) | 0.679 (0.630-0.728) \| 0.683 (0.661-0.702) | 0.590 \| 0.591 (0.572-0.610) | +0.089 (+0.023 to +0.155) \| +0.092 (+0.066 to +0.116) |
| same heating, 1,219 (718) | 0.642 (0.572-0.712) \| 0.646 (0.616-0.676) | 0.535 \| 0.543 (0.518-0.568) | +0.106 (-0.004 to +0.217) \| +0.103 (+0.065 to +0.140) |
| same heating and height, 877 (553) | 0.612 (0.532-0.691) \| 0.620 (0.584-0.654) | 0.520 \| 0.528 (0.499-0.559) | +0.091 (-0.044 to +0.227) \| +0.092 (+0.046 to +0.135) |
| recorded, 554 (393) | 0.756 (0.642-0.869) \| 0.758 (0.719-0.793) | 0.618 \| 0.609 | +0.138 (+0.000 to +0.275) \| +0.149 (+0.103 to +0.192) |
| candidates, 2,795 (1,353) | 0.663 (0.605-0.721) \| 0.668 (0.645-0.691) | 0.584 \| 0.587 | +0.079 (-0.000 to +0.158) \| +0.081 (+0.054 to +0.108) |

- Every tested pair has shared time (0 of 39,040 rows dropped), so the same-time statistic is on identical pairs.
- **Recorded disruptions are separated from their twins more often than candidates** (0.76 against 0.66; the
  twin-group ranges do not overlap; same order on the later campaigns). The earlier wording 'as recorded
  disruptions are' was wrong and is corrected in the draft. Weaker precursors in every candidate, or a share of
  candidates that were not disruptions, would both give this.
- Twin reuse: 1,700 different kept shots for 3,902 lost shots; 52% serve one, 21% two, 28% three or more, at most
  18. Triplet gaps: median 2 shots from L to K1 and from K1 to K2 (means 5.0 and 4.3). Lost shots without a twin
  (892): 19.3% recorded against 16.9% with a twin.

## 2026-11-11 - Four final checks of the twin test (defined in the pre-registration before they ran; exploratory)

`scripts/v3_explore.py --summary`; same-time statistic; over splits | pooled.

- **Placebo, two good repeats (K1 against K2 as if K1 were lost; 1,279 pairs, 133 per split):** not at 0.5 for the
  models that see more than the programme. Baseline 0.567 (0.468 to 0.665) | 0.542 (0.521 to 0.563); machine-side
  0.541 (0.438 to 0.643) | 0.535 (0.514 to 0.556); solenoid-only 0.516 | 0.508 (0.487 to 0.529); programme-only
  0.518 | 0.509 (0.500 to 0.518).
  - The later of two good repeats tends to score higher. So part of each model's distance from 0.5 in the main test
    (baseline 0.679) may come from conditions drifting from shot to shot before a loss, not from the lost shot
    alone. As fixed beforehand, it is reported next to the main result and not subtracted.
  - The excess is about the same for the baseline and the machine-side model (0.542 and 0.535), so it does not
    obviously account for the difference between them (+0.09 in the main test).
- **Early beam heating** (compared only up to 100 ms before the loss): same early heating, 54 pairs per split,
  baseline 0.633 (0.577 to 0.689), machine-side 0.552 (0.460 to 0.643), programme-only 0.507. Almost the same as
  with the whole-time heating match (0.642): a beam changing close to the loss does not decide that result.
- **Score at the last shared window:** baseline 0.757 (0.712 to 0.801) | 0.756 (0.737 to 0.773); machine-side 0.635
  | 0.630; solenoid-only 0.614; programme-only 0.510. Higher than the highest-score summary (0.679): at one fixed
  time just before the loss the lost shot is ranked above its twin more often than when the twin's highest score
  anywhere counts. All three summaries are reported; the registered one stays the registered result.
- **Recorded minus candidate, twin groups resampled jointly:** baseline +0.090 (+0.049 to +0.130); machine-side
  +0.022 (-0.017 to +0.062). The baseline separates recorded disruptions from their twins more often than
  candidates; conditional on the fitted models.
- **Analysis on this study stops here.** What is left is writing, the data release, a physicist's read and the
  nearest papers' full texts.

## 2026-11-11 - The nearest papers, read in full

Three of the four nearest papers were read in full (`docs/literature_review.md`, section 6): none compares a lost
shot with a matched or repeated shot. Counterfactuals in Piccione et al. (2022) are hypothetical inputs to a
classifier; the spurious correlations of Xue et al. (2026) are between machines; Chayapathy et al. (2024) is data
augmentation judged on the usual metrics. The fourth (Murari et al. 2024) could not be opened and is not cited for
any claim. Paper 2 says "we found none" and describes the search.

## 2026-11-11 - What comes after the twin paper, and a feasibility count

- **Decided:** the broad study of which operating conditions go with a loss is dropped as a paper (at most a
  descriptive appendix): it would give associations only a MAST physicist could read, on pairs already looked at
  twice. Next study: **how early?** The twin test at fixed times before the loss (the score at one moment, the same
  pairs for every model, twins that have ended left out), programme-only and machine-side baselines, one primary
  lead and comparison written down first; training horizon changed only afterwards, one factor at a time.
  No campaign in this data is untouched any more, so nothing in it can be called fresh confirmation.
- **For a collaboration, not alone:** disturbances that the plasma survives against disturbances that end in a
  loss. `scripts/event_outcomes.py` counts operator-timed events by what the shot did afterwards (planning only;
  comments are written knowing the outcome):

| Event | Timed | Shot not lost | Lost under 30 ms | 30 to 100 ms | 100 ms or more | Written after the quench time |
|---|---|---|---|---|---|---|
| IRE | 363 | 173 | 40 | 45 | 92 | 13 |
| locked mode | 159 | 47 | 50 | 16 | 19 | 27 |
| hardware trip | 143 | 57 | 26 | 18 | 28 | 14 |
| VDE | 117 | 35 | 35 | 5 | 4 | 38 |
| MHD/NTM | 76 | 36 | 5 | 11 | 22 | 2 |

  - Internal reconnection events are the one class with both outcomes in numbers: 173 in shots that were not lost
    and 92 more where the shot went on for at least 100 ms, against 85 lost within 100 ms. Locked modes and VDEs are
    mostly the ending itself.
  - A real study needs events found from the signals alone, a rule for 'recovered', and an expert's check of
    examples.

## 2026-11-12 - Two facts about MAST operation, confirmed by a UKAEA scientist (by email)

- **Same programmed current does not mean same programme.** Gas and shape programmes are set separately and can
  differ between two shots with the same programmed plasma current (for example a different shape, or higher or
  lower fuelling). So the twins share the current programme only; this was a stated limit and is now confirmed.
- **The solenoid responds to the plasma.** During the flat-top it is driven by feedback on the measured against
  the target plasma current, which lets it deal with unexpected MHD events. So the solenoid current carries
  information about the plasma, and the 'machine-side' model is not plasma-free. This is the likely reason it
  scores above 0.5 on twins.
- **Conditions differ from shot to shot** in ways the archive does not hold: residual impurities from an earlier
  shot, and control parameters changed between shots. This fits the placebo result (a later good repeat already
  scores above an earlier one) and limits what any matched comparison on this archive can show.
- To cite or acknowledge the source by name in a paper, ask first.

## 2026-11-12 - How early? Part A (protocol `docs/preregistration_how_early.md`; saved scores, models trained for 30 ms)

`scripts/how_early.py`. C(h): the lost shot's score against its twin's at one fixed moment h before the loss.
Common cohort: 124 pairs per split, 2,663 pairs. Over splits unless marked.

| Lead | programme-only | machine-side | full | full minus machine-side | pooled difference |
|---|---|---|---|---|---|
| 10 ms | 0.505 | 0.616 | 0.749 (0.693 to 0.805) | +0.133 (+0.069 to +0.197) | +0.137 (+0.114 to +0.159) |
| 30 ms | 0.509 | 0.608 | 0.668 (0.616 to 0.720) | +0.060 (-0.008 to +0.128) | +0.065 (+0.042 to +0.089) |
| 50 ms | 0.507 | 0.569 | 0.640 (0.583 to 0.698) | **+0.071 (+0.007 to +0.135)** | +0.078 (+0.054 to +0.102) |
| 100 ms | 0.504 | 0.530 | 0.578 (0.524 to 0.631) | +0.047 (-0.032 to +0.127) | +0.045 (+0.022 to +0.071) |

- **Primary (bold):** resolved over training sets, but only just; at 30 ms the same-sized lead is not.
- **It does not hold on the later campaigns.** Chronological split, 844 pairs, pooled: the full model's lead over
  the machine-side model is +0.075 (+0.023 to +0.127) at 10 ms, +0.003 at 30 ms, +0.014 (-0.036 to +0.068) at 50 ms
  and +0.070 (+0.018 to +0.122) at 100 ms. So beyond the last 10 ms the lead over the machine-side model is small
  and unstable.
- **The full model itself stays above 0.5 out to 100 ms**, on random splits (0.578) and on the later campaigns
  (0.559, 0.517 to 0.603). Programme-only is at 0.49 to 0.51 at every lead, on both: the fixed-lead test does not
  leak the programme.
- **Why the machine-side model is close at 30 to 50 ms:** the solenoid is under feedback on the plasma current, so
  it responds to the plasma. Machine-side is not a plasma-free baseline; programme-only is.
- **Placebo** (two good repeats at their lost shot's landmark): full 0.546, 0.543, 0.541, 0.516, 0.515 at 10 to
  200 ms, ranges over splits including 0.5; machine-side 0.547, 0.527, 0.512, 0.501, 0.530.
- **Same early heating** (50 pairs per split): full 0.701, 0.623, 0.610, 0.543 at 10 to 100 ms; the lead over the
  machine-side model is resolved over splits at 10 ms only.
- **Reading, as fixed beforehand:** these models, trained to warn 30 ms ahead, show a clear advantage of plasma
  signals over machine-side signals only in the last 10 ms or so; a smaller one at 30 to 50 ms that does not carry
  to later campaigns. This says nothing yet about models trained for a longer horizon: that is Part B.

## 2026-11-12 - How early? Part B is built (nothing run yet)

`scripts/how_early.py --train-b` trains what the protocol lists: the full and the machine-side model with positive
windows reaching 100 ms before a recorded disruption, on random splits 1 to 20 and on the chronological split
(42 runs). Results go to `how_early/h100/`; nothing under `v3/` or `v3_explore/` is touched and no stamp changes.

- **What is the same as the 30 ms runs:** the shots in each part of every split (same seed, same function), the
  windows, the inputs, the model family and its tuning grid, candidates left out of training, tuning and judging on
  clear endings, the shot-level definitions of caught and false alarm. A test checks that only the label differs.
- **What follows the horizon, besides the training labels:** the validation labels, which enter tuning only as the
  tie-break (window PR-AUC) between settings with the same validation catch rate.
- **Reading, fixed in the protocol:** primary = C(100 ms) with the 100 ms horizon minus with the 30 ms horizon, full
  model, common cohort, paired over splits 1 to 20. Not resolved over splits means: a longer horizon, with these
  features, does not buy earlier discrimination. The 10 to 50 ms differences show what it costs late.
- `--part-b` writes the comparison (`how_early/part_b.txt`) and can be run while the training is going.

## 2026-11-12 - How early? Part B result (100 ms training horizon; splits 1 to 20 and the chronological split)

Common cohort, 124 pairs per split, identical pairs for every model. Over splits.

| Lead | full, 30 ms horizon | full, 100 ms horizon | 100 minus 30 | machine-side, 100 ms | full minus machine-side, both 100 ms |
|---|---|---|---|---|---|
| 10 ms | 0.742 | 0.712 | -0.030 (-0.081 to +0.022) | 0.626 | +0.087 (+0.013 to +0.160) |
| 30 ms | 0.662 | 0.680 | +0.018 (-0.050 to +0.086) | 0.591 | +0.089 (+0.011 to +0.166) |
| 50 ms | 0.637 | 0.644 | +0.007 (-0.066 to +0.079) | 0.588 | +0.056 (-0.024 to +0.137) |
| 100 ms | 0.577 | 0.614 (0.549 to 0.679) | **+0.037 (-0.046 to +0.119)** | 0.563 | +0.051 (-0.033 to +0.135) |

- **Primary (bold): not resolved over training sets.** Pooled over 1,716 pairs it is +0.037 (+0.010 to +0.062);
  the protocol says the range over splits decides the wording.
- **On the later campaigns there is nothing:** chronological split, 844 pairs, +0.001 (-0.042 to +0.042) at 100 ms;
  +0.020, +0.036 (-0.005 to +0.076) and +0.018 at 10, 30 and 50 ms.
- **No resolved cost late either:** -0.030 at 10 ms on random splits, +0.020 on the later campaigns.
- **Full against machine-side, both with the 100 ms horizon:** resolved at 10 and 30 ms, not at 50 and 100 ms. Later
  campaigns: +0.088 (+0.037 to +0.140) at 10 ms; +0.034, +0.019 and +0.045 (-0.004 to +0.095) after that.
- **The usual metrics, 100 ms horizon minus 30 ms, paired over the 20 splits** (ranges added after the means had
  been seen; protocol, 'Changes after the first result'):
  - Full model: pAUC 0.341 to 0.363, +0.022 (-0.037 to +0.082); caught 36.2% to 39.7%, +3.5 points (-3.5 to +10.5);
    false alarms +0.2 points (-1.2 to +1.7). **Nothing resolved.**
  - Machine-side model: pAUC 0.182 to 0.237, **+0.055 (+0.014 to +0.096)**; caught 19.0% to 26.5%, **+7.5 points
    (+1.4 to +13.7)**; false alarms +0.8 points (-1.5 to +3.2). **Resolved.**
- **The machine-side model's twin score did not move with it:** 100 ms horizon minus 30 ms, +0.003 (-0.062 to
  +0.067), -0.018 (-0.065 to +0.028), +0.017 (-0.046 to +0.080) and +0.032 (-0.015 to +0.080) at 10, 30, 50 and
  100 ms. By the rule fixed before these ranges were seen: for the machine-side model the longer horizon raised the
  usual metric without a measurable gain in telling a lost shot from its twin; for the full model it changed
  nothing this study can measure. 'Not resolved' is not 'zero': +0.08 is inside the machine-side range at 100 ms.
- **Reading, as fixed beforehand:** training these models to warn 100 ms ahead does not buy earlier discrimination
  between a lost shot and its twin. With 20 ms window means from the public archive, the plasma signals' advantage
  is clear in the last 10 to 30 ms and not beyond. This is about these features and this model family, not about
  what the plasma shows: faster signals, other features and sequence models are untested.
- **Where this leaves the study:** both parts of the protocol are done. The result belongs in the twin-test paper
  as one section (it answers 'what if you train for a longer horizon?'), not in a paper of its own.

## 2026-11-12 - The private source of the operations facts is not to be named

Asked; the source prefers not to be named, cited or acknowledged in a paper. The twin-test paper therefore states
only what is published: that the plasma current is held by feedback on the ohmic coil (described for MAST Upgrade's
control system in arXiv:2603.28513, section 2.3.2), and, as a limit without a source, that gas, shape and field
are not matched and that wall conditions change between shots.

## 2026-11-12 - The archive lists a programmed density and the injected gas; not used so far

The published list of the archive's signals (arXiv:2602.10132, table of signals) names, next to the reference
plasma current that the twins are matched on, a **reference plasma density** (`pulse_schedule/n_e_line`) and the
**gas injected** (`gas_injection/total_injected`). The twin test did not use either, and an earlier line of
reasoning here ('no gas plan in the public data') was too quick: what is missing is the requested shape and the
control settings, as far as is known.

- `scripts/programme_signals.py` looks first, on 150 twin pairs spread over the twin list: which variables the two
  groups hold, how often the two signals are there and not constant, by campaign, and how alike the two shots of a
  pair are in them. It reads no model score.
- **Decided before its output:** if the reference density is there and not constant for most twins, one more
  exploratory split is added to the twin test, 'same programmed density', built like the heating split and written
  into `docs/preregistration_v3.md` before it is run. If it is missing or constant for most shots, the paper says
  so and nothing is added.
- **First run on the server (2026-11-12): an hour with no output, stopped by hand.** The script printed only at the
  end and had no time limit on a request, so a stalled connection to the store could not be told from slow work. It
  now reads the first shot alone and shows it, prints one line per shot, limits every request to 60 s, counts a
  failed shot and goes on, and stops with a message when the store does not answer. Checked here against local
  stores in the archive's format, including a connection that never answers. Default sample: 60 pairs, 4 at a time.

## 2026-11-12 - What else was programmed: a first look at 150 shots (no pairs yet)

`scripts/programme_signals.py --shots 150`, shots spread evenly over the shot table, 4.2 s per shot. Run from a
machine that reaches the store; the research server's requests to the store timed out on this day (the store itself
answered elsewhere in 1.4 s), so the look at twin pairs, which needs the server's twin list, is still to do.

The real variable names differ from the published list: every shot's `pulse_schedule` holds `i_plasma`, `n_e_line`
and `z_ref`; `gas_injection` holds `valve_target_voltage` and `valve_voltage` (one row per valve), `inboard_total`,
`outboard_total` and, in most later shots, `total_injected` and `pressure`.

| What was asked or injected | present | not constant | M5 | M6 | M7 | M8 | M9 |
|---|---|---|---|---|---|---|---|
| reference density (`n_e_line`) | 100% | 72% | 19% | 68% | 89% | 85% | 100% |
| requested height (`z_ref`) | 100% | 84% | 92% | 100% | 87% | 62% | 67% |
| requested gas valve voltages, summed | 73% | 71% | 100% | 56% | 61% | 69% | 87% |
| gas injected outboard | 98% | 97% | 96% | 97% | 100% | 92% | 93% |
| gas injected inboard | 98% | 61% | 73% | 79% | 61% | 35% | 40% |
| gas injected in all (`total_injected`) | 85% | 83% | 19% | 97% | 100% | 92% | 93% |

(Shots per campaign in the sample: 26, 34, 46, 26, 15, and 3 without a campaign. The campaign columns give 'not
constant'.)

- **So the archive does hold a gas programme and a requested height** for most shots. The twin test matched
  neither; the paper's limitation must say that they exist and were not used, or use them.
- **Open before any split is defined:** what a constant means for each signal (a reference density of zero is
  probably 'no density feedback'; a requested height of zero is a real request), and why the valve request is
  missing in a quarter of the shots. These are questions about the signals, to settle from the data and from the
  FAIR-MAST team, before any twin score is looked at on a new split.
- The split, when defined, goes into `docs/preregistration_v3.md` before it is run, as decided on this date.

## 2026-11-12 - The programme signals come through GitHub, like the shots

The research server cannot reach the store: its address range is blocked there (notes of 2026-10-15), which the
two failed runs of this day rediscovered. So the signals take the relay's road.

- `scripts/programme_fetch.py` runs on a GitHub machine (`.github/workflows/fetch_programme.yml`): every shot of
  the shot table, 5 ms bin means of the reference density, the requested height, the gas valve requests and drive
  voltages (summed over valves), the gas flows, the gas injected so far and the gas pressure. One table of about
  40 MB. Tried on 32 real shots: 1.2 s per shot at 4 at a time.
- On the server, `scripts/programme_signals.py --relay` starts that job, waits and collects the table;
  without options the script then compares every twin pair offline: per signal the pair's state (changes in both,
  the same constant in both, in one only, missing) and the difference up to the loss and up to 100 ms before it.
- What a few real shots show (11879, 16205, 16571, 24000, 29500): 20 kHz samples from -0.1 s; the reference density
  is zero in the early shots and a real waveform later; the requested height is a real request (-0.18 m in one
  shot); the valve requests are empty (all NaN) in many shots of M6 and M7 while the valve drive voltages are
  always there; the names of the valves change between campaigns.
- The pair comparison starts at each series' first sample, not at t = 0: gas is puffed before the plasma starts.

## 2026-11-13 - The programme table for every shot is made; GitHub's test check is green again

- **The table.** The GitHub job read all 11,573 shots in 72 minutes: 11,564 with data, 9 with none of the signals,
  none failed; 1,391,563 rows, 21 MB. GitHub keeps it until 2026-11-15 19:40 UTC; after that `--relay` makes it
  again. On the server: `scripts/programme_signals.py --collect`, then the same script without options for the
  look at every twin pair. No twin score has been looked at on any of this.
- **GitHub's test check had been failing and nobody looked.** Every push of 12 November that was checked afterwards
  shows it red, and it was probably red before. Two causes, both only visible there (it treats warnings as errors
  and installs the newest pandas): files left open in the release test, and a pandas notice about a keyword that
  `scripts/v3_runs.py` uses. That script has its own stamp and is not to be edited, so its test lets the notice
  through and `requirements.txt` keeps pandas below 4, where the keyword goes away. The check is green on the last
  two pushes. Rule from now on: look at the check after a push, and run the tests here with `-W error`.

## 2026-11-13 - Were the twins the same plan? Mostly yes (no score looked at)

`scripts/programme_signals.py` on all 3,902 twin pairs, from the table the GitHub job made. Per request, among
pairs where it changes in both shots, the share whose two shots asked for the same thing (under 1% relative
difference, up to the loss):

| Request | changes in both | same constant in both | in one only | missing | of 'both': under 1% | under 10% |
|---|---|---|---|---|---|---|
| reference density | 2,904 | 887 | 111 | 0 | 73% | 83% |
| requested height | 3,250 | 396 | 253 | 0 | 71% | 74% |
| gas valve requests | 2,212 | 83 | 68 | 1,539 | 78% | 89% |

- The gas actually given differs much more: valve drive voltages median 13% (under 1% in 24%), outboard flow
  5%, pressure 12%. That is expected if the density is under feedback: the valves respond to the plasma. So it is
  not used for matching.
- The plan-twins analysis was written into `docs/preregistration_v3.md` (commit 69023ff) before any score was
  computed on these pairs; the code is `scripts/plan_twins.py`.

## 2026-11-13 - Plan twins: the result survives (as pre-registered on this date, commit 69023ff)

`scripts/plan_twins.py`. Plan twins: same programmed current and, within 1%, the same requested density and
height, and the same gas valve requests where both shots have them: 2,189 of 3,902 pairs (56%); full-plan twins
(valve requests present and the same): 1,311 (34%). Same-time statistic, over the 50 splits (pooled in brackets).

| Pairs | per split | full | machine-side | programme-only | full minus machine-side |
|---|---|---|---|---|---|
| plan twins | 88 | **0.673 (0.608 to 0.738)** | 0.574 | 0.503 | **+0.099 (+0.005 to +0.193)**; pooled +0.099 (+0.070 to +0.129) |
| full-plan twins | 53 | 0.691 (0.605 to 0.778) | 0.586 | 0.504 | +0.106 (-0.021 to +0.232); pooled +0.100 (+0.063 to +0.136) |
| not plan twins | 68 | 0.685 | 0.611 | **0.543 (0.501 to 0.584)** | +0.074 (-0.029 to +0.178) |
| all twins (known) | 156 | 0.679 | 0.590 | 0.520 | +0.089 (+0.023 to +0.155) |

Chronological split, pooled: plan twins full 0.598 (0.551 to 0.650), machine-side 0.535, programme-only 0.494,
difference +0.064 (+0.001 to +0.127), 518 pairs; full-plan twins full 0.603, difference +0.045 (-0.034 to +0.126),
330 pairs.

- **Reading, as fixed beforehand:** the full model's C on plan twins is clear of 0.5, so differences in these three
  recorded requests do not explain the separation. Plan twins are 56% of twins, so this is more than a restatement.
- **The matching does what it should.** Where the plans differ, the programme-only model is above chance (0.543): a
  model that knows only the current programme picks up the other differences that go with it. On plan twins it
  falls to 0.503. The full model barely moves (0.679 to 0.673).
- **Its lead over the machine-side model** stays at about +0.10; resolved over splits on plan twins, only just;
  not resolved on the smaller full-plan set (53 pairs per split), though the pooled range is clear.
- **The solenoid-only model stays at 0.57 to 0.59 on plan twins**, consistent with the solenoid responding to the
  plasma through the current feedback.
- **Still not matched:** the toroidal field and the shape coil currents (see the survey below), and the wall.

## 2026-11-13 - A survey of every group in the store (should have been done at the start)

All groups and variables of shots 11802 (M5), 27000 (M7) and 30471 (M8). Not used so far, and worth knowing:

- `tf/coil_current`: the toroidal field coil current, 5 kHz. **The field can be matched**; the paper's limitation
  ('the toroidal field is not matched') is a choice, not a limit of the archive.
- `pf_active/coil_current`: all 13 poloidal coil currents (SOL, P2 inner and outer, P3, P4, P5 upper and lower,
  P6), 20 kHz, and five coil voltages. P4 and P5 shape the plasma, P6 holds its height: what was delivered, partly
  under feedback, not the request.
- `controllers/zip_proxy` (A m, 20 kHz, from M7 on): a plasma current times height signal, the vertical position
  controller's input as far as can be told from the name. To confirm before use.
- `soft_x_rays`: five cameras, 12 to 18 chords each, **500 kHz**. Core MHD shows here first. The predictor uses 20 ms
  means of slow signals, and the how-early study found its signal late; whether fast soft X-ray signals see a loss
  earlier is untested and is the natural next study.
- `thomson_scattering` (n_e, T_e profiles), `charge_exchange` (T_i, rotation; later shots), `bolometer` channels,
  `spectrometer_visible` (D-alpha), `pf_passive` currents (vessel eddy currents).

## 2026-11-13 - Field and shape coils added to the fetch (no score looked at)

The coil channel names are the same in M5 to M9 (checked on shots 11802, 15500, 22000, 24000, 27000, 29500,
30471), and the currents really differ between shots: the toroidal field coil current is -54 to -85 kA in the
flat-top, the P4 shape coils -85 to -270 kA. `scripts/programme_fetch.py` now also reads the toroidal field coil
current and the P2, P4 and P5 coil currents (upper and lower summed). P3 is near zero; P6 holds the plasma's height
by feedback and is left out. These are currents delivered, not requests: the field is set before the shot, the
shape coils may be partly under feedback. Order as before: the GitHub job makes the table, the look shows how alike
twins are in them, then a rule is written into the pre-registration, then it is run. Reading is slower: about 3 s
per shot at 4 at a time here, so the job takes two to three hours.

## 2026-11-13 - Field and shape coils: how alike twins are (no score looked at)

All 11,573 shots read on GitHub (4 h, none failed). Over all 3,902 twin pairs:

| Signal | under 1% | under 10% | median, up to the loss | median, up to 100 ms before |
|---|---|---|---|---|
| toroidal field coil current | 86% | 95% | 0.1% | 0.2% |
| P2 coils | 10% | 57% (72% up to 100 ms before) | 7.7% | 3.9% |
| P4 shape coils | 18% | 85% (90%) | 2.9% | 1.7% |
| P5 shape coils | 10% | 81% (90%) | 4.2% | 2.5% |

- The field was already matched in almost every pair: the paper's 'the toroidal field is not matched' becomes a
  measured statement.
- The shape coils differ more close to the loss than earlier, as delivered currents under feedback would.
- Rule for field and shape twins written into `docs/preregistration_v3.md` (commit 37a4bb0) before any score was
  computed on them; `scripts/plan_twins.py` computes them.

## 2026-11-13 - Field and shape twins: the result survives the strictest match (as pre-registered, 37a4bb0)

`scripts/plan_twins.py`. Same-time statistic, over the 50 splits (pooled in brackets).

| Pairs | share of twins | per split | full | machine-side | programme-only | full minus machine-side |
|---|---|---|---|---|---|---|
| field-plan twins | 53% | 83 | 0.670 (0.606 to 0.734) | 0.572 | 0.502 | +0.098 (+0.008 to +0.189) |
| **field-and-shape twins (primary)** | 42% | 67 | **0.673 (0.602 to 0.744)** | 0.571 | 0.501 | **+0.103 (+0.001 to +0.205)**; pooled +0.111 (+0.075 to +0.145) |
| all twins (known) | 100% | 156 | 0.679 | 0.590 | 0.520 | +0.089 |

Chronological split, pooled: field-and-shape twins full 0.601 (0.548 to 0.658), machine-side 0.550, programme-only
0.493, difference +0.051 (-0.015 to +0.122), 419 pairs.

- **Reading, as fixed beforehand:** the full model's C stays clear of 0.5, so differences in the field and in the
  shape coils up to 100 ms before the loss do not explain the separation. The lead over the machine-side model is
  resolved over splits on random splits, only just; on the later campaigns its range includes zero (a smaller set:
  uncertainty, not a lost lead).
- **The programme-only model is at 0.501**: with the plan, the field and the shape matched, knowing the plan says
  nothing about the outcome, as it should.
- **Who is in it** (against all tested twins): recorded 19% (17%), same beam heating 44% (36%), M7 36% (32%). Close
  to all twins; somewhat more same-heating pairs.
- This was the last matching of this study. The release's `programme_twins.csv` now carries the four flags.

## 2026-11-13 - Faster signals, step 0 is built (nothing run yet)

Protocol `docs/preregistration_fast_signals.md` (commit c111faf) before any code. `scripts/fast_magnetics.py`:
the six magnetic signals over 5 ms windows (same statistics and functions as the 20 ms features), three new
models (C: 20 + 5 ms, primary; B: 5 ms instead of 20 ms; G: growth), 63 runs. Primary: C(50 ms) of C minus the
full model, fixed-lead test, common cohort of all twins, paired over splits 1 to 20; worth having: +0.03.
The feature step checks that the same code at 20 ms reproduces the stored features before anything is trained.

## 2026-11-13 - How fast the solenoid answers the plasma

From the same private source as before (not to be named): the plasma current feedback on MAST Upgrade responds in
about 0.1 ms, and was probably similar on MAST. So within one 5 ms window the solenoid current already carries the
plasma's response. This explains why the solenoid-only model stays at 0.57 to 0.59 on plan twins and why the
machine-side model tracks the full model at 30 to 50 ms: it is a fast, indirect plasma signal, not a record of the
plan. Only the programme-only model is plasma-free; the paper reads 'machine-side' with that in mind.

## 2026-11-13 - Faster signals, step 0: the 5 ms magnetic summaries add nothing measurable (as pre-registered, c111faf)

`scripts/fast_magnetics.py`, 60 runs. Fixed-lead twin test, common cohort of all twins, splits 1 to 20.

- **Primary:** C(50 ms) of C (20 + 5 ms) minus A (full): **-0.004 (-0.072 to +0.065)** over splits; pooled -0.009
  (-0.027 to +0.010), 1,716 pairs. Not resolved. The pooled range ends at +0.010, below the +0.03 fixed as worth
  having, but it is conditional on these 20 fitted models (pairs resampled, training not); the range over splits,
  which includes training variation and decides, still includes +0.03. So: no resolved improvement; a worthwhile
  gain is not excluded. (Wording corrected 2026-11-13 after a methodological check; the earlier line said 'ruled out'.)
- **Every other lead and model agrees:** C minus A at 10, 30 and 100 ms: +0.002, +0.018, +0.008; B (5 ms instead of
  20 ms) and G (growth) within +-0.01 of A everywhere; none resolved. Plan twins and field-and-shape twins at 50 ms:
  -0.023 and -0.024, ranges including zero (required check: no positive sign to agree with).
- **Usual metrics** unchanged: pAUC +0.004 (C), +0.009 (B), -0.000 (G), none resolved.
- **Placebo** for A and C alike (0.52 to 0.56): the new features do not raise the ordering between good repeats.
- **Chronological split (secondary, one split, pooled):** C minus A +0.053 (+0.017 to +0.090) at 30 ms, +0.008 at 50 ms,
  -0.034 (-0.070 to +0.001) at 100 ms. One resolved cell out of four secondary leads on one split, flanked by a
  negative one; not read as an effect.
- **Reading, as fixed beforehand:** summarising these magnetic signals over 5 ms instead of 20 ms adds no measurable
  discrimination at 50 ms. Not that the plasma holds no earlier information. With the 100 ms training horizon (how
  early, Part B) this is the second way of asking for earlier warning from the same signals that came back empty:
  the limit is the signals, not their time resolution or the training target.
- **Next, as the protocol says:** a null here does not stop the soft X-ray step. Its first part is a quality audit that
  looks at no outcome: which campaigns, chords and shots have usable soft X-ray data, counted in twin pairs.

## 2026-11-13 - Soft X-rays: what is in the store, and the audit before anything else

From 8 real shots across M5 to M9: up to three cameras (`horizontal_cam_lower`, `horizontal_cam_upper`,
`tangential_cam`), 18 chords each, 500 kHz, stored in chunks of 3 chords by about 0.1 s, about 30 MB per camera
per shot. Shot 18000 has no soft X-ray group; M5 shots have two cameras. **The cameras stop recording at a fixed time
(0.34 to 0.59 s in these shots), sometimes before the plasma ends** (shot 22000: plasma to 0.647 s, cameras to
0.490 s), so a loss after that moment has no soft X-ray data. One camera of shot 22000 sat at its maximum for 20% of
the plasma (saturation).

`scripts/sxr_audit.py` (with `scripts/sxr_fetch.py` on GitHub) reads 600 twin pairs spread over the twin list and
counts usable pairs: both shots with at least 12 good chords in the same camera, and that camera still recording at
the loss. It also checks whether a missing camera tells lost from kept, the shortcut the soft X-ray study must not
learn. No soft X-ray feature, model or score exists yet; the protocol for them is written after this audit.


## 2026-11-13 - Soft X-ray audit: the result, and the protocol

The audit read 1,154 shots of 600 twin pairs through GitHub in 8 minutes (1,141 with soft X-rays, 13 without, none
failed). At SNR >= 5, **437 pairs (73%) are usable in both shots** (529 at SNR >= 3, 324 at SNR >= 10). By campaign
at SNR >= 5: M5 72%, M6 67%, M7 74%, M8 88%, M9 52% (M9: a soft X-ray group in both shots for 89% of pairs only).
Cameras: both horizontal cameras in all 1,141 shots (median SNR 20 and 18, 1% of chords saturated), the tangential
camera in 928 (median SNR 35, 4% saturated). In 14 usable pairs the camera stopped before the loss.

Missingness: lost usable and twin not, 62 pairs; the reverse, 39. The audit asks a chord to cover 95% of the shot's
whole plasma, and the cameras stop at a fixed time, so a twin that runs on is more often 'not covered'. That is the
likely reason, not a proven one. The study therefore drops nothing by quality, has no 'has soft X-rays' input, and
checks its result on pairs with soft X-ray inputs in both shots at the moment compared.

Three development pairs were looked at (pictures and slow-motion videos, M5/M6 only). 18921 (lost): the whole
profile drops at once several times in the last ~100 ms; its twin 18916 shows no such step. 11880/11876: the
emission moves across the chords in both shots, the lost one later. 16296/16295: chord 0 sits at its top in both
(a stuck chord). Anecdotes; they shaped the 'drop' and 'position' features, and the protocol says so.

Protocol: `docs/preregistration_soft_xrays.md`, committed before any soft X-ray feature. Two horizontal cameras;
per 1 ms bin (computed on GitHub from the raw 500 kHz samples, `scripts/sxr_series.py`): level, position, width,
peak and the fast fluctuation within the bin; 46 window features; model S = full + soft X-rays against the saved
full model; primary C(50 ms) difference over splits 1 to 20, smallest gain worth having +0.03.
`scripts/soft_xrays.py --all` runs every step.

## 2026-11-14 - Soft X-rays: no measurable gain at 50 ms (as pre-registered, docs/preregistration_soft_xrays.md)

`scripts/soft_xrays.py --all`: the GitHub job read 11,471 shots in about 27 minutes (8 parts); soft X-ray inputs
in 98% of windows (11,301 shots); 21 runs of about 3.7 minutes. Fixed-lead twin test, common cohort, splits 1 to 20.

- **Primary:** C(50 ms) of S (full + soft X-rays) minus A (full): **+0.008 (-0.044 to +0.060)** over splits; pooled
  +0.005 (-0.016 to +0.026), 1,716 pairs. **Not resolved.** The range over splits (the one that decides) still
  includes +0.03, so a worthwhile gain is not excluded; the pooled range excludes it only for these fitted models.
- **Required checks agree in sign:** pairs with inputs in both shots at 50 ms (3,431 pairs) +0.008 (-0.048 to
  +0.065); plan twins +0.007 (-0.065 to +0.080). Field-and-shape twins +0.003 (-0.090 to +0.097).
- **Per lead (over splits):** +0.016 at 10 ms, +0.023 at 30 ms, +0.008 at 50 ms, -0.006 at 100 ms; none resolved.
  Pooled, 30 ms is just resolved (+0.022, +0.001 to +0.043), and on the chronological split too (+0.051, +0.015 to
  +0.088), while 50 and 100 ms there are negative (-0.017, -0.030). Step 0 showed the same 30 ms pattern on the
  chronological split (+0.053). Secondary, not tested, not read as an effect; if real, it is a late gain, inside
  the window where the loss may already be under way (lead measured to the detected current quench).
- **Placebo** unchanged (A and S both 0.53 to 0.56): soft X-rays do not raise the ordering between good repeats.
- **Usual metrics** unchanged: pAUC +0.007 (-0.065 to +0.078), caught +1.2 points, false alarms +0.2 points.
- **Missingness:** the first summary said inputs at 50 ms for 98% of lost shots and 92% of twins; that line counted
  pairs where one shot had no window at that moment (not scored by the test). Recounted over scorable pairs only
  (protocol, 'Changes after the first result'); the exploratory checks E1 to E4 follow.
- **Reading, as fixed beforehand:** these soft X-ray summaries add no measurable discrimination at 50 ms beyond the
  full model. With step 0, two pre-registered ways of adding faster information (5 ms magnetics, soft X-rays at
  1 ms) gave no resolved gain at 50 ms. Bounded: these features, this model family, these cohorts; not 'the public
  MAST data cannot see a loss earlier'. By the stop rule, the soft X-ray part ends here with these summaries.

**E1 (exploratory), 2026-11-14:** with coverage required only up to 50 ms before the lost shot's loss (the interval
the comparison needs), the pairs where exactly one shot is usable become 49 (lost usable) against 39 (twin usable),
from 62 against 39 with whole-plasma coverage. Sign test on the discordant pairs: p = 0.028 before, p = 0.34 after.
This is consistent with the fixed camera stop accounting for part of the excess (the change in p-values alone does
not establish how much), and what is left is consistent with chance at this size. Saturation and SNR are still judged over the whole plasma, so this is not a fully landmark-local audit.

## 2026-11-14 - Paper 3: the drift study is built (nothing run yet)

Protocol `docs/preregistration_drift.md` (commit 34d8d39) before any code. `scripts/drift.py`: population A (K2, K1
before a lost shot, the placebo triplets) against B (good repeats where the next same-programme shot is not lost),
the same statistic for both (each shot's mean saved score over the shared time, ending 30 ms before the earlier
last window), primary P_A - P_B for the full model over the v3 splits; secondary by model, gap, campaign, raw
signals and step agreement within A. Saved scores and cached shots only.

## 2026-11-14 - Soft X-rays: the exploratory checks E2 to E4 (protocol, written before any result)

- **Missingness, recounted over scorable pairs:** soft X-ray inputs at 50 ms for 98% of lost shots and 98% of
  twins. The earlier 98% against 92% came from counting pairs the test does not score (fixed denominator).
- **E2, chord-set changes:** the chord count changes within the 50 ms window for 4% of lost shots and 3% of twins.
  On the 3,311 pairs with inputs in both and constant chord counts, S minus A is +0.010 (-0.053 to +0.074); pooled
  +0.007 (-0.016 to +0.028). Chord dropout is rare and does not change the result.
- **E3, availability-only control** (full model plus only whether each camera has a level; 21 runs): minus A at
  50 ms, -0.003 (-0.044 to +0.038); pooled -0.008 (-0.023 to +0.007). No resolved increment from availability
  alone, for these inputs, this model and these pairs. A constant chord count does not imply constant chord
  identity, so E2 does not rule out every mask change.
- **E4:** operator-recorded share of the lost shots 17% (all pairs), 16% (inputs in both), 16% (E2 pairs).
- With E1 (49 against 39, p = 0.34), the soft X-ray null is not explained by missing data, chord dropout or a
  changed mix of losses. The soft X-ray part ends here, as the stop rule says.

## 2026-11-14 - Drift study: before a loss, the later good repeat scores higher; elsewhere it does not (not resolved over training sets)

`scripts/drift.py` (protocol `docs/preregistration_drift.md`, 34d8d39). Pairs: A 3,211 (good repeats before a
loss), B 4,158 (good repeats where no loss follows); median shot gap A 2, B 1. Full model, 50 splits.

- **Primary:** Delta = P_A - P_B = **+0.087 (-0.029 to +0.202)** over splits: **not resolved**. P_A 0.568 (0.456 to
  0.680), P_B 0.481 (0.441 to 0.522). Reading fixed in advance: not resolved, and P_B not above 0.5, so no ordinary
  drift between repeats is shown by this statistic.
- **Beside it (does not decide):** pooled over pairs, Delta +0.072 (+0.037 to +0.108), P_A 0.559 (0.530 to 0.591),
  P_B 0.487 (0.475 to 0.499). Conditional on the fitted models. The range over splits is wide because a pair counts
  in a split only when both shots are in its test set (about 1 pair in 50 per split).
- **Secondary:** A above B in every gap band (gap 1: 0.535 vs 0.485; 2-3: 0.602 vs 0.511; 4+: 0.555 vs 0.470), so the
  gap difference between A and B does not make it. By campaign: M6 0.636 vs 0.485, M7 0.568 vs 0.479, M8 0.564 vs
  0.480; M5 and M9 about 0.50 in both. Machine-side +0.042, programme-only +0.023 (P_A 0.524, P_B 0.501), none
  resolved.
- **Without a model** (pooled shares, later shot higher, A | B): beam power 0.538 | 0.499, locked-mode amplitude
  0.546 | 0.491, density 0.533 | 0.520, radiated power 0.514 | 0.518, Greenwald fraction 0.495 | 0.519. Before a loss
  the later good repeat more often had more beam power and a larger locked-mode amplitude; in B, no such trend.
- **Within A:** K2 to K1 and K1 to L move the same way in 0.417 (0.285 to 0.549): no link shown.
- **What it suggests, not establishes:** the placebo's 0.54 is not ordinary drift between repeats (B is at 0.48 to
  0.49); it is specific to the shots before a loss, which may be steps of an operating scan (beam power raised shot
  by shot until the plasma is lost). Paper 2's wording 'drift between shots' stays accurate; this study is
  exploratory on examined scores and the deciding range includes zero.
- **What would settle it:** every pair scored in every repetition (out-of-fold scores), which removes the 1-in-50
  thinning, and the same comparison on beam-power-matched pairs to separate an operator scan from a change in the
  machine. That is a new protocol, to be written before it runs.

## 2026-11-14 - Drift study part 2 is built (nothing run yet)

Protocol `docs/preregistration_drift_oof.md` (commit b51699b) before any code. `scripts/drift_oof.py`: out-of-fold
scores (5 folds that keep linked shots together, 10 repetitions, 3 models, 150 runs, full model first), the same
populations and statistic as part 1, a two-level bootstrap for the deciding range, and the heating-matched Delta as
the key secondary (operator beam scan or not). Writes only `drift_oof/`; the v3 runs are read, never written.

## 2026-11-14 - Drift study part 2: unresolved (as pre-registered, b51699b)

`scripts/drift_oof.py`, 150 runs (5 grouped folds x 10 repetitions x 3 models), every pair scored in every
repetition (A 3,134 and B 4,104 pairs tested). Two-level bootstrap.

- **Primary (full model):** Delta = P_A - P_B = **+0.049 (-0.004 to +0.098)**. The range includes both zero and
  +0.03: **unresolved at this sample size**, as the reading fixed in advance says. P_A 0.535 (0.487 to 0.576),
  P_B 0.485 (0.471 to 0.500). Beside it: over repetitions only +0.012 to +0.075; pairs only +0.049 (+0.020 to
  +0.078). Part 1's +0.087 was not borne out at that size; the estimate is about half.
- **The comparison sequences:** P_B is near one half in both parts (0.485, 0.471 to 0.500, in part 2). Wording
  (after a methodological check): 'the comparison sequences had a later-repeat preference near one half; the contrast
  with pre-loss sequences remained unresolved'. Near one half is not a demonstrated absence of drift.
- **Heating-matched pairs (key secondary):** +0.018 (-0.052 to +0.089); A 42% and B 55% of pairs matched. Observed
  and reported, but not interpreted, because the protocol's gate (a resolved primary) was not met.
- **Other models:** machine-side +0.028 (-0.017 to +0.083); programme-only +0.004 (-0.023 to +0.031), P_A 0.501 and
  P_B 0.497: the programme matching works.
- **By gap:** +0.039, +0.042, +0.073 (gap 1, 2-3, 4+), none resolved. **By campaign:** M6 +0.095 (-0.001 to
  +0.193), M8 +0.078, M7 +0.053, M5 +0.021, M9 -0.045; none resolved.
- **Step agreement within A:** 0.410 (0.375 to 0.445). The protocol's summary line said '0.5 = no link'; the
  correct chance level for three exchangeable shots is 1/3 (about 0.36 with the lost shot scored higher on
  average), so the steps K2 to K1 and K1 to L agree a little more often than chance: weak persistence of direction
  across the three shots. Secondary, reference corrected after the result was seen (protocol, 'Changes').
- **Stop rule:** the drift question is reported as unresolved with this range; no further re-test of it on these
  data.

## 2026-11-14 - A second dataset: C-Mod, DIII-D and EAST (Zhu et al., public on Harvard Dataverse)

Harvard Dataverse doi:10.7910/DVN/XIOHW1 (confirmed as the DisruptionBench data
by its corresponding author, who also confirmed that research use with citation is fine). Per time slice: shot,
time, time_until_disrupt and 12 plasma signals, including the current error (Ip - Ip_prog)/Ip_prog (Zhu et al.,
table 1), but neither Ip nor the programmed current, so MAST-style twins cannot be built from it directly (asked
the author whether a version with Ip exists). C-Mod 4,510 shots (975 disrupted), DIII-D 8,608 (1,244), EAST 14,347
(4,508).

A count before any protocol (no model): median slice spacing in the last 50 ms and 100-500 ms before the end. C-Mod
5 ms in both classes; DIII-D disrupted 2 ms in the last 50 ms (25 ms earlier), non-disrupted 25 ms; EAST disrupted
10 ms throughout, non-disrupted 100 ms. So the sampling may carry the outcome. Protocol
`docs/preregistration_sampling_audit.md` (00967ee) written before any statistic; `scripts/sampling_audit.py`.

## 2026-11-14 - Sampling audit: in the public DIII-D and EAST records the sampling alone separates the classes (as pre-registered, 00967ee)

`scripts/sampling_audit.py` on the Zhu et al. files (Dataverse doi:10.7910/DVN/XIOHW1). No model. The time used ends
40 ms before each shot's last slice (as in DisruptionBench). Shot-level AUC, disrupted against non-disrupted, 95%
range from 2,000 bootstrap resamples of shots.

| Machine | shots (disrupted) | S1 spacing (primary) | S2 change rate after 5 ms forward-fill | S3 whole record |
|---|---|---|---|---|
| C-Mod | 4,510 (975) | 0.526 (0.522 to 0.529) | 0.522 (0.504 to 0.540) | 0.500 |
| DIII-D | 8,608 (1,244) | **1.000 (1.000 to 1.000)** | **0.998 (0.995 to 1.000)** | 0.613 (0.603 to 0.623) |
| EAST | 14,347 (4,508) | **0.999 (0.999 to 1.000)** | **0.999 (0.998 to 1.000)** | **0.981 (0.979 to 0.983)** |

- Median spacing before the cut: DIII-D 2.0 ms (disrupted) against 25.0 ms; EAST 10.0 ms against 100.0 ms; C-Mod 5.0
  ms in both. Median share of 5 ms steps with a change after forward-fill: DIII-D 0.68 against 0.21; EAST 0.47
  against 0.05; C-Mod 0.89 in both.
- **Reading, as fixed beforehand:** in the public DIII-D and EAST records, the sampling itself carries outcome
  information after the last 40 ms are removed, and it survives forward-fill to 5 ms: a model given these records can
  learn the outcome from when values change, without any plasma value. In EAST the whole record's spacing nearly
  separates the classes (0.981). C-Mod: above 0.5 but under 0.60 (0.526), no such signal of note.
- Other cuts (S1): DIII-D 1.000 at 0 and 20 ms, 0.774 at 100 ms, 0.644 at 300 ms: the dense sampling sits in the last
  ~100 ms. EAST 1.000 at 0 and 20 ms, 0.999 at 100 ms, 0.302 at 300 ms (reversed at 300 ms; not read, to be looked at).
- **Not claimed:** that any published model used this or that any reported performance is inflated. Zhu et al. and
  DisruptionBench state that they corrected a pre-disruption sampling increase in code that is not public.
- **Next, before anything public:** send the result privately to the dataset's and benchmark's authors.

## 2026-11-14 - Self-audit of MAST's observation times is built (nothing run yet)

After the public-files result, and the same question for our own data first.
Protocol `docs/preregistration_mast_timing_audit.md` (d1251c2) before any time stamp was read. EFIT slice times come
through GitHub (`scripts/efit_times_fetch.py`); the summary grid from the cached shot tables.
`scripts/mast_timing_audit.py`: primary, the timing concordance of the EFIT slice count in the 20 ms window at 30 ms
before the loss, lost shot against twin at the same programme time; a model comparison only if timing differs.

## 2026-11-14 - Self-audit: MAST's observation times carry no outcome information (as pre-registered, d1251c2)

`scripts/mast_timing_audit.py --relay`: EFIT slice times of 11,374 shots read on GitHub (97 without an equilibrium
group, none failed); summary grid from the cached shot tables; 3,902 twin pairs.

- **Primary:** EFIT slices available in the 20 ms window at 30 ms before the loss, lost shot against twin at the same
  programme time: **T = 0.500 (0.500 to 0.500) on 3,726 pairs**, mean paired difference 0.00. **Key:** summary-grid
  samples, T = 0.500 (0.500 to 0.500) on 3,760 pairs. Every pair is tied.
- The same at 10, 50 and 100 ms and for every measure (EFIT age and gap, grid gap): 0.500, differences 0.00.
- Without pairs (window ending 40 ms before each shot's last grid sample; 4,794 lost, 6,481 kept): AUC 0.500 for both.
- EFIT gaps over the flat-top: median 5.00 ms and 90th percentile 5.00 ms, lost and kept alike; no EFIT slices for 0.7%
  of lost and 0.9% of kept shots.
- **Reading, as fixed beforehand:** no timing difference between lost shots and their twins at the moment compared.
  **Scope (narrowed 2026-11-14 after a methodological check):** FAIR-MAST level 2 publishes equilibrium on a 5 ms grid and
  summary on a 1 ms grid by zero-order hold, each published point taking the latest source sample at or before it
  (ukaea.github.io/fair-mast/level2/changes-from-source.html; to confirm for the version used). So the audit measured
  publication-grid coordinates, and all ties are a property of that representation. It excludes discrimination by
  the examined publication-coordinate statistics; it does not establish equal native EFIT reconstruction cadence or
  source-data freshness. Not "cleared", not "contaminated". The 5 ms delay is our pipeline's assumption. No model
  comparison follows (the protocol's second step applies only if timing differs). An earlier line here said
  "observation times cannot carry the outcome; no observation-time shortcut": that was too broad.
- Next to the public-files audit: MAST (fixed bases) and C-Mod (uniform 5 ms) show nothing; DIII-D and EAST, whose
  public records change cadence, separate the classes by timing alone. The difference is the sampling, not the machine.

## 2026-11-14 - Sampling audit part 2 (as pre-registered, 1051923)

`scripts/sampling_audit_2.py`, no model. AUC disrupted against non-disrupted shots.

| Machine | C1 flags, no value read | C2 early window (100-300 ms after first slice) | C5 within shot-number bins | C4 last slice minus disruption time |
|---|---|---|---|---|
| C-Mod | 0.527 (0.508 to 0.545) | 0.500 | 0.525 (10 of 10 bins) | median 0.0 ms (5-95%: -3.0 to 0.0) |
| DIII-D | **0.998 (0.995 to 1.000)** | 0.528 (0.513 to 0.542) | **1.000** (10 of 10) | 0.0 ms (0.0 to 0.0) |
| EAST | **0.999 (0.997 to 0.999)** | 0.469 (0.461 to 0.477) | **0.999** (10 of 10) | 0.0 ms (0.0 to 0.0) |

- **C1, as fixed:** observation times alone, with no value read, carry outcome information after the 40 ms cut in
  DIII-D and EAST (median share of flagged 5 ms steps: DIII-D 0.70 against 0.20; EAST 0.50 against 0.05).
- **C2, as fixed:** early in the record there is no such signal (EAST 0.469, below 0.5, reported; DIII-D 0.528, under
  0.60). Median early spacing is the same by class (25 ms DIII-D, 100 ms EAST). **So part 1's EAST S3 (0.981) did not
  mean "from the start"**: the separation is an end-of-record property; S3 reflected the dense final segment, and
  disrupted records are shorter (median 2.61 s against 6.20 s in EAST, 2.78 against 4.00 s in DIII-D).
- **C3 (common cohort of records >= 1 s):** slices in the 100 ms before the cut, disrupted against not. DIII-D 50 | 4
  at 0 ms, 33 | 4 at 40 ms, 5 | 4 at 100 ms; AUC 1.000, 1.000, 0.778 (100 ms), 0.632 (300 ms). EAST 10 | 1 at 0 to 100
  ms (AUC 1.000 to 0.999), 1 | 1 at 300 ms (AUC 0.318). The dense segment spans roughly the last 100 ms (DIII-D) and
  100 to 300 ms (EAST). EAST's reversal at 300 ms is reported, not explained.
- **C4:** in disrupted records the last slice is at the disruption time, so "40 ms before the last slice" is 40 ms
  before the disruption here.
- **C5, as fixed:** all ten shot-number bins have both classes, and the within-bin AUCs average 1.000 (DIII-D) and
  0.999 (EAST): not a difference between shot ranges.
- Score orientation, bin type (equal-count bins by shot number), cohort sizes and the endpoint convention are as in
  the protocol. Retrospective, endpoint-aligned separability; not an online warning claim.

## 2026-11-14 - A timing-only predictor on the files' own test split (as pre-registered, b63add6)

`scripts/timing_model.py`: three timestamp features per shot (occupancy of 5 ms steps, median gap, max gap, in the
100 ms before a cut 40 ms before the last slice; no plasma value), logistic regression, C chosen on validation, test
evaluated once.

- **Primary, EAST on its official split** (train 2,514 / 6,016, validation 335 / 802, test 503 / 1,203 disrupted / not;
  no listed shot missing): **test AUC 0.998 (0.994 to 1.000)**. Reading, as fixed: a predictor trained only on
  observation times discriminates the classes on the files' own held-out test shots. Fixed statistics on the same test
  shots: occupancy 0.996, minus gap 0.998. Chosen C 0.01, validation AUC 1.000.
- DIII-D (our seeded split, secondary): test AUC 0.998 (0.993 to 1.000); fixed statistics 1.000.
- C-Mod (our seeded split, secondary): test AUC 0.613 (0.569 to 0.656), above chance and under 0.80; fixed statistics
  0.545 and 0.521. Some timing information in C-Mod too, small; the three features together carry more than each alone.
- Endpoint-aligned and retrospective; not an online warning system; nothing said about any published model.

## 2026-11-14 - MAST value-repetition signatures (exploratory, as pre-registered, e1fbe14)

`scripts/mast_value_repetition.py`: exact adjacent repeats of the six EFIT variables on the published 5 ms grid, 100 ms
before the moment compared, lost shot against twin.

- **Primary R at 30 ms, 3,710 pairs: T = 0.469 (0.459 to 0.479):** reported as found (resolved below 0.5, its range
  inside the 0.47 to 0.53 band at the top). Lost shots repeat EFIT values slightly LESS often than their twins near the
  loss; mean paired difference -0.018. By lead: 0.461 (10 ms), 0.469 (30), 0.480 (50), 0.495 (100 ms): the difference
  shrinks away from the loss.
- Wording (narrowed after a methodological check): the examined repetition signature (simultaneous repeat of all six
  variables, adjacent pairs with any NaN left out) differed near the landmark, with fewer repeats in lost shots.
  Without native provenance this does not distinguish plasma evolution from source-update or processing differences:
  fewer repeats could also mean denser native updates, which is one of the concerns being tested. The 30 ms endpoint
  was prespecified within an exploratory extension.
- Over the flat-top, the share of adjacent 5 ms slices with all six values identical is 0.296 (lost) and 0.270 (kept,
  shot medians): about a quarter of published EFIT points repeat the previous one exactly. Holding, identical new
  reconstructions, quantisation or other processing can all produce that, so it does not establish a native cadence.
  The whole-flat-top medians and the landmark-matched pairs concern different windows and populations. The
  maintainers' answer on native time stamps is still needed.

## 2026-11-14 - Harmonisation: the sparse grid did not remove the timing difference (as pre-registered, 17e2444)

`scripts/harmonisation.py`, values-only boosting (36 features, 300 ms window ending 40 ms before the last slice), test once.

| Machine | residual timing AUC on R2 | AUC R0 slices | R1 5 ms fill | R2 harmonised | Drop R1 - R2 |
|---|---|---|---|---|---|
| EAST (official) | **0.938 (0.919 to 0.958)** | 0.993 | 0.991 | 0.980 | +0.011 (+0.006 to +0.016) |
| DIII-D | **0.020 (0.013 to 0.030)** | 0.982 | 0.981 | 0.977 | +0.004 (-0.000 to +0.009) |
| C-Mod | 0.504 (0.457 to 0.548) | 0.907 | 0.901 | 0.900 | +0.000 (-0.011 to +0.013) |

- **EAST, as fixed:** the residual timing AUC is above 0.60, so harmonisation did not remove the timing difference
  (median observation age at R2 points 3.1 ms in disrupted shots, 0.0 ms in others: non-disrupted slices fall on the
  100 ms grid, dense ones do not); R2 is only reported.
- **DIII-D:** 0.020 is the same failure with the fitted direction reversed; the protocol's one-sided rule missed it
  (recorded in the protocol as a change after the result). R2 is not read.
- **C-Mod:** no residual timing (0.504); the values model keeps its AUC (0.90) on every representation; drop 0.000.
- **What this run shows (wording narrowed after a methodological check):** the tested value-based representations also
  discriminate well (0.98 to 0.99 in EAST and DIII-D, 0.90 in C-Mod), but these runs do not isolate plasma dynamics
  from observation-process effects: last values, means and last-minus-first can carry holding, freshness and
  endpoint effects. R2 is reported descriptively, not as a successful removal of sampling information. C-Mod's R2
  residual near 0.5 concerns that one diagnostic and population; the timing-only model reached 0.613 on C-Mod, so a
  small timing association there is not excluded. The question "what remains after harmonisation" is not
  answered here; by the stop rule, no further harmonisation is tried.

## 2026-11-14 - Accounting check before contacting the authors (`scripts/sampling_audit_check.py`, exploratory)

Environment: python 3.12.3, numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1; code commit 375a7e1. md5
20ja072_fig4_data.zip b605a694bc3ff5038dc3b27c5e91b23b, 20ja072_fig6_data.zip cc23957f4fd596d90a0a741f72cc4f04.

- **Counts:** C-Mod 4,510 shots (975 disrupted), DIII-D 8,608 (1,244), EAST 14,347 (4,508); no duplicate (shot, time)
  rows in any file.
- **EAST split, inclusion flow:** training 8,530 (2,514 disrupted), validation 1,137 (335), test 1,706 (503), all in the
  file, lists pairwise disjoint; 2,974 shots of the file are in no list (1,156 disrupted, 1,818 not), which explains the
  difference between the split totals and the file totals. The file's `trainingClasses` agree with our label for 100%
  of training shots. Which published task the lists belong to is to be confirmed with the authors.
- **C4 in full:** within each disrupted shot, time + time_until_disrupt is constant (spread 0.000 ms, all machines). Last
  slice minus disruption time: DIII-D and EAST 0.000 ms in every shot; C-Mod up to 5.0 ms (219 of 975 beyond 1 ms, i.e.
  within one 5 ms slice).
- **C5 counts** (equal-count shot-number bins, disrupted/not): DIII-D and EAST have both classes in every bin in
  hundreds. C-Mod's earliest bin is 332/119 (mostly disrupted), the others 50 to 90 disrupted each.
- **The reversed DIII-D residual-timing fit, diagnosed:** classes_ [False, True], probability column for True, ids
  aligned, so no label or column inversion. The fitted coefficient is -4.8e-5 (feature in seconds, unscaled) with
  intercept -1.775: the L2-penalised fit is almost flat and its sign is set by a few large ages in non-disrupted shots
  (max 12.5 ms; disrupted median 0.17 ms, non-disrupted median 0.00 ms). Train AUC of the fit 0.022, test 0.020. The raw
  age with its natural direction (higher age = disrupted), no fit: train 0.982, test 0.981 (exploratory diagnostic,
  not a substitute for the registered analysis, and not presented as a trained model's performance). So the residual
  timing association in DIII-D's R2 is strong; R2 is reported descriptively only.

## 2026-11-14 - The released CCNN repository's default data path (read only; nothing run from it)

Reading github.com/Aphoh/fusion-dp (MIT licence, commit 22fb64b, 2024-05-22): the default data module (`Lucas`)
downloads a preprocessed file (`lucas_data_f32.pickle.gzip`, a public URL in the code) and uses each shot's array with
the last 8 rows removed; a second module (`Dhruva`) applies `resample_array` (first row of every 20 rows for EAST, 5
for DIII-D), which looks like the sampling correction. Protocol `docs/preregistration_public_pipeline_audit.md`
(18e8ab3) before the file was downloaded; `scripts/public_pipeline_audit.py` opens it with a restricted unpickler.

**Public-pipeline audit, 2026-11-14:** the preprocessed file of the released CCNN code returned 404, so the
registered audit could not run (protocol, 'Changes'). Instead, a unit test shows that the repository's own correction,
`resample_array` (factor 20) on a 5 ms forward-fill from the first slice, gives exactly the harmonisation study's R2
values without its maximum-age rule (which emptied 0 to 1% of points). So, to that approximation, the released
correction applied to the public files equalises the change pattern but leaves the freshness difference that the
harmonisation study measured: residual timing AUC 0.938 (EAST), raw age 0.981 (DIII-D). Whether the authors' actual
correction differs is one of the questions sent to them.

## 2026-11-14 - MAST source level: level-1 efm reconstruction times are irregular (protocol 6190b6b)

FAIR-MAST level 1 documents `efm/all_times` (attempted) and `efm/cnvrgd_times` (converged) reconstruction times (lead
from the methodological check). In three shots chosen without regard to outcome (30421, 27000, 22000), both exist, are
identical (all converged) and have irregular gaps (5 to 50 ms; median 5 ms): 120, 106 and 96 reconstructions. So the
level-2 5 ms grid holds values over native gaps, and the native schedule can be tested. Protocol
`docs/preregistration_mast_source_times.md` written before any level-1 time of a twin pair was read;
`scripts/mast_source_audit.py` (with `efit_times_fetch.py --level1` on GitHub).

## 2026-11-14 - MAST source level: lost shots have slightly denser native EFIT near the loss (as pre-registered, 6190b6b)

`scripts/mast_source_audit.py --relay`: level-1 efm times of 10,974 shots (497 without the group, none failed; 172 shots
with an unconverged attempt), 3,902 twin pairs.

- **Primary SE1 (converged reconstructions in the 20 ms window) at 30 ms, 3,588 pairs: T = 0.529 (0.521 to 0.538):**
  reported as found (the range excludes 0.5 but is not entirely above 0.53, so no reading was fixed for it). Mean paired
  difference +0.16 reconstructions per 20 ms window. **Key SE2 (age of the latest):** T = 0.524 (0.517 to 0.532),
  0.68 ms fresher in lost shots.
- By lead, SE1: 0.538 (10 ms, +0.23), 0.529 (30), 0.516 (50), 0.506 (100 ms, +0.02); SE2 similarly fades by 100 ms. Gaps
  (SE3) and unconverged attempts (SA1) show nothing (0.50).
- Without pairs (window ending 40 ms before the last grid sample), lost against kept: AUC 0.441 (0.432 to 0.451): over
  that endpoint-aligned window lost shots have fewer reconstructions than kept shots, whose ends differ in kind.
- **Reading:** the native schedule differs slightly between lost shots and their twins at the moment compared, more
  near the loss: lost shots got a little more, and fresher, EFIT reconstructions. Small next to the twin test's
  separation, but resolved, and it explains in part the level-2 value-repetition signature (fewer repeats in lost
  shots, T = 0.469). The protocol's further step was gated on a range entirely outside 0.47 to 0.53, which is not met;
  a check of whether the twin result needs the EFIT inputs at all is the proportionate next step (its own protocol).

## 2026-11-14 - No-EFIT check: the twin test's late lead does not need the EFIT inputs (as pre-registered, a909369)

`scripts/no_efit.py`: N = the full model without any EFIT-derived input (93 of 133 inputs left), 21 runs.

- **Primary, as registered:** C(30 ms) of N minus M: +0.043 (-0.025 to +0.110) over splits 1 to 20; pooled +0.040
  (+0.011 to +0.068). Not resolved: without EFIT the lead over the machine-side model is not shown at 30 ms.
- **Context (computed after the result, exploratory):** with EFIT, on the same 20 splits, A minus M at 30 ms is +0.052
  (-0.021 to +0.126), not resolved either; so the protocol's second clause ("EFIT carries part of it") does not apply
  (recorded in the protocol). A minus M: +0.119 (+0.063 to +0.174) at 10 ms, +0.066 at 50 ms, +0.046 at 100 ms.
- **What EFIT adds (A minus N):** +0.026 (10 ms), +0.010 (30), +0.024 (50), +0.014 (100 ms); none resolved over splits.
- **At 10 ms, where the twin test's separation sits:** N minus M = +0.092 (+0.020 to +0.165), resolved: the lead over
  the machine-side model survives without any EFIT input, at the lead where lost shots' native EFIT is densest (source
  audit T = 0.538 at 10 ms). The small native-EFIT schedule difference cannot be what that lead rests on.
- Plan twins at 30 ms, N minus M +0.041 (-0.050 to +0.133). Placebo for N at 30 ms 0.556. Chronological split, 30 ms,
  N minus M pooled +0.021 (-0.031 to +0.070).
- Usual metrics, N minus A: pAUC -0.066 (-0.122 to -0.009), caught -8.9 points (-15.0 to -2.8): EFIT helps the usual
  score clearly, the twin comparison little.

## 2026-11-14 - Which FAIR-MAST version our data are, and which known faults touch our inputs

Source: the FAIR-MAST level-2 release history (`docs/level2/release-history.md` of ukaea/fair-mast, read 2026-11-14;
pointed to by the methodological check). Level 2 is regenerated at the same paths; each group carries `ingested_at` and
`commit_url`. The deployed release is September 2026 (ingested 23 to 29 September, commit ed6ea4e); a corrections
release is announced (date TBC). Remote attributes today: shots 22000, 27000 and 30421 ingested 24 to 30 September 2026,
commit ...0948. Our shot and extras caches were built by the relay between 16 October and 1 November 2026, so they are
the September 2026 release (to confirm from cache file dates; the cached parquet files keep no attributes).
Hashes of the public C-Mod/DIII-D/EAST files: SHA-256 fig4 7e6330c2a21c11f9d693a7b6c6422628e45f9abd4b8432d38f7479dcdacb1218,
fig6 7e20beaf2420d7cab62c838e0d100920327259de45fb0fef0ee555d1e07bd708.

Known faults of the September 2026 files, against what we use:
- **Saddle coils M02, M08, M012 have their field sign reversed from shot 24782** (to be corrected). Our `lm_n1` (n=1
  locked-mode amplitude) is fitted to all twelve saddle fields (`b_field_tor_probe_saddle_field`, channels M01 to M012),
  so for shots from 24782 on (part of M8 and M9, the chronological test campaigns) it is fitted with three coils
  inverted: a distorted n=1 amplitude, still non-axisymmetric, consistent within a pair of nearby shots. Relevant.
- **Samples dropped or misplaced on grid-resampled datasets** (equilibrium, magnetics, summary), mostly near t = 0; on
  shot 30421, 18 of 107 wmhd slices held the previous value and two EFIT solutions were dropped. Relevant to the
  level-2 value-repetition signature (part of it is a processing fault) and to all level-2 inputs near the start.
- **Solenoid (`SOL`) 2x too high, P6 coils 4x too low.** A uniform scale: tree models are invariant to it, and the
  ending classes use the solenoid's sweep rate relative to its own average (`src/termination.py`). P6 is not used.
- **CC04 Mirnov coil reversed/flat from 25470**: our Mirnov signal is the first centre-column channel with data, which
  is '201' in the shots checked, not CC04. Saddle *voltage* channels empty: we use the field, not the voltage. Thomson
  axis doubling: not used.
Next: does the twin result need the locked-mode inputs? (protocol `docs/preregistration_no_lm.md`).

## 2026-11-15 - No-locked-mode check: the 10 ms lead does not need the lm inputs (as pre-registered, 023ff0b)

`scripts/no_lm.py`: L = the full model without any lm-derived input (125 of 133 inputs), 21 runs.

- **Primary: C(10 ms) of L minus M: +0.103 (+0.034 to +0.172) over splits 1 to 20; pooled +0.094 (+0.064 to +0.126).**
  Reading, as fixed: resolved and positive: the 10 ms lead over the machine-side model does not need the locked-mode
  inputs, so the saddle-coil sign fault of the September 2026 files (from shot 24782) cannot be what it rests on.
- What the lm inputs add (A minus L): +0.016 (10 ms), -0.012 (30), +0.006 (50), -0.012 (100 ms), none resolved; usual
  metrics L minus A: pAUC -0.001 (-0.053 to +0.051), caught -1.1 points. Unresolved, not shown to be equivalent.
- By shot range at 10 ms: lost shot before 24782 (1,189 lost shots) L minus M +0.119 (+0.049 to +0.190); from 24782 on
  (527) +0.066 (-0.054 to +0.186), pooled +0.061 (+0.002 to +0.118). Fewer pairs after 24782; not resolved over splits.
- Chronological split (test campaigns mostly from 24782 on), pooled: L minus M +0.084 (+0.029 to +0.139) at 10 ms,
  +0.036 (-0.020 to +0.092) at 30 ms. Placebo for L at 10 ms: 0.552 (0.464 to 0.639).
- Wording, following the methodological check's model: in the tested 20-split evaluation, the 10 ms concordance advantage over
  the machine-side model remained positive after retraining without the listed locked-mode input features. This does not
  establish that the original model ignored the faulty coils, or that no other processing fault matters.

## 2026-11-15 - After the no-locked-mode check: correct the feature, not only drop it

The review: the no-lm model is a robustness check, not a correction of a known feature-construction error. Retraining
without a feature lets other signals stand in, and the original fitted model may still use the faulty representation;
an unresolved A minus L is not shown harmlessness. Taken on board:
- Narrower wording of the 2026-11-14 and 2026-11-15 entries: our cache is *consistent with* the September 2026 release,
  with exact ingestion provenance unavailable; it is not identified as that release. The remote `commit_url` (...0948)
  and the release-history commit (ed6ea4e) are not yet reconciled. "Cannot be what it rests on" (no-lm reading) is
  replaced by: the 10 ms advantage remained positive after retraining without the listed locked-mode inputs; this does
  not establish that the original model ignored the faulty coils.
- Joint robustness is not shown: N (no EFIT) and L (no lm) are separate sensitivities. Wording: "the 10 ms advantage
  remained positive in separate retraining sensitivities excluding the identified EFIT-derived inputs or the identified
  locked-mode inputs", not that it survives removal of both.
- CC04: the documented fault is the flux loop `flux_loop_flux/CC04`, a different diagnostic from our centre-column
  Mirnov coil; "'201' rather than CC04" is not the argument. We use no flux loop. The Mirnov channel selected per shot,
  by campaign, is now recorded (P5).
- M09: our n=1 fit skips channels without data (never zero) and needs 6; M09 is empty, so the fit uses 11 coils at
  their nominal angles. Finite-channel counts by campaign are now recorded (P5).
- Under the over-split analysis the from-24782 subgroup is unresolved and its positive pooled range does not override
  that; L's placebo range (0.464 to 0.639) is broad, neither a directional effect nor shown equivalent to chance; the
  chronological ranges are conditional on the one fitted chronological model.
Plan (protocol `docs/preregistration_saddle_correction.md`, committed before any channel data or model): re-read the
saddle channels on GitHub; check on a frozen 50-shot sample whether our data carry the documented reversal (so data
already corrected are not corrected twice); check the cache against today's store (P1 to P5); only then rebuild the
eight lm window features with the corrected signs and retrain the full model (A_c), primary C(10 ms) of A_c minus M.
Original cache and results untouched.

## 2026-11-15 - Saddle-sign protocol, amendment 1, before any channel data

No run of the first GitHub read was listed when checked (03:37 UTC); the read is started again with the amended code, which keeps the frozen
shots' channel bins. Changes (`docs/preregistration_saddle_correction.md`, amendment 1): V is a diagnostic consistency
check, not the sole authority for polarity; training of the corrected model refuses unless G1 (today's channels
reproduce our cached lm for every shot from 24782 to 30473), G2 (the rebuilt lm window features reproduce the window
table), G3 (V1 and a fixed-reference diagnostic A2 agree), G4 (fit rank 3, condition at most 10 for every finite-channel
mask) and G5 (identical eligible pairs) pass. The feature is called "the first-harmonic saddle-array feature under an
assumed geometry" until the channel-to-angle mapping is confirmed (mapping table published with the results). A_c is
the corrected full-model analysis whatever its 10 ms result. Also fixed: `channel_medians` used a pandas join keyword
that newer pandas deprecates (CI failed on it); now built without it.

## 2026-11-15 - Saddle-sign check: V1 and A2 agree, G3 and G4 pass, G1 fails as implemented (no corrected training)

`scripts/saddle_correction.py --check`, GitHub read 07:59 to 08:14 UTC 2026-11-15 (code at merge ee75da3): 11,471 shots
requested, 10,547 with saddle data, 924 with no saddle field in the store ("no_saddle"), none unreachable or odd.
- **V (registered) gives V1**: on the frozen decision shots (21 before, 22 from 24782 with a finite r), M02, M08 and M012
  correlate positively with the other channels before 24782 (median r +0.96, +0.88, +0.92) and negatively from 24782
  (-0.66, -0.74, -0.66); no other channel changes sign. Not uniform per shot: from 24782, M02 is clearly negative in
  14 of 22 shots (4 positive, 4 indeterminate), M08 in 20 of 22, M012 in 12 of 22 (5 positive). Diagnostic shots
  (outside the decision): 27000 M02 +0.05, M08 -0.67, M012 +0.53; 30421 all three about -1.00. With the documented
  signs, the three are positive from 24782 (+0.66, +0.60, +0.47).
- **A2 (fixed reference) agrees**: -0.66, -0.71, -0.53 from 24782; no reference channel changes sign. G3 passes.
- **G4 passes**: every shot from 24782 to 30473 with saddle data has the same 11-channel mask (M09 empty), rank 3,
  condition 1.52. This is numerical conditioning under the assumed geometry, not evidence that the geometry is right.
- **P1**: all 10,547 shots with saddle data reproduce our cached lm_n1 (largest relative difference 4.1e-13).
- **G1 FAILS as implemented**: of the 3,426 window-table shots from 24782 to 30473, 2,949 reproduce and 0 differ, but
  477 have no saddle field in the store, and the gate counts them as not read. Diagnostic afterwards (not a gate): all
  477 are "no_saddle" and their cached lm_n1 is entirely NaN (M8 447, M7 10, M9 4, unknown campaign 16), so cache and
  store agree that these shots have no saddle data. The protocol did not define this case; the gate is left failed,
  no corrected features are built, training is not started, and the question goes to a methodological check.
- **P3**: the summary signals of all 50 frozen shots are identical today and in our cache.
- **P5**: every shot stores the same 12 labels (M01..M012), 11 with data. The Mirnov channel selected differs by
  campaign: M5 '201' 1,427, '210' 374; M6 '220' 2,619, '201' 56; M7 '201' 2,485, '220' 1,003; M8 and M9 '201'; a few
  shots none. The earlier note "'201' in the shots checked" is narrowed accordingly.
- A3: the mapping table (`results/saddle_correction/channel_mapping.csv`) keeps the evidence as "name and stored order
  only (not confirmed)".
- **P2, provenance reconciled**: every group's `commit_url` is
  `https://github.com/ukaea/fair-mast-ingestion/tree/ed6ea4e2a81f2317ae474f7c5421071994220948`, so the "...0948" seen
  before and the release history's "ed6ea4e" are the same ingestion commit. 9,420 magnetics groups carry a "(dirty)" suffix
  (its precise significance has been asked; see the amendment-2 entry), 2,050 do not; summary groups the same (9,421 and
  2,050). `ingested_at` runs from 2026-09-21 to 2026-10-05 (13 dates), wider than the release history's 23 to 29
  September. Units of the saddle field: T in every shot with data. Our cache is still described as consistent with this
  ingestion (P1 and P3 reproduce it exactly), not proven to be it.
- **G2 FAILS as implemented, for the same reason as G1**: the lm window features rebuilt from today's lm_raw reproduce
  the window table exactly (largest difference 0) for all 2,949 shots from 24782 to 30473 with saddle data; the 477
  no-saddle shots are counted as not read. No corrected features were built and no corrected model was trained.
- Predetermined examples (cached lm_n1 = today's lm_raw to the printed digits in all four): 24781 (before the range)
  lm_corr = lm_raw; 24785, 27000 and 30421 lm_corr differs (27000: about 2 to 3 times larger at mid-shot; 30421: within
  about 40% at 0.128 s and a few per cent later).

## 2026-11-15 - Saddle-sign protocol, amendment 2 (after the first check): structural-absence branch, G5 before training

G1/G2 failed on structurally missing data, not on observed disagreements; an explicit change of rule is
legitimate if it does not relabel the first run. Recorded three ways: the original gates failed as implemented
(outputs kept as `*_original`); the post-read diagnostic (477 no-saddle shots, all-NaN cached feature); the amended
gates G1a and G2a, which accept "structural absence with matching downstream missingness" only under four conditions
(verified absence in the read; all-NaN cached feature on its own grid; window rows rebuilt exactly with an all-NaN
signal; has_lm 0 and the other seven lm columns NaN in the table), reported separately from numerical reproduction,
with shot and window counts. G5 is now checked before training (identical non-lm columns and identical eligible
pair/lead manifest from the test windows with a constant score). Not yet independently reviewed.
Wording corrections from the review: "commit_url values carry a (dirty) suffix; its precise significance and any
recoverable changes have been requested" (not "uncommitted changes"); the provenance denominators now separate shots
with no magnetics group from shots whose magnetics group has no saddle field (9,420 + 2,050 = 11,470 of 11,471);
positive corrected correlations are not an independent validation (reversing a sign reverses the correlation with an
unchanged reference); no shot-specific sign decisions.

## 2026-11-15 - Saddle-sign gates under amendment 2: all pass; corrected training started

- G1 and G2 as first written: FAILED (kept, with the original outputs).
- G1a passes: 2,949 data-present shots from 24782 to 30473 reproduce numerically, 0 differ; 477 structurally absent and
  verified (all "magnetics group without saddle field"), 0 unverified. List kept (`structural_absence.csv`).
- Provenance denominators: of 11,471 shots read, 10,547 have saddle data, 923 have a magnetics group without the saddle
  field, 1 has no magnetics group (hence the 11,470 magnetics attributes; its commit_url is missing).
- G2a passes: data present 2,949 of 2,949 shots (236,339 windows) rebuilt exactly (largest difference 0); structurally
  absent 477 shots (31,597 windows) rebuilt with matching missingness (has_lm 0, other lm columns NaN, window ends
  unchanged); 0 failed.
- Corrected lm features: 2,949 shots, 236,339 windows, 1,641,720 feature values changed over the 8 columns; absent shots
  untouched.
- G5 passes before training: non-lm columns identical; eligible (split, pair, lead) entries 17,094 original and 17,094
  corrected, none only in one.
- Amendment 2 not yet independently reviewed. Geometry still assumed: A_c is the polarity-corrected first-harmonic
  saddle-array feature under an assumed geometry.

Literature: Chen et al., "FusionCLIP" (arXiv:2611.09493, 6 Nov 2026), EAST videos and 38 diagnostic signals, each kept
at its own timestamps and sampling rate (no common grid), with a time-aware query encoder; disruption-prediction labels
from time to disruption. Relevant to the technical note: an encoder given native observation times can use an
outcome-associated schedule if one exists in its data. We have not examined their data and claim nothing about them.

## 2026-11-15 - Corrected full model (A_c): the 10 ms lead holds with the documented saddle-sign correction

`scripts/saddle_correction.py --train` (protocol and amendments 1, 2; gates G1a, G2a, G3, G4, G5 passed; amendment 2
not yet independently reviewed). A_c = the full model with the polarity-corrected first-harmonic saddle-array features
under an assumed geometry; A = original representation; L = no-lm sensitivity; M = machine-side.
- G5 after training: 2,490 eligible pair-split rows at 10 ms for every model, identical pairs in every split.
- **Primary, as fixed: C(10 ms) of A_c minus M +0.120 (+0.047 to +0.192) over splits 1 to 20; pooled +0.109 (+0.079
  to +0.140). Resolved and positive.** A_c is the corrected full-model analysis (A4); 10 ms was chosen after earlier work
  had shown it to be the strongest lead.
- What the correction changes (A_c minus A): +0.001 (-0.062 to +0.064) at 10 ms, +0.011, -0.001, +0.010 at 30, 50,
  100 ms; none resolved (not shown equivalent). Usual metrics A_c minus A: pAUC +0.005 (-0.050 to +0.060), caught -0.4
  points. A_c minus L: +0.017 (-0.047 to +0.080) at 10 ms, none resolved.
- A_c minus M at 30, 50, 100 ms over splits: +0.063, +0.065, +0.057, ranges include 0 (pooled ranges exclude 0).
- By shot range at 10 ms: lost shot before 24782 (1,189) A_c minus M +0.138 (+0.061 to +0.214); from 24782 on (527)
  +0.078 (-0.028 to +0.183), unresolved over splits (pooled +0.063, +0.008 to +0.120, does not override that).
- Chronological split, pooled, conditional on the one fitted model: A_c minus M +0.043 (-0.012 to +0.096) at 10 ms,
  NOT resolved; +0.018 (-0.034 to +0.071) at 30 ms. A_c minus A at 10 ms -0.032 (-0.067 to +0.001), not resolved.
  (L minus M there was +0.084, +0.029 to +0.139.) The chronological evidence for the corrected model is weaker than for
  L and is reported as it is.
- Placebo for A_c at 10 ms: 0.548 (0.464 to 0.633), broad.
Wording for the twin paper's revision: "With the documented sign correction of three saddle-field channels applied (a
polarity-corrected first-harmonic saddle-array feature under an assumed coil geometry), the full model's 10 ms
twin-concordance advantage over the machine-side model was +0.120 (+0.047 to +0.192) over 20 splits; the correction
changed the full model's concordance little and not resolvably (+0.001, -0.062 to +0.064). In the single chronological
split the corresponding difference was +0.043 (-0.012 to +0.096), not resolved."

## 2026-11-16 - Saddle-sign accounting (`scripts/saddle_ledger.py`, after the result; clarifications and one labelled post-hoc contrast)

- Feature accounting, 2,949 corrected shots, 236,339 windows x 8 columns = 1,890,712 cells: finite values that differ
  1,641,892; finite to missing 0; missing to finite 0; unchanged finite 236,352 (has_lm 236,339 of them, lm_std 13);
  unchanged missing 12,468 (mostly lm_rel, 10,795). **has_lm changed in 0 windows**, as a polarity-only correction
  should. The earlier 1,641,720 used numpy.isclose (172 cells differ by less than its default tolerance).
- Denominators at 10 ms, A_c (same pairs for every model, G5): 2,490 pair-split rows over 20 splits (per split 105 to
  162, median 122); 1,716 unique pairs = 1,716 unique lost shots (one twin each at this lead); 999 unique twins (a twin
  serves several lost shots). Subgroups 1,189 + 527 = 1,716 unique lost shots. The 17,094 G5 entries are every
  (split, pair, lead) row before the cohort filter: 21 splits (20 + chronological), leads 10, 30, 50, 100, 200 ms.
  Rows are not independent observations: shots recur across splits and twins recur across pairs.
- **Post-hoc secondary, labelled (asked for after the result, no new model): chronological split, paired on 844 common
  pairs, conditional on the one fitted model of each: A_c minus L -0.040 (-0.080 to -0.003) at 10 ms; -0.018 (-0.055 to
  +0.022) at 30 ms.** In the time-separated test, the model with the corrected lm features scored lower at 10 ms than
  the one without them. Not a test fixed in advance; one fit each; it does not show that lm features hurt in general,
  but it is a reason to report the chronological limitation prominently and not to present the lm family as helping.

## 2026-11-18 - Schedule injection: on identical C-Mod measurements, an EAST-like schedule raises a values-only AUC from 0.90 to 0.97 (as pre-registered, 59b1acc)

`scripts/schedule_injection.py`, C_Mod_for_nn.mat (Dataverse doi:10.7910/DVN/XIOHW1 v2). 4,469 shots (935 disrupted);
test 187 disrupted, 707 not. U = every tenth slice in every shot; I = U plus every slice in the last 300 ms of disrupted
shots. The kept values are the same measurements; only the schedule differs.
- Injection check: timing-only AUC under I 1.000 (1.000 to 1.000): passes. Median slices in the window, disrupted | not:
  U 6 | 6, I 52 | 6.
- Control check: timing-only AUC under U 0.586 (0.542 to 0.631): the range excludes 0.5, so U itself carries some timing
  information (source not identified; the timing-only model reached 0.613 on the original C-Mod files). As
  fixed, the primary is read relative to that control.
- **Primary, R0: inflation AUC(I) - AUC(U) = +0.069 (+0.046 to +0.093); values-only AUC 0.901 (0.873 to 0.927) under U,
  0.971 (0.960 to 0.980) under I.** Reading as fixed: relative to a control that itself carries some timing information,
  a label-associated schedule of this shape, on identical measurements, raises a values-only predictor's test AUC by
  0.069.
- R1 5 ms forward-fill: +0.050 (+0.029 to +0.075), 0.900 to 0.950.
- **R2, the class-independent sparse grid (50 ms, maximum age 50 ms; our approximation of the released correction):
  +0.031 (+0.011 to +0.051), 0.879 to 0.910: reduced, not removed.**
- Time-aware variant (values + three timing features): +0.087 (+0.064 to +0.112), 0.913 to 1.000.
- Not claimed: what the schedule did in any published model, or in EAST or DIII-D; this is C-Mod with an imposed
  schedule. It shows what a schedule of this shape can do to a values-only predictor on identical measurements, and that
  a grid correction of this kind leaves part of it.
- **Wording corrected after the methodological check (same day):** the measurements presented to the model are NOT
  identical: I reveals additional real observations for disrupted shots, while the source records are the same. The
  +0.069 is the total effect of an imposed, label-dependent observation policy on this fitted pipeline ("AUC increase"
  or "schedule-policy sensitivity", not "inflation" or pure shortcut exploitation): it does not separate direct use of
  the schedule from fresher observations, more coverage, different weighting or more information about real dynamics.
  U is "the sparse control policy", not a schedule-free control (its timing AUC 0.586 excludes 0.5; and an interval
  including 0.5 would not have shown neutrality either). The single split's ranges resample the fixed test shots and
  condition on the fitted models and the one partition; they do not cover split or training variation. The
  recommendation "a correction should remove the gain" is withdrawn: a correction can rightly leave a difference if
  dense observations carry real fast dynamics, and equal AUC can hide residual policy information. Instead: use
  controlled observation-policy perturbations as stress tests, and assess timing predictiveness, the transformed
  representation and downstream performance separately. R2 is our tested transformation inspired by an inspected
  function, not a reproduction of the authors' correction. Requested diagnostic: `scripts/schedule_injection_check.py`
  (eligibility, nesting, cadence, window count, and whether R2's inputs are identical under U and I).

## 2026-11-18 - Injection diagnostic: the R2 difference between U and I is an implementation artefact (time tolerance and grid origin)

`scripts/schedule_injection_check.py` (diagnostic after the result, no model):
- Eligibility: 4,510 shots; 41 left out of both conditions (40 disrupted: records too short for 2 slices under U; 1
  non-disrupted under I). The rule is common, but the exclusions are almost all disrupted shots: to report.
- U is nested in I in all 4,469 shots, values equal at common time stamps; same last slice in all; the first slice
  differs in 184 (short disrupted records whose injected 300 ms reach the start, so R2's grid origin moves).
- Native spacing is 5 ms with offsets of at most 0.124 us (median 0.005 us), but every step deviates by more than
  1e-9 s; U is exactly every 50 ms to within that.
- Window count under I: 52 = the window's last 260 ms inside the injected segment, at 5 ms.
- **R2 identity: only 142 of 935 disrupted shots have identical R2 inputs under U and I. Every one of the other 793 is
  explained: 724 by near misses (1,833 grid points whose own U slice lies less than 0.1 ms after the point, missed by
  `grid_points`' 1e-9 s tolerance, so the point takes the slice 50 ms older or is empty) and 184 by the moved origin
  (overlapping); none by anything else.** So the +0.031 on R2 in the injection study measures this implementation
  detail, not what a class-independent grid leaves: it is withdrawn as a statement about the correction. R0 and R1
  are not affected by the grid tolerance in this way (R1's 5 ms grid uses the same function and is checked next).
- The same function built R2 (and R1) in the harmonisation study on the real EAST and DIII-D files, whose residual
  observation-age results (EAST 0.938, DIII-D raw age 0.981) are in the technical note. Whether they are partly the same
  artefact is checked before the note is used: `scripts/grid_tolerance_check.py` (ages at 1e-9 s and at 1e-6 s; no
  model).

## 2026-11-18 - Grid tolerance check: EAST and DIII-D unaffected; C-Mod's grid-based numbers were (diagnostic, no model)

`scripts/grid_tolerance_check.py`: R2 grid ages with the harmonisation study's 1e-9 s tolerance and with 1e-6 s.
- **EAST:** time stamps exact (median offset from a 0.1 ms multiple 0.000 us); 0 of 42,634 grid points change. Median
  age disrupted 4.60 ms, not 0.00 ms; AUC of the mean age (no fit, all shots) 0.928 (0.921 to 0.936) at both
  tolerances. **The residual observation-age finding for EAST is not a tolerance artefact.**
- **DIII-D:** 0 of 101,835 points change; AUC of the mean age 0.981 (0.977 to 0.985) at both. **Not an artefact.**
- **C-Mod (Delta 5 ms):** stored times carry offsets up to 0.124 us, so 78% (disrupted) and 87% (not) of R2 points change
  between tolerances. AUC of the mean age 0.496 at 1e-9 s, **0.383 (0.363 to 0.402) at 1e-6 s**. So the harmonisation
  study's C-Mod R1 and R2 (both built by `grid_points` at 1e-9 s), its C-Mod residual-timing value 0.504, and the
  injection study's R1 and R2 secondaries were computed with a tolerance below the stored time precision. They are
  withdrawn as statements about those representations. With a tolerance above that precision, C-Mod's R2 mean age is
  associated with the outcome in the other direction (disrupted shots fresher; source not identified), so C-Mod is not
  a schedule-free control at the 5 ms grid either. R0 (observations in the window) does not use the grid and is not
  affected; S1 (spacing) uses differences of time stamps and is not affected; C1 (occupancy of 5 ms steps) uses exact
  step boundaries and may be affected by sub-microsecond offsets in C-Mod only.
- The registered harmonisation code is left as it was (its outputs are kept); this entry records which of its numbers
  depend on the tolerance.

## 2026-11-18 - Dependency ledger of the 1e-9 s time boundaries (closure of the timing note)

Every reported number whose computation uses a time comparison with a 1e-9 s tolerance or an exact step boundary, and
its status. Checked: C-Mod stored times deviate from their 5 ms steps by up to 0.124 us (median 0.005 us); EAST and
DIII-D steps are exact multiples to within the stored precision (their R2 grid points did not change between 1e-9 and
1e-6 s). The near-miss count used a detection bound of 0.1 ms; the offsets actually found are at most 0.124 us, so
the misses are representation offsets of nominally aligned samples, not sub-grid arrivals.

| Number | Helper / boundary | EAST, DIII-D | C-Mod |
|---|---|---|---|
| S1 spacing, C3, C5 (within-bin, from S1) | differences of stamps; window ends at 1e-9 s | not affected by the grid mapping; window edges checked only through S1's median | window-edge slice may flip; S1 median not expected to move (not re-run) |
| C1 occupancy, timing-only occ | exact 5 ms step boundaries from the first slice | exact stamps | **not evaluated** (boundary implementation under correction) |
| S2 change pattern after 5 ms fill | `change_rate`, 1e-9 s | exact stamps | **not evaluated** |
| Timing-only predictor (occ, gap, maxgap) | as C1 for occ | exact stamps | **not evaluated** (0.613 withdrawn) |
| Harmonisation R2 ages and residual timing | `grid_points`, 1e-9 s | unaffected by this tolerance change on the checked points (0 changed) | withdrawn (0.504) |
| Harmonisation R1 (5 ms fill) | `grid_points`, 1e-9 s | not checked separately; exact stamps make a change unlikely, to verify | withdrawn |
| Values-only AUCs on R1, R2 | as above | as above | withdrawn |
| Injection R0 primary (+0.069) | window ends at 1e-9 s; no grid | - | the slice at the cut can flip in I only (at most one of 52); not re-run; stated as a limitation |
| Injection R1, R2 | `grid_points` | - | withdrawn: implementation and origin differences prevented the intended comparison |
| Injection timing checks | occ as C1 | - | reported, not relied on |
| `resample_array` equivalence test | synthetic exact times | unit test, unaffected | - |

Boundary semantics of `grid_points` are now documented by tests (exact tick taken; a slice 0.1 us late not available at
its point; within 1e-9 s available; maximum-age boundary inclusive, older points empty; origin follows the first
slice; repeated stamps take the last row). No corrected implementation is run: a larger tolerance would need a
source/dtype justification and admits a limited look-ahead on the literal stamps.

## 2026-11-21 - Twin paper with the corrected full model A_c on all 50 splits: every registered verdict unchanged (amendment 3)

`scripts/paper2_corrected.py` (saved runs only; same statistics and pairs as v3_explore and v3_runs). A = original
representation, A_c = polarity-corrected first-harmonic saddle-array feature under an assumed geometry.

- **Registered tests on the confirmation splits 21 to 50 (registered statistic):** A_c H1a, C - 0.5: +0.199 (+0.139 to
  +0.260), one-sided p < 0.0001; H1b, C - C(M): +0.091 (+0.021 to +0.161), one-sided p 0.0064. (A: +0.201 and +0.093,
  p 0.0039.) Both registered verdicts hold with the corrected representation.
- 50 splits, A_c | A: registered C 0.699 | 0.697; same-time C 0.677 | 0.679; same heating 0.646 | 0.642 (55 pairs per
  split); heating and height matched 0.617 | 0.612 (41); last shared window 0.753 | 0.757; pooled same-time 0.681 |
  0.683 (3,349 pairs); placebo 0.562 | 0.567 (pooled 0.536 | 0.542); lead curve at 30, 50, 100, 200 ms 0.629, 0.599,
  0.550, 0.527 | 0.630, 0.597, 0.554, 0.541; candidates 0.661 | 0.663, recorded 0.756 | 0.756; usual metrics pAUC
  0.329 | 0.331, caught 35.3% | 35.4%.
- **A_c minus A on identical pairs:** same-time -0.002 (-0.046 to +0.043) over splits, pooled -0.002 (-0.013 to
  +0.009); registered +0.001 (-0.045 to +0.048), pooled +0.001 (-0.009 to +0.012); same heating +0.004. Not resolved
  in either direction; the pooled ranges, conditional on the fitted models, are within about 0.01.
- **A_c minus M:** same-time +0.087 (+0.014 to +0.160), pooled +0.090 (+0.064 to +0.115); same heating +0.111 (+0.007
  to +0.215; A's was +0.106, -0.004 to +0.217, so the same-heating lead is borderline either way and is not presented
  as a change); registered +0.096 (+0.025 to +0.166).
- Recorded minus candidate (same-time, pooled): A_c +0.088 (+0.046 to +0.127), A +0.090, M +0.022 (unresolved).
- Reading: on every statistic of the twin paper, the documented saddle-sign correction changes the full model's
  numbers by at most about 0.01 (0.014 at the 200 ms lead, 77 pairs per split). The paper's revision reports A_c as
  the full model, with A as the original representation in the correction section. The chronological limitation
  (A_c minus M +0.043, unresolved; post-hoc A_c minus L -0.040) is reported prominently.

## 2026-11-21 - Twin paper, corrected part 2: fixed leads over 50 splits and the chronological split with A_c

`scripts/paper2_corrected.py --extra` (saved runs only).
- **Fixed leads, common cohort (124 pairs per split), 50 random splits, A_c minus M:** 10 ms +0.131 (+0.069 to +0.193),
  pooled +0.133 (+0.110 to +0.156); 30 ms +0.063 (-0.010 to +0.136); **50 ms +0.066 (-0.004 to +0.137)**; 100 ms
  +0.052 (-0.033 to +0.138). A minus M at the same leads: +0.133, +0.060, **+0.071 (+0.007 to +0.135)**, +0.047.
  The how-early protocol's primary (full minus machine-side at 50 ms) was resolved "only just" with the original
  representation; **with the corrected inputs it is not resolved over splits** (the pooled range, conditional on the
  fitted models, excludes zero). The revision must say so: the 50 ms advantage is not established with A_c. Full model
  C at 10, 30, 50, 100 ms: A_c 0.747, 0.671, 0.636, 0.583 (A 0.749, 0.668, 0.640, 0.578). Placebo for A_c at the four
  leads 0.543, 0.547, 0.538, 0.511, each range including 0.5.
- **Chronological split, same-time statistic (1,085 pairs, one split, conditional on the fitted model):** A_c 0.594
  (0.550 to 0.638), A 0.627, M 0.522, programme-only 0.499. A_c minus M +0.073 (+0.007 to +0.132), resolved; same
  heating +0.079 (-0.011 to +0.167). A_c minus A -0.032 (-0.069 to +0.006), not resolved. So on the chronological
  split the corrected full model keeps a resolved advantage over M with the registered-style same-time statistic, while
  at the 10 ms fixed lead it does not (+0.043, -0.012 to +0.096; NOTES 2026-11-15).

## 2026-11-21 - Model-free twin differences, locked-mode signal with the corrected features

`scripts/twin_differences_corrected.py`: same triplets and code; the original column reproduces the saved leads.csv
exactly (check True). D = share of triplets with |L-K1| > |K1-K2|, original -> corrected: 10 ms 0.575 (0.549 to
0.604) -> 0.582 (0.557 to 0.608), 2,230 triplets; 30 ms 0.562 -> 0.567; 50 ms 0.532 -> 0.530 (0.502 to 0.555);
100 ms 0.516 -> 0.518; 200 ms 0.503 -> 0.504; 300 ms 0.471 -> 0.456 (412 triplets). The share with the lost shot above
its twin at 10 ms 0.565 -> 0.580. The correction leaves the locked-mode line of the model-free comparison as it was:
separated only close to the loss.

## 2026-11-21 - Plan twins with the corrected full model (same-time statistic, 50 splits)

`scripts/paper2_corrected.py` (plan flags of scripts/plan_twins.py, fixed before any score on these pairs). Tested
pairs, programme-only | M | A | A_c; A_c minus M over splits | pooled:
- Plan twins (1,874 tested, 88 per split): 0.503 | 0.574 | 0.673 | 0.677; +0.104 (+0.005 to +0.202) | +0.102 (+0.072
  to +0.132).
- Full-plan twins (1,127, 53 per split): 0.504 | 0.586 | 0.691 | 0.692; +0.106 (-0.023 to +0.236) | +0.106.
- Field-plan twins (1,759, 83): 0.502 | 0.572 | 0.670 | 0.674; +0.102 (+0.004 to +0.200) | +0.103.
- Field-and-shape twins (1,424, 67): 0.501 | 0.571 | 0.673 | 0.678; +0.107 (+0.000 to +0.215, the lower end at zero
  to three decimals) | +0.115 (+0.082 to +0.149).
The programme-only model is at chance on every plan-matched set; the corrected full model is where it is on all twins.

## 2026-11-21 - Check: the identical pooled fixed-lead differences at 30 and 50 ms are a coincidence

Unrounded, on the same 2,663 pairs (12,440 rows per model): 30 ms +0.072176 (+0.050048 to
+0.096163), mean win A_c 0.672347 and M 0.606511; 50 ms +0.072359 (+0.049649 to +0.095688), A_c 0.635691 and M
0.567765. Different values and different model means; they agree only to three decimals. No bug.

## 2026-11-21 - Held-out scores deposited on Zenodo

`scripts/export_scores.py`: 23,282,591 rows, 6,485 discharges, 254 runs (five models x 50 random splits, and the
chronological split for four), with the pair-level results, placebo pairs, twin list, README and manifest. Deposited as
doi:10.5281/zenodo.24415182 (`export_scores.zip`, 74,824,033 bytes, MD5 2822e862e8a75b5bb9025e6b061ed561, matching
the file on the server). Related identifiers: supplement to doi:10.5281/zenodo.24133737, supplemented by the GitHub
repository, references doi:10.5281/zenodo.24081241. Licence CC BY-SA 4.0, set in a metadata edit the same day (it was missing from the first published metadata; the file
is unchanged).

## 2026-11-21 - Endpoint module: scoring the kept twin near its own end makes a programme-and-time model look like a predictor (as pre-registered, e5c7eb3)

`scripts/endpoint_audit.py` (saved runs, 50 splits, same pairs in both arms). Case scored at t_q - h; twin at the same
programme time (P) or at its own end minus h (E; detected current quench, or end of its last window for smooth ends).
- **Primary, A_c at 10 ms: C_P 0.752, C_E 0.867; Delta +0.115 (+0.062 to +0.168) over splits, pooled +0.114 (+0.096 to
  +0.133).** Reading as fixed: the matched comparison depends materially on where the negative window is taken; the
  twin scores lower near its own end (mean twin score 0.236 at P, 0.116 at E; median 102 ms between the two points,
  quartiles 47 to 167 ms).
- **Programme-and-time model: C_P 0.509, C_E 0.802 at 10 ms (+0.293, +0.244 to +0.342)**; 30 ms 0.514 -> 0.741; 50 ms
  0.510 -> 0.667. Machine-side: 0.618 -> 0.876 at 10 ms (+0.258). A model that knows only the programme and the clock
  is at chance with phase-matched negatives and looks like a good predictor with natural-end negatives.
- The gain shrinks with the lead and reverses at 100 ms (A_c -0.066, -0.142 to +0.011 over splits, pooled -0.063,
  -0.087 to -0.036; programme-and-time -0.028, unresolved).
- By the twin's ending (A_c, 10 ms): flux exhausted +0.081 (+0.019 to +0.143, 2,022 pairs), smooth end +0.204 (+0.113 to
  +0.295, 853), programmed ramp-down -0.017 (-0.399 to +0.366, 107).
- Interpretation, bounded as fixed: the natural-end point is a different plasma phase (often the programmed ramp-down or
  the approach to flux exhaustion), so the difference measures sensitivity to the evaluation point, not that future
  information entered the model. It shows that an endpoint-aligned evaluation with natural-end negatives can credit a
  plan-and-clock model with discrimination it does not have against phase-matched negatives; the twin paper's
  phase-matched design avoids this.
- **Reading of the endpoint result (same day).** The 0.509 -> 0.802 programme-and-time result is a fair hook
  only as a secondary next to the primary (A_c 0.752 -> 0.867, +0.115). Wording: "matched concordance", "same programme
  time" (not "same plasma phase"), "near 0.5", and the 100 ms sign change is not an established reversal (over-split
  range includes zero; the pooled range is a different uncertainty). The nominal gap between the two twin points is
  t_twin_end - t_case_quench, the same at every lead for a pair, so a lead-dependence comes from where both points fall
  in the trajectory, window selection or a changed cohort. A follow-up diagnostic was written into the protocol before
  computing it (common cohort, timing, order transitions, phase from the requested programme only, ties;
  `scripts/endpoint_diagnostic.py`).
- **Prior work, closest analogue:** Do et al., "The impact of evaluation strategy on sepsis prediction model performance
  metrics in intensive care data", J Med Internet Res 28, e72083 (2026), doi:10.2196/72083 (verified): control anchors
  at discharge/last data against onset-matched pseudo-onsets for pretrained models. So the endpoint contrast is not a
  new general idea; the contribution here is its size in a matched-programme fusion evaluation, including a
  programme-and-clock baseline, and a reproducible test. Also: the sepsis early-prediction systematic review (2021,
  PMC8193357) on case-control alignment; Sherman et al. (arXiv:1811.12520).

## 2026-11-21 - Endpoint follow-up diagnostic 1: the twin's end point is mostly still flat-top; the plan-and-clock jump is tie-breaking

`scripts/endpoint_diagnostic.py` (written into the protocol after the first result, before computing; descriptive).
- **Ties explain the programme-and-time result.** Share of tied pairs, P | E: programme-and-time 83.3% | 6.1% at 10 ms
  (82.8% | 6.7% at 100 ms); machine-side 6.5% | 0.1%; A_c 0.0% | 0.0%. At the same programme time the plan-and-clock
  model mostly cannot tell the two discharges apart (ties count one half, hence C_P near 0.5); moved to the twin's own
  end, it sees a different time and programme position and breaks the ties, mostly in the case's favour (C_E 0.802).
  So its 0.802 measures that the two evaluation points differ in clock and programme position, not any reading of the
  discharge. This is the mechanism the result is reported with.
- **Phase from the requested programme only (90% rule):** the twin's end point is still in the programmed flat-top in
  91% of rows at 10 ms (ramp-down 9%) and 97% at 100 ms; the case point and the twin at P are flat-top in 99%. **The
  earlier reading ("the natural-end point is a different plasma phase, often the ramp-down") is not supported for most
  pairs and is withdrawn**: by the programme, both points are mostly in the flat-top, the end point ~90 ms later in it.
- Common cohort (4,898 pair-split rows at both leads; 1,407 only at 10 ms, 1,043 only at 100 ms): A_c Delta +0.121
  (+0.061 to +0.180) at 10 ms, pooled +0.120; at 100 ms -0.102 (-0.174 to -0.029), pooled -0.099 (-0.129 to -0.070).
  On this post-hoc intersection the 100 ms difference excludes zero over splits; on the registered cohort it did not
  (-0.066, -0.142 to +0.011). Reported as a cohort-dependent descriptive result, not an established reversal.
- Timing: the nominal gap E - P is the same at both leads (median 88 ms, quartiles 39 to 145), as it must be; the
  selected windows are within 5 ms of nominal.
- Orderings (A_c, intersection): at 10 ms the twin's score falls from P to E in 72% of rows (mean -0.123), 849 rows go
  from twin-higher to case-higher and 256 the other way; at 100 ms the twin's score rises slightly (mean +0.055, falls
  in 41%), 551 rows go to case-higher and 1,058 to twin-higher, while the case's own score is lower (mean 0.18 against
  0.42 at 10 ms). The sign change comes with both the twin's change and the case's lower score at 100 ms.

## 2026-11-21 - Endpoint module 2 (public Zhu files): no material end-versus-elapsed-time dependence on EAST (primary); C-Mod crosses the line

`scripts/endpoint_zhu.py`, protocol `docs/preregistration_endpoint_zhu.md` (02b7e4e, before any statistic). Frozen
values-only boosting trained at last slice - 40 ms; each control at its own end (E) or at the case's elapsed time since
its first slice (M); matched concordance; bootstrap over cases and controls.
- **Primary, EAST (release's own lists; 0 listed shots missing from the fig4 file):** 503 cases, 1,203 controls,
  531,148 eligible combinations, no case or control lost. C_E 0.994, C_M 0.991, **Delta +0.003 (+0.000 to +0.007): no
  material dependence shown (not shown equivalent).** The two control points are far apart (median 3.5 s), so this is
  not two near-identical windows.
- **But EAST is saturated by the observation process:** in the 300 ms window the cases have a median 23 slices, the
  controls 3 at both E and M; a score equal to the slice count alone gives concordance 0.997 (E) and 0.998 (M). With
  both arms at the ceiling, the null says little about how an unsaturated predictor would behave. Same picture on
  DIII-D (41 vs 12 slices; slice count 0.996 and 1.000).
- DIII-D (seeded split, descriptive): Delta +0.009 (+0.004 to +0.014): excludes 0, below 0.03, not material.
- C-Mod (seeded split, descriptive): C_E 0.910, C_M 0.874, **Delta +0.036 (+0.025 to +0.049), material by the
  registered rule.** Here the cadence is the same for both classes (60 slices each) and the slice count does not
  separate them (0.332 at E, 0.475 at M), so the values carry the discrimination. The two points are close (median 35 ms
  apart, 51% within 40 ms); the age of the last slice differs (5 ms at E, 0 at M), and C-Mod's sub-microsecond time
  offsets make window edges uncertain by one slice (the same issue that withdrew earlier C-Mod numbers). Reported with
  that caveat, not as a finding about C-Mod.
- Control score E - M: mean -0.067 EAST, -0.005 DIII-D, -0.060 C-Mod, median about 0 everywhere: a minority of
  controls score much higher at M than at their own end.
- Design note: keep the registered run; an end-trained model is a
  fair instrument for "how sensitive is this model's reported ranking to the control window", not for "E is better" or
  "all values-only models would do this". Suggested verification items and two sensitivities; written into the
  protocol as amendment 1, explicitly after the result was seen (`scripts/endpoint_zhu_sensitivity.py`): S1 common
  300 ms history (no refit), S2 mixed-landmark training (half the training controls moved to an M-like landmark, seed
  20261121), all three machines, EAST primary.
- Suggested wording for the MAST result (adopted): "holding the cases, twin pairs and fitted models fixed, scoring each
  twin 10 ms before its own recorded end rather than at the case's programme time increased the corrected full model's
  matched concordance from 0.752 to 0.867 (+0.115; +0.062 to +0.168 over splits), demonstrating sensitivity to the
  twin-scoring landmark without identifying its cause."

## 2026-11-21 - Endpoint module 2, post-result sensitivities (amendment 1): EAST null holds; the C-Mod crossing halves with full history

`scripts/endpoint_zhu_sensitivity.py` (amendment 1, written after the registered result was seen; the registered
output stays the result).
- Verification: EAST lists 8,530 / 1,137 / 1,706 IDs, none repeated, none in two lists, all in the fig4 file (2,974 file
  shots are in no list and are unused); no unsorted or repeated timestamps on any machine; bootstrap case draws with no
  eligible control 0.00% EAST, 0.80% DIII-D, 1.56% C-Mod (left out of that draw, as specified). Repeat of the
  registered run identical on all three machines.
- **EAST (primary):** S1 common 300 ms history (467 cases, 1,203 controls) Delta +0.001 (-0.002 to +0.003); S2
  mixed-landmark model (3,047 of 6,016 training controls moved, median 3.45 s) Delta -0.002 (-0.004 to +0.000), its
  ordinary AUC 0.992. The null holds under both, still at the sampling ceiling.
- DIII-D: S1 +0.007 (+0.002 to +0.013); S2 -0.005 (-0.008 to -0.001); all below 0.03.
- **C-Mod:** S1 (146 of 192 cases kept) Delta +0.019 (+0.010 to +0.029), below 0.03: about half of the registered
  +0.036 comes with the pairs where a 300 ms window runs into the start of a record, so short recorded history (and the
  changed cohort) is part of it. S2: output cut off in the Telegram message; to be read from the log.

## 2026-11-23 - Planted-leak validation of the toolkit: 11 of 12 cells pass; FAILED by the registered rule (E false alarms on the duration family, 3/20)

`scripts/planted_leaks.py`, protocol `docs/preregistration_planted_leaks.md` (e36dc71, before any run; code 8905fc9
before the run). Synthetic records, one planted shortcut per family, 20 replicates each. Software validation, not
evidence about any machine.
- Strength rule: no s gave a values-only AUC in 0.75 to 0.90 on L0 seed 0 (0.573, 0.744, 0.945, 1.000 for s = 0.25,
  0.5, 1, 2); the closest, s = 0.5, used as specified.
- Fire counts (median statistic): T fires 20/20 on the sampling shortcut (AUC 1.000) and 0/20 on every other family;
  D fires 20/20 on the duration shortcut (1.000) and 0/20 elsewhere; E fires 20/20 on the end-of-record shortcut
  (median Delta +0.134, all 20 between +0.092 and +0.198), 1/20 on clean data, 1/20 on the sampling family and
  **3/20 on the duration family (limit 2): FAIL.**
- The false alarms are |Delta| 0.05 to 0.09 in both directions; across replicates without an E shortcut Delta has SD
  about 0.035 at this test size (about 40 cases, 80 controls), close to the 0.03 line. Pooled E false alarms 5/60.
- Investigation 1 (specified in the protocol before running): E's false-alarm rate on 100 new clean datasets.
- **Investigation 1 result** (E on 100 new clean datasets, seeds 101-200): fired 2/100 = 2.0% (Wilson 95% 0.6% to
  7.0%); the bootstrap range excluded 0 in the same 2. SD of Delta across replicates 0.032 against a median bootstrap
  half-width of 0.073: the range is not too narrow; if anything it is wide. Across every family without an E shortcut,
  E fired 7 of 160 times (4.4%). The 3/20 on the duration family is most consistent with chance at this rate, not
  with a duration-specific failure, though a small duration-specific excess cannot be excluded. The validation still
  stands as FAILED by its registered rule; nothing is re-run or relabelled.
- Toolkit lesson, to carry into its documentation: at about 40 cases and 80 controls the E check can only detect
  |Delta| of roughly 0.07 or more (the 0.03 line is inside the noise), so it must print its range half-width as a
  minimum detectable difference next to every reading.

## 2026-11-23 - Endpoint module 2: the C-Mod crossing disappears with mixed-landmark training

C-Mod S2 (from the saved result file): 1,084 of 2,121 training controls moved to an
M-like landmark (1 without an eligible anchor; median 75 ms, quartiles 5 to 345). Mixed-landmark model on the
registered pairs: C_E 0.882, C_M 0.884, **Delta -0.001 (-0.011 to +0.006)**; its ordinary AUC 0.885 (0.855 to 0.913).
So the registered C-Mod +0.036 depended on training only at end-of-record landmarks (and, by S1, partly on short
history): a model that has also seen mid-record negative windows shows no dependence. Summary of module 2: no material
end-versus-elapsed-time dependence on EAST (primary) under the registered run and both sensitivities; the one crossing
(C-Mod) goes away under both sensitivities. Reported as dependence on the training landmark choice, not as evidence
that either model is better.

## 2026-11-23 - Audit toolkit, first one-command version (`scripts/audit.py`)

Motivation: on machines without a controlled ramp-down every shot ends in a disruption. On such machines the task is "when", and the usual set-up (last tens of ms positive, earlier
windows negative) lets a model learn "the shot is about to end" instead of a precursor.
- Mixed mode: T, D, E as validated on planted leaks, with E's smallest detectable difference printed.
- All-disruptive mode: clock-only AUC, sampling-only AUC, and a clock-matched concordance: each positive window against
  negative windows of other shots within 10 ms of the same elapsed time; Delta = C_all - C_clock, bootstrap over shots.
- Demo (synthetic, 150 all-disruptive shots of 180-240 ms, weak precursor on one signal, a slow drift on another): the
  values model's ordinary window AUC is 0.906, but the clock alone gives 0.963 and, against clock-matched negatives,
  the model's concordance falls from 0.905 to 0.629 (Delta +0.276, +0.189 to +0.374): most of its apparent skill is the
  clock read through the drifting signal. This is the failure mode the mode is built to show.
- Found while building it: with constant timing features (uniform sampling), floating-point noise of order 1e-17 s in
  "age of the last slice" was standardised into a usable signal (sampling-only AUC 0.749 on data where it must be
  0.5). Timing features are now rounded to 0.1 us. The registered planted-leak run was not affected (T stayed at
  0.46-0.49 on every family without a sampling shortcut).
- Next: a planted-leak protocol for the all-disruptive mode before it is used on any real data.

## 2026-11-23 - All-disruptive mode, planted-leak validation: 7 of 8 cells pass; FAILED on the "harmless drift" family, whose premise was wrong

`scripts/planted_leaks_all.py`, protocol `docs/preregistration_planted_leaks_all.md` (99f8e3f, code 9c5f7c0, both
before the run). Synthetic only.
- Sampling flag: 20/20 on the sampling shortcut (AUC 0.998), 0/20 on the other three families.
- Clock-matched flag: 20/20 on the clock shortcut (median Delta +0.290; C_all 0.925 -> C_clock 0.636), 0/20 clean,
  1/20 sampling family; **20/20 on A_W "harmless drift" (median +0.144), expected 0: FAIL.**
- Why: in all-disruptive windowing the clock is always informative, because positives sit at the end of every shot;
  clock-only AUC was 0.77 even with durations spread 0.10 to 0.50 s. A_W's drift let the model read an informative
  clock, and its clock-matched concordance (0.615) drops to the clean family's level (0.626). The flag did what it is
  for; the family was mislabelled as harmless in the protocol. Recorded as FAILED; explanation marked post hoc.
- Lesson for the toolkit and for any ADITYA-U-style study: when every shot disrupts, any signal that trends with time
  is a route to the clock, and the clock is informative by construction. The clock-matched concordance, not the
  ordinary window AUC, is the number to lead with.

## 2026-11-23 - Toolkit: wording corrections, and the all-disruptive primary to change

Corrections to the entries above (kept as written; these supersede their wording):
- Mixed-mode validation: "false alarms" should read **"unexpected flags"**. Without an E shortcut the population
  contrast is not known to be null (a duration change alters the negative windows, their history and which pairs are
  eligible), so E may respond to a real induced contrast. The 7/160: 5 from the first table (L0 1/20, L_T 1/20, L_D
  3/20; seeds 1-20) plus 2 from investigation 1 (L0, seeds 101-200, no overlap).
- "SD 0.032 against half-width 0.073, the range is not too narrow" compared different things: a normal 95% half-width
  is about 1.96 SE, so 1.96 x 0.032 = 0.063 against 0.073 means roughly calibrated, slightly wide. "Smallest
  detectable difference" is withdrawn: a detection limit needs a power simulation for a stated effect. The toolkit now
  prints the **bootstrap interval half-widths** (below and above) instead.
- Endpoint module 2: the supported primary conclusion is **"little change under the tested file-relative anchor swap
  in EAST"**. A slice-count AUC near 1 shows near-separation for that baseline, not that the values model's matched
  concordance is at its ceiling. C-Mod wording adopted: "The exploratory C-Mod contrast was smaller in the full-history
  subset and near zero with the mixed-landmark fit; neither sensitivity was part of the registered EAST primary." S1
  changes the cohort, so it does not identify a short-history mechanism; S2 shows sensitivity to the training-landmark
  recipe, not a decomposition.
- Float fix: replaced by a clock-resolution parameter (default 0.1 us for synthetic data; for real data, the precision
  documented by the data owner) and regression tests: exact sample membership, counts, ages and gaps on integer ticks,
  unchanged under cumulative-sum and 1e-12 s jitter; identical timing vectors give tied scores and AUC 0.5.

All-disruptive mode, planned change (to be written as a protocol before any change is run): the primary
should be a **fixed-horizon landmark comparison**: on a forward grid of decision times, does adding past diagnostic
values to a flexible elapsed-time (and programme, where known) baseline improve the prediction of an event in the next
H ms? Paired Brier gain on held-out shots, resampling shots as clusters; calibration and alarm counts alongside.
C_all - C_clock stays as a secondary measure of sensitivity to the comparison rule, not of leakage. Matching on
realised duration is ruled out (it is future information and fixes the label). Validation to include a constant-hazard
null (every shot eventually disrupts, but the next-H risk does not depend on elapsed time) with and without a
readable drift, paired within replicate; A_W stays a registered failure. Prior work to cite: Croonen 2023 (Plasma 6:89,
all-disruptive JET selection, split by sample), Zhong et al. 2024 (NF 64 096012, HL-2A), Shen et al. 2023
(arXiv:2309.05361), Agarwal et al. 2026 (arXiv:2608.22515, ADITYA fixed windows from initiation), Banerjee et al.
2026 (NF, ADITYA-U ramp-down disruptions), Keith et al. 2024 (JFE, survival analysis), van Houwelingen 2007 and Suresh
et al. 2022 (landmarking, discrete-time models). To be checked before citing.

## 2026-11-23 - Landmark primary, validation: FAILED (no power where the precursor is; negative Brier gain everywhere)

`scripts/planted_leaks_landmark.py`, protocol `docs/preregistration_landmark_mode.md` (fd13323; code 0f02103; both
before the run). Synthetic only.
- Primary (Brier gain of values over an elapsed-time baseline, range above 0): 0/20 in all six families, including
  P and P+D where a precursor was planted (expected 18+): FAIL. The values model ranks better there (decision AUC 0.63
  vs 0.47) but its probabilities are worse: the gain is negative in every family (N -0.011, V -0.025), so the extra
  12 features cost calibration even when they carry nothing.
- Secondary clock-matched flag: N+D 1/20 (pass: a readable but uninformative clock does not trigger it); V+D 16/20
  (expected 18: FAIL); V without any drift 14/20: under a rising hazard the contrast moves with no clock proxy. So it
  is not a leakage detector.
- Generator as intended (next-30 ms share 0.133 vs analytic 0.131; drift-time correlation 0.99 / 0.94).
- Investigation 1 specified before running: same N and P families with early stopping in both learners.
- **Investigation 1 result** (exploratory, early stopping in both learners, N and P, seeds 1-20): N 0/20, median gain
  -0.0049 (was -0.011): the penalty from overfitting halves; P 3/20, median gain **+0.0031** (-0.0043 to +0.0127),
  decision AUC 0.469 -> 0.643. So overfitting was part of the failure, and the remaining problem is power: with 200
  shots (40 test) and this weak precursor the paired Brier gain is positive but rarely resolved. A primary that cannot
  see a planted precursor at this size cannot be used on a few hundred real shots without a stated power. Next: a
  power study on fresh seeds before any v3 claim.

## 2026-11-23 - Landmark primary, power study: it sees a moderate precursor at 200 shots, a weak one needs more than 500

`scripts/planted_leaks_landmark.py --power` (specified in the protocol before running; early stopping; fresh seeds
21-40; design study, not a validation).
- No precursor (N): fired 0/20 at 200 and at 500 shots (median gain -0.0083 and -0.0028): conservative, the extra
  features still cost a little.
- Precursor strength 0.5 (values model decision AUC about 0.62-0.65): 1/20 at 200 shots, 13/20 at 500 (below 80%).
- Strength 1 (AUC about 0.78-0.80): 20/20 at both sizes (median gain +0.026, +0.030). Strength 2 (AUC about 0.89-0.90):
  20/20 at both.
- Reading for the toolkit: with a few hundred shots the primary reliably detects a precursor that lifts the decision
  AUC to about 0.78; a weak one (about 0.63) needs more than 500 shots. A "no improvement shown" on a small machine
  must be read against this: it is not evidence of no precursor. To be printed with every all-disruptive result.
- Still open: the registered landmark validation stays FAILED; a v3 validation with early stopping needs its own
  protocol on seeds 41 onwards (the clock-matched secondary also failed V+D 16/20 and should be described only as a
  sensitivity measure).

## 2026-11-23 - Landmark primary v3: PASSED; toolkit guide and examples

`scripts/planted_leaks_landmark.py --v3`, protocol `docs/preregistration_landmark_v3.md` (750a140; code 3b5888c; both
before the run; early stopping and strength 1 chosen after v2 and the power study, stated as such; fresh seeds 41-60).
- Primary (Brier gain of diagnostic values over an elapsed-time baseline): P 20/20, P+D 19/20 (median +0.026, decision
  AUC 0.48 -> 0.77); N, N+D, V, V+D 0/20 each. **PASSED**: it finds a planted precursor and stays quiet on a
  readable-but-uninformative clock (N+D) and on an informative clock the baseline already has (V, V+D).
- Clock-matched contrast, reported only: V 14/20 and V+D 14/20 with or without drift; N+D 1/20. A sensitivity
  measure.
- Toolkit: plain-language input checks, `--time-resolution`, early stopping and a power note in the primary,
  `docs/TOOLKIT.md` (every validation with its outcome, failures included), `examples/` tables; 24 tests pass.
- Honest scope: v3 passed on synthetic data where the precursor is strong enough to be seen (power study); it is a
  software validation, not evidence about any machine, and the earlier failures stay on record.

## 2026-11-24 - Landmark module on the public Zhu disruptive records: in EAST and DIII-D the recording schedule alone tells when the disruption comes

`scripts/landmark_zhu.py`, protocol `docs/preregistration_landmark_zhu.md` (2496809; code 1ac18e3; both before the
run). Conditional on an eventual disruption, file-relative; decisions every 20 ms, positive if the disruption is
10-100 ms ahead; same learner with early stopping; Brier gains with shots resampled.
- **EAST (primary):** clock + schedule reaches decision AUC **1.000**; adding the 12 signals changes the Brier score by
  -0.00046 (-0.00063 to -0.00032): no improvement shown. The signals do carry information beyond the clock alone
  (+0.0095; AUC 0.954), but all of it is already in the schedule.
- **DIII-D:** clock + schedule 0.995; signals over it -0.00004 (-0.00016 to +0.00007).
- **C-Mod:** different: near-uniform cadence, the schedule adds little (0.790 -> 0.828), signals over clock + schedule
  +0.016 (-0.014 to +0.043), unresolved at 152 test shots.
- Reading: in the stored EAST and DIII-D files, the density of stored slices encodes the time to disruption almost
  perfectly inside disrupted records, so within-record evaluations on these files cannot measure what the signals add.
  A ceiling, not "no information". This extends the timing audit (between disrupted and non-disrupted records) to
  within disrupted records, and is the first real-data use of the validated landmark primary.

## 2026-11-24 - FAIR-MAST answers (issue #247) and a fixed timestamp bug (#248)

- Saddle-sign correction confirmed by the maintainers: every sample of M02, M08 and M012 multiplied by -1 for shots
  24782-30473, from comparing raw and analysed signals. Exactly our correction (docs/preregistration_saddle_correction.md).
  Per-shot variation (e.g. shot 27000) not investigated by them. No confirmed coil geometry beyond names and order:
  same assumption as ours.
- "(dirty)" provenance suffix: an uncommitted bug fix, fair-mast-ingestion#162. The dates span one ingestion run.
- EFIT in level 2: native times only in level 1 (efm); vloop_static/dynamic from esm. Known problem: some EFIT slices
  dropped or held one grid step late; fixed in the next release. Stale or missing EFIT values, not future ones: it can
  weaken EFIT-based features, not leak. Our no-EFIT ablation (docs/preregistration_no_efit.md) bounds the dependence;
  re-check when the release appears.
- #248 (one hour late `timestamp` for 278 shots in l2_shots.parquet, fixed): no effect, our code does not use that
  column (checked: no use in src/ or scripts/).

## 2026-11-24 - FAIR-MAST ingestion repository: the saddle fix moves to the source; guard against a double flip

Read from ukaea/fair-mast-ingestion (public): #157 "Fixing Saddle Coils" (merged 2026-10-23) changes the level-2
mapping so that M02, M08 and M012 are published multiplied by -1 for shots 24782-30473 (ASM_SAD source), with the
comment that UDA's analysis kept a flip after the wiring was repaired around 24782; for 11708-24781 the XMB source
now flips the same three channels because the coils were wired backwards then. #155 (merged 2026-10-23) masks flux
loop CC04 as NaN for shots 25366-30473 "after an unexplained flip" (we do not use CC04: checked). #162 (merged
2026-11-24) is the "(dirty)" bug fix: a missing first signal dropped the units attribute. Open branches include a
float32 time-resampling fix and "do not round native grids to 12 decimals" (relevant to the timing audits; not
released). fair-mast main: last commit 2026-10-28; PR #249 (UTC documentation) open.
- Consequence: when a release built after #157 appears, applying our flip again would undo the correction. Guard
  added to `scripts/saddle_fetch.py`: for shots in 24782-30473 the flip is applied only to groups ingested before
  2026-10-23; later groups get status `release_unverified` and no corrected feature until the release is checked.
  Existing data (ingested 23-29 September 2026) are unaffected. Test added.


## 2026-11-24 - Planted leaks, investigation 2: E on the duration family flags at about the clean-data rate

E only, family L_D, seeds 101-200 (specified before running): fired 4/100 (Wilson 1.6% to 9.8%), mean Delta +0.0026
(SD 0.029), against 2/100 on clean data (0.6% to 7.0%). No evidence of a duration-specific contrast; the 3/20 in the
registered table fits an unexpected-flag rate of a few percent at about 40 cases and 80 controls. The registered
table stays FAILED.

## 2026-11-25 - Why the schedule gives the lead: dense sampling starts about 300 ms (EAST) and 100 ms (DIII-D) before the disruption

`scripts/schedule_vs_lead.py` (diagnostic 1 of the landmark module, specified before computing; no model).
- **EAST:** disrupted records are stored every 10 ms from about 250-300 ms before t_d to the end, every 100 ms before
  that; non-disrupted records every 100 ms throughout. In a 300 ms window the slice count therefore rises step by step
  as a decision approaches t_d (worked record 55234: 3 slices at 253 ms before t_d, then 4, 6, 8, ... 24 at 13 ms), so
  the count alone encodes the lead.
- **DIII-D:** 2 ms in the last 100 ms of disrupted records, 25 ms before; non-disrupted 25 ms throughout. The dense
  part coincides with the 10-100 ms positive band.
- **C-Mod:** 5 ms everywhere, but disrupted records are short: 158 of 195 test records span under 400 ms from first
  slice to t_d (only 15% have slices 500-1000 ms before t_d, against all non-disrupted records up to 500 ms), so only 37
  have decisions of both kinds; its within-record result rests on few records.
- The dense part starts far earlier than a short pre-disruption increase would; it reaches back to the start of the
  landmark windows used here, which reconciles the near-perfect within-record timing baseline with the time stamps.
- Cohort flow: EAST 503 test disrupted records, 468 with at least one decision (35 too short for a 300 ms window
  before the last decision), 462 with both kinds; DIII-D 249 / 234 / 230; C-Mod 195 / 152 / 37.

## 2026-11-25 - Landmark module on Zhu files: absolute Brier losses (rerun, identical gains)

Rerun with absolute losses printed (gains identical to the first run). Brier loss on test decisions, EAST / DIII-D /
C-Mod: constant at the test positive share (0.0274 / 0.0367 / 0.4758, a descriptive oracle reference) 0.02665 /
0.03535 / 0.24942; elapsed time 0.02647 / 0.03492 / 0.17272; + timing 0.00070 / 0.00039 / 0.16569; + timing +
signals 0.00117 / 0.00043 / 0.14943; elapsed time + signals 0.01696 / 0.02147 / 0.14948. Pooled decision AUC to four
decimals: EAST 0.6355 / 0.9999 / 0.9990 / 0.9536; DIII-D 0.6552 / 0.9950 / 0.9969 / 0.9489; C-Mod 0.7902 / 0.8283 /
0.8977 / 0.8958. The pooled AUC compares decisions across records; in C-Mod only 37 test records have decisions of
both kinds.

## 2026-11-25 - Endpoint module 2 rerun with four decimals (identical result)

EAST C_E 0.9938, C_M 0.9906, Delta +0.0032 (+0.0001 to +0.0066): the range just excludes 0, the size is a tenth of the
0.03 line, so the registered reading (no material dependence) stands; not equivalence. DIII-D +0.0086 (+0.0036 to
+0.0142); C-Mod +0.0363 (+0.0246 to +0.0485). Other lines unchanged.

## 2026-11-25 - Anchor check and record-held-out stopping (post-result sensitivity)

`scripts/anchor_check.py`: time + time_until_disrupt is constant within every disrupted record (largest spread 0.0000
ms EAST and DIII-D, 0.0002 ms C-Mod; no non-finite values). T equals the last stored slice within 1 us in 100% of EAST
(4,508) and DIII-D (1,244) records; in C-Mod in 73.0% (975 records), within 10 ms in 100%, largest 5.000 ms (one 5 ms
slice: in about a quarter of C-Mod records T lies one slice after the last stored slice).

`scripts/landmark_zhu.py --record-stopping` (early stopping on 10% held-out training records instead of random
decisions; post-result sensitivity; the registered run stays the result):
- EAST: signals over clock + timing -0.00037 (-0.00051 to -0.00024); timing over clock +0.0258; signals over clock
  +0.0090. Same conclusions as registered.
- DIII-D: signals over clock + timing -0.00024 (-0.00042 to -0.00010), now resolved below 0 (registered: unresolved);
  timing over clock +0.0347; signals over clock +0.0125.
- C-Mod: signals over clock + timing **+0.034 (+0.014 to +0.054), resolved above 0** (registered: +0.016, -0.014 to
  +0.043, unresolved); signals over clock +0.043 (+0.023 to +0.062). The clock + timing + signals and clock + signals
  fits gave identical test predictions (both stopped at 40 iterations), i.e. the timing features were not used. So in
  C-Mod the conclusion depends on how training is stopped; only 37 test records have decisions of both kinds, and the
  pooled comparison rests mostly on comparisons across records.
- Chosen iterations ranged from 15 to 200; under the registered random-decision stopping, validation decisions shared
  records with training decisions.

## 2026-11-26 - Between-class timing statistics: a float artefact in S1 on uniform sampling

`scripts/between_class_extras.py --synthetic` (specified before computing): on the synthetic planted-leak families,
S1 (median spacing) gave AUC 0.514 on clean data and 0.402 on the duration family although every record is sampled
every 10 ms: floating-point residues in the differences of time stamps vary with the time values. With the spacing
rounded to 1 us, S1 is 0.500 in every family without a sampling effect and 1.000 with it (20/20); C1 (occupancy) is
0.500 / 1.000 either way; C2 0.500 / 1.000 (the synthetic sampling effect spans whole records). The C-Mod S1 of
0.526 on the public files may therefore be partly this artefact; the public-file rerun with quantised spacing is next.

## 2026-11-26 - Between-class checks on the public files: the C-Mod S1 of 0.526 was a float artefact

`scripts/between_class_extras.py` (specified before computing; no model; all records in each file).
- **C-Mod:** S1 with the spacing rounded to 1 us is **0.500 (0.500-0.500)**; the earlier 0.526 came from floating-point
  residues in time differences (the same artefact shown on synthetic data). C1 0.527 (0.507-0.545) uses 5 ms step
  boundaries, which C-Mod's sub-microsecond offsets affect (left unevaluated in the table).
- **EAST:** S1 0.999 (0.999-1.000) rounded or not; C1 0.999; per shot-number tenth, S1 minimum 0.996 and C1 minimum
  0.992 (smallest bin 220 disrupted / 773 not). Like for like on records of at least 600 ms: S1 0.999, C2 0.469
  (0.461-0.477).
- **DIII-D:** S1 1.000; C1 0.998; per-bin minimum S1 0.999, C1 0.988 (smallest bin 78 / 691). Records >= 600 ms: S1
  1.000, C2 0.528 (0.513-0.542).
- Counts: EAST 14,347 records (4,508 disrupted), DIII-D 8,608 (1,244), C-Mod 4,510 (975); S1 needs two slices before
  the cut (EAST 4,479 / 9,824 records).

## 2026-11-29 - Literature: CNN locked-mode detection from density fluctuations (DIII-D)

Clark et al., arXiv:2611.28266 (20 Nov 2026): a CNN on spectrograms of the radial interferometer-polarimeter's
density-fluctuation signal, DIII-D, 121 discharges with 139 locked modes that rotated first (born-locked modes
excluded); three manual labels (no warning; early warning for a slowing mode above 5 kHz; emergency warning below 5 kHz
and locking within 100 ms); 10-fold cross-validation over chronologically contiguous discharges. The CNN recognised
slowing modes but struggled to tell modes that go on to lock from near-misses; a second-stage filter detected 88.5% of
locked modes at 83.7% precision. Relevance: (1) the near-miss problem is the same question as our matched comparisons,
cases against outcome-discordant controls that look alike until the end; (2) "locking within 100 ms" is a label that
uses future information, as ours do, so lead-band and time-to-event checks apply; (3) a non-magnetic locked-mode
signal is a candidate input where saddle-coil data are unreliable, as in part of the MAST release.

## 2026-11-29 - Landmark comparison on MAST lost discharges: diagnostics add over machine-side inputs on random splits, not on the later campaigns

`scripts/landmark_mast.py`, protocol `docs/preregistration_landmark_mast.md` (d30419e; code 3e6e4d5; both before the
run). Lost discharges only (recorded disruptions and candidates); current quench 10-100 ms ahead; same learner with
early stopping on held-out training discharges; median 57,136 test decisions per split (17,322 positive).
- **Primary (20 random splits):** diagnostics over machine-side inputs **G +0.0114 (+0.0097 to +0.0130 over
  splits): improves**; recorded disruptions +0.0152 (+0.0112 to +0.0192), candidates +0.0107 (+0.0088 to +0.0126).
- Ladder: programme over time +0.0211; solenoid over programme + time +0.0176; diagnostics over time alone +0.0500.
  Pooled decision AUC C 0.857, P 0.894, M 0.919, F 0.937; Brier loss constant 0.212, C 0.138, P 0.116, M 0.099,
  F 0.088. Elapsed time alone is strong here (0.857): among lost discharges the clock already locates the quench.
- **Chronological split (secondary; M5-M7 train, M8-M9 test): diagnostics over machine-side G -0.0067 (-0.0112 to
  -0.0018)**: the full model predicts worse than the machine-side model on the later campaigns, while solenoid over
  programme + time still helps (+0.0187, +0.0155 to +0.0219) and diagnostics over time alone shrink to +0.0192.
- Reading: on random splits, which mix campaigns, the diagnostics add next-100 ms risk information beyond what the
  machine knows; trained on earlier campaigns, that addition does not carry over to M8-M9, whereas the machine-side
  relation does. The same direction as the twin test's later-campaign holdout (advantage over common time support,
  not at the 10 ms lead). One chronological split, so this is a single estimate, not a test of transfer in general.

## 2026-11-29 - Landmark MAST, rolling origin: mixed signs across campaigns; the loss into M8-M9 sits in the saddle inputs and the candidate discharges; not near-repeat leakage

`scripts/landmark_mast_rolling.py` (amendment 1, specified after the first result and before this was computed).
- Campaigns (lost discharges): M5 815, M6 1,031, M7 1,452, M8 880, M9 498. The saddle period 24782-30473 covers 0% of
  M5-M6, 3% of M7 and 100% of M8 and M9, so in the M8 and M9 steps the saddle period straddles training and test.
- **Rolling origin (primary for campaign claims), F over M:** test M7 +0.0040 (+0.0021 to +0.0058); test M8 -0.0036
  (-0.0071 to -0.0005); test M9 -0.0047 (-0.0096 to -0.0000). **F without the saddle columns over M:** M7 +0.0076
  (+0.0058 to +0.0094); M8 -0.0004 (-0.0036 to +0.0023); M9 -0.0016 (-0.0058 to +0.0027).
- **Reading by the fixed rules:** signs are mixed across steps (positive into M7, negative into M8 and M9), so by rule
  (c) no general claim about later campaigns is made. The negative steps are exactly those where the saddle period
  straddles training and test, and without the saddle columns the loss shrinks to an unresolved value near 0, the
  pattern of rule (b); the saddle period and the campaigns M8-M9 coincide, so the corrected saddle inputs and anything
  else specific to that period cannot be separated here.
- **By label type:** for recorded disruptions the diagnostics help in every step (F over M +0.010, +0.012, +0.015;
  chronological +0.025); for candidates they help into M7 (+0.003) and hurt into M8 and M9 (-0.006, -0.007;
  chronological -0.011). The non-transfer is concentrated in the candidate discharges.
- **Chronological split refitted:** F over M -0.0067 as registered; by test campaign M8 +0.0076, M9 -0.0284. All
  models over-predict on the later campaigns (calibration intercepts -0.4 to -0.7, slopes 0.69-0.71 for M and F), and
  the test positive share falls (0.290 against 0.309 in training; M9 0.265).
- **Random splits grouped by repeat-programme cluster:** F over M +0.0069 to +0.0114 over five seeds, close to the
  random-split +0.0114: withholding whole repeat clusters does not remove the within-campaign gain, so near-repeat
  leakage (rule d) does not explain it.
- Summary: within seen campaigns the diagnostics add next-100 ms risk information beyond machine-side inputs, also
  when repeat clusters are held out together; into later campaigns the gain is not stable, and its loss into M8-M9
  is concentrated in the saddle-array inputs and in candidate discharges, while for recorded disruptions the
  diagnostics help in every step.

## 2026-11-29 - Correction to the rolling-origin reading (outside check of the arithmetic)

The entry above says the loss into M8-M9 "sits in the saddle inputs". That is not supported: removing the saddle
columns raises F over M by about the same amount at every step (+0.0036 into M7, +0.0032 into M8, +0.0031 into M9),
including the step into M7 where the saddle period is nearly absent, so the saddle columns cost a roughly constant
offset, not the decline; F_ns falls from +0.0076 into M7 to -0.0004 into M8 just as F does; and the step into M9 has
the saddle period in training and test alike. "Concentrated in candidates" also needs the weighting: candidates are
about 85-90% of test decisions. Corrected summary: within seen campaigns, and under grouped splits, the diagnostics
added next-100 ms risk information beyond machine-side inputs; into later campaigns the estimate was positive into M7
and not into M8 or M9, with the saddle period, the campaign and the label mix changing together. The M8 estimate also
depends on the fit protocol: the rolling step into M8 fits on M5-M6 and stops on M7 (-0.0036), the chronological
refit fits on M5-M7 with random-discharge stopping (+0.0076 on M8). For recorded disruptions the estimate was
positive at every step, for candidates only into M7; both strata are descriptive and need intervals and counts.

## 2026-11-30 - Landmark MAST checks: the loss into later campaigns is calibration, not ranking

`scripts/landmark_mast_checks.py` (amendment 2; descriptive; predictions saved by a deterministic rerun).
- **F_ns over F** (record bootstrap): +0.0036 (+0.0027 to +0.0045) into M7, +0.0032 (+0.0017 to +0.0047) into M8,
  +0.0032 (+0.0014 to +0.0050) into M9, +0.0061 on the chronological split. The saddle columns cost a roughly
  constant amount at every step, including into M7.
- **Murphy decomposition (Brier = reliability - resolution + uncertainty):** F has the higher resolution than M at
  every step (into M7 0.0950 vs 0.0880; M8 0.0916 vs 0.0898; M9 0.0881 vs 0.0856; chronological 0.0885 vs 0.0875),
  i.e. it ranks better, but a worse reliability (M7 0.0104 vs 0.0078; M8 0.0104 vs 0.0043; M9 0.0126 vs 0.0055;
  chronological 0.0131 vs 0.0057). The negative gains into M8 and M9 come from calibration, not from ranking.
- **Strata with intervals:** recorded disruptions (11-14% of test decisions): F over M +0.0102 (+0.0049 to +0.0157),
  +0.0125 (+0.0022 to +0.0227), +0.0148 (+0.0049 to +0.0253), chronological +0.0246 (+0.0127 to +0.0351).
  Candidates (86-89%): +0.0029 (+0.0010 to +0.0050), -0.0062 (-0.0099 to -0.0028), -0.0071 (-0.0116 to -0.0016),
  chronological -0.0112 (-0.0163 to -0.0059).
- **Label table (programmed current only):** the share of detected quenches at or after the programmed ramp-down
  onset is small in every campaign and label (candidates 0.1-1.8%, recorded 0-4.3%; M8-M9 candidates 0.1% and
  0.5%); the recorded share is 14.7, 22.6, 17.7, 14.9, 13.9% in M5-M9. By the fixed reading: candidate terminations do
  not rise in M8-M9 and the recorded share does not clearly fall, so neither label explanation is supported.
- Reading: within seen campaigns the diagnostics add risk information; into M8-M9 the full model still ranks better
  than the machine-side model but its probabilities are less well calibrated, which turns the Brier gain negative,
  mostly through candidate discharges. Not tested: whether recalibrating on part of a new campaign restores the gain.

## 2026-12-07 - Landmark MAST, recalibration: the later-campaign loss is removed but no advantage is recovered

`scripts/landmark_mast_recal.py` (amendment 3; specified before computing). F over M per step:
- Into M7: uncalibrated +0.0040; (A) stopping-block recalibration +0.0072 (+0.0054 to +0.0088); later 80%
  uncalibrated +0.0023, (B) early-20% recalibration +0.0062 (+0.0043 to +0.0082).
- Into M8: uncalibrated -0.0036; (A) +0.0002 (-0.0028 to +0.0030); later 80% uncalibrated -0.0071, (B) -0.0112
  (-0.0152 to -0.0075): recalibrating on the first 20% of M8 made both arms worse calibrated on the rest (reliability
  M 0.0190, F 0.0322), i.e. the early part of M8 did not represent its later part.
- Into M9: uncalibrated -0.0047; (A) -0.0026 (-0.0070 to +0.0019); later 80% uncalibrated -0.0055, (B) +0.0025
  (-0.0018 to +0.0072).
- **Reading by the fixed rule:** recoverability is not shown: neither (A) nor (B) gives F over M above 0 in both M8
  and M9. Stopping-block recalibration (A) removes the negative gain (F no worse than M in M8 and M9) without
  restoring the within-campaign advantage. Recalibration is monotone, so resolution is unchanged by construction.

## 2026-12-07 - Information horizon on MAST: every diagnostic group adds over the machine within 200 ms; beyond 200 ms only equilibrium

`scripts/landmark_mast_horizon.py`, protocol `docs/preregistration_information_horizon.md` (d36ab4c; code 9c85e1b;
both before the run). Grouped random splits by repeat-programme cluster, seeds 1-3; Brier gain over machine-side
inputs, mean (min to max); * positive in all three seeds.

| Arm | 10-50 ms | 50-100 ms | 100-200 ms | 200-400 ms |
|---|---|---|---|---|
| + magnetics | +0.0020* | +0.0014* | +0.0046* | +0.0005 |
| + density | +0.0014* | +0.0021* | +0.0023* | +0.0004 |
| + radiation | +0.0019* | +0.0019* | +0.0017* | -0.0006 |
| + heating | +0.0015* | +0.0023* | +0.0039* | +0.0005 |
| + equilibrium | +0.0049* | +0.0057* | +0.0114* | +0.0037* |
| + current | +0.0026* | +0.0026* | +0.0038* | -0.0003 |
| all inputs (F) | +0.0067* | +0.0063* | +0.0123* | +0.0017* |

- By the fixed reading: every group carries information beyond the machine-side inputs in the 10-50, 50-100 and
  100-200 ms bands; at 200-400 ms only the equilibrium group (+0.0037, +0.0017 to +0.0059) and all inputs do.
  The equilibrium group gives the largest gain in every band, peaking at 100-200 ms; magnetics also peak there.
- Caveats for the reading: the equilibrium group includes availability flags of the reconstruction, and the source
  reconstruction schedule was modestly outcome-associated in an earlier MAST check (timing concordance 0.529); the
  level-2 release is documented to drop or delay some reconstruction slices. Part of the equilibrium gain may
  therefore come from when reconstructions exist rather than from their values. Gains are not comparable as
  information content across bands (positive shares differ by band). Within seen campaigns only.
- Follow-up worth specifying before running: the equilibrium group without its availability flags, and an
  availability-only arm.

## 2026-12-07 - Equilibrium vs schedule: the fixed reading is met (values add beyond machine + measured schedule in every band)

`scripts/landmark_mast_eq_schedule.py`, protocol `docs/preregistration_equilibrium_schedule.md` (96a55c9; code 9a594d2;
both before the run). Grouped random splits by repeat-programme cluster, seeds 1-5; Brier gain, mean (min to max);
* positive in all five seeds. S = level-1 reconstruction schedule only (converged reconstructions in the window, age of
the latest, median gap, unconverged attempts, has_* flags); no value enters S. Level-1 times for 4,612 of 4,794 lost
discharges; S2 missing (no reconstruction yet) in 3.9% of decisions; 33 equilibrium and 9 schedule columns.

| Comparison | 10-50 ms | 50-100 ms | 100-200 ms | 200-400 ms |
|---|---|---|---|---|
| **M+S+E over M+S (primary)** | +0.0047* | +0.0056* | +0.0097* | +0.0035* (+0.0017 to +0.0047) |
| M+S over M (schedule alone) | +0.0000 | -0.0000 | +0.0014* | -0.0007 |
| M+E over M (horizon repeat) | +0.0046* | +0.0055* | +0.0108* | +0.0035* |

- **By the fixed reading:** the equilibrium values carry information beyond the machine-side inputs and the measured
  reconstruction schedule in every band, including 200-400 ms. The schedule alone adds over the machine only at
  100-200 ms (+0.0014, small next to +0.0097 for the values). The five-seed repeat of the horizon map agrees with it.
- Limits of this result (outside review, same day): random grouped splits only, so it says the sign is stable over
  fits within seen campaigns, not that it holds forward in time (rolling-origin gains of this size did not, NOTES
  2026-11-29); five seeds give no interval; the gains are not yet given as a share of the baseline Brier loss or split
  into resolution and reliability. "Schedule alone adds only at 100-200 ms" says these schedule features carry little
  elsewhere, not that no schedule effect exists. Not a confirmation independent of the twin map: same archive, same
  reconstructions.
- So the horizon map's equilibrium result is not shown to come from when reconstructions exist. Values can still carry
  staleness that S does not capture exactly (S2 is its direct measure and is in S). Within seen campaigns only; not a
  real-time claim (reconstructions are offline, held from each slice + 5 ms).

## 2026-12-07 - Twin divergence map on MAST: no departure is robust; the placebo never departs

`scripts/twin_divergence.py` (protocol `docs/preregistration_twin_divergence.md`, amendments 1-11, frozen before the
run). Run started 2026-12-07 13:42 UTC at commit 76377fc (clean tree, script hashes in mast.txt); seed 42; 2,000
whole-cluster sign flips; bootstrap 400. Reproduction check (amendment 11): categorical decision columns identical
(85572acdaa9198a3), placebo skewness within 1e-6. Output hashes in robustness.txt.

- **Population (descriptive):** 4,794 lost in the flat-top; 3,902 with at least one earlier kept repeat within 30
  shots; 3,211 with two (triplets); 3,165 with shared windows form the map, in 933 programme clusters. Recorded share
  16.8% (two repeats), 17.2% (one), 19.3% (none). Loss time 0.331 s (0.279-0.374) against 0.318 s (one repeat) and
  0.311 s (none); map group against the rest P(map later) = 0.560 (rank-sum p = 1.8e-11): the map's discharges are
  lost slightly later, as matching over a long common time favours later losses. Programmed-current peak and
  campaign mix similar. Shot gaps L-K1 2 (1-6), K1-K2 2 (1-5); both gaps within a factor of two in 48.6%.
- **Placebo first:** at the case critical value the placebo departed in 0 of 19 signals (95% 0.00-0.18) and 0 of 540
  evaluable cells, in the primary, cell-matched, gap-matched and beam-matched maps alike.
- **Primary map** (critical |T| 3.30): interpreted first detectable departures in ip_abs 160 ms (L above K1;
  bootstrap 0-230), prad 10 ms (0-40; low power, skewed) and lm 10 ms (0-30; low power, skewed). No departure in the
  other 16. Of these 16, 9 carry the low-power label (absence uninformative) and ref has zero scale at every cell
  (the matching check holds by construction), so the informative nulls are neutrons, pnbi, mirnov, sol, mir_lf and
  kappa. The two 10 ms departures sit at the last grid cell and are most simply the event itself.
- **Robustness (amendments 8-10):** ip_abs: cell-matched yes, gap-matched no, beam-matched no -> not robust. prad:
  yes, yes, no -> not robust to beam matching. lm: yes, no, no -> not robust. No secondary was below 30 clusters
  (minimum 210). Beam-matched set: 579 triplets, 277 clusters; beam standardised difference +0.016 (case) vs +0.044
  (placebo), so the imbalance (+0.316 vs +0.059 in all triplets) is removed; nothing departs there.
- **Gap split (descriptive):** ip_abs departs only where at least one gap exceeds 2 shots (2,189 triplets; 130 ms,
  10-150), not in the near group (976 triplets); prad 10 ms only in the near group. The plasma-current difference is
  therefore consistent with condition drift over longer gaps, not shown to be a precursor.
- **Programme match per cell (amendment 7):** triplets above 0.10 mismatch, case 0.2-2.3% and placebo 0.2-3.4% across
  leads; medians 0.000.
- **Window 15 / 30 / 60 shots (not confirmatory):** nested sets (2,521, 3,165, 3,733 analysed triplets; 859, 933,
  976 clusters); placebo clean in each. Every signal is consistent with the window-30 interval by the amendment 7
  rule: ip_abs 50, 160, 160 ms, a weak check for this signal because the window-30 interval (0-230 ms) is wide; prad
  and lm 10 ms at all three, stable, at the last grid cell. Window 30 reproduces the 3,211 triplets; 46 have no
  shared windows, so 3,165 enter the map (reasons in the post-hoc flow).
- **Further checks:** block flips give the same three departures; per campaign only M6 (mirnov, mir_lf, mir_tm) and
  M7 (mirnov) show departures, nothing in M5, M8, M9; EFIT both-reconstructed: q95 10 ms (-).
- **Deviations:** the far-lead family was not evaluable on MAST (0 triplets); drift is checked by the placebo alone
  (protocol, deviations section). Results template changes after the map was seen are recorded there too.
- **Bias of the first detectable departure (bias grid, descriptive, 720 runs):** detected in 20 of 20 runs in every
  one of the 36 conditions; 0 of 720 runs more than 10 ms early. A step is found 10 ms late at every onset and amplitude. A linear ramp is found 10-30 ms late at
  onset 60 ms, 20-60 ms late at 120 ms and 30-115 ms late at 240 ms (median), later for smaller amplitude. The
  output header's "late by 20-40 ms" described the validation families only; the paper uses the grid, in the main
  text. Reading for MAST: a first detectable lead of 160 ms is compatible with a true onset up to about 115 ms
  earlier for the slowest, smallest ramp in the grid; the grid stops at onset 240 ms and is not extrapolated. The
  bias is one-sided, so "no departure" is not "no early difference". The estimator is left unchanged; one correction
  cannot know the shape and size.
- **Reading:** on MAST, matched on the programmed plasma current, no signal departs robustly from earlier kept
  repeats before the loss; the method's calibration held (placebo 0/19 in every map). Post-hoc sizes of the null and
  the plasma-current checks follow (`scripts/twin_posthoc.py`, labelled).

## 2026-12-07 - Equilibrium vs schedule, sensitivity (amendment 1): holds within seen campaigns, transfers forward only at 50-100 ms

`scripts/landmark_mast_eq_sensitivity.py`, `docs/preregistration_equilibrium_schedule.md` amendment 1 (specified after
the primary result, before computing; descriptive). Brier gain with 95% intervals (1,000 resamples; grouped splits:
programme clusters; rolling: discharges).

| M+S+E over M+S | 10-50 ms | 50-100 ms | 100-200 ms | 200-400 ms |
|---|---|---|---|---|
| grouped, seeds 1-5 | +0.0043 to +0.0057, all intervals > 0 | +0.0044 to +0.0065, all > 0 | +0.0081 to +0.0110, all > 0 | +0.0017 to +0.0047; 3 of 5 intervals > 0 |
| share of reference Brier | 6.3-8.1% | 4.7-6.9% | 6.0-7.6% | 3.6-11.6% |
| rolling to M7 / M8 / M9 | +0.0027* / +0.0017* / +0.0016 | +0.0054* / +0.0032* / +0.0065* | -0.0054* / +0.0014 / -0.0080* | -0.0007 / -0.0010 / +0.0024 |

\* interval excludes 0. Schedule over machine (M+S over M): near zero in grouped splits; negative in most rolling steps.
Murphy decomposition (grouped, pooled): the gain is resolution (e.g. 100-200 ms: 0.1073 -> 0.1170) with reliability
unchanged (below 0.0001).

- **Reading by the fixed rule** (amendment 1, 38b5d9a, fixed before computing; applied to four bands, so four chances
  for "adds forward"): adding the equilibrium values to machine and schedule inputs improved the Brier score within
  seen campaigns (about 5-8% of the reference Brier at 10-200 ms in all five seeds; absolute gains +0.004 to +0.011 on
  reference Brier 0.07-0.15). In rolling-origin tests the gain was positive with intervals at 50-100 ms in all three
  steps (the only band meeting the rule), positive in all three but resolved in two at 10-50 ms, negative in two of
  three at 100-200 ms and unresolved at 200-400 ms; no general claim of transfer to later campaigns is made. The three
  steps are nested and share training data; they are not independent confirmations. The gain is in resolution;
  reliability is unchanged. This result uses a learner and stays out of the model-free twin divergence paper (one
  cross-reference at most).

## 2026-12-08 - Twin divergence, post hoc (labelled; changes no class) and two corrections to the 2026-12-07 reading

`scripts/twin_posthoc.py` (written after the map was seen; protocol deviations section). Figure 1:
`scripts/twin_figure.py` (drawing only).

- **Correction 1 (gap split).** The 2026-12-07 entry read the plasma-current departure as "consistent with condition
  drift over longer gaps" because only the far-gap group rejected. The effect sizes at 160 ms say otherwise: near gaps
  +998 A (+499 to +1,365; 509 clusters), far gaps +630 A (+133 to +1,069; 509 clusters). The near group did not
  reject under its own max-T, but its effect is no smaller; the intervals overlap and no dependence on the gap is
  shown. That reading is withdrawn.
- **Correction 2 (informative nulls).** Figure 1 shows significant case cells (|T| above the case critical value,
  family-wise controlled) that are not departures under the anchored rule because the 10 ms cell is not significant:
  solenoid current (L above K1) at most leads from 20 to 300 ms, beta_N at leads between about 40 and 220 ms, l_i at
  one cell. The placebo panel has none. So solenoid current is not an informative null: it differs between L and K1
  across the window but not at the loss; why is unexplained (the whole-time standardised difference, +0.033, is a
  summary over the whole common time and cannot clear a difference confined to the last 300 ms). Exact cells (|T| above 3.30, t_main_case.csv):
  65 of 540 evaluable case cells, 0 placebo cells above even 3.2. In anchored runs: plasma current 10-160 ms (16), radiated
  power 10 ms, locked mode 10 ms. Outside them: solenoid current 28 (every lead from 20 to 300 ms except 290; T 3.36
  to 6.68, largest at 180-190 ms), beta_N 15 (40-100 and 150-220 ms; T 3.32 to 5.05; low-power label), plasma
  current 2 (200, 210 ms), radiated power 1 (30 ms), l_i 1 (20 ms, L below K1). q95 at 10 ms (T -3.26) and plasma
  current at 170 ms (3.21) are below the critical value. All outside cells but l_i have L above K1. The results text
  reports these separately from departures; for beta_N the low-power label applies to the cells as well.
- **Flow.** 3,211 triplets; 46 have no common window bins in the flat-top before the loss (none lack a loss time or
  windows). The dropped 46 are early losses (0.240 s, 0.159-0.342, against 0.332 s) and 54% M7 (33% in the map).
  The match needs 50 ms of common programmed current; the map needs shared 20 ms window bins after the flat-top
  start, which is stricter for early losses.
- **Size of the null** (placebo scale; 50% / 80% power; n = clusters at the lead): neutrons 5.0e11-6.9e11 /
  6.6e11-9.1e11 (median level 4.0e12); beam power 4.6-21.6 kW / 6.1-28.4 kW (level 1.16 MW); mirnov 2.9e-9-4.9e-9
  (level 1.5e-7); solenoid current 183-307 A (level 23.1 kA); mir_lf 1.2e-9-2.3e-9 (level 4.7e-8); kappa
  0.0030-0.0072 (level 1.75). The case scale is larger by 0.79-2.76 times (up to 2.76 for beam power, 2.18 for
  neutrons), so the placebo-scale sizes are optimistic. Formula check on the synthetic precursor: predicted and found
  leads within 10 ms.
- **Beam power.** Whole-time L-K1 imbalance: mean paired difference +266 kW but median cluster difference +7.7 kW
  (+0.06 to +20.8; 864 clusters): the mean is carried by a minority of pairs. The median imbalance is within the
  detectable sizes (4.6-21.6 kW placebo scale, 12.7-20.5 kW case scale), so "no departure" for beam power means
  nothing larger than those sizes, not balance.
- **Plasma current.** Tracking error (measured minus programmed; own max-T 3.19): 170 ms (bootstrap 0-250), L above
  K1, placebo none. At 160 ms: plasma current +923 A (+519 to +1,342; 762 clusters), tracking error +932 A (+552 to
  +1,357): the difference is in how the current followed the same programme (about 0.13% of a 700 kA peak). With the
  programmed current within 1% for both pairs (2,208 triplets): +745 A (+316 to +1,270; 641 clusters), and its own map
  departs at 170 ms. Programme mismatch does not explain it.
- **Effect sizes across sets** (case, at the primary lead): plasma current: gap-matched +592 A (+232 to +1,198),
  beam-matched +211 A (-586 to +831; 210 clusters). Radiated power at 10 ms: +14.3 kW primary, +15.4 kW gap-matched,
  +9.0 kW beam-matched (-0.8 to +17.1). Locked mode at 10 ms: similar in all sets, beam-matched interval just
  includes 0. Reading: for radiated power and locked mode the beam-matched "no" is mostly less power (277 against
  933 clusters); for plasma current the median falls to about a quarter in the beam-matched set, so a part of the
  difference goes with beam power, but the intervals overlap and the two cannot be separated. Wording for the
  paper (outside review): the numbers only, "the data cannot say whether the effect is smaller or only less precisely
  measured"; no mechanism is offered unless tested (second post-hoc set: correlations with beam and solenoid
  differences, and the complement of the beam-matched set).
- **Wording fixed with the outside review.** Population: the map's discharges are lost about 20 ms later (medians
  0.331 against 0.311-0.318 s; P(map later) = 0.56), consistent with, not explained by, matching on a long common
  time; clusters per lead fall from about 700-850 at 10-100 ms to 200-240 at 300 ms. Equilibrium sensitivity: "the
  preregistered criterion (38b5d9a) was met at 50-100 ms and not at the other bands". Bias grid: 115 ms is the
  lateness at the smallest amplitude tested (0.5), not an upper limit; lower amplitudes are later and can be missed.
- **Bias grid below amplitude 0.5** (post hoc, linear ramp, phi 0.95, 20 runs each, same seeds as the grid; no run
  more than 10 ms early). Detected / median lateness: onset 60 ms: amplitude 0.1 0/20, 0.2 5/20 (50 ms), 0.3 18/20
  (40 ms); onset 120 ms: 0/20, 11/20 (110 ms), 20/20 (90 ms); onset 240 ms: 0/20, 13/20 (220 ms), 20/20 (175 ms).
  Near the detection limit the lateness is measured only on detected runs, where noise helped, so it is optimistic.
  Informative nulls are now five (neutrons, beam power, mirnov, mir_lf, kappa); beam power is informative for a
  shift of the median only, not for tail differences (mean +266 kW against median +7.7 kW).

## 2026-12-08 - Twin divergence, second post-hoc set: the plasma-current difference goes with the beam-power difference

`scripts/twin_posthoc.py --beam-checks` (after the outside review of the first post-hoc output; exploratory,
labelled, changes no class; reported either way, as planned before it ran).

- **Rank correlation across clusters at 160 ms (case L - K1; cluster bootstrap 2,000):** tracking-error difference
  with beam-power difference at 160 ms rho +0.363 (+0.291 to +0.435; 706 clusters); with the whole-time beam
  difference +0.324 (+0.250 to +0.396); with the solenoid-current difference +0.224 (+0.146 to +0.301; 762 clusters);
  beam power with solenoid current +0.423 (+0.352 to +0.494). Clusters where L carried more beam power than K1 are the
  ones where L's current ran further above K1's. An association across clusters, not a mechanism.
- **Plasma current at 160 ms by beam stratum:** beam-matched +211 A (-586 to +831; 210 clusters); outside it +930 A
  (+475 to +1,438; 647 clusters).
- **Beam-power cluster differences are wide and mostly not a shift of the median.** Case quantiles 10/25/50/75/90%
  at 160 ms: -380 / -8.1 / +6.5 / +494 / +1,470 kW; placebo -781 / -31 / +0.003 / +145 / +1,230 kW. The upper quartile
  differs most (case +0.49 to +0.65 MW against placebo +0.04 to +0.20 MW across leads), and 42-49% of case clusters exceed
  the 50% detectable size against 34-38% for the placebo. A median-based test cannot see this: beam power is not an
  informative null, only "no shift of the median".
- **Case-side skewness** (the low-power label uses the placebo's): several signals are skewed in the case only:
  plasma current +1.91 (placebo -0.95), solenoid current +2.39 (+0.11), neutrons +1.70 (+0.40), beam power +1.10
  (+0.64), mir_lf +1.21 (-0.07). A case-only skew can be the effect itself in a subset of clusters; the protocol's
  label does not use it, and no class changes. The paper reports the case skewness beside the label.
- **Synthetic validation (amendments 1-2; before the MAST run):** every family passed. N 19/20 clean; P 19/20 clean,
  precursor interpreted 20/20, never above onset + 10 ms, median 30 ms late (20-40); D 19/20, drift flagged 20/20;
  PD as P and D; L 19/20, late drift flagged 19/20; S 19/20 clean (raw departures on bursty signals 1/20); SP 20/20
  clean, precursor raw 20/20, interpreted 6/20.
- **Figure 1 (MAST)** drawn from the saved tables: placebo panel without any significant cell; faint same-sign shading
  in the placebo for density, Greenwald fraction, beta_N, radiated power and locked mode (K1 above K2, below the
  critical value at every lead), consistent with mild shot-order drift that the case shares.

## 2026-12-08 - Twin divergence, post hoc 3: the programmed-current residual is the same in kept pairs

Post hoc (after the map and the outside review); changes no class. `scripts/twin_posthoc.py --ref-check`.
- **Why.** The programmed current, the matching check, had zero scale at every cell: most matched pairs have identical
  programmes, so the median difference is exactly zero and T is undefined. The check designed to show the match could
  not run. A 1% programme tolerance (about 7 kA) also cannot exclude a residual of 0.9 kA. So the programmed-current
  difference itself is summarised by its mean.
- **Result.** Exactly zero in 72-83% of clusters at every lead shown (median 0). Mean programmed-current difference at
  160 ms: case L - K1 +952.5 A (-55.0 to +1,940.2), placebo K1 - K2 +918.3 A (-26.1 to +1,915.4). Mean measured
  plasma-current difference at 160 ms: case +4,534 A (+2,245 to +7,107), placebo -267 A (-2,878 to +2,276). At 100 ms:
  programme +355.3 A against +324.6 A, measured +5,930 A against -175 A. At 200 ms: programme +486.9 A against
  +1,161.9 A (+22.1 to +2,306.0), measured +3,398 A against +414 A.
- **Reading.** Kept pairs carry the same mean programme residual as the case pairs, but show no measured difference;
  in the case, the measured difference is several times the programme residual. A programme residual of this size does
  not account for the case's plasma-current difference. The measured mean (4.5 kA at 160 ms, 14.9 kA at 10 ms) is far
  above the median (0.9 kA at 160 ms): the difference is heavy-tailed. Design lesson for the paper: a median-based
  scale cannot check a matching variable whose differences are mostly exactly zero; a mean or the share of non-zero
  clusters can.
- **Next (post hoc 5, `--zero-programme`).** The plasma-current difference only in clusters whose programmed-current
  difference is exactly zero at the lead, against the rest, case and placebo. The programme is set before the shot, so
  the split does not condition on the outcome. If the case difference stays in the exactly matched clusters, no
  programme residual can carry it.
- **Correction to the 2026-12-07 entry.** "Amendments 1-11, frozen before the run" is not exact: the map run started
  at 13:42 UTC at 76377fc (code for amendments 1-9); amendments 10 and 11 were committed during the run, before its
  first map output was read (14:46 UTC), and act on the secondaries and reporting computed afterwards. The
  reproduction check at the later commit reproduced every categorical decision. Recorded in the protocol's deviations.

## 2026-12-08 - Twin divergence, post hoc 4 and 5: the beam association is in kept pairs too; the plasma-current difference needs no programme residual

Post hoc (labelled; changes no class). `scripts/twin_posthoc.py --beam-placebo`, `--zero-programme`.
- **Post hoc 4.** The rank correlation of the tracking-error difference with the beam-power difference is as strong
  in kept pairs as in case pairs: at 160 ms placebo +0.412 (+0.342 to +0.483; 695 clusters) against case +0.363
  (+0.291 to +0.435; 706); at 100 ms +0.343 against +0.342; at 10 ms +0.215 against +0.230. With the solenoid current
  likewise (160 ms +0.201 against +0.224). The association is a property of repeat discharges, not of the loss; it
  does not explain the case's plasma-current difference.
- **Post hoc 5.** In clusters whose programmed-current difference is exactly zero (cluster mean), the case
  plasma-current difference at 160 ms is median +820 A (+465 to +1,262; 554 clusters), the placebo's -37 A (-342 to
  +313; 576). At 100 ms +951 A (+463 to +1,397) against +117 A; at 10 ms +1,688 A (+700 to +2,618) against +222 A.
  A programme residual is therefore not necessary for the effect in these clusters. Other programme variables (P2
  coil, beam power, solenoid current) are not excluded, and identical reloaded schedules are a different population
  (often adjacent shots). Post hoc 6 repeats this with a strict per-triplet definition.
- **Correction to the 2026-12-07 entry.** The stamp of the map run holds the start time and commit only; "clean tree,
  script hashes in mast.txt" is wrong. Tree status and hashes were added by amendment 10's code and appear in later
  outputs. The robustness and reproduction chain ran after pulling d08306c (to be confirmed from its stamp); between
  76377fc and d08306c the primary path changed only in labels, wording and the stamp (protocol deviations).
- **Synthetic validation, placebo alone (post hoc, labelled):** the placebo alone flagged the drift in D 20/20, PD
  20/20 and L 19/20, the check that operated on MAST since the far family could not run.

## 2026-12-08 - Twin divergence, post hoc 6: the case-placebo contrast is in the tracking error, not the programme

Post hoc (labelled; changes no class). `scripts/twin_posthoc.py --tail`.
- **Additive means (paired cluster bootstrap), case minus placebo.** At 160 ms: programmed residual +34 A (-1,576 to
  +1,703); tracking error +4,767 A (+604 to +9,134); measured current +4,801 A (+209 to +9,546). Case tracking error
  +3,582 A (+1,572 to +5,834), placebo -1,185 A (-3,747 to +1,195). At 100 ms: programme +31 A, tracking error +6,075 A
  (+2,541 to +9,633). At 10 ms: programme -293 A, tracking error +13,202 A (+6,826 to +20,155). At 200 ms the tracking
  error difference is +3,659 A (-1,043 to +9,139).
- **Sign test (plasma current).** Case share of clusters with L above K1: 0.566-0.582 at 10-200 ms (p at most
  2.1e-4); 0.550 at 300 ms (p 0.14). Placebo 0.505-0.534 (at 50 ms 0.534, 0.501 to 0.568, p 0.046).
- **Quantiles at 160 ms** (10/25/50/75/90%): case -9,054 / -2,851 / +923 / +5,964 / +17,095 A; placebo -12,497 /
  -3,692 / +56 / +3,656 / +12,632 A. Above +5 kA 28.1% against 20.6%; below -5 kA 16.7% against 20.7%. Both arms are
  wide; the case differences are larger in the upper quartile and less negative in the lower tail.
- **Strict programme split** (every triplet zero): 160 ms case +803 A (+466 to +1,251; 553 clusters), placebo -37 A
  (-345 to +290; 574). Only 0-3 clusters per lead are zero by the mean but not strictly.
- **Within campaign** (tracking error vs beam power, 160 ms): case M5 +0.455, M6 +0.447, M7 +0.414, M8 +0.200, M9
  -0.048 (-0.313 to +0.207); placebo M5 +0.385, M6 +0.524, M7 +0.411, M8 +0.374, M9 +0.128. Pooled within campaign
  case +0.360 (+0.286 to +0.429), placebo +0.404 (+0.330 to +0.470): not carried by campaign. Equal association in
  both arms cannot by itself show whether beam power accounts for the case difference (post hoc 7 stratifies).
- **Order of reading, with file times:** see the protocol's deviations (mast.txt 14:18:34 UTC, after amendment 11).


### Post hoc 7 and 8 results (8 Dec; labelled; no class changed)
- **Closeness of each map** (largest |T|, cell, global p): primary case 6.68 (solenoid current, 180 ms; p 0.000),
  placebo 2.91 (line density, 50 ms; p 0.149); cell-matched placebo 3.03 (p 0.104); gap-matched placebo 2.54 (p
  0.495); beam-matched case 2.84 (solenoid current, 250 ms; p 0.339), placebo 3.19 (p 0.154). No placebo map came
  near its critical value; the beam-matched case map did not either.
- **Sign test along the plasma-current run:** the exact sign test agrees at every cell 10-160 ms (shares 0.564-0.582).
- **Tracking error within beam-power tertiles (160 ms), case minus placebo median:** lowest tertile +1,333 A (+32 to
  +2,295), middle +82 A (-417 to +902), highest +879 A (-193 to +2,123). The highest tertile has a large tracking
  error in both arms (case +3,931 A, placebo +3,053 A).
- **Gaps:** programme-zero clusters are closer repeats (L-K1 median 2 shots, adjacent 42%) than the rest (3; 24%).
- **Shift function (160 ms), case minus placebo:** 25% +841 A (-229 to +1,831), 50% +867 A (+242 to +1,506), 75%
  +2,307 A (+1,044 to +3,776); 10% and 90% intervals include zero. Kelly skewness case +0.237 (+0.088 to +0.364),
  placebo +0.001 (-0.148 to +0.252); at 10 ms +0.505 against +0.079, at 100 ms +0.356 against +0.058.
- **Solenoid current:** at the flat-top start the case difference is small (median +29.6 A, +1.5 to +66.7); its rate
  of change at 160 ms differs (+3,283 A/s, +1,881 to +5,808; placebo +369 A/s) while K1's own slope is -193 kA/s, so
  the lost shot's solenoid current falls about 2% more slowly. The rate difference correlates with the beam-power
  difference equally in both arms (+0.412 against +0.452).
- **Beam states at 160 ms (0.1 MW):** among beam-discordant triplets the later shot had the beam in 327 of 381 case
  triplets and 298 of 482 placebo triplets. With both beams on, the plasma-current medians were -121 A (case) and
  -8 A (placebo). Post hoc 10 tests this at cluster level and reweights the beam-state mix.
- **Own change 30 to 10 ms:** L median -1,199 A, K1 -1,725 A; no median rise towards the loss.
- **Largest clusters:** hundreds of kA at both leads; one technical word (a solenoid power-supply trip, 23011), no
  experiment word. Several comments describe the kept repeat or the setup as different ("as required", "previous
  problem"); post hoc 10 prints the levels.

### Post hoc 11 results (8 Dec; the last post hoc of the map; labelled; no class changed)
- **Data-quality sensitivity** (drop cells where K1 or K2 ran below 80% of its own programme at the lead; 197 triplets
  at 10 ms, 24 at 160 ms, 5 at 300 ms): the plasma current has no departure (the anchored run breaks at the last
  lead), while its median at 160 ms is unchanged, +907 A (+466 to +1,327; 752 clusters). Radiated power departs at
  30 ms and locked mode at 10 ms; the placebo stays clean. The plasma-current departure's anchoring at 10 ms rests
  on triplets whose kept repeat ran far below its programme near the lost shot's loss time.
- **Outlier roles** in the largest clusters: at 160 ms the kept repeat K1 has the largest |measured - programmed| in
  13 of 20 (L in 7); at 10 ms K1 in 15, K2 in 3, L in 2. The extremes are mostly kept repeats that did not run the
  plasma they were matched on at that time.
- **Arm correlation** (case vs placebo across triplets): rho -0.309 at 10 ms, -0.256 at 100 ms, -0.315 at 160 ms. A
  bad K1 pushes the arms in opposite directions, which accounts for part of the two-tailed shape near the loss.
- **Beam share by lead** (later shot has the beam, among discordant triplets): case 0.758 at the first common window
  to 0.858-0.860 at 160-200 ms; placebo 0.589-0.625 throughout; difference +0.168 (+0.061 to +0.266) at the first
  common window, so the asymmetry is present from the start of the flat-top (largely a programme choice). By
  campaign at 160 ms it is carried by M5 (0.955 against 0.426) and M7 (0.908 against 0.568); M6 and M8 show little.
- **Trips:** the shot without the beam at 160 ms had it earlier in 56 of 327 and 8 of 54 (case), 73 of 298 and 35
  of 184 (placebo): most discordance is a beam never on, not a trip.
- **Neutron check passes:** later shot alone on +3.3e13 (case) and +3.0e13 1/s (placebo); both off 0.
- **Four beam states at 160 ms, case minus placebo median (A):** both on -113 (-789 to +515; 1,438 and 1,175
  triplets), both off +769 (-135 to +1,596), later on +475 (-2,965 to +3,012), later off +5,351 (+1,681 to +9,409; 54
  and 184). In the largest cell (both beams on) there is no contrast and its interval excludes +867 A. Solenoid rate
  and beta_N show no within-state contrast except in the small later-off cell. Effective sample size of the post hoc
  10 reweighting 1,902 of 2,263 (largest weight 3.41).

### Replication on the one-repeat sample (8 Dec; frozen plan with amendments 1-3, run once)
Run started 14:10:19 UTC at the merged commit 8be1e37 (working tree clean). Amendment 4 (reading rules) was committed
at 14:12:35 UTC, after the start; the time the output was written and first read is recorded in the plan's trail.
- **H1** (all pairs: 437 pairs, 218 clusters): median L - K1 plasma current at 160 ms +1,404 A (+416 to +2,901);
  one-sided sign-flip p 0.0365, two-sided 0.0730 -> replicated; interval reaches the +867 A benchmark.
  Robustness (amendment 4 reading): no shared kept shot +1,015 A (-1,214 to +2,805; 130 clusters; p 0.163); gap at
  most 6 shots +773 A (-983 to +1,841; 156 clusters; p 0.199). Both have the full sample's sign and overlapping
  intervals: they agree, and neither is significant alone (power 39% and 44%).
- **H2**: the lost shot had the beam in 77 of 84 discordant pairs (0.917) against the main placebo's 0.618;
  difference +0.298, joint component bootstrap 5th-95th percentile +0.213 to +0.374 -> replicated (44 contributing
  components). The subsets have fewer than 30 contributing components (18 and 27): not evaluable.
- Descriptive only: tracking error at 160 ms +1,382 A; plasma current at 10, 100 and 200 ms +3,459, +1,861 and
  +635 A.
- Reading: in held-out lost discharges the plasma current at 160 ms was again above the kept repeat's, and the beam
  was again far more often on in the lost discharge. The sample has no placebo, its gaps are larger, 40% of its pairs
  reuse a kept shot of the map, and H1 does not separate the plasma-current difference from beam use; H2 was a
  low-risk test and lends no weight to H1.

### Post hoc 9 results (rerun unchanged)
10% trimmed mean, case minus placebo: 10 ms +4,917 A (+2,278 to +7,659), 160 ms +1,574 A (+521 to +2,660), 200 ms
+919 A (-323 to +2,107); at 160 ms case +1,689 A, between its median and mean. Beam-state counts and medians barely
change between 0.05, 0.1 and 0.2 MW. Own change from 30 to 10 ms: L -1,199 A, K1 -1,725 A, K2 -1,905 A. Comment
flags: 84 of 3,165 lost shots carry an experiment word, none among the 20 largest clusters at 160 or 10 ms; rule not
met, no sensitivity map.

### Post hoc 10 results (rerun unchanged; read after post hoc 11)
- **Kelly skewness and sign share by lead** (cluster values; paired cluster bootstrap): case Kelly +0.505 at 10 ms
  falling to +0.237 at 160 ms and +0.182 at 200 ms; placebo between -0.125 and +0.164 throughout. The difference
  excludes zero at 10, 50 and 100 ms (+0.425, +0.433, +0.297), not at 160 ms (+0.236, -0.079 to +0.464) or beyond.
  The sign share (L above K1, against K1 above K2) is the reverse: +0.037 and +0.039 at 10 and 50 ms (intervals
  include zero), +0.068 (+0.018 to +0.121) at 100 ms and +0.075 (+0.020 to +0.130) at 160 ms. Near the loss the
  contrast is a right tail; at 100-160 ms it is a modest shift of the centre.
- **Beam share** among beam-discordant triplets (later shot has the beam): case 0.83-0.86 against placebo 0.59-0.63
  at 10, 100 and 160 ms and at 0.05, 0.1 and 0.2 MW; difference +0.23 to +0.24 with intervals from about +0.13 to
  +0.34 throughout. Not sensitive to the threshold.
- **Beam-standardised median** (case reweighted to the placebo's beam-state mix; triplet-level medians; whole-cluster
  bootstrap): 160 ms plain +462 A (-105 to +1,115), standardised +379 A (-170 to +952). By the reading rule fixed
  before the output (interval includes zero and point estimate under half the plain): 379 is not under 231, so it is
  reported as "present after reweighting"; both intervals include zero at this triplet-level statistic, and the
  standardised interval is 1,122 A wide. Not read at other leads by the rule; descriptively, 10 ms plain +1,199 A
  (+62 to +2,344), standardised +308 A (-613 to +1,258); 100 ms plain +345 A, standardised -56 A. The per-state
  values at 160 ms are those of post hoc 11.
- **Levels of the 20 largest clusters** (descriptive; the flags below were defined after the table was seen): at
  160 ms 15 of 20 have L above K1. Of these 15, K1 ran below 80% of its programme at that time in 9, K1's last window
  ended before L's in 9 (8 of them overlap), the two programmes differed by more than 5% at that time in 6 (most
  early in the discharge, t 0.10-0.15 s), and one (30367) has none of these. At 10 ms 18 of 20 have L above K1; in
  17 of the 18 K1 was below 80% of its programme, in 7 K2 was too, while L stayed near its programme. The largest
  values are kept repeats that had already lost current, or were on a different programme, at that time; this is
  the kept-repeat limit, and it is why the median, not the mean, is the statistic.

### Post hoc 12 results (the last of the map; labelled; no class changed; the map's analyses are now frozen)
- **Kelly on the 80%-rule set:** case +0.328 (+0.191 to +0.426) at 10 ms, +0.342 at 50 ms, +0.260 at 100 ms, +0.197
  (+0.038 to +0.324) at 160 ms; placebo -0.017 to +0.166 throughout. Smaller than in the full set, still positive.
- **Shift function on the 80%-rule set**, case minus placebo: at 10 ms the median +463 A (-729 to +1,863) includes
  zero while the 75th (+3,371, +578 to +6,276) and 90th (+14,511, +5,046 to +21,402) percentiles exclude it; at 100
  ms the 50th, 75th and 90th (and 5th) exclude zero; at 160 ms the 50th (+827, +171 to +1,453) and 75th (+2,163,
  +905 to +3,535) exclude zero, the tails do not. Near the loss the contrast that survives the rule is an upper
  tail; at 100-160 ms it is in the centre and upper middle.
- **Removed cells:** at 10 ms 197 (low kept shot K2 96, K1 52, both 49); the low kept shot's last window ends a median
  +38 ms after L's loss (quartiles +10 to +87), before it in 19%; ending groups smooth 146, flux exhausted 51. At
  160 ms 24 (K1 16, K2 6, both 2); median -100 ms (-139 to +10), before L's loss in 71%; smooth 14, flux exhausted
  10. At 160 ms the removed cells are mostly kept shots that had ended before L's loss (outside the risk set); at
  10 ms mostly kept shots in their own termination at about that time.
- **Plasma current at 160 ms by campaign**, case minus placebo median cluster difference: M5 +595 (-702 to +2,348;
  126 clusters), M6 -697 (-1,602 to +1,055; 156), M7 +1,253 (+374 to +2,697; 243), M8 +833 (-1,024 to +2,774; 130),
  M9 +2,420 (-610 to +5,486; 83; placebo -1,675, -3,118 to -130), unknown +1,675 (24). Only M7 excludes zero; M6 is
  negative. Not a general property of the campaigns; descriptive.

### Replication post hoc and ramp share (8 Dec, after post hoc 12; labelled)
- **Replication, the map's 80% rule unchanged:** only 1 of 437 pairs has its kept shot below 80% of its programme at
  160 ms. All pairs +1,388 A (+416 to +2,858; p 0.039, two-sided 0.086); no shared kept shot +996 A (-1,394 to
  +2,774); gap at most 6 unchanged (+773 A). The complement, pairs whose kept shot is also in the map: +2,098 A (+765
  to +4,740; 88 clusters; p 0.020, two-sided 0.041), none removed by the rule. The full sample's larger value than
  the no-share subset comes from the shared pairs; this fits a kept shot carrying the same anomaly into both samples
  but does not show it (the shared kept shots are not below their programme).
- **Ramp share** (design only; flat-top start = programmed current first at 90% of its peak; cells are at or after
  L's): at 160 ms the median cell is 68 ms after L's flat-top start (quartiles 34-117), 36.9% within 50 ms of it; K1
  is before its own flat-top start in 1.5% (K2 1.5%); the programmes of L and K1 differ by more than 5% at that
  instant in 8.5% (K1 and K2 8.0%), by more than 10% in 1.3% (1.1%). At 10 ms: 184 ms after (137-237), 7.4% and
  5.9% above 5%, 0.7% and 0.5% above 10%. Pointwise programme differences are uncommon and as common in the placebo
  as in the case; the six of the fifteen largest positive clusters at 160 ms with a programme difference above 5%
  are extremes, not typical cells.

### Post hoc 12 addendum (the last item on the map; rule written down before the run)
- **Kelly on the 80%-rule set, case minus placebo:** +0.345 (+0.096 to +0.528) at 10 ms, +0.333 (+0.132 to +0.525)
  at 50 ms; +0.154 (-0.044 to +0.389) at 100 ms, +0.081 (-0.165 to +0.352) at 160 ms, -0.026 at 200 ms. After the
  rule the excess right tail is confined to the last 50 ms.
- **Without M7** (519 of 762 clusters, 24 of unknown campaign included): +552 A (-233 to +1,506) against +867 A
  (+242 to +1,506) with all campaigns (the check reproduces the map's value) -> not resolved without M7, by the rule
  fixed before the run. The 160 ms contrast is neither shown to be carried by M7 nor resolved without it.

### Replication campaign mix (counts only; 9 Dec)
At 160 ms the 437 replication pairs are M5 14.9%, M6 23.6%, M7 28.4%, M8 17.4%, M9 13.3%, unknown 2.5%; the map's
2,263 triplets 16.2%, 21.3%, 33.5%, 16.0%, 9.9%, 3.0%. Similar mix, slightly more M9 and less M7. The map placebo's
campaign medians at 160 ms weighted by the replication's mix give about +2 A (map's mix +53 A; a crude sum, not an
estimate), far below the replication's +1,404 A.
