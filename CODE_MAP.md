# CODE_MAP

A plain-English tour of the repo. Read the files in the order below. 

## Reading order
0. `docs/GUIDE.md` - the whole project as a story in simple words. Start here.
1. `docs/SPEC.md` and `CONTRIBUTING.md` - what the pipeline does and how to change it.
2. `src/config.py` - every tunable number, each with a why-comment.
3. `src/data.py` -> `src/labels.py` -> `src/features.py` -> `src/dataset.py` -> `src/alarms.py` -> `src/models.py` -> `src/evaluate.py` -> `src/experiment.py` - the pipeline in the order the data flows. `src/notify.py` is separate (Telegram).
4. `scripts/` - thin command-line entry points that call `src/`.
5. `tests/` - synthetic-data tests (no network).

## Files
| File | Status | Purpose |
|---|---|---|
| `src/config.py` | done | Constants: URLs, window/horizon/threshold settings, seeds, paths, Phase 4 window policy, model settings. |
| `src/data.py` | done (checked against the real servers by CI) | Load shot table (the official copy in the FAIR-MAST S3 bucket; still tries the retired mastapp.site first) and per-shot signals, with a local cache. |
| `src/labels.py` | done | Note-based and signal-based disruption labels. |
| `src/features.py` | done | Causal window features; feature sets v1, v1+magnetics, v2 (default), machine. |
| `src/termination.py` | done (real data) | How each shot ended (flat-top drop, flux exhausted, ramp-down, smooth), from the programmed current and the solenoid sweep at the quench. |
| `src/dataset.py` | done (synthetic tests) | Shot pool, labels for every source (incl. 'physics'), endings, candidates, shot selection, window table, splits by shot. |
| `src/alarms.py` | done | Turn a score sequence into a first-alarm time. |
| `src/models.py` | done | Physics baseline B0 and the three ML models with their small grids. |
| `src/evaluate.py` | done | Shot outcomes, metrics, trade-off curve, threshold choice, bootstrap CIs, plots. |
| `src/experiment.py` | done | Tune on validation, test once, write `results/<exp>/`. Shared by `run_experiment.py` and `run_all.py`. |
| `src/conformal.py` | built | Conformal alarm threshold with a provable false-alarm limit (E8, ROADMAP B1). |
| `src/pu.py` | built | Positive-unlabelled learning for unnoted quenches (E9, ROADMAP A1). |
| `docs/ROADMAP.md` | done | The long-term research plan. Read it after SPEC. |
| `CONTRIBUTING.md` | done | Rules for changing the code: no leakage, split by shot, never fabricate results, comment style, workflow. |
| `docs/SERVER.md` | done | Running the pipeline continuously on a server: setup, GitHub data relay, optional Telegram notifications. |
| `src/notify.py` | done | Telegram messages and files, and `logs/messages.log` with every message. Prints only if no bot is configured. |
| `scripts/download.py` | done | CLI: `--n 50` random shots (seeded) or `--ids ...`. Checks the connection first. |
| `scripts/inspect_shots.py` | done | Time step, time range, ip sign, missing signals for ~20 shots spread over campaigns. |
| `scripts/label_report.py` | done | Phase 2 report. Writes `results/label_report/`. |
| `scripts/feature_check.py` | done | Phase 3 features on real shots, real-data causality check. Writes `results/features/`. |
| `scripts/check_live.py` | done | Loads the shot table and shot 11860 from the real servers. Run by CI. |
| `scripts/build_dataset.py` | done | `--scale small|full`: download, label, select, window, split. Writes `data/processed/windows.parquet` and `shots.parquet`. |
| `scripts/run_experiment.py` | done | `--exp E0..E7 [--split temporal] [--model hgb]`. |
| `scripts/run_all.py` | done | The whole pipeline with plain-English Telegram messages, `results/SUMMARY.md` and a results zip; reuses every result whose code and data are unchanged; after E0-E3 runs the other experiments side by side, one per CPU core while memory allows. |
| `deploy/setup_vps.sh` | done | One-time VPS setup: venv, private `.env` (token, chat id, `MAST_HOME`), tests, network check, systemd service for the research server. |
| `scripts/research_server.py` | done | Runs forever: waits out outages, full run per new commit, repeat runs when idle (E10 seeds, then the comparisons), one per CPU core, daily heartbeat, Telegram commands from the owner only. |
| `scripts/repeat_runs.py` | done | Repeat-run comparisons: the E10 recipe with one change (`config.COMPARISONS`: E14 and E15 recipes, input groups, time since start), paired seed by seed with its baseline (E10 or `COMPARISON_BASELINES`), judged with the Nadeau-Bengio corrected t-test. `--summary` prints them in words. |
| `src/server.py` | done | The research server's decisions and texts (state file, command parsing, what to run next), kept separate so they are testable. |
| `src/resume.py` | done | Reuse finished work: a result is reused only when the science code and data that made it are unchanged (a fingerprint, the "stamp"). Restarts and docs-only commits never retrain. |
| `src/explain.py` | done | Every result in plain English: what the experiment asks, the numbers as shot counts, chance level, and what they mean. Goes to the log and `results/REPORT.md`. |
| `src/banner.py` | done | The tokamak picture and training bars the research server prints in its terminal at start-up and after every job. Looks only. |
| `src/stats.py` | done | `corrected_interval`: the 95% range of a paired change over repeated random splits, Nadeau-Bengio corrected because the splits share shots; used by the comparisons and the status picture's verdict. `corrected_p`: the p-value of the same corrected t-test; `holm`: Holm-Bonferroni adjusted p-values for a family of tests; `p_from_interval`: the same test's p-value worked back from a saved range (the status picture's Holm verdicts). Outside every stamp (computed fresh, never cached). |
| `src/status_card.py` | done | The one picture Telegram gets: training progress, what the model can do against a random guess, signals it relies on, what is needed next. |
| `src/registry.py` | done | Save / load trained models with their feature list and threshold, in `MODELS_DIR` (private). |
| `src/predict.py`, `scripts/predict_shot.py` | done | Run a saved model over a whole shot as if live; plot score, alarm and the detector's quench. |
| `src/relay.py` | done | GitHub data relay, server side: start the fetch job, find and follow its run, download and safely unpack every part's artifact into `DATA_DIR` and merge their manifests. |
| `scripts/relay_fetch.py`, `.github/workflows/fetch_data.yml` | done | GitHub data relay, GitHub side: download the shots a run needs (live shot table, or the 400 report shots if mastapp.site is down) and write `manifest.json`. |
| `src/extras.py` | done (real data checked) | Signals beyond the summary, reduced causally to 1 ms: saddle-coil n=1 (locked mode), Mirnov RMS and band RMS, programmed and solenoid current, line-average density, EFIT scalars. Cached per shot. |
| `src/sources.py` | done | Data-source watcher: shot-table status, FAIR-MAST folders and shot-store count, DEFUSE status, and what changed. |
| `src/literature.py` | done | Weekly arXiv search for new disruption-prediction papers; each reported once on Telegram. |
| `src/gold.py` | done (for an expert) | Blind hand-labelling on Telegram (/gold, /d /n /u) and agreement report (/goldreport). |
| `scripts/label_statistics.py` | done (real data) | Statistics of the automatic labels: shares with Wilson intervals, the solenoid ratio of noted vs un-noted quench endings (AUC with a bootstrap interval, Mann-Whitney, Cliff's delta), the same on the shots outside the 400-shot rule sample (replication), and the sampling weight to all MAST shots. Writes `auto_labels/statistics.txt`. |
| `scripts/paper_numbers.py` | done | The paper's model tables from the saved repeat runs, no retraining: skill over random alarms (caught minus false alarms per split), every comparison's change in caught, false alarms, window PR-AUC and pAUC (area under caught vs false alarms up to 10%, from the saved `tradeoff_test.csv`) with Holm-adjusted p-values, skill on operator-recorded disruptions (recorded minus smooth endings), and alarms in time by ending group with the mixture share of the candidates that behave like recorded disruptions. Reads `RESULTS_DIR` or an unzipped `/report`; writes `paper/numbers.md` there (private). Outside every stamp. |
| `scripts/termination_evidence.py` | done (real data) | Independent evidence: current fall time, heating, radiation, Mirnov and locked-mode levels at the quench, compared between recorded disruptions, the candidates and flux-exhausted endings. Writes `results/termination_evidence/`. |
| `scripts/auto_labels.py` | done (real data) | Writes the termination classes of `src/termination.py` for every shot to `results/auto_labels/`. Run by the server after each new dataset. |
| `scripts/blind_sample.py` | done (real data) | A blind sample for an expert check of the termination classes: seeded draw of candidates, recorded flat-top disruptions and un-noted flux-exhausted endings, coded B01.., one plot each without labels or shot numbers; answer sheet and a private key in `MAST_HOME/blind/`. |
| `scripts/tcabr.py` | done (real data) | A second tokamak: reads the TCABR NetCDF file (Zenodo 21843354) into this project's 1 ms frame, labels each discharge (its own label, our detector's time), builds the usual windows plus native loop-voltage, H-alpha and hard-X-ray features, and runs the E10 recipe on many splits for 'portable' (also on MAST) and 'native' inputs. Needs h5py. |
| `docs/literature_review.md`, `docs/paper/draft.md` | started | Checked references and what they mean for our claims; paper skeleton (numbers TBD from real runs). |
| `scripts/diagnose_network.py` | done | DNS, TCP per address, HTTPS and zarr checks, with a plain-language verdict; sent to Telegram. |
| `scripts/inspect_groups.py` | done | Catalogue of every signal stored for a shot (all groups) from the store metadata. Writes `results/data_catalogue/`. |
| `scripts/termination_study.py` | done (real data) | Programmed current and solenoid current at the quench, noted vs unnoted. Writes `results/termination_study/`. |
| `.github/workflows/ci.yml` | done | On every push: `pytest`, plus `check_live.py` on a fresh machine. |
| `notebooks/colab_pipeline.ipynb` | done (not yet run in Colab) | Clone, install, every phase in order. |
| `tests/synthetic.py` | done | `make_shot(kind=...)` builds fake shots. |
| `tests/test_data.py`, `test_labels.py`, `test_features.py` | done | Data layer, labels, causality and window rules. |
| `tests/test_dataset.py` | done | Labels and selection, no window at or after t_disrupt, horizon labels, near-quench flag, splits (no shot in two splits, stratified, temporal). |
| `tests/test_alarms.py` | done | K-in-a-row rule on hand-made sequences, fast version agrees with the loop. |
| `tests/test_evaluate.py` | done | Outcomes and rates, threshold choice, bootstrap, baseline rule, two tiny end-to-end experiment runs, Telegram without credentials. |
| `tests/test_research.py` | done | Conformal rank and guarantee (simulated), PU weights, premature rate, E8/E9 end to end. |
| `tests/test_resume.py` | done | Stamps follow science code and data (not server code), saved outcomes reused only under the same stamp, dataset rebuilt only when inputs change, leftover-job check, false-alarm breakdown, every message type on real experiment outputs. |
| `tests/test_server.py` | done | Server decisions, command parsing, Telegram parsing, `.env` loading, diagnosis verdicts, connection retries, catalogue. |
| `scripts/candidate_notes.py` | done | Post-shot comments by ending group: how many mention a hardware trip, a VDE, a locked mode, MHD/NTM, a collapse or IRE, or an early end (H-mode as a control), with Wilson ranges, with seeded examples for the candidates; are the candidates hardware endings? Writes `auto_labels/notes_by_ending.txt`. Outside every stamp. |
| `results/auto_labels/notes_hand_check.md` | data | 30 candidate and 30 flux-exhausted loss-event matches read by hand: precision of the word lists (26/30 and 10/30). |
| `requirements-lock.txt` | data | The research server's exact library versions (pip freeze) behind the paper's numbers. |
| `scripts/mast_events.py` | v3 step 1 | MAST-Events: events (disruption, VDE, locked mode, MHD/NTM, IRE, early end, plasma lost, hardware trip) with the time written next to them from every comment (negation within the same clause skipped; a unit-bearing time may also come just before the event), and repeat-shot pairs and 'twins' named in comments. Writes `events/events.csv`, `pairs.csv`, `summary.txt`. Outside every stamp. |
| `scripts/mast_label_model.py` | v3 step 2 | Dawid-Skene latent-class model over three sources (note, loss words with times, solenoid class): P(disrupted), cause and event time per shot; abstentions neutral; Thornton check overall and inside flat-top drops; refit without each source. Writes `events/catalogue.csv`, `label_model.txt`. |
| `scripts/twin_check.py` | v3 | Keeps the repeat-shot pairs whose programmed current matches (RMS difference < 10% of peak, peaks within 10%); writes `events/twins.csv`; a control on unnamed shots 10 apart; programme twins without a comment (`events/programme_twins.csv`). |
| `scripts/v3_runs.py` | v3 | The pre-registered v3 tests (`docs/preregistration_v3.md`): baseline, machine-only and evidence recipes on the E10 splits, saved test scores, the hysteresis alarm (H3) and the matched-pair twin test (H1). Stamped on its own; the research server runs it after the comparisons. `--summary` gives development (1-20) and confirmation (21-50) results. |
| `scripts/thornton_compare.py` | done | Our ending classes against Thornton's 2011 MAST disruption database (IDL save file from github.com/spamela/disruption_detector): quench agreement and timing, solenoid-state agreement with Cohen's kappa, and the share of each ending group his full-performance rule keeps. |
| `results/auto_labels/per_shot.csv` | data | How each of the 11,471 labelled shots ended (columns in the README next to it); CC BY-SA 4.0 like FAIR-MAST. |
| `tests/test_paper_numbers.py` | done | Corrected p-value against the corrected interval, Holm, pAUC, the paper tables on made-up runs, and the word counts of `candidate_notes.py`. |
| `tests/test_mast_events.py` | done | Event times in real comment styles, negation traps, non-times (kV, kA), pairs and twins on made-up shots. |
| `scripts/v3_explore.py` | v3 | Exploratory, not pre-registered: two more models on the v3 splits (programmed current only, solenoid only) and twin-test breakdowns from the saved v3 scores (lost shot's kind, kept twin's ending, lead time). `--train` runs what is missing, `--summary` prints the tables. Outside every stamp; writes `v3_explore/`. |
| `tests/test_v3_explore.py` | done | Ladder inputs, pair-by-pair wins equal the pre-registered concordance, lead times, tables from saved runs, one ladder run end to end. |
| `scripts/twin_differences.py` | v3 | Exploratory, no model: for each lost shot and its two nearest same-programme kept shots, the lost-minus-twin difference of every signal against the twin-minus-twin difference (D and direction per lead time, with cluster-bootstrap ranges), and how long before the loss each signal left the band of good repeats. Writes `twin_differences/`. |
| `tests/test_twin_differences.py` | done | Triplets, the common time grid for shots with different first samples, the trailing divergence time, a planted departure is found and the other signals are not. |
| `scripts/paper2_numbers.py` | v3 | The remaining counts and exploratory descriptions for the twin-test paper from saved files: twin counts, beam-heating shares, evidence shots, alarm rules chosen, C and paired differences on exact and same-heating twins. Run after `v3_explore.py --summary`. |
| `scripts/make_release.py` | v3 | Builds the public data release on the server (not uploaded anywhere): shots, events without the comment text, named pairs, programme twins with their beam heating, triplets, a README with every column, checksums and a zip. |
| `scripts/twin_score.py` | v3 | The twin test for anyone's predictor, standalone (numpy and pandas only): a CSV of scores plus the release's `programme_twins.csv` gives C with a 95% range, on all pairs, same-heating pairs and exact-programme pairs. Copied into the data release. |
| `scripts/plot_twin_pair.py` | v3 | A picture of one twin pair: the lost shot and its twin, panel by panel (current with the programme, beam power; density and vertical position to be added), sent to Telegram. `--list` suggests pairs. |
| `scripts/event_outcomes.py` | planning | A feasibility count: operator-timed events by whether the shot went on or was lost soon after. For planning a recovery-against-loss study; not an analysis. |
| `scripts/how_early.py` | next study | `docs/preregistration_how_early.md`. Part A: the twin test at fixed times before the loss (the score at one landmark, twins that have ended left out, a common cohort across leads), for the saved v3 models, with the placebo and the chronological split; no training. Part B (`--train-b`, `--part-b`): the full and machine-side models trained with a 100 ms horizon on splits 1 to 20 and the chronological split, compared with the 30 ms models on identical pairs; writes to `how_early/h100/`. |
| `tests/test_how_early.py` | done | The score at a landmark, eligibility, cohorts, the summary from made-up saved runs; Part B changes only the label horizon, skips finished runs, and its summary. |
| `scripts/programme_signals.py` | a look before an analysis | What else was programmed: how often the reference density, the requested height, the gas valve requests and the gas given are there and not constant, by campaign, and for every twin pair how alike its two shots are in each (state, difference up to the loss and up to 100 ms before it). `--relay` starts the GitHub job, waits and collects its table; `--collect` only collects; without options it compares every twin pair from the collected table, offline; `--shots N` reads the store directly where it answers. Reads no model score. |
| `scripts/programme_fetch.py` | runs on GitHub's machine | For every shot of the shot table, the 5 ms bin means of the signals above, in one table (`DATA_DIR/programme/programme.parquet`) with a manifest. Started by `.github/workflows/fetch_programme.yml`. |
| `scripts/plan_twins.py` | exploratory, pre-registered 2026-11-13 | The twin test on plan twins: pairs whose two shots also asked for the same density, height and gas valve voltages (from `programme_signals/pairs.csv`), from the saved pair wins and the chronological split. No training. |
| `tests/test_plan_twins.py` | done | Which pairs are plan twins, the summary and the chronological lines from made-up wins. |
| `scripts/fast_magnetics.py` | next study, step 0 | `docs/preregistration_fast_signals.md`: the six magnetic signals summarised over 5 ms (`--features`, with a check that the same code at 20 ms reproduces the stored features), models C (20 + 5 ms), B (5 ms instead of 20 ms) and G (growth) on splits 1 to 20 and the chronological split (`--train`), and the fixed-lead twin test against the full model (`--summary`). |
| `tests/test_fast_magnetics.py` | done | The 20 ms reproduction, no later sample in a 5 ms window, the recipes, one run end to end, the summary from made-up runs. |
| `scripts/sxr_fetch.py` | runs on GitHub's machine | Faster signals, step 1: per shot, camera and chord, the soft X-ray signal's coverage of the plasma, noise, signal-to-noise and saturation. Started by `.github/workflows/fetch_sxr.yml` with the shot list the server sends. |
| `scripts/sxr_audit.py` | a look before an analysis | Picks 600 twin pairs, sends their shots to the GitHub job (`--relay`), collects the table and counts usable pairs by camera and campaign, at three signal-to-noise cuts, and whether missing data tells lost from kept. Looks at no model score. |
| `scripts/sxr_view.py` | runs on GitHub's machine | What the soft X-ray camera sees for a few example twin pairs (M5 and M6 only): a slow-motion video of the last 300 ms before the loss and a still picture; the server sends them to Telegram. |
| `tests/test_sxr_audit.py` | done | Shot-list encoding, chord quality, the fetch and the pair audit on made-up cameras. |
| `scripts/sxr_series.py` | runs on GitHub's machine | Soft X-ray study (`docs/preregistration_soft_xrays.md`): per shot, horizontal camera and 1 ms bin, from the raw samples with each chord's pre-plasma offset removed: level, position, width, peak and the fluctuation within the bin. Stuck and dead chords are left out; a bin needs 12 chords. Started by `.github/workflows/fetch_sxr_series.yml` (8 parts). |
| `scripts/soft_xrays.py` | faster signals, step 1 | `--all`: reads the cameras through GitHub, makes the 46 window features (only bins up to the window end), trains S = full + soft X-rays on splits 1 to 20 and the chronological split, and writes the comparison with the saved full model (primary C at 50 ms, required checks, placebo, missingness), then the exploratory checks E2 (chord-count changes), E3 (availability-only control, `--control`) and E4 (recorded share). Outside every stamp; writes `soft_xrays/`. |
| `tests/test_soft_xrays.py` | done | The 1 ms signals measure what they say and use no later sample, stuck/dead chords, window features causal and the drop, one run end to end, the summary from saved runs. |
| `scripts/drift.py` | paper 3 | Do MAST losses come at the end of a cross-shot trend? (`docs/preregistration_drift.md`). Population A (the two good repeats before a loss) against B (good repeats where no loss follows), each shot's mean saved score over the shared time; primary P_A - P_B for the full model over the v3 splits; by gap, campaign, model, raw signals, and step agreement within A. Saved scores only, no training. Writes `drift/`. Outside every stamp. |
| `tests/test_drift.py` | done | Population B's rule, the shared-time statistic, the split and pooled comparison, signal shares loading each shot once, the summary. |
| `scripts/drift_oof.py` | paper 3, part 2 | `docs/preregistration_drift_oof.md`: out-of-fold scores so every pair counts in every repetition. 5 folds keeping linked shots together x 10 repetitions x 3 models (full model first, its summary sent as soon as its 50 runs are done); two-level bootstrap (repetition, then groups of linked pairs); key secondary on heating-matched pairs. Reads `drift/pairs.csv`; writes `drift_oof/` only. Outside every stamp. |
| `tests/test_drift_oof.py` | done | Folds keep linked shots together and balance, 60/20/20 splits, the two-level bootstrap, the heating match, one run end to end, the summary from saved runs. |
| `scripts/sampling_audit.py` | audit of a public dataset | `docs/preregistration_sampling_audit.md`: does the public C-Mod / DIII-D / EAST dataset of Zhu et al. (Dataverse doi:10.7910/DVN/XIOHW1) carry its outcome in its sampling? No model: per shot, the slice spacing before a 40 ms cut (primary), the change rate after forward-fill to 5 ms, the whole-record spacing; shot-level AUC with a bootstrap range. Reads the `.mat` files from a local folder (not redistributed). Writes `sampling_audit/`. Outside every stamp. |
| `tests/test_sampling_audit.py` | done | Spacing and the cut, change rate after forward-fill, AUC with ties, the summary on made-up records. |
| `scripts/sampling_audit_2.py` | audit of a public dataset, part 2 | `docs/preregistration_sampling_audit_2.md`: observation flags with no value read (C1), a fixed early window (C2), the cut diagnostic on a common cohort (C3), last slice against disruption time (C4), shot-number bins (C5). No model. Writes `sampling_audit/part2.txt`. Outside every stamp. |
| `tests/test_sampling_audit_2.py` | done | Flags read no values, the early window, the summary on made-up records. |
| `scripts/timing_model.py` | audit of a public dataset, part 3 | `docs/preregistration_timing_model.md`: a timing-only predictor (occupancy, median gap, max gap; no plasma value) on EAST's official train/validation/test lists, logistic regression tuned on validation, test evaluated once; DIII-D and C-Mod on a seeded split (secondary). Writes `sampling_audit/timing_model.txt`. Outside every stamp. |
| `tests/test_timing_model.py` | done | Max gap, timestamp-only features, the seeded split, separation on dense records and chance on identical schedules. |
| `scripts/harmonisation.py` | audit of a public dataset, part 4 | `docs/preregistration_harmonisation.md`: values-only boosting (36 features) on published slices, a 5 ms forward-fill and a class-independent sparse grid with a maximum age; residual timing check on the harmonised grid first; primary the EAST test-AUC drop from forward-fill to harmonised. Test once. Writes `sampling_audit/harmonisation.txt`. Outside every stamp. |
| `tests/test_harmonisation.py` | done | Grid points take the latest slice and respect the maximum age, value-only features, the analysis on a schedule-only difference. |
| `scripts/sampling_audit_check.py` | accounting before the authors | Exploratory diagnostics: file hashes and environment, shot counts and duplicates, the EAST split's inclusion flow and disjointness, the disruption-time convention in full, class counts per shot-number bin, and a diagnosis of the reversed DIII-D residual-timing fit. Writes `sampling_audit/check.txt`. |
| `tests/test_sampling_audit_check.py` | done | The check runs on made-up files laid out like the release. |
| `scripts/public_pipeline_audit.py` | audit of a released pipeline | `docs/preregistration_public_pipeline_audit.md`: the preprocessed file that the released CCNN repository's default data module downloads, opened with a restricted unpickler (numpy and containers only); change occupancy in the last 20 rows before its 8-row end cut, the whole record, and after the repository's `resample_array`. No model. `--download` fetches the file named in that code. |
| `tests/test_public_pipeline_audit.py` | done | The unpickler refuses code, both layouts, counter exclusion, occupancy, resample_array, the summary. |
| `scripts/efit_times_fetch.py` | runs on GitHub's machine | The EFIT slice times (the `equilibrium` group's `time`) of the shots the server names, for the timing self-audit. Started by `.github/workflows/fetch_efit_times.yml` (4 parts). |
| `scripts/mast_timing_audit.py` | self-audit | `docs/preregistration_mast_timing_audit.md`: do MAST's observation times tell a lost shot from its twin? EFIT slice count, age and gap, summary-grid count and gap, at the same programme time in both shots (fixed leads); timing concordance with a clustered range; unpaired AUC; flat-top EFIT gaps. `--relay` reads the times through GitHub. No model. Writes `mast_timing_audit/`. Outside every stamp. |
| `tests/test_mast_timing_audit.py` | done | Measures, the denser direction, fixed-lead eligibility, the clustered range and readings, the fetch counting. |
| `scripts/mast_source_audit.py` | self-audit at source level | `docs/preregistration_mast_source_times.md`: FAIR-MAST level-1 `efm` attempted and converged reconstruction times (read on GitHub, `efit_times_fetch.py --level1`), lost shot against twin at the same programme time; converged count, age, gap, unconverged attempts; two-sided readings. No model. |
| `tests/test_mast_source_audit.py` | done | Level-1 times with a converged flag, the source measures, the paired comparison and two-sided readings. |
| `scripts/no_efit.py` | robustness of paper 2 | `docs/preregistration_no_efit.md`: the full model without any EFIT-derived input (q95, li, beta_N, elongation, axis height, Greenwald fraction), trained like the v3 baseline on splits 1 to 20 and the chronological split; primary C(30 ms) of it minus the machine-side model, fixed-lead twin test. Writes `no_efit/`; never writes into v3/. |
| `tests/test_no_efit.py` | done | No EFIT-derived input remains, the rest is kept, one run end to end. |
| `scripts/no_lm.py` | robustness of paper 2 | `docs/preregistration_no_lm.md`: the full model without any locked-mode input (the saddle-coil sign fault of the September 2026 files from shot 24782), splits 1 to 20 and the chronological split; primary C(10 ms) of it minus the machine-side model; split by shot range. Writes `no_lm/`. |
| `tests/test_no_lm.py` | done | No lm-derived input remains, the rest is kept. |
| `scripts/saddle_fetch.py` | GitHub side | `docs/preregistration_saddle_correction.md` step 1: per shot, lm_n1 as `src/extras.py` computes it and with saddle channels M02, M08, M012 sign-corrected for shots 24782 to 30473; per channel r against the median of the others; Mirnov channel selected; ingestion attributes; summary signals of the frozen sample. Run by `.github/workflows/fetch_saddle.yml`. |
| `scripts/saddle_correction.py` | correction of paper 2's full model | Frozen sample, relay, validation V and the fixed-reference diagnostic A2, execution gates (amendment 1: cache and rebuild reproduced, polarity, fit conditioning, fixed comparison; amendment 2: G1a/G2a with a narrow structural-absence branch, G5 pair manifest before training; training refuses otherwise), provenance P2, P3, P5, the channel mapping table, the corrected lm window features (kept apart, swapped in at load time), the corrected full model A_c on splits 1 to 20 and the chronological split, primary C(10 ms) of A_c minus machine-side. Writes `saddle_correction/`. |
| `scripts/paper2_corrected.py` | twin paper revision | The paper's 50-split statistics (registered and same-time C, matched subsets, placebo, lead curve, last window, recorded vs candidate, registered tests on splits 21-50, differences on identical pairs) with A_c next to A, by v3_explore's own functions; saved runs only, writes nothing in v3/ or v3_explore/. |
| `tests/test_paper2_corrected.py` | done | Registered tests and pooled differences on synthetic pairs. |
| `scripts/twin_differences_corrected.py` | twin paper revision | The model-free twin differences for the locked-mode signal, original and with the documented saddle-sign correction, on the saved triplets; checks the original against the saved leads.csv. |
| `scripts/export_scores.py` | twin paper, public reproduction | Packages the held-out window scores of the twin-pair and placebo discharges for every model and split, the pair-level results, the twin list, a README and a manifest with SHA-256, as a zip for Zenodo. |
| `scripts/endpoint_audit.py` | audit toolkit, module 1 | `docs/preregistration_endpoint.md`: for a frozen predictor and the same twin pairs, the case at t_q - h and the twin either at the same programme time (P) or at its own end minus h (E); Delta = C_E - C_P over splits and pooled, by model, lead and twin ending. Saved runs only. Writes `endpoint/`. |
| `scripts/endpoint_diagnostic.py` | audit toolkit, module 1 follow-up | Follow-up diagnostic 1 (written after the first result): common cohort at 10 and 100 ms, selected-window timing, order transitions, phase of each point from the requested programme only (90% rule), ties. Descriptive. |
| `tests/test_endpoint_audit.py` | done | The two arms, the smooth-end rule, the summary and reading. |
| `scripts/endpoint_zhu.py` | audit toolkit, module 2 | `docs/preregistration_endpoint_zhu.md`: in the public Zhu et al. files, a frozen values-only model (36 R0 features), each test case at its own decision point, each control at its own end (E) or at the case's elapsed time since its first retained slice (M); matched concordance, Delta = C_E - C_M with a bootstrap over cases and controls; EAST primary. Writes `sampling_audit/endpoint_zhu.txt`. |
| `tests/test_endpoint_zhu.py` | done | Window and eligibility, win matrix and concordance, bootstrap and reading, an end-to-end run on a synthetic file. |
| `scripts/endpoint_zhu_sensitivity.py` | audit toolkit, module 2, post-result | Amendment 1 (after the result): EAST partition and timestamp checks, empty-case share of the bootstrap, S1 common 300 ms history (no refit), S2 mixed-landmark training (one refit per machine, seed 20261121). Writes `sampling_audit/endpoint_zhu_sensitivity.txt`. |
| `tests/test_endpoint_zhu_sensitivity.py` | done | Vectorised eligibility, reproducible eligible mixed landmarks, partition check, end-to-end run. |
| `scripts/planted_leaks.py` | audit toolkit, validation | `docs/preregistration_planted_leaks.md`: synthetic records with one planted shortcut each (sampling L_T, duration L_D, end-of-record L_E, clean L0); checks T (timing-only AUC), D (elapsed-time AUC), E (endpoint module 2); 20 replicates per family. No data needed. Writes `toolkit/`. |
| `tests/test_planted_leaks.py` | done | The generator plants what it says; timing features. |
| `scripts/audit.py` | audit toolkit, one command | Any long table (shot, time, signals; `disrupted` or `--all-disrupt`). Mixed mode: T timing ceiling, D clock ceiling, E endpoint dependence with the smallest detectable difference. All-disruptive mode (small tokamaks where every shot disrupts): windows near the disruption vs earlier, clock-only and sampling-only AUC, and the clock-matched concordance of a values model (negatives of other shots at the same elapsed time). `--demo` runs on synthetic data. Prints summary numbers only. All-disruptive mode not yet validated on planted leaks. |
| `docs/TOOLKIT.md` | audit toolkit, user guide | Input format, both modes, how to read each number, power, every validation with its outcome (failures included). |
| `scripts/landmark_zhu.py` | landmark module, real data | `docs/preregistration_landmark_zhu.md`: within the disrupted records of the public Zhu files, Brier gain of the signals over clock + recording schedule for next-100 ms risk (EAST primary), plus schedule over clock and signals over clock. Writes `sampling_audit/landmark_zhu.txt`; Telegram in parts. |
| `tests/test_landmark_zhu.py` | done | Disruption time from time_until_disrupt; end-to-end on a synthetic file. |
| `scripts/schedule_vs_lead.py` | landmark module, diagnostic | Diagnostic 1 of `docs/preregistration_landmark_zhu.md`: gap between stored slices by time before the disruption (disrupted) or record end (non-disrupted), per-record bands, cohort flow, one worked EAST record. No model. |
| `tests/test_schedule_vs_lead.py` | done | End-to-end on a synthetic file. |
| `scripts/anchor_check.py` | landmark module, diagnostic | Diagnostic 2: within-record spread of time + time_until_disrupt and T minus the last slice, record by record. No model. |
| `scripts/between_class_extras.py` | timing audit, checks | Per-bin minimum, like-for-like S1/C2 cohort, S1 with quantised spacing, population counts; `--synthetic` runs S1/C1/C2 on the planted-leak families. No model. |
| `scripts/landmark_mast.py` | landmark comparison, MAST | `docs/preregistration_landmark_mast.md`: among lost discharges, Brier gain of all corrected inputs over machine-side inputs for a current quench 10-100 ms ahead; 20 random splits (corrected range) and the chronological split. Writes `landmark_mast/`. |
| `tests/test_landmark_mast.py` | done | Labels, too-late exclusion, a planted signal gives a positive gain, summary. |
| `scripts/landmark_mast_rolling.py` | landmark comparison, MAST, amendment 1 | Rolling origin by campaign (M, F, F without saddle columns; early stopping on the last training campaign), descriptive calibration and label/campaign breakdowns of the chronological split, random splits grouped by repeat-programme cluster. |
| `scripts/landmark_mast_checks.py` | landmark comparison, MAST, amendment 2 | From saved rolling/chronological predictions: F_ns minus F, Murphy Brier decomposition, recorded/candidate strata with intervals; label table of quench timing against the programmed ramp-down onset. |
| `scripts/landmark_mast_recal.py` | landmark comparison, MAST, amendment 3 | Recalibration test: F over M after a two-parameter logistic map fitted on the stopping block (A) or on the first 20% of the test campaign (B, evaluated on the rest). |
| `scripts/landmark_mast_horizon.py` | information horizon, MAST | `docs/preregistration_information_horizon.md`: Brier gain over machine-side inputs of each diagnostic group (magnetics, density, radiation, heating, equilibrium, current) and of all inputs, per lead band (10-50, 50-100, 100-200, 200-400 ms), grouped random splits, seeds 1-3. |
| `examples/example_mixed.csv`, `examples/example_all_disruptive.csv` | audit toolkit | Small synthetic input tables showing the expected format (the second has a `prog_*` column). |
| `tests/test_audit.py` | done | Window labels, no float noise in constant timing features, matched concordance by hand, mixed mode end to end, the demo flags the clock. |
| `scripts/planted_leaks_all.py` | audit toolkit, validation | `docs/preregistration_planted_leaks_all.md`: the first all-disruptive mode (sampling and clock-matched flags) on four synthetic families. Result 7/8, FAILED on A_W. |
| `tests/test_planted_leaks_all.py` | done | The four families' generators. |
| `scripts/planted_leaks_landmark.py` | audit toolkit, validation | `docs/preregistration_landmark_mode.md`: the landmark primary (Brier gain of values over an elapsed-time baseline) on constant- and time-varying-hazard shots, each with and without a drift from the same draws. |
| `tests/test_planted_leaks_landmark.py` | done | Paired draws, hazard shapes, landmark labels, cluster bootstrap. |
| `scripts/schedule_injection.py` | technical note: how much a schedule alone inflates | `docs/preregistration_schedule_injection.md`: C-Mod's own uniformly sampled measurements under two schedules that keep the same values (every tenth slice; plus an EAST-like dense last 300 ms in disrupted shots); values-only boosting on R0/R1/R2 and a time-aware variant; primary AUC(I) minus AUC(U) on the same test shots. Writes `sampling_audit/schedule_injection.txt`. |
| `scripts/grid_tolerance_check.py` | diagnostic for the technical note | R2 grid ages on EAST, DIII-D, C-Mod with the harmonisation study's 1e-9 s tolerance and with 1e-6 s (above the stored time precision): points that change, median ages by class, AUC of the mean age. No model. |
| `scripts/schedule_injection_check.py` | diagnostic, after the result | Eligibility, U nested in I, cadence, the window count, and whether R2's inputs are identical under U and I (and, where not, whether the slice behind a grid point is fresher under I). No model. |
| `tests/test_schedule_injection.py` | done | Thinning keeps original rows and the last slice, 50 ms spacing, injection only in disrupted shots; end to end on synthetic data; the reading. |
| `scripts/saddle_ledger.py` | accounting for paper 2's correction | From saved outputs only, after the result: how the changed lm values are counted (and that has_lm did not change), the denominators (rows, unique pairs, unique lost shots, the 17,094 manifest), and the labelled post-hoc paired chronological contrast A_c minus L. Writes `saddle_correction/ledger.txt`. |
| `tests/test_saddle_correction.py` | done | lm_raw equals `src/extras.py` exactly; signs only for the listed channels in range; the correction restores the true amplitude; V1/V2/V3 and the shot minimum; A2; conditioning; rebuild tolerance; training refuses without gates; the sample rule; the column swap. |
| `scripts/mast_value_repetition.py` | self-audit, exploratory | `docs/preregistration_mast_value_repetition.md`: exact adjacent repeats of the six EFIT variables on the published 5 ms grid, lost shot against twin at the same programme time (a trace, not a recovery, of sparser source reconstructions). Reads the collected EFIT times and cached extras. No model. |
| `tests/test_mast_value_repetition.py` | done | Slice values read from the held grid, exact repetition with NaN left out, the paired comparison. |
| `tests/test_programme_signals.py` | done | Reading a group (a row per valve is summed), the sample, a pair's state and difference, the summary, stopping when the store does not answer, the table for the server and reading it back, collecting it from GitHub with made-up replies. |
| `tests/test_v3_runs.py` | done | The hysteresis alarm reduces to the v2 rule, evidence relabelling touches only training windows, twin concordance, the H1-H3 statistics, the queue order, one baseline and one evidence run end to end. |
| `tests/test_mast_label_model.py`, `tests/test_twin_check.py` | done | The latent-class model recovers known source accuracies; silence is not evidence; twins with the same and a different programme. |
| `tests/test_label_statistics.py` | done | Wilson interval, AUC with ties, label shares and ratio test on a made-up table, sampling weight, evidence measures on a synthetic quench vs ramp-down, the group comparison. |
| `tests/test_repeat_runs.py` | done | Idle queue order, lanes from cores and free memory, exact peak memory of a child, half-written results, the corrected interval, comparison summary and wording, a comparison without a change reproduces E10, the comparison stamp is separate. |
| `tests/__init__.py` | done | Empty. Makes `tests` a package so `from src import ...` works. |

## Where things are written
`src/config.py` reads the private `.env` (git-ignored) at import. `MAST_HOME` there decides where data, results, models and logs go (`DATA_DIR`, `RESULTS_DIR`, `MODELS_DIR`, `LOGS_DIR`). Unset, it is the current folder, as before.

## src/data.py in detail
- `load_shot_table(use_cache=True)` -> DataFrame, one row per shot. Reads `data/shot_table.parquet` if present, otherwise downloads it from mastapp.site, or if that fails from the identical copy in the S3 bucket (`SHOT_TABLE_MIRROR_URL`), and saves it. Raises an error naming both failures if neither answers.
- `load_shot(shot_id, use_cache=True, retries, backoff)` -> DataFrame with columns `time, ip, power_radiated, neutron_rates_total, power_nbi` (float64). Missing signals are NaN columns. Reads `data/raw/{shot_id}.parquet` if present, otherwise streams the zarr `summary` group, retries on errors (but not when the shot does not exist), and saves the result. Raises if the group is empty, has no time, or has none of the four signals. An empty group is retried, because zarr 3 returns one when the connection fails.
- `check_connection(shot_id=REFERENCE_SHOT, attempts=1)` -> (ok, message). Reads one shot straight from the server with no cache; big runs pass more attempts so one timeout does not kill them.
- `check_shot_table()` -> (ok, message). The shot table is cached or can be downloaded now.
- `open_group(shot_id, group)` -> xarray Dataset of any group (pulse_schedule, pf_active, magnetics, ...), not cached.
- `download_shots(ids, workers, retries, backoff)` -> dict with lists `cached`, `downloaded`, `failed`. Skips shots already on disk, downloads the rest in parallel with a progress bar, and appends failures (shot_id, reason) to `data/skipped.csv`.
- `log_skipped(rows)` appends (shot_id, reason) rows to `data/skipped.csv`; `dataset.py` uses it too.
- Private helpers: `_open_summary` (the only function that touches the network for signals, so tests replace it), `_summary_to_frame`, `_fetch_shot`, `_cache_path`.

## src/labels.py in detail
- `note_label(comment)` -> bool. True if the operator comment contains "disrupt" and no negation ("no disrupt", "not disrupt", "non-disrupt", "didn't disrupt"). NaN or None gives False.
- `parse_note_time(comment)` -> seconds or NaN. Finds the first "at <number> [ms|s]" after the word "disrupt". A number without a unit counts as seconds below 1.5 and ms from 10 up.
- `median_filter(x, size=3)` -> array. Running median that keeps the same length.
- `detect_disruption(time, ip, min_frac_of_peak=None)` -> dict with `status` ("disrupted", "clean" or "unknown"), `detected`, `t_disrupt` (s), `quench_rate` (A/s), `peak_ip` (A). Steps: take |ip|, smooth, give up if the peak is under `MIN_PEAK_IP`, find the earliest sample (above `CQ_MIN_FRAC_OF_PEAK` of the peak) that loses `CQ_DROP_FRAC` of its value within `CQ_MAX_MS`, move to the start of that fall, and use a nearby Ip spike as the time if there is one.
- `final_label(note_flag, signal_flag, source=None)` -> bool. Applies `config.LABEL_SOURCE` ("signal", "note" or "both"; currently "both").
- `shot_label(time, ip, comment, source=None)` -> dict with `status`, `disrupted`, `t_disrupt`, `note`, `signal_status`, `t_quench` (detector time whatever the label). The one function later phases should call to label a shot. `unknown` shots are to be skipped.

## scripts/label_report.py in detail
- `choose_shots(table, n, seed, pool_ids)` -> sorted list of ids: every note-disrupted shot in the pool (at most n/2), filled up to n with random note-clean shots.
- `fall_time_ms(time, ip)` -> ms for |Ip| to go from 90% to 10% of peak on the final fall.
- `label_one(shot_id, table_row)` -> one row with both labels and trace measurements.
- `plot_cases(cases, path, title, show_fall)` draws |Ip| with the signal time (red) and note time (blue).
- `sensitivity(df)` re-runs the detector for several `CQ_MIN_FRAC_OF_PEAK` values. `final_counts` counts disrupted shots under each `LABEL_SOURCE`. `md_table` formats tables. `build_report` writes the markdown from the numbers.
- Run: `python scripts/label_report.py --n 400` (whole table as pool), `--pool-file ids.json` to sample from a list, or `--ids-file results/label_report/sample_ids.json` to reuse the exact shots behind the committed report.

## Where to look for results
`results/SUMMARY.md` and `results/E0` ... `results/E7` once `run_all.py` has run (each has `metrics.json`, `config.json`, plots). `results/features/summary.md` and `shot_11860.png` (Phase 3). `results/label_report/report.md`, `per_shot.csv`, `review_list.csv`, three `disagreements_*.png`, `rampdowns.png`, `sample_ids.json`.

## src/features.py in detail
Read it top to bottom; each function uses only the ones above it.
- `SIGNALS` maps feature prefixes to shot columns: `ip_abs` (|ip|), `prad`, `neutrons`, `pnbi`. `STATS` = mean, std, last, slope, delta.
- `EXTRA_SIGNALS` (lm, mirnov, sol) and `V2_SIGNALS` (Mirnov bands, ne, fgw, q95, li, betan, kappa, zmag, ref); `GROUPS` (density, efit, mirnov_bands) for leave-one-group-out; `REL_SIGNALS` (change against the shot's own earlier median) and `LONG_SIGNALS` (100 ms trend).
- `prepare_signals(shot_df)` -> DataFrame with `time` and every signal (ip made absolute; missing ones NaN); `greenwald_fraction(ne, ip, a)` builds fgw sample by sample.
- `find_t_start(sig)` -> first time |Ip| >= IP_ON, or NaN (never, or already on at the first sample).
- `find_t_plasma_off(sig, t_start)` -> first time the plasma has ended (|Ip| < IP_ON, from t_start + WINDOW_MS on, after reaching MIN_PEAK_IP), or +inf.
- `window_features(sig, t_end, t_start)` -> dict of every feature from samples in (t_end - WINDOW_MS, t_end], the shot's own history before it and the last LONG_WINDOW_MS. This is the function the causality tests target. `slope` (closed-form least squares) and `relative_change` are its helpers.
- `window_ends(sig, t_start, t_stop)` -> array of window end times (real sample times, every STRIDE_MS, before t_stop and before the plasma ends).
- `shot_windows(shot_df, t_stop=inf)` -> one row per window: `t_end`, `t_start`, then the features. Pass `t_stop = t_disrupt` for disrupted shots.
- `feature_names()` -> the 30 v1 columns (`extended=True`: + 19 magnetics); `v2_names()` -> every feature; `machine_names()` -> solenoid, programmed current and time only (E14). `FEATURE_SETS` / `model_features(name)` pick one (default `config.FEATURE_SET`).
- `DERIVED_INPUTS`, `uses_signal`, `features_without(signal)` and `features_without_group(group)` -> feature list minus everything built from one signal or group (E5, comparisons).

## src/dataset.py in detail
- `candidate_ids(table, n_clean)` -> every note-disrupted shot plus a random pool of note-clean shots, worth downloading.
- `label_shot(shot_id, comment, campaign)` -> one row with `status_/t_disrupt_` for each of "both", "signal", "note", plus `t_quench`, and `status`, `disrupted`, `t_disrupt` for the configured source.
- `label_shots(ids, table)` -> those rows for many shots; `unknown` shots are logged to `skipped.csv` and left out.
- `select_shots(shots, n_disrupted, n_clean)` -> seeded sample (None = take all).
- `add_endings(shots)` -> adds `termination`, `ref_frac`, `sol_ratio`, `candidate` (un-noted flat-top drop), `clear` (noted disruption the detector sees, or no quench) and the 'physics' label source (`status_physics`, `t_disrupt_physics`). Needs the cached extras.
- `stop_time(row)` -> when that shot's windows end. With `STOP_AT_QUENCH`, at the detector's quench for every shot.
- `build_windows(shots)` -> all windows of all shots, features as float32 (`compact`); window-less shots are logged.
- `window_labels(t_end, t_disrupt, horizon_ms)` -> 1 inside the horizon, else 0 (the SPEC 8.3 rule for one shot).
- `labelled_windows(windows, shots, source, horizon_ms)` -> windows with `label`, `disrupted`, `t_disrupt`, `near_quench` for one label source and horizon, plus the shot's `termination`, `candidate`, `clear`, `note`; windows at or after `t_disrupt` dropped.
- `random_split(shots)` / `temporal_split(shots)` -> shot_id -> split name. Whole shots only, stratified by label.

## src/alarms.py in detail
- `first_alarm(scores, times, threshold, k)` -> time of the first window that is the k-th in a row at or above the threshold, or NaN. The plain version to read first.
- `alarm_level(scores, k)` -> smallest of the last k scores at each window. The rule fires exactly when this reaches the threshold.
- `alarm_times(scores, times, thresholds, k)` -> first-alarm time for many thresholds at once (used for curves); tested against `first_alarm`.

## src/models.py in detail
- `PhysicsBaseline(slope_quantile, ratio_quantile)` -> B0. `fit` sets the two thresholds from training clean windows; `predict_proba` gives 1 when |Ip| falls faster than the slope threshold or Prad/Pnbi is above the ratio threshold.
- `make_model(name, params)` -> unfitted "baseline", "logreg" (imputer + scaler + LR), "forest" (imputer + RF) or "hgb".
- `GRIDS`, `grid(name)` -> at most 12 parameter combinations per model. `scores(model, X)` -> P(disruption coming) per window.

## src/evaluate.py in detail
- `shot_alarm_table(windows, scores)` -> one row per shot and a shots x thresholds array of alarm times.
- `outcomes(shots, t_alarm)` -> caught / tardy / missed / false_alarm / quiet per shot, and warning times in ms.
- `shot_metrics(result, warning_ms)` -> rates and warning-time median and quartiles.
- `tradeoff_curve(shots, alarm_matrix)` -> metrics at every threshold. `choose_threshold(curve)` -> lowest threshold with <= 5% false alarms. `meets_limit(rate)`.
- `bootstrap_ci(result, warning_ms)` -> 95% intervals, resampling disrupted and clean shots separately.
- `window_metrics(y, scores, threshold)` -> precision, recall, F1, PR-AUC.
- `false_alarms_by_ending(shot_ids, result, quench_ids)` -> false alarms on clean shots that ended in an unnoted current quench vs the rest. Tests whether false alarms sit on shots whose 'clean' label may be wrong.
- Plots: `plot_tradeoff`, `plot_warning_hist`, `plot_importance`, `plot_example`.

## src/experiment.py in detail
- `tune(name, train, val, columns)` -> best grid combination by validation catch rate at the chosen threshold.
- `test_once(best, test, columns, out_dir)` -> test metrics with CIs, writes the trade-off, warning-time and example plots.
- `usable(columns, train)` drops columns with no value in the training windows. `judged(frame, judge)` keeps all shots or only the clear endings.
- `run_model(..., judge, drop_candidates)` -> tune, optionally test, permutation importance, `metrics.json`, `config.json`. The validation part also records the shot counts, the share of positive windows (what random guessing scores in PR-AUC) and, on all shots, `alarms_by_ending` (`ending_alarms`).
- `RECIPES` and `sweep_settings(knob, value)` -> a dict (horizon, source, columns, judge, drop_candidates) for one sweep or comparison value.
- `run(exp, split, model)` -> one experiment id. E0-E3 one model each; E4 horizon sweep, E5 signal ablation, E7 label source (incl. physics), E13 feature sets, E14 machine-only vs all signals on current-only and our labels, E15 the three ways to treat candidates (all on validation only, via `sweep`); E6 baseline and best model on the temporal split.

## src/notify.py in detail
- `send(text)` and `send_file(path, caption)` post to Telegram using `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` from the environment or `.env`. They never raise, so a network hiccup cannot kill a training run. `log(text)` keeps a message off Telegram; every message, sent or not, is appended to `LOGS_DIR/messages.log`.

## src/resume.py in detail
- `science_files()` -> every file whose change can change a number: `src/*.py` except the server, Telegram, GitHub, watcher and message files (`NOT_SCIENCE`), plus `scripts/build_dataset.py`.
- `stamp(data_files, extra)` -> 16-character fingerprint of the science code, the science settings (`science_settings`, config values minus server/path settings), the data files and any extra text. Same stamp means same inputs, so the result would be the same (everything is seeded).
- The code part is taken once when the program starts (`CODE_AT_START`), from the code it actually loaded, so a file edited during a run cannot lend its fingerprint to results made by the old code.
- `save(folder, stamp, outcome)` writes `stamp.json` last and atomically; `load(folder, stamp)` returns the saved outcome only if the stamp matches. `clean_json` turns NaN into None so the file is valid JSON.
- Where it is used: `build_dataset.build` skips rebuilding windows if `build_stamp` (selected shots' files, their labels, scale) matches; `run_all.run_or_reuse` skips an experiment whose stamp (science code + processed dataset) matches; the research server keeps the E10 seed sweep unless that stamp changed (`keep_or_restart_seeds`). `scripts/repeat_runs.py` stamps its results on its own (that stamp plus its own file and `config.COMPARISONS`), so editing it reruns only the comparisons.
- Why so strict: a reused number must come from exactly the code that is in the repo now (CONTRIBUTING.md: never a stale or made-up result). Even a comment change in a science file reruns once; changes to the server, messages or docs never do.

## src/explain.py in detail
- `describe(exp, outcome)` -> the message for any experiment; it dispatches to `model_text` (E0-E3), `sweep_text` (E4, E5, E7, E11, E12, E13), `temporal_text` (E6), `conformal_text` (E8), `pu_text` (E9), `seed_text` (E10).
- `of(rate, n)` -> '3 of 34 (8.8%)'. `chance_text` compares the catch rate with an alarm that fires at random as often. `ending_text` says where the false alarms fell.
- Every sentence is computed from the numbers; conditional wording ("real skill", "campaign drift", "lean towards the unnoted drops") only appears when the numbers support it.

## src/status_card.py in detail
- `collect(state)` -> the numbers on the picture, all read from disk: dataset counts (`dataset_info`, from the build's `stamp.json`), experiments finished with the current code (`experiments_done`), repeat runs done, shots labelled automatically (`auto_labels`), `skill()` (average catch and false-alarm rate over the E10 seeds and a verdict against a random alarm, from the corrected 95% range in `src/stats.py`), `signal_usefulness()` (from E5).
- Repeat-run numbers are shown only if they were made with the current code and data (`seeds_still_valid`); before any repeat run, the single E3 test is shown, labelled as one test only (`one_test`).
- `comparison_effects()` -> the repeat-run comparisons with a corrected range, read from `E10/comparisons/summary.csv` (short names in `CARD_WORDS`); `draw_effects` draws them (bar = average change in disruptions caught, line = 95% range, coloured only when clear) in place of the single-split E5 bars once they exist.
- `needs(info)` -> the to-do list (more shots, repeat runs, your labels, `config.NEXT_STEP`). `draw(info, path)` -> the PNG. `send(caption, state)` draws it and sends it.
- Why a picture: the owner reads on a phone; one picture replaces dozens of messages. Every number on it comes from a file that code wrote.

## src/conformal.py in detail
- `shot_alarm_levels(windows, scores)` -> per shot, the highest threshold at which it would still alarm.
- `conformal_threshold(clean_levels, alpha)` -> threshold so a new clean shot alarms with probability <= alpha (if shots are exchangeable). Uses the ceil((n+1)(1-alpha))-th smallest calibration level; +inf if there are too few shots.
- `min_calibration_shots(alpha)` -> how many clean calibration shots that needs (19 for 5%, 99 for 1%).

## src/pu.py in detail
- `fit_pu(params, train, holdout, columns)` -> (model, c, weights). Elkan & Noto: g learns "labelled positive vs rest", c = mean g on held-out positives, each unlabelled window is used as positive with weight w = (1-c)/c * g/(1-g) and as negative with weight 1-w. g for the weights is out-of-fold (grouped by shot).
- `label_frequency`, `unlabelled_weights` are the two formulas on their own, so they can be tested.

## E8 and E9 in src/experiment.py
- `seed_summary()` (E10) -> mean and spread over every seed so far, plus the false alarms by shot ending added up over all seeds (`add_endings`), the strongest test of whether false alarms sit on unnoted current drops.
- `run_conformal` (E8): tune on half the validation shots, calibrate on the other half's clean shots, report test false-alarm and catch rate for each alpha, next to the usual tuned threshold.
- `run_pu` (E9): standard vs PU model with identical settings, on all test shots and on the unambiguous ones (`unambiguous()`: disrupted shots plus shots with no quench at all). Also reports c and the mean weight of unnoted-quench windows, i.e. how disruption-like the model thinks they are.
- `premature_rate` (in `evaluate.shot_metrics`): share of disrupted shots caught more than `PREMATURE_WARNING_MS` early.

## The research server in detail
- `src/server.py`: `new_state`, `read_state`, `write_state` (the state file in `LOGS_DIR`), `parse_command('/predict 11860')`, `next_job(state, head, now, processed_ready)` -> 'pipeline' for every new commit (a failed one is retried after `PIPELINE_RETRY_HOURS`), else 'idle' while repeat runs are left, else None. `status_text`, `HELP`. `snapshot_results(results_dir, history_dir, label)` copies every result to `HISTORY_DIR` (`MAST_HOME/results_history`) unless the disk would keep less than `HISTORY_SPARE` x its size free.
- Idle work (`server.idle_jobs(state, limit)`): the E10 seeds 1..`SEED_SWEEP_MAX`, then every comparison in `config.COMPARISONS` seed by seed; each round takes jobs of one kind so they finish together. `server.lanes(cores, peak_mb, free_mb)`: one job per CPU core while each fits in free memory with `MEMORY_SPARE` to spare (one at a time until a job has been measured). `server.reap(proc)` gets a finished child's exit code and its exact peak memory from the kernel (`os.wait4`); `server.job_env(threads)` limits a job's threads (OpenMP, BLAS, joblib). Gradient boosting gives bit-identical results with 1 or 2 threads.
- Restarts: the server remembers the pids of the jobs it started (`job_pids`); a new server stops jobs left over from a killed one (`stop_leftover_jobs`, checked with `server.is_our_job` so an unrelated process is never touched). Finished experiments are reused, so only the unfinished part runs again. An idle run counts as done once tried; one that did not save complete JSON (`server.result_saved`) has its folder removed so no summary reads half a run.
- `scripts/research_server.py`: `main` loops forever: pull code every `UPDATE_CHECK_MINUTES` (and restart itself on new code), heartbeat, pick the next job, wait out network outages (`wait_for_network`), run jobs as child processes (`run_job`, or `run_jobs` side by side) while still answering commands (`poll_commands` -> `handle_command`). `run_idle` runs one round of idle work, `record_idle` and `report_idle` book it and log the running summary (a status picture every 10 seeds). `keep_results` copies every result to `results_history/` before a full run whose science stamp differs from the one the results were made with (`state['results_stamp']`), and refuses the run if it cannot; `keep_or_restart_seeds` archives the repeat runs when the science stamp changes, and only the comparisons when `repeat_runs.stamp()` changes. A lock file stops a second copy.
- Commands come only from `TELEGRAM_CHAT_ID`, and each maps to a fixed action; nothing typed in the chat is run as a shell command.
- Data access (`server.access_mode`): 'direct' (STFC and shot table answer), 'direct-report' (STFC answers, no shot table), 'relay' (STFC blocks this server and `GITHUB_TOKEN` is set), or wait. `server.pipeline_args` turns that into `run_all.py` options (`--offline`, `--from-report`). `relay_needed` fetches again only for a new scale or after `/fetch`.

## The GitHub data relay in detail
- `scripts/relay_fetch.py` runs on GitHub's machine: `choose_shots(scale)` -> (ids, 'live' or 'report'); `--part k --parts n` keeps every n-th shot; downloads them and their extras; writes `data/manifest.json` (scale, table source, part, `full_n_clean`, `extras_columns`, counts, commit, time). The workflow runs `config.RELAY_PARTS` such jobs side by side.
- `src/relay.py` runs on the server: `trigger(scale)` -> request time; `find_run(requested_at)` / `pick_run(runs, requested_at)` -> the run that request started (GitHub gives no id back); `run_status(run_id)`; `download(run_id)` -> every part's artifact (`is_part`) unpacked and the manifests merged (`merge_manifests`); `server.relay_needed` asks for a new fetch when the manifest's shot selection or extras columns differ from the code's; `unpack(zip, data_dir)` refuses entries that would land outside `data_dir`. `check(response)` turns a failed GitHub call into a plain error with GitHub's message and, for 401/403, what to change on the token. The token is read from the environment at call time and is never part of `config` (so never in results).
- `build_dataset.build(..., offline=True)` and `run_all.py --offline` use only shots already on disk (`data.is_cached`).

## Models you can reuse
- `src/registry.py`: `save(model, tag, ...)`, `load(tag)` -> (model, meta), `saved_tags()`, `best_tag()`. E0-E3 and E6 save their tuned model (tag = experiment folder, e.g. `E3`, `E6_hgb`).
- `src/predict.py`: `predict(shot_df, model, meta)` -> (windows with score, t_alarm). `plot_prediction(...)`.
- E10 (`experiment.run_seed`, `seed_summary`): one more random split per seed; the summary gives mean and spread over all seeds so far.

## src/extras.py in detail
- `bin_index`, `bin_mean`, `bin_rms`: fast samples into 1 ms bins ending at each grid time (only past samples).
- `hold_last`: a slow signal held at its last value (programmed current, solenoid current).
- `early_offset`, `n1_amplitude`, `saddle_n1`: per-coil offset from its first 5 ms of data, then a cosine fit around the 12 coils at each time; NaN until the offset is known.
- `band_rms` (each 1 ms bin's own spectrum, summed over each `MIRNOV_BANDS_KHZ` band, Parseval-scaled), `mirnov_signals` (RMS and bands from one coil read), `efit_signals` (EFIT scalars held from `EFIT_DELAY_MS` after each slice), `slow_signal` (also the summary's `line_average_n_e`), `compute_extras`, `is_current` (a cached file lacking a column is computed again), `load_extras`, `download_extras`, `with_extras` (merges cached extras into a shot, NaN where missing).

## Automatic termination labels in detail (src/termination.py, scripts/auto_labels.py)
- `measures(t, ref, sol, t_q)` -> programmed current at the quench as a fraction of its maximum (`ref_frac`) and `solenoid_ratio`: the solenoid's sweep rate over the last `AUTO_SOL_WINDOW_MS` divided by its average rate during the programmed flat-top (about 1 = still sweeping, about 0 = stopped).
- `classify(has_quench, m)` -> 'smooth_end' (no fast quench), 'programmed_rampdown' (`ref_frac` < `AUTO_RAMPDOWN_FRAC`), 'flux_exhausted' (ratio < `AUTO_SOL_STOPPED_RATIO`), 'flat_top_drop' (otherwise), 'unknown' (signals missing).
- `shot_ending(t_quench, extras)` -> (class, measures) for one shot; `dataset.add_endings` uses it for every shot of the dataset.
- In `scripts/auto_labels.py`: `label_shot(row)` reads the cached extras; `summarise(table)` counts classes overall and by operator note; `summary_text` is the Telegram message. Output: `RESULTS_DIR/auto_labels/`.
- The research server runs it after a full run whenever the dataset is newer than the last labels (`label_shots`), and `/report` sends the per-shot table.
- Since v2 (NOTES 2026-10-30) the classes feed the 'physics' label source and E15, so `src/termination.py` and the `AUTO_*` settings are science: changing them retrains.

## Repeat-run comparisons in detail (scripts/repeat_runs.py)
- `run(name, seed)`: the E10 split of that seed (`dataset.random_split`), the change `config.COMPARISONS[name]` applied through `experiment.sweep_settings`, then `experiment.run_model` with the best model, tested once. Output: `RESULTS_DIR/E10/comparisons/<name>/seed_<n>/` (inside E10, so it is archived with the seeds it is paired with).
- `pairs()` puts each finished run next to its baseline run of the same seed (`baseline_folder`: E10, or the comparison `COMPARISON_BASELINES` names); only `COMPARISON_SEEDS` splits each, run by the server after E10 seeds 1-20 (`server.idle_jobs`); `summary()` gives per comparison the mean test catch and false-alarm rates, both sides, and `stats.corrected_interval(changes)`: the 95% range of the paired change with the variance scaled by (1/n + n_test/n_train) instead of 1/n (Nadeau & Bengio 2003), because repeated random splits share shots. No range before `MIN_SEEDS` (5) splits. Writes `comparisons/summary.csv`; `explain.comparisons_text` words it.
- In `run_all.py`: `run_side_by_side` reuses unchanged experiments after E0-E3 and runs the rest in spawned processes (`run_in_processes`), one per core while memory allows (its own peak after E0-E3 is the estimate); a process that breaks down (for example out of memory) is rerun on its own.

## Watchers and the gold tool in detail
- `sources.probe()` -> snapshot dict (shot table in the FAIR-MAST bucket, DEFUSE, folders, store count; mastapp.site is no longer probed since it was retired); `sources.changes(old, new)` -> sentences for Telegram; `sources.table_available(snapshot)` -> can the full table be read anywhere (then a server holding only the 400 report shots fetches the full dataset). On a blocked server the probe runs on GitHub (`relay_fetch.py --task probe`).
- `literature.search()`, `parse_feed(xml)`, `check()` (new papers only), `digest(papers)`.
- `gold.build_queue(shots)` (seeded, over-samples unnoted quenches), `next_item`, `record`, `plot_blind`, `evaluate`, `report_text`.
- Experiments E11 (without t_since_start), E12 (UKAEA-style), E13 (feature sets) are knobs of `experiment.sweep` via `sweep_settings`.
