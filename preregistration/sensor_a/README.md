# Sensor A: pre-registration

`FREEZE_SHEET_A.md` is the frozen protocol (H0) for a retrospective, two-stage test of Mirnov fluctuation
persistence before flat-top loss in MAST (FAIR-MAST level 2, campaigns M6-M9), against matched earlier repeats.

At the commit that adds it, no Sensor A score had been computed on any real shot. Later records are appended to
this folder and never edit the sheet:

- H1: Stage 1 (score check on synthetic data and kept-only shots): PASS, NO SCORE or INCOMPLETE.
- H2: blinded eligibility audit (counts only).
- H3: validation of the confirmatory test on the real eligible graph.
- Then one run of the committed confirmatory code.

The sheet's SHA-256 at H0 is the reference for every later record.

## Folder contents

- `H1_STAGE1.md`: record H1 of Stage 1. Result: **NO SCORE** (the KKK minimum and K1 fail on real pool data;
  all 24 synthetic cells pass and the R0 control fails N3 as required).
- `FINDING_A.md`: methodological finding beside H1. On the centre-column array at the 50 ms lead the AR(2) decay time is
  not a usable persistence measure in most windows; Sensor A is closed there. Synthetic checks in `finding/`.
- `FREEZE_SHEET_A_v2_PARKED.md`: the protocol-version-2 design that was considered and parked (never frozen).
- `exploratory/v2_feasibility/`: exploratory pool analysis (no contrast) behind the finding.
- `inputs/e1_graph.csv`: the E1 triplet graph (metadata only), exported with `tools/export_graph.py`.
- `code/`: the frozen pipeline (`core.py`), the synthetic generators (`sim.py`), the Stage 1 runner (`stage1.py`) and
  gate aggregator (`aggregate_stage1.py`), and the helpers for the GitHub Actions runs.
- `IMPLEMENTATION_NOTES.md`: how the code reads details the sheet leaves open.
- `runs/`: per-rep results of the synthetic runs and the gate tables (written by the workflow
  `.github/workflows/sensor_a_stage1.yml`), and the KKK results on real pool data (`runs/kkk/`).
