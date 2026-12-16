# Scout memory (seed; the server keeps the growing copy in MAST_HOME/scout/memory.md)

## What the project uses and knows
- Inputs in use: plasma current and its control error, n=1 saddle locked-mode amplitude, Mirnov RMS in 4 bands (1 ms),
  density and Greenwald fraction, EFIT q95, li, beta_N, elongation, vertical position, solenoid current, total
  radiated power, neutrons, beam power. Gradient boosting on 20 ms windows every 5 ms.
- The clear lead over machine-side inputs is only in the last ~10 ms before the current quench. Window AUC on M7 by
  lead: 0.85 (0-10 ms), 0.66 (10-30), 0.60 (30-50), 0.58 (50-100), 0.55 (100-200), 0.51 (200-300); machine-side
  inputs alone about 0.56 at every lead.
- Shot-level ranking is weak (AUC about 0.56): about a third of normal shots have their highest score in their last
  30 ms (the programmed end), which forces a high threshold at a 5% false-alarm rate.
- Within-shot difference-in-differences screen (losses vs same-day normal shots): neutrons deviate about 100 ms
  before a loss and plasma current about 75 ms (programme differences, not precursors); Mirnov 20-30 ms; control
  errors 10 ms; bolometer nothing. Placebo flags nothing.
- Flat-top history before losses (M5-M7): median about 135 ms; 64% have >= 100 ms, 21% >= 200 ms, 4% >= 300 ms.

## Tested and closed (do not re-suggest without a new angle)
- Critical slowing down / AR(2) early-warning scores: not identifiable on this array.
- 5 ms magnetic summaries; soft X-ray summaries at 50 ms; raw-signal deep sequence models; OMAHA; fast cameras.
- Bolometers (abm: prad_pol, 16-chord poloidal fan, tangential chords; core/edge, up/down, peaking) and plasma control
  errors (xdc: five shape flux errors, vertical-field error, delta_psi, dpsi_dr): no gain on M7 or M6 at 5% false
  alarms; robust to a 5 ms delay.
- Campaign-start threshold recalibration: no gain.
- Disruption time from Ip deviating from its request (NSTX t_IpDev, Gerhardt 2013): on MAST, Ip runs about 3% above
  its request and normal shots deviate by 2-10% as often as or more than disrupted shots, so it does not separate them.

## Open lines
- Telling a programmed end (flux exhaustion, ramp-down) from a real loss.
- Hazard (risk) model from the shot programme and plant state, 100-300 ms ahead.
- Internal reconnection events (IREs) and their lethality; disruption types; MAST-U.

## Sources already reported
- source: Detection of Disruptions in the High-beta Spherical Torus NSTX | Gerhardt 2013 | https://www.osti.gov/biblio/1062404
- source: Characterization of the plasma current quench during disruptions in NSTX | Gerhardt 2009 | doi 10.1088/0029-5515/49/2/025005
- source: Disruption Precursor Onset Time Study Based on Semi-supervised Anomaly Detection | Ai 2023 | https://arxiv.org/abs/2303.14965
- source: Horizon-Aware Early Event Prediction for Tokamak Disruption Alarms | Koshizuka 2026 | https://arxiv.org/abs/2609.24443
