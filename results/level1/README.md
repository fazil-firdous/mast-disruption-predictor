# Level-1 features, M5-M7

`l1_features_m5m7.parquet`: bolometer (`bol_*`) and plasma-control-system (`pcs_*`) features from the FAIR-MAST
level-1 store, one row per 20 ms causal window (`shot_id`, `t_end`), development campaigns M5-M7 only (8,462 shots,
609,987 windows). Made by `scripts/l1_features.py` from the `abm` and `xdc` sources downloaded with
`scripts/level1_fetch.py`; M8-M9 are not included (locked test set).

Servers that cannot reach the STFC data servers install it with `scripts/l1_install.py`, which lines it up with
their own window table.
