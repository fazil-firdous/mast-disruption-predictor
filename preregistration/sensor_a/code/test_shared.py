"""Shared-shot rule (0.11): a reused shot reads one waveform, and reordering triplet rows changes nothing."""
import numpy as np, pandas as pd
from sim import one_rep

g = pd.DataFrame([(1010, 1009, 1008, 0, 0.40, 0.15), (1011, 1009, 1007, 0, 0.42, 0.15),
                  (2020, 2018, 2016, 1, 0.35, 0.14), (2022, 2019, 2016, 1, 0.38, 0.14)],
                 columns=["shot_id", "k1", "k2", "day", "t_loss", "ft_start_L"])
ok = True
for stage, scen, variant in [("S1", "N0", "V0"), ("S1", "N5", "V0"), ("S1", "N8", "V0"), ("S1", "P3", "V0"),
                             ("S2", "N0", "V2"), ("S2", "N0", "V3"), ("S2", "N0", "V9")]:
    kw = dict(stage=stage, variant=variant, windows=("lead", "t0") if stage == "S2" else ("lead",))
    a = one_rep(g, scen, 3, **kw)
    b = one_rep(g.iloc[[3, 1, 0, 2]], scen, 3, **kw)
    same = a == b or all((a[k] == b[k]) or (isinstance(a[k], dict) and all(
        (a[k][j] == b[k][j]) or (a[k][j] != a[k][j] and b[k][j] != b[k][j]) for j in a[k])) for k in a)
    ok &= bool(same)
    print(stage, scen, variant, "identical under reordering:", bool(same))
print("ALL OK" if ok else "FAIL")
