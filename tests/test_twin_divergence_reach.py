import pandas as pd

from scripts import twin_divergence_reach as tr


def test_window_filter_and_check():
    wide = pd.DataFrame({"shot_id": [100, 200, 300], "k1": [99, 190, 280], "k2": [98, 175, 250], "group": "x"})
    assert list(tr.within(wide, 15)["shot_id"]) == [100]
    assert list(tr.within(wide, 30)["shot_id"]) == [100, 200]
    assert list(tr.within(wide, 60)["shot_id"]) == [100, 200, 300]
    primary = pd.DataFrame({"shot_id": [200, 100], "k1": [190, 99], "k2": [175, 98]})
    assert tr.same_triplets(tr.within(wide, 30), primary)
    assert not tr.same_triplets(tr.within(wide, 60), primary)


def test_compare_windows_reading():
    import numpy as np
    def t(dep, lo, hi, n):
        return pd.DataFrame({"signal": ["a"], "departure_ms": [dep], "boot_lo": [lo], "boot_hi": [hi], "clusters": [n]})
    lines = tr.compare_windows({15: t(40.0, 20, 60, 100), 30: t(50.0, 30, 70, 200), 60: t(np.nan, np.nan, np.nan, 300)})
    assert "not shown at window 60" in lines[0] and "window-dependent" not in lines[0]
    lines = tr.compare_windows({15: t(150.0, 100, 200, 100), 30: t(50.0, 30, 70, 200), 60: t(60.0, 40, 80, 300)})
    assert "window-dependent (w15)" in lines[0] and "(w60)" not in lines[0]
    lines = tr.compare_windows({15: t(np.nan, np.nan, np.nan, 100), 30: t(np.nan, np.nan, np.nan, 200)})
    assert lines[0].endswith("consistent")
