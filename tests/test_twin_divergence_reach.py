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
