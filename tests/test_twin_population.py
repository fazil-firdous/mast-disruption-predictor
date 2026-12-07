import numpy as np
import pandas as pd

from scripts import twin_population as tp


def test_assign_groups():
    twins = pd.DataFrame({"shot_id": [10, 11]})
    triplets = pd.DataFrame({"shot_id": [10]})
    g = tp.assign([10, 11, 12], twins, triplets)
    assert g == {10: tp.ORDER[0], 11: tp.ORDER[1], 12: tp.ORDER[2]}


def test_table_and_gaps():
    frame = pd.DataFrame({"group": [tp.ORDER[0]] * 3 + [tp.ORDER[2]], "campaign": ["M5", "M5", "M6", "Unknown"],
                          "recorded": [True, False, False, True], "t_quench": [0.3, 0.4, 0.5, np.nan],
                          "prog_peak": [8e5, 9e5, np.nan, 7e5]})
    lines, rows = tp.table(frame)
    assert rows.set_index("group").loc[tp.ORDER[0], "n"] == 3
    assert abs(rows.set_index("group").loc[tp.ORDER[0], "campaign_M5"] - 2 / 3) < 1e-12
    assert "one repeat only: 0" in lines[1]
    trip = pd.DataFrame({"shot_id": [10, 20], "k1": [9, 17], "k2": [7, 16]})
    g = tp.gaps(trip)
    assert "median (quartiles) 2" in g[0] and "within a factor of two" in g[2]
    assert g[2].endswith("50.0%")  # (1, 2) yes; (3, 1) no


def test_rank_sum_line():
    frame = pd.DataFrame({"group": [tp.ORDER[0]] * 3 + [tp.ORDER[2]] * 3, "t_quench": [0.4, 0.5, 0.6, 0.1, 0.2, 0.3]})
    line = tp.rank_sum_line(frame)
    assert "P(map later) = 1.000" in line and "medians 0.500 s and 0.200 s" in line
