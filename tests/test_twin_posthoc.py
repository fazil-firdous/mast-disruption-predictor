from collections import namedtuple

import numpy as np
import pandas as pd

from scripts import twin_posthoc as tp

Row = namedtuple("Row", "shot_id k1 k2")


def test_detectable_scale():
    dc = np.zeros((1, 2, 100))
    dc[0, 0] = np.r_[np.full(50, 1.0), np.full(50, -1.0)]
    dc[0, 1, 20:] = np.nan  # only 20 clusters -> below MIN_CLUSTERS
    m = tp.detectable(dc, 3.0)
    assert np.isclose(m[0, 0], 3.0 * 1.4826 / 10) and np.isnan(m[0, 1])


def test_tight_match_and_flow():
    bins = np.arange(10)
    v = lambda ref: np.column_stack([np.zeros(10), np.full(10, ref)])  # noqa: E731
    by = {1: (bins, v(100.0)), 2: (bins, v(100.5)), 3: (bins, v(100.0)), 4: (bins, v(105.0))}
    t_loss = 10 * tp.td.STRIDE_S
    assert tp.tight_match(by, Row(1, 2, 3), t_loss, None, 1)
    assert not tp.tight_match(by, Row(1, 4, 3), t_loss, None, 1)
    trip = pd.DataFrame({"shot_id": [1, 1, 5], "k1": [2, 9, 2], "k2": [3, 3, 3]})
    f = tp.flow(trip, by, {1: t_loss, 5: np.nan}, {})
    assert f["no finite loss time"] == 1 and f["a shot without windows"] == 1 and f["analysed"] == 1
