from collections import namedtuple

import numpy as np

from scripts import twin_matching as tm

Row = namedtuple("Row", "shot_id k1 k2")


def test_relative_and_ref_mismatch():
    assert np.allclose(tm.relative(np.array([1.0, 2.0]), np.array([1.0, 1.0])), [0.0, 0.5])
    assert np.isnan(tm.relative(np.zeros(2), np.zeros(2))).all()
    bins = np.arange(10)
    by = {1: (bins, np.full((10, 1), 10.0)), 2: (bins, np.full((10, 1), 9.0)), 3: (bins, np.full((10, 1), 10.0))}
    t_loss = 10 * tm.td.STRIDE_S
    lead, case, ctrl = tm.ref_mismatch(by, Row(1, 2, 3), t_loss)
    assert len(lead) == 10 and np.allclose(case, 0.1) and np.allclose(ctrl, 0.1)
    assert tm.ref_mismatch(by, Row(1, 2, 9), t_loss) is None


def test_per_lead_mask_and_shares():
    step = tm.tv.STEP_MS
    mism = [(np.array([10.0, 10 + step, 20.0]), np.array([0.05, 0.3, 0.2]), np.array([0.01, 0.0, 0.05])), None]
    case, ctrl = tm.per_lead(mism, (10, 20, 30))
    assert case[0, 0] == 0.05 and case[1, 0] == 0.2 and np.isnan(case[2, 0]) and np.isnan(case[:, 1]).all()
    m = tm.mask_for(case, ctrl, 3)
    assert m.shape == (3, 3, 2) and m[:, 0, 0].all() and not m[:, 1, 0].any() and not m[:, :, 1].any()
    rows = tm.share_rows(case, ctrl, (10, 20, 30), "main")
    assert rows[1]["case_above"] == 1.0 and rows[0]["case_above"] == 0.0 and rows[2]["triplets"] == 0
