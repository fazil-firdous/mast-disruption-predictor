"""The rule-v1 K=2 alarm needs two adjacent finite scores of the same shot."""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import dev_rule_v1 as rule  # noqa: E402

THETA = 0.8


def first_alarm(scores, times=None, shots=None):
    times = 0.020 + 0.005 * np.arange(len(scores)) if times is None else times
    frame = pd.DataFrame({"shot_id": 1 if shots is None else shots, "t_end": times})
    return rule.shot_table(frame, np.array(scores, float), THETA)["t_alarm"]


@pytest.mark.parametrize("scores", list(itertools.product((0.1, 0.9, np.nan), repeat=4)))
def test_matches_two_adjacent_scores(scores):
    hits = [i for i in range(1, 4) if scores[i] >= THETA and scores[i - 1] >= THETA]
    got = first_alarm(scores).iloc[0]
    if hits:
        assert got == pytest.approx(0.020 + 0.005 * hits[0])
    else:
        assert np.isnan(got)


def test_missing_tick_breaks_the_pair():
    assert np.isnan(first_alarm([0.1, 0.9, 0.9], times=[0.020, 0.025, 0.035]).iloc[0])


def test_other_shot_does_not_confirm():
    assert first_alarm([0.9, 0.9], times=[0.020, 0.025], shots=[1, 2]).isna().all()
