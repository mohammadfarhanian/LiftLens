"""Synthetic-only tests: PDP must use the served scorer and approved input schema."""

import numpy as np
import pandas as pd
import pytest

from liftlens.data import APPROVED_FEATURES
from liftlens.explain import FICTIONAL_PROSPECT
from liftlens.pdp import age_partial_dependence


class FakeScorer:
    def __init__(self):
        self.batches = []

    def predict(self, records):
        assert 1 <= len(records) <= 25
        assert all(set(r) == set(APPROVED_FEATURES) for r in records)
        self.batches.append(records)
        return [r["age"] / 120 for r in records]


def test_age_pdp_changes_only_age_and_uses_bounded_serving_batches():
    rows = [dict(FICTIONAL_PROSPECT, age=30 + i % 25, balance=i) for i in range(31)]
    sample = pd.DataFrame(rows).loc[:, list(APPROVED_FEATURES)]
    scorer = FakeScorer()
    result = age_partial_dependence(scorer, sample, grid=(25, 50, 75))
    assert [r["age"] for r in result] == [25, 50, 75]
    np.testing.assert_allclose([r["mean_predicted_probability"] for r in result],
                               [25 / 120, 50 / 120, 75 / 120])
    assert len(scorer.batches) == 6  # 31 records in two chunks per grid point
    assert scorer.batches[0][0]["balance"] == 0
    assert scorer.batches[0][0]["age"] == 25


def test_age_pdp_rejects_wrong_source_or_age_grid():
    sample = pd.DataFrame([FICTIONAL_PROSPECT]).loc[:, list(APPROVED_FEATURES)]
    with pytest.raises(ValueError):
        age_partial_dependence(FakeScorer(), sample.assign(duration=123))
    with pytest.raises(ValueError):
        age_partial_dependence(FakeScorer(), sample, grid=(25, 25))
    with pytest.raises(ValueError):
        age_partial_dependence(FakeScorer(), sample, grid=(15,))
    with pytest.raises(ValueError):
        age_partial_dependence(FakeScorer(), sample, batch_size=26)
