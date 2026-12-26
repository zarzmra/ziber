"""auc() on synthetic cases, for every implementation in the repo."""

import pytest

from scripts import full_history_auc, pooling_eval, tier2_tfidf_eval


def split_call(scores, labels):
    return pooling_eval.auc([s for s, y in zip(scores, labels) if y == 1],
                            [s for s, y in zip(scores, labels) if y == 0])


@pytest.mark.parametrize("auc", [
    split_call, tier2_tfidf_eval.tier2_auc, full_history_auc.auc])
@pytest.mark.parametrize("scores, labels, expected", [
    ([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], 1.0),
    ([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0], 0.0),
    ([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0], 0.5),
    ([0.9, 0.3, 0.6, 0.1], [1, 1, 0, 0], 0.75),
    ([0.6, 0.6, 0.1], [1, 0, 0], 0.75),
])
def test_auc(auc, scores, labels, expected):
    assert auc(scores, labels) == expected
