from scripts.tier2_tfidf_eval import tier2_auc


def test_auc_splits_scores_by_label():
    assert tier2_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert tier2_auc([0.1, 0.9], [1, 0]) == 0.0
