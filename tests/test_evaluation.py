from beauty_recs.evaluation import _is_head_item, _ranking_metrics


def test_single_target_full_catalog_ranking_metrics():
    metrics = _ranking_metrics(3, (1, 3, 5))

    assert metrics["Recall@1"] == 0
    assert metrics["HitRate@3"] == 1
    assert metrics["NDCG@3"] == 0.5
    assert metrics["MRR@5"] == 1 / 3
    assert metrics["Recall@5"] == 1


def test_target_beyond_cutoff_is_a_miss():
    metrics = _ranking_metrics(None, (5, 10))

    assert metrics["Recall@5"] == metrics["NDCG@10"] == metrics["MRR@10"] == 0


def test_five_training_reviewers_is_head_not_long_tail():
    assert not _is_head_item(4)
    assert _is_head_item(5)
