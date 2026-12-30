import pandas as pd
import pytest

from beauty_recs.models import MODEL_NAMES, RecommendationIndex


@pytest.fixture
def training_data():
    positive = pd.DataFrame(
        [
            ("u1", "i1", "2021-01-01"),
            ("u1", "i2", "2021-02-01"),
            ("u2", "i1", "2021-03-01"),
            ("u2", "i3", "2021-04-01"),
            ("u3", "i2", "2021-05-01"),
        ],
        columns=("user_id", "parent_asin", "timestamp"),
    )
    positive["timestamp"] = pd.to_datetime(positive["timestamp"], utc=True)
    positive["rating"] = [5, 4, 5, 4, 5]
    ratings = positive[["user_id", "parent_asin", "timestamp", "rating"]].copy()
    metadata = pd.DataFrame(
        [
            ("i1", "Glow Beauty Vitamin C Serum", "Glow", {"Brand": "Glow"}),
            ("i2", "Glow Beauty Hydrating Serum", "Glow", {"Brand": "Glow"}),
            ("i3", "Clear Beauty Facial Cleanser", "Clear", {"Material": "gentle"}),
            ("i4", "Glow Beauty Moisturizer", "Glow", {"Brand": "Glow"}),
        ],
        columns=("parent_asin", "title", "store", "details"),
    )
    metadata["average_rating"] = [1.0, 5.0, 2.0, 5.0]
    metadata["rating_number"] = [99_999] * len(metadata)
    return positive, ratings, metadata


def test_model_contract_cold_start_and_full_catalog(training_data):
    positive, ratings, metadata = training_data
    index = RecommendationIndex(max_features=500).fit(
        positive, metadata, rating_interactions=ratings, catalog_items=["unseen-review-item"]
    )

    assert set(MODEL_NAMES) == {
        "random",
        "popularity",
        "recency",
        "bayesian",
        "content",
        "collaborative",
        "hybrid",
    }
    assert "i4" in index.item_index
    assert "unseen-review-item" in index.item_index
    assert not {"i1", "i2"}.intersection(
        result["item_id"] for result in index.recommend("u1", k=3)
    )
    assert all(result["item_id"] != "i1" for result in index.similar_items("i1", k=3))
    assert len(index.recommend("new-user", k=3)) == 3
    assert all(
        result["cold_start_reason"] == "unseen user"
        for result in index.recommend("new-user", k=3)
    )
    assert index.score_items("new-user", "content").tolist() == index.item_popularity.tolist()
    assert index.similar_items("unknown-seed", k=2)[0]["cold_start_reason"] == "unknown seed item"
    assert all(len(index.score_items("u1", name)) == len(index.item_ids) for name in MODEL_NAMES)
    with pytest.raises(ValueError, match="Unknown model"):
        index.score_items("u1", "unknown")


def test_metadata_snapshots_do_not_change_bayesian_or_content_scores(training_data):
    positive, ratings, metadata = training_data
    first = RecommendationIndex(max_features=500).fit(positive, metadata, ratings)
    changed_snapshot = metadata.assign(average_rating=0.0, rating_number=10**12)
    second = RecommendationIndex(max_features=500).fit(positive, changed_snapshot, ratings)

    assert first.score_items("u1", "bayesian").tolist() == second.score_items("u1", "bayesian").tolist()
    assert first.score_items("u1", "content").tolist() == second.score_items("u1", "content").tolist()


def test_artifact_round_trip_preserves_recommendations(training_data, tmp_path):
    positive, ratings, metadata = training_data
    index = RecommendationIndex(max_features=500).fit(positive, metadata, ratings)
    before = index.recommend("u1", k=3)

    index.save(tmp_path)
    restored = RecommendationIndex.load(tmp_path)

    assert restored.recommend("u1", k=3) == before
    assert restored.similar_items("i1", k=3) == index.similar_items("i1", k=3)


def test_collaborative_history_cap_uses_latest_timestamps():
    items = ["z-old", *(f"a-new-{i:02d}" for i in range(50))]
    ordered_items = sorted(items)
    index = RecommendationIndex()
    index.item_index = {item: position for position, item in enumerate(ordered_items)}
    timestamps = pd.date_range("2021-01-01", periods=len(items), tz="UTC")
    positive = pd.DataFrame(
        {
            "user_id": ["u1"] * len(items),
            "parent_asin": items,
            "timestamp": timestamps,
        }
    )

    neighbors = index._build_neighbors(positive)

    assert index.item_index["z-old"] not in neighbors
    assert index.item_index["a-new-00"] in neighbors


def test_build_neighbors_no_duplicate_edges_and_hybrid_cold_start(training_data):
    positive, ratings, metadata = training_data
    # Out-of-order item IDs should still produce canonical sorted pairs with no duplicate edges
    shuffled = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "parent_asin": ["i3", "i1", "i1", "i3"],
            "timestamp": pd.date_range("2021-01-01", periods=4, tz="UTC"),
        }
    )
    index = RecommendationIndex(max_features=500).fit(positive, metadata, ratings)
    neighbors = index._build_neighbors(shuffled)
    for item_id, nbrs in neighbors.items():
        ids = [n for n, _ in nbrs]
        assert len(ids) == len(set(ids)), f"Duplicate neighbor edge for {item_id}"

    # Hybrid cold-start must flag popularity_fallback=True
    _, fallback = index._scores_with_fallback("brand-new-user", "hybrid")
    assert fallback is True
