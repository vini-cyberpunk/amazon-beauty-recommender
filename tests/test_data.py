import gzip
import json

import pandas as pd

from beauty_recs.data import (
    download_dataset,
    load_reviews,
    locate_dataset,
    normalize_interactions,
    temporal_split,
)


def _review(user, item, rating, timestamp, title="review", text="text", asin=None, verified=True):
    return {
        "rating": rating,
        "title": title,
        "text": text,
        "images": [],
        "asin": asin or item,
        "parent_asin": item,
        "user_id": user,
        "timestamp": timestamp,
        "helpful_vote": 0,
        "verified_purchase": verified,
    }


def test_load_reviews_removes_exact_eight_column_duplicates(tmp_path):
    path = tmp_path / "reviews.jsonl.gz"
    first = _review("u1", "i1", 5, 1_600_000_000_000)
    equivalent_numeric_types = first | {
        "rating": 5.0,
        "timestamp": float(1_600_000_000_000),
        "verified_purchase": 1,
    }
    repeat_pair = _review("u1", "i1", 2, 1_600_000_100_000, asin="child-2", verified=False)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in (first, first.copy(), equivalent_numeric_types, repeat_pair):
            stream.write(json.dumps(row) + "\n")

    reviews, audit = load_reviews(path)
    interactions, pair_audit = normalize_interactions(reviews)

    assert audit == {"raw_review_rows": 4, "exact_duplicate_rows": 2}
    assert "text" not in reviews.columns
    assert pair_audit["repeated_user_item_pairs"] == 1
    assert pair_audit["collapsed_repeat_rows"] == 1
    assert len(interactions) == 1
    assert interactions.loc[0, "rating"] == 2
    assert not interactions.loc[0, "verified_purchase"]


def test_temporal_split_is_global_and_keeps_only_returning_positive_users():
    rows = [
        ("returning", "old", 5, "2021-01-01"),
        ("returning", "target", 4, "2022-03-01"),
        ("returning", "later", 5, "2022-05-01"),
        ("cold", "only", 5, "2022-02-01"),
        ("negative", "bad", 1, "2021-01-01"),
        ("negative", "good", 5, "2022-04-01"),
    ]
    frame = pd.DataFrame(
        [
            {
                "user_id": user,
                "parent_asin": item,
                "rating": rating,
                "timestamp": pd.Timestamp(date, tz="UTC"),
            }
            for user, item, rating, date in rows
        ]
    )

    train, targets, audit = temporal_split(frame, "2022-01-01")

    assert set(train["user_id"]) == {"returning"}
    assert set(targets["user_id"]) == {"returning"}
    assert targets.iloc[0]["parent_asin"] == "target"
    assert (train["timestamp"] < pd.Timestamp("2022-01-01", tz="UTC")).all()
    assert (targets["timestamp"] >= pd.Timestamp("2022-01-01", tz="UTC")).all()
    assert audit["post_cutoff_users_without_train_history"] == 2
    assert audit["returning_test_users"] == 1


def test_existing_root_dataset_is_reused_by_downloader(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    reviews = root / "All_Beauty.jsonl.gz"
    metadata = root / "meta_All_Beauty.jsonl.gz"
    reviews.touch()
    metadata.touch()

    assert locate_dataset(root) == (reviews, metadata)
    assert download_dataset(root) == (reviews, metadata)
