import gzip
import json

import pandas as pd

from beauty_recs.config import PipelineConfig
from beauty_recs.models import MODEL_NAMES
from beauty_recs.pipeline import load_index, run_pipeline


def _write_rows(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_small_end_to_end_pipeline_is_temporal_and_reloadable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    reviews = []
    for user, first, heldout in (
        ("u1", "i1", "i4"),
        ("u2", "i2", "i5"),
        ("u3", "i1", "i5"),
        ("u4", "i3", "i4"),
    ):
        reviews.extend(
            [
                {
                    "rating": 5,
                    "title": "positive",
                    "text": "review text excluded from model",
                    "images": [],
                    "asin": first,
                    "parent_asin": first,
                    "user_id": user,
                    "timestamp": int(pd.Timestamp("2021-01-01", tz="UTC").timestamp() * 1000),
                    "helpful_vote": 0,
                    "verified_purchase": True,
                },
                {
                    "rating": 5,
                    "title": "held out",
                    "text": "target review text",
                    "images": [],
                    "asin": heldout,
                    "parent_asin": heldout,
                    "user_id": user,
                    "timestamp": int(pd.Timestamp("2022-02-01", tz="UTC").timestamp() * 1000),
                    "helpful_vote": 0,
                    "verified_purchase": True,
                },
            ]
        )
    _write_rows(data_dir / "All_Beauty.jsonl.gz", reviews)
    products = [
        {
            "parent_asin": item,
            "title": f"Beauty product {item} soothing cream",
            "store": "Example",
            "details": {"Brand": "Example"},
            "average_rating": 5.0,
            "rating_number": 999_999,
            "features": [],
            "description": [],
            "price": None,
            "categories": [],
            "bought_together": None,
        }
        for item in ("i1", "i2", "i3", "i4", "i5", "i6")
    ]
    _write_rows(data_dir / "meta_All_Beauty.jsonl.gz", products)
    config = PipelineConfig(
        cutoff="2022-01-01",
        data_dir=data_dir,
        artifact_dir=tmp_path / "artifacts" / "latest",
        max_features=500,
    )

    summary, index = run_pipeline(config)
    loaded = load_index(config.artifact_dir)

    assert summary["evaluation"]["target_count"] == 4
    assert summary["evaluation"]["candidate_count"] == 6
    assert set(summary["evaluation"]["models"]) == set(MODEL_NAMES)
    assert summary["audit"]["temporal"]["returning_test_users"] == 4
    assert summary["audit"]["test_item_cold_start_rate"] == 1.0
    assert summary["evaluation"]["models"]["hybrid"]["latency_queries"] == 4
    assert loaded.recommend("unseen-user", k=2) == index.recommend("unseen-user", k=2)
    assert (tmp_path / "reports" / "real_run.json").is_file()
    assert (tmp_path / "artifacts" / "LATEST").is_file()
