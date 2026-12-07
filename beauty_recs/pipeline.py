from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from beauty_recs.config import PipelineConfig
from beauty_recs.data import (
    audit_dataset,
    load_metadata,
    load_reviews,
    locate_dataset,
    normalize_interactions,
    temporal_split,
)
from beauty_recs.evaluation import evaluate
from beauty_recs.models import RecommendationIndex

LOGGER = logging.getLogger(__name__)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _numeric_payload_bytes(index: RecommendationIndex) -> int:
    matrices = (index.item_features, index.user_items)
    matrix_bytes = sum(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes for matrix in matrices
    )
    arrays = (
        index.item_popularity,
        index.recency_popularity,
        index.bayesian_rating,
    )
    neighbor_edges = sum(len(values) for values in index.collaborative_neighbors.values())
    return int(matrix_bytes + sum(array.nbytes for array in arrays) + neighbor_edges * 12)


def _directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _benchmark_requests(
    index: RecommendationIndex, targets: pd.DataFrame, requests: int = 200
) -> dict[str, float | int]:
    users = targets["user_id"].astype(str).drop_duplicates().head(requests).tolist()
    if not users:
        return {"queries": 0, "mean_latency_ms": 0.0, "p95_latency_ms": 0.0}
    index.recommend(users[0], k=10, model="content")
    timings = []
    for user in users:
        started = time.perf_counter()
        index.recommend(user, k=10, model="content")
        timings.append((time.perf_counter() - started) * 1000)
    return {
        "queries": len(timings),
        "mean_latency_ms": float(np.mean(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95)),
    }


def _examples(index: RecommendationIndex, train: pd.DataFrame) -> dict[str, Any]:
    user_counts = train.groupby("user_id")["parent_asin"].nunique()
    returning = user_counts[user_counts >= 2]
    user = str(returning.index[0] if len(returning) else user_counts.index[0])
    seed = str(train.loc[train["user_id"].astype(str) == user, "parent_asin"].iloc[0])
    seed_title = index.metadata.get(seed, {}).get("title", "") or seed
    unknown_item = "UNKNOWN-DEMO-ITEM"
    unknown_user = "UNKNOWN-DEMO-USER"
    return {
        "item_to_item": {
            "seed_item": seed,
            "seed_title": seed_title,
            "recommendations": index.similar_items(seed, k=5),
        },
        "returning_user": {
            "user_id": user,
            "user_history_count": int(user_counts.loc[user]),
            "recommendations": index.recommend(user, k=5, model="content"),
        },
        "cold_start_user": {
            "user_id": unknown_user,
            "recommendations": index.recommend(unknown_user, k=5, model="hybrid"),
        },
        "cold_start_item": {
            "item_id": unknown_item,
            "recommendations": index.similar_items(unknown_item, k=5),
        },
    }


def _versioned_output(config: PipelineConfig) -> tuple[Path, Path | None]:
    requested = config.artifact_dir
    if requested.name == "latest":
        requested.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return requested.parent / f"run-{stamp}", requested.parent / "LATEST"
    requested.mkdir(parents=True, exist_ok=True)
    return requested, None


def run_pipeline(config: PipelineConfig) -> tuple[dict[str, Any], RecommendationIndex]:
    started = time.perf_counter()
    review_path, metadata_path = locate_dataset(config.data_dir)
    LOGGER.info("Loading reviews from %s", review_path)
    reviews, load_audit = load_reviews(review_path)
    metadata = load_metadata(metadata_path)
    interactions, pair_audit = normalize_interactions(reviews)
    audit = audit_dataset(
        reviews, metadata, load_audit, interactions, pair_audit, config.cutoff
    )
    boundary = pd.Timestamp(config.cutoff, tz="UTC")
    rating_train = interactions.loc[interactions["timestamp"] < boundary].copy()
    positive_train, targets, temporal = temporal_split(interactions, config.cutoff)
    audit["temporal"] = temporal
    LOGGER.info(
        "Training with %s positive interactions; evaluating %s returning users",
        len(positive_train),
        len(targets),
    )
    index = RecommendationIndex(
        seed=config.seed,
        max_features=config.max_features,
        max_neighbors=config.max_neighbors,
    ).fit(
        positive_train,
        metadata,
        rating_interactions=rating_train,
        catalog_items=reviews["parent_asin"].astype(str).unique(),
    )
    evaluation = evaluate(index, targets, positive_train, config.top_k)
    benchmark = _benchmark_requests(index, targets)
    examples = _examples(index, positive_train)
    artifact_dir, latest_pointer = _versioned_output(config)
    index.save(artifact_dir)
    _write_json(artifact_dir / "audit.json", audit)
    _write_json(artifact_dir / "evaluation.json", evaluation)
    _write_json(artifact_dir / "examples.json", examples)
    summary: dict[str, Any] = {
        "dataset": "Amazon Reviews 2023 / All_Beauty",
        "dataset_source": "UCSD McAuley Lab",
        "serving_model": "content",
        "data_paths": [str(review_path), str(metadata_path)],
        "python": platform.python_version(),
        "config": {
            "cutoff": config.cutoff,
            "seed": config.seed,
            "top_k": list(config.top_k),
            "max_features": config.max_features,
            "max_neighbors": config.max_neighbors,
            "positive_interaction": "rating >= 4; verified_purchase is not used as a filter or weight",
        },
        "build_seconds": index.fit_seconds,
        "pipeline_seconds": time.perf_counter() - started,
        "artifact_numeric_memory_estimate_bytes": _numeric_payload_bytes(index),
        "artifact_size_bytes": _directory_size(artifact_dir),
        "request_latency": benchmark,
        "audit": audit,
        "evaluation": evaluation,
        "examples": examples,
        "artifact_dir": str(artifact_dir),
    }
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "config": summary["config"],
        "catalog_items": len(index.item_ids),
        "training_users": index.train_users,
        "positive_training_interactions": index.train_interactions,
        "artifact_numeric_memory_estimate_bytes": summary["artifact_numeric_memory_estimate_bytes"],
        "artifact_size_bytes": summary["artifact_size_bytes"],
        "pipeline_seconds": summary["pipeline_seconds"],
        "fit_seconds": index.fit_seconds,
        "evaluation_protocol": evaluation["protocol"],
    }
    _write_json(artifact_dir / "manifest.json", manifest)
    summary["artifact_size_bytes"] = _directory_size(artifact_dir)
    manifest["artifact_size_bytes"] = summary["artifact_size_bytes"]
    _write_json(artifact_dir / "manifest.json", manifest)
    if latest_pointer is not None:
        latest_pointer.write_text(f"{artifact_dir.name}\n")
    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    _write_json(reports / "real_run.json", summary)
    return summary, index


def load_index(artifact_dir: Path) -> RecommendationIndex:
    if artifact_dir.name == "latest" and not artifact_dir.exists():
        pointer = artifact_dir.parent / "LATEST"
        if not pointer.is_file():
            raise FileNotFoundError(
                f"No saved index at {artifact_dir}; run `beauty-recs run` first."
            )
        artifact_dir = artifact_dir.parent / pointer.read_text().strip()
    if not (artifact_dir / "index.joblib").is_file():
        raise FileNotFoundError(f"No saved model index at {artifact_dir}")
    return RecommendationIndex.load(artifact_dir)


def print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
