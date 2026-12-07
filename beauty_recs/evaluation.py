from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from beauty_recs.models import MODEL_NAMES, RecommendationIndex


def _is_head_item(train_reviewers: int) -> bool:
    return train_reviewers >= 5


def _ranking_metrics(rank: int | None, ks: tuple[int, ...]) -> dict[str, float]:
    result: dict[str, float] = {}
    for k in ks:
        hit = float(rank is not None and rank <= k)
        result[f"Recall@{k}"] = hit
        result[f"HitRate@{k}"] = hit
        result[f"NDCG@{k}"] = 1 / math.log2(rank + 1) if hit and rank is not None else 0.0
        result[f"MRR@{k}"] = 1 / rank if hit and rank is not None else 0.0
    return result


def evaluate(
    index: RecommendationIndex,
    targets: pd.DataFrame,
    train: pd.DataFrame,
    ks: tuple[int, ...] = (5, 10, 20),
) -> dict[str, Any]:
    if targets.empty:
        raise ValueError("Temporal evaluation has no returning-user test targets")
    max_k = max(ks)
    train_user_counts = train.groupby("user_id")["parent_asin"].nunique().to_dict()
    train_item_counts = train.groupby("parent_asin")["user_id"].nunique().to_dict()
    train_item_counts = {str(item): int(count) for item, count in train_item_counts.items()}
    item_positions = index.item_index
    model_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in MODEL_NAMES}
    recommendations: dict[str, list[list[int]]] = {name: [] for name in MODEL_NAMES}
    latencies: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
    truth = []
    users = []
    for row in targets.itertuples(index=False):
        user = str(row.user_id)
        target = str(row.parent_asin)
        target_position = item_positions.get(target)
        if target_position is None:
            continue
        history = index._known_history(user)
        for model in MODEL_NAMES:
            started = time.perf_counter()
            scores = index.score_items(user, model)
            if len(history):
                scores[history] = -np.inf
            count = min(max_k, int(np.isfinite(scores).sum()))
            chosen = np.argpartition(scores, -count)[-count:]
            chosen = chosen[np.argsort(scores[chosen])[::-1]]
            latencies[model].append((time.perf_counter() - started) * 1000)
            rank_candidates = np.flatnonzero(chosen == target_position)
            rank = None
            if len(rank_candidates):
                rank = int(rank_candidates[0]) + 1
            model_rows[model].append(
                {
                    **_ranking_metrics(rank, ks),
                    "user_id": user,
                    "target": target,
                    "user_group": "warm (>=3 train products)"
                    if train_user_counts.get(user, 0) >= 3
                    else "low-history (1-2 train products)",
                    "item_group": "head (>=5 train users)"
                    if _is_head_item(train_item_counts.get(target, 0))
                    else "tail/cold (<5 train users)",
                }
            )
            recommendations[model].append(chosen[:max_k].tolist())
        truth.append(target)
        users.append(user)

    if not truth:
        raise ValueError("No test targets are present in the candidate catalog")
    report: dict[str, Any] = {
        "protocol": "global chronological cutoff; one earliest post-cutoff positive per returning user",
        "candidate_set": "full catalog minus each user's positive training history",
        "target_count": len(truth),
        "candidate_count": len(index.item_ids),
        "models": {},
    }
    tail_items = {
        position
        for position, item in enumerate(index.item_ids)
        if not _is_head_item(train_item_counts.get(item, 0))
    }
    for model in MODEL_NAMES:
        frame = pd.DataFrame(model_rows[model])
        metrics: dict[str, Any] = {
            key: float(frame[key].mean()) for key in frame if key.startswith(("Recall@", "NDCG@", "HitRate@", "MRR@"))
        }
        model_recs = recommendations[model]
        selected = {item for recs in model_recs for item in recs}
        selected_arrays = [np.asarray(recs[:10], dtype=np.int32) for recs in model_recs]
        diversity = []
        for recs in selected_arrays:
            if len(recs) < 2:
                continue
            similarity = index.item_features[recs] @ index.item_features[recs].T
            upper = similarity.toarray()[np.triu_indices(len(recs), k=1)]
            diversity.append(float(1 - upper.mean()) if len(upper) else 0.0)
        metrics.update(
            {
                "catalog_coverage_at_20": len(selected) / len(index.item_ids),
                "long_tail_share_at_20": (
                    float(np.mean([item in tail_items for recs in model_recs for item in recs]))
                    if model_recs
                    else 0.0
                ),
                "mean_train_popularity_at_20": (
                    float(
                        np.mean(
                            [
                                index.item_popularity[item]
                                for recs in model_recs
                                for item in recs
                            ]
                        )
                    )
                    if model_recs
                    else 0.0
                ),
                "mean_intra_list_diversity_at_10": float(np.mean(diversity)) if diversity else 0.0,
                "mean_query_latency_ms": float(np.mean(latencies[model])),
                "p95_query_latency_ms": float(np.percentile(latencies[model], 95)),
                "latency_queries": len(latencies[model]),
                "slices": {},
            }
        )
        for slice_name in sorted(frame["user_group"].unique()):
            subset = frame.loc[frame["user_group"] == slice_name]
            metrics["slices"][slice_name] = {
                "users": int(len(subset)),
                **{
                    key: float(subset[key].mean())
                    for key in subset
                    if key.startswith(("Recall@", "NDCG@", "HitRate@", "MRR@"))
                },
            }
        for slice_name in sorted(frame["item_group"].unique()):
            subset = frame.loc[frame["item_group"] == slice_name]
            metrics["slices"][slice_name] = {
                "targets": int(len(subset)),
                **{
                    key: float(subset[key].mean())
                    for key in subset
                    if key.startswith(("Recall@", "NDCG@", "HitRate@", "MRR@"))
                },
            }
        report["models"][model] = metrics
    return report
