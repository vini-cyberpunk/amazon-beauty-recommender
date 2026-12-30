from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


MODEL_NAMES = ("random", "popularity", "recency", "bayesian", "content", "collaborative", "hybrid")


def _detail_text(details: dict[str, Any]) -> str:
    useful = ("brand", "manufacturer", "material", "color", "skin type", "hair type", "scent", "item type")
    values = []
    for key, value in details.items():
        normalized = str(key).casefold().replace("_", " ")
        if any(term in normalized for term in useful) and value:
            values.append(f"{key} {value}")
    return " ".join(values)


def _metadata_document(title: Any, store: Any, details: Any) -> str:
    parts = [str(title or "")]
    store_value = str(store or "").strip()
    if store_value.casefold() not in {"generic", "unknown", "none", "n/a"}:
        parts.append(store_value)
    if isinstance(details, dict):
        parts.append(_detail_text(details))
    return " ".join(part for part in parts if part).strip()


class RecommendationIndex:
    """Train-only sparse content and item co-occurrence index with cold-start fallbacks."""

    def __init__(self, seed: int = 17, max_features: int = 250_000, max_neighbors: int = 100):
        self.seed = seed
        self.max_features = max_features
        self.max_neighbors = max_neighbors

    def fit(
        self,
        positive_train: pd.DataFrame,
        metadata: pd.DataFrame,
        rating_interactions: pd.DataFrame | None = None,
        catalog_items: Iterable[str] | None = None,
    ) -> "RecommendationIndex":
        started = time.perf_counter()
        if positive_train.empty:
            raise ValueError("Cannot fit a recommender with no positive training interactions")
        for column in ("user_id", "parent_asin", "timestamp"):
            if column not in positive_train:
                raise ValueError(f"Training interactions are missing {column!r}")

        products = set(metadata["parent_asin"].astype(str)) | set(
            positive_train["parent_asin"].astype(str)
        )
        if catalog_items is not None:
            products.update(str(item) for item in catalog_items)
        self.item_ids = sorted(products)
        self.item_index = {item: index for index, item in enumerate(self.item_ids)}
        self.metadata = {}
        for row in metadata.itertuples(index=False):
            self.metadata[str(row.parent_asin)] = {
                "title": str(row.title or ""),
                "store": str(row.store or ""),
            }
        documents = []
        metadata_copy = metadata.copy()
        metadata_copy["parent_asin"] = metadata_copy["parent_asin"].astype(str)
        metadata_rows = metadata_copy.set_index("parent_asin", drop=False)
        for item in self.item_ids:
            if item in metadata_rows.index:
                row = metadata_rows.loc[item]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                document = _metadata_document(row["title"], row["store"], row["details"])
            else:
                document = ""
            documents.append(document)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=self.max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.item_features = self.vectorizer.fit_transform(documents).tocsr()

        positive = positive_train.copy()
        positive["parent_asin"] = positive["parent_asin"].astype(str)
        positive["user_id"] = positive["user_id"].astype(str)
        self.user_ids = sorted(positive["user_id"].unique())
        self.user_index = {user: index for index, user in enumerate(self.user_ids)}
        rows = positive["user_id"].map(self.user_index).to_numpy()
        columns = positive["parent_asin"].map(self.item_index).to_numpy()
        self.user_items = sparse.csr_matrix(
            (np.ones(len(positive), dtype=np.float32), (rows, columns)),
            shape=(len(self.user_ids), len(self.item_ids)),
            dtype=np.float32,
        )
        self.user_items.sum_duplicates()
        self.user_items.data[:] = 1.0
        self.item_popularity = np.asarray(self.user_items.sum(axis=0)).ravel().astype(np.float32)
        times = pd.to_datetime(positive["timestamp"], utc=True)
        reference = times.max()
        age_days = (reference - times).dt.total_seconds().to_numpy() / 86_400
        recency_weights = np.power(0.5, age_days / 365.0).astype(np.float32)
        recency = np.bincount(columns, weights=recency_weights, minlength=len(self.item_ids))
        self.recency_popularity = recency.astype(np.float32)

        ratings = rating_interactions if rating_interactions is not None else positive_train
        ratings = ratings.loc[ratings["parent_asin"].astype(str).isin(self.item_index)].copy()
        ratings["parent_asin"] = ratings["parent_asin"].astype(str)
        ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
        ratings = ratings.dropna(subset=["rating"])
        sums = ratings.groupby("parent_asin")["rating"].sum()
        counts = ratings.groupby("parent_asin")["rating"].count()
        global_mean = float(ratings["rating"].mean()) if len(ratings) else 4.0
        bayesian = np.full(len(self.item_ids), global_mean, dtype=np.float32)
        prior_strength = 10.0
        for item, index in self.item_index.items():
            count = int(counts.get(item, 0))
            if count:
                bayesian[index] = (float(sums[item]) + prior_strength * global_mean) / (
                    count + prior_strength
                )
        self.bayesian_rating = bayesian
        self.global_rating_mean = global_mean
        self.rating_prior_strength = prior_strength
        self.collaborative_neighbors = self._build_neighbors(positive)
        self.fit_seconds = time.perf_counter() - started
        self.train_interactions = int(len(positive))
        self.train_users = int(len(self.user_ids))
        self.train_items = int(np.count_nonzero(self.item_popularity))
        return self

    def _build_neighbors(self, positive: pd.DataFrame) -> dict[int, list[tuple[int, float]]]:
        item_counts = Counter(
            positive["parent_asin"].astype(str).map(self.item_index).tolist()
        )
        pair_counts: Counter[tuple[int, int]] = Counter()
        ordered = positive.sort_values("timestamp", kind="stable")
        grouped = ordered.groupby("user_id", sort=False)["parent_asin"].agg(list)
        for values in grouped:
            indices = []
            seen = set()
            for value in reversed(values):
                item = self.item_index[str(value)]
                if item not in seen:
                    indices.append(item)
                    seen.add(item)
                    if len(indices) == 50:
                        break
            indices.reverse()
            indices.sort()
            pair_counts.update(combinations(indices, 2))
        neighbors: dict[int, list[tuple[int, float]]] = {}
        for (left, right), count in pair_counts.items():
            similarity = count / math.sqrt(item_counts[left] * item_counts[right])
            neighbors.setdefault(left, []).append((right, similarity))
            neighbors.setdefault(right, []).append((left, similarity))
        for item, values in neighbors.items():
            neighbors[item] = sorted(values, key=lambda pair: (-pair[1], pair[0]))[
                : self.max_neighbors
            ]
        return neighbors

    def _known_history(self, user_id: str) -> np.ndarray:
        row = self.user_index.get(str(user_id))
        if row is None:
            return np.empty(0, dtype=np.int32)
        return self.user_items.indices[
            self.user_items.indptr[row] : self.user_items.indptr[row + 1]
        ]

    def _content_scores(self, history: np.ndarray) -> np.ndarray:
        if not len(history):
            return np.zeros(len(self.item_ids), dtype=np.float32)
        profile = self.item_features[history].sum(axis=0)
        profile = sparse.csr_matrix(profile, dtype=np.float32)
        norm = sparse.linalg.norm(profile)
        if norm:
            profile /= norm
        return (self.item_features @ profile.T).toarray().ravel().astype(np.float32)

    def _collaborative_scores(self, history: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(self.item_ids), dtype=np.float32)
        for item in history:
            for candidate, similarity in self.collaborative_neighbors.get(int(item), ()):
                scores[candidate] += similarity
        return scores

    @staticmethod
    def _scaled(scores: np.ndarray) -> np.ndarray:
        maximum = float(scores.max(initial=0.0))
        return scores / maximum if maximum > 0 else scores

    def _scores_with_fallback(self, user_id: str, model: str) -> tuple[np.ndarray, bool]:
        if model not in MODEL_NAMES:
            raise ValueError(f"Unknown model {model!r}; choose from {MODEL_NAMES}")
        history = self._known_history(user_id)
        if model == "random":
            seed_bytes = hashlib.sha256(f"{self.seed}:{user_id}".encode()).digest()[:8]
            return (
                np.random.default_rng(int.from_bytes(seed_bytes, "big")).random(
                    len(self.item_ids), dtype=np.float32
                ),
                False,
            )
        if model == "popularity":
            return self.item_popularity.copy(), False
        if model == "recency":
            return self.recency_popularity.copy(), False
        if model == "bayesian":
            return self.bayesian_rating.copy(), False
        if model == "content":
            content = self._content_scores(history)
            has_content = bool(np.any(content))
            return (content if has_content else self.item_popularity.copy()), not has_content
        if model == "collaborative":
            collaborative = self._collaborative_scores(history)
            has_collaboration = bool(np.any(collaborative))
            return (
                collaborative if has_collaboration else self.item_popularity.copy(),
                not has_collaboration,
            )
        content = self._scaled(self._content_scores(history))
        collaborative = self._scaled(self._collaborative_scores(history))
        popularity = self._scaled(self.item_popularity)
        popularity_fallback = not bool(np.any(content)) and not bool(np.any(collaborative))
        return (
            (0.45 * content + 0.35 * collaborative + 0.20 * popularity).astype(np.float32),
            popularity_fallback,
        )

    def score_items(self, user_id: str, model: str = "hybrid") -> np.ndarray:
        return self._scores_with_fallback(user_id, model)[0]

    def recommend(
        self, user_id: str, k: int = 10, model: str = "content", exclude_seen: bool = True
    ) -> list[dict[str, Any]]:
        if k <= 0:
            raise ValueError("k must be positive")
        history = self._known_history(user_id)
        scores, popularity_fallback = self._scores_with_fallback(user_id, model)
        if exclude_seen and len(history):
            scores[history] = -np.inf
        count = min(k, int(np.isfinite(scores).sum()))
        if not count:
            return []
        candidates = np.argpartition(scores, -count)[-count:]
        candidates = candidates[np.argsort(scores[candidates])[::-1]]
        cold_user = str(user_id) not in self.user_index
        results = []
        for candidate in candidates:
            item = self.item_ids[int(candidate)]
            title = self.metadata.get(item, {}).get("title", "") or item
            cold_reason = "unseen user" if cold_user else None
            if popularity_fallback:
                reason = "train-only popularity fallback because no usable personalization signal exists"
                cold_reason = cold_reason or "no usable content or co-occurrence signal"
            elif cold_user:
                reason = f"{model} baseline; no user personalization is available"
            elif model == "content":
                reason, cold_reason = "similarity from product title/store/selected details", None
            elif model == "collaborative":
                reason, cold_reason = "co-occurrence in other users' training reviews", None
            elif model == "hybrid":
                reason, cold_reason = "blended content, review co-occurrence, and train popularity", None
            else:
                reason, cold_reason = f"{model} baseline", None
            results.append(
                {
                    "item_id": item,
                    "title": title,
                    "score": float(scores[candidate]),
                    "reason": reason,
                    "cold_start_reason": cold_reason,
                }
            )
        return results

    def similar_items(self, item_id: str, k: int = 10) -> list[dict[str, Any]]:
        if k <= 0:
            raise ValueError("k must be positive")
        index = self.item_index.get(str(item_id))
        known_profile = index is not None and self.item_features.getrow(index).nnz > 0
        if known_profile:
            scores = (self.item_features @ self.item_features.getrow(index).T).toarray().ravel()
            scores[index] = -np.inf
            reason = "cosine similarity from product title/store/selected details"
            cold_reason = None
        else:
            scores = self.item_popularity.copy()
            if index is not None:
                scores[index] = -np.inf
            reason = "train-only popularity fallback; no usable product text"
            cold_reason = "unknown seed item" if index is None else "seed has no usable metadata text"
        count = min(k, int(np.isfinite(scores).sum()))
        if not count:
            return []
        candidates = np.argpartition(scores, -count)[-count:]
        candidates = candidates[np.argsort(scores[candidates])[::-1]]
        return [
            {
                "item_id": self.item_ids[int(candidate)],
                "title": self.metadata.get(self.item_ids[int(candidate)], {}).get("title", "")
                or self.item_ids[int(candidate)],
                "score": float(scores[candidate]),
                "reason": reason,
                "cold_start_reason": cold_reason,
            }
            for candidate in candidates
        ]

    def save(self, artifact_dir: Path) -> None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(artifact_dir / "item_features.npz", self.item_features, compressed=True)
        state = self.__dict__.copy()
        del state["item_features"]
        state.pop("vectorizer", None)
        joblib.dump(state, artifact_dir / "index.joblib", compress=3)

    @classmethod
    def load(cls, artifact_dir: Path) -> "RecommendationIndex":
        state = joblib.load(artifact_dir / "index.joblib")
        instance = cls(
            seed=state["seed"],
            max_features=state["max_features"],
            max_neighbors=state["max_neighbors"],
        )
        instance.__dict__.update(state)
        instance.item_features = sparse.load_npz(artifact_dir / "item_features.npz").tocsr()
        return instance
