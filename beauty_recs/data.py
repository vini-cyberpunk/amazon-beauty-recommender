from __future__ import annotations

import gzip
import hashlib
import json
import logging
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)
REVIEW_NAME = "All_Beauty.jsonl.gz"
META_NAME = "meta_All_Beauty.jsonl.gz"
DATA_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
REVIEW_COLUMNS = (
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "user_id",
    "timestamp",
    "verified_purchase",
)
MODEL_REVIEW_COLUMNS = (
    "rating",
    "asin",
    "parent_asin",
    "user_id",
    "timestamp",
    "verified_purchase",
)
META_COLUMNS = (
    "parent_asin",
    "title",
    "store",
    "details",
    "has_features",
    "has_description",
    "has_price",
    "has_categories",
    "has_bought_together",
    "has_details",
)
REQUIRED_REVIEW_COLUMNS = set(MODEL_REVIEW_COLUMNS)


def locate_dataset(data_dir: Path) -> tuple[Path, Path]:
    """Find both official data files, preferring data/raw over the data root."""
    for folder in (data_dir / "raw", data_dir):
        reviews, metadata = folder / REVIEW_NAME, folder / META_NAME
        if reviews.is_file() and metadata.is_file():
            return reviews, metadata
    raise FileNotFoundError(
        f"Could not find {REVIEW_NAME} and {META_NAME} in {data_dir} or {data_dir / 'raw'}; "
        "run `beauty-recs download`."
    )


def _read_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc


def _review_dedup_digest(row: dict[str, Any]) -> bytes:
    values = []
    for column in REVIEW_COLUMNS:
        value = row.get(column)
        if column == "verified_purchase" and value is not None:
            value = bool(value)
        elif column in {"rating", "timestamp"} and value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                pass
            else:
                value = int(number) if column == "timestamp" and number.is_integer() else number
        values.append(value)
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).digest()


def load_reviews(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load compact interaction columns while deduplicating exact source records."""
    rows: list[dict[str, Any]] = []
    seen: set[bytes] = set()
    raw_count = 0
    exact_duplicates = 0
    for row in _read_jsonl(path):
        raw_count += 1
        missing = REQUIRED_REVIEW_COLUMNS.difference(row)
        if missing:
            raise ValueError(f"Review row {raw_count} is missing required columns: {sorted(missing)}")
        digest = _review_dedup_digest(row)
        if digest in seen:
            exact_duplicates += 1
            continue
        seen.add(digest)
        rows.append({column: row.get(column) for column in MODEL_REVIEW_COLUMNS})
    frame = pd.DataFrame.from_records(rows, columns=MODEL_REVIEW_COLUMNS)
    if frame.empty:
        raise ValueError(f"No reviews found in {path}")
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce")
    frame["verified_purchase"] = frame["verified_purchase"].fillna(False).astype(bool)
    frame = frame.dropna(subset=["rating", "timestamp", "user_id", "parent_asin"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    return frame, {"raw_review_rows": raw_count, "exact_duplicate_rows": exact_duplicates}


def load_metadata(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in _read_jsonl(path):
        if not row.get("parent_asin"):
            continue
        details = row.get("details")
        rows.append(
            {
                "parent_asin": str(row["parent_asin"]),
                "title": row.get("title") or "",
                "store": row.get("store") or "",
                "details": details if isinstance(details, dict) else {},
                "has_features": bool(row.get("features")),
                "has_description": bool(row.get("description")),
                "has_price": row.get("price") is not None,
                "has_categories": bool(row.get("categories")),
                "has_bought_together": bool(row.get("bought_together")),
                "has_details": bool(details),
            }
        )
    frame = pd.DataFrame.from_records(rows, columns=META_COLUMNS)
    if frame.empty:
        raise ValueError(f"No product metadata found in {path}")
    if frame["parent_asin"].duplicated().any():
        frame = frame.drop_duplicates("parent_asin", keep="last")
    return frame


def normalize_interactions(reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep the latest review per user/product pair; ratings are not purchase counts."""
    required = {"user_id", "parent_asin", "rating", "timestamp"}
    missing = required.difference(reviews.columns)
    if missing:
        raise ValueError(f"Reviews are missing required columns: {sorted(missing)}")
    ordered = reviews.sort_values(["timestamp"], kind="stable")
    pair_sizes = ordered.groupby(["user_id", "parent_asin"], sort=False).size()
    duplicates = int((pair_sizes > 1).sum())
    excess = int((pair_sizes - 1).clip(lower=0).sum())
    unique = ordered.drop_duplicates(["user_id", "parent_asin"], keep="last").reset_index(drop=True)
    return unique, {
        "repeated_user_item_pairs": duplicates,
        "collapsed_repeat_rows": excess,
        "unique_user_item_pairs": len(unique),
    }


def temporal_split(
    interactions: pd.DataFrame, cutoff: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Use only positive train interactions and one earliest post-cutoff positive per user."""
    boundary = pd.Timestamp(cutoff, tz="UTC")
    positive = interactions.loc[interactions["rating"] >= 4].copy()
    train = positive.loc[positive["timestamp"] < boundary].copy()
    later = positive.loc[positive["timestamp"] >= boundary].sort_values(
        ["timestamp", "user_id"], kind="stable"
    )
    train_users = set(train["user_id"].unique())
    targets = later.drop_duplicates("user_id", keep="first")
    eligible = targets.loc[targets["user_id"].isin(train_users)].copy()
    eligible_users = set(eligible["user_id"])
    all_test_users = set(targets["user_id"])
    if train.empty:
        raise ValueError(f"No positive training interactions before cutoff {cutoff}")
    audit = {
        "cutoff_utc": boundary.isoformat(),
        "positive_train_interactions": int(len(train)),
        "post_cutoff_positive_users": int(len(all_test_users)),
        "returning_test_users": int(len(eligible_users)),
        "post_cutoff_users_without_train_history": int(len(all_test_users - train_users)),
        "temporal_user_overlap": int(len(eligible_users)),
        "test_targets": int(len(eligible)),
        "train_users": int(len(train_users)),
        "train_items": int(train["parent_asin"].nunique()),
    }
    return train.reset_index(drop=True), eligible.reset_index(drop=True), audit


def audit_dataset(
    reviews: pd.DataFrame,
    metadata: pd.DataFrame,
    load_audit: dict[str, int],
    interactions: pd.DataFrame,
    pair_audit: dict[str, int],
    cutoff: str,
) -> dict[str, Any]:
    review_items = set(reviews["parent_asin"].astype(str).unique())
    metadata_items = set(metadata["parent_asin"].astype(str).unique())
    train, targets, temporal = temporal_split(interactions, cutoff)
    train_items = set(train["parent_asin"].astype(str))
    titles = metadata["title"].fillna("").astype(str)
    lengths = titles.str.len()
    out_of_domain_terms = ("leather", "tattoo", "piercing", "plunger", "automotive")
    flagged_titles = [
        title[:180]
        for title in titles
        if any(term in title.casefold() for term in out_of_domain_terms)
    ]
    title_noise = titles.str.contains(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", regex=True).sum()
    whitespace_noise = titles.str.contains(r"^\s|\s$|\s{2,}", regex=True).sum()
    return {
        **load_audit,
        **pair_audit,
        "review_rows_after_exact_dedup": int(len(reviews)),
        "unique_review_products": len(review_items),
        "metadata_products": len(metadata_items),
        "review_product_join_coverage": (
            len(review_items & metadata_items) / len(review_items) if review_items else 0.0
        ),
        "orphan_review_products": len(review_items - metadata_items),
        "orphan_review_rows": int((~reviews["parent_asin"].astype(str).isin(metadata_items)).sum()),
        "distinct_users": int(reviews["user_id"].nunique()),
        "users_with_multiple_distinct_products": int(
            (interactions.groupby("user_id")["parent_asin"].nunique() >= 2).sum()
        ),
        "title_length_mean": float(lengths.mean()),
        "title_length_median": float(lengths.median()),
        "title_length_p95": float(lengths.quantile(0.95)),
        "title_control_character_rows": int(title_noise),
        "title_whitespace_noise_rows": int(whitespace_noise),
        "out_of_domain_title_flag_count": len(flagged_titles),
        "out_of_domain_title_examples": flagged_titles[:10],
        "metadata_store_coverage": float(metadata["store"].astype(bool).mean()),
        "metadata_feature_coverage": float(metadata["has_features"].mean()),
        "metadata_description_coverage": float(metadata["has_description"].mean()),
        "metadata_price_coverage": float(metadata["has_price"].mean()),
        "metadata_category_coverage": float(metadata["has_categories"].mean()),
        "metadata_bought_together_coverage": float(metadata["has_bought_together"].mean()),
        "metadata_details_coverage": float(metadata["has_details"].mean()),
        "temporal": temporal,
        "test_item_cold_start_rate": (
            float((~targets["parent_asin"].isin(train_items)).mean()) if len(targets) else 0.0
        ),
        "verified_purchase_share": float(reviews["verified_purchase"].mean()),
        "positive_rating_threshold": "rating >= 4; unverified reviews included with no extra weight",
        "repeat_pair_policy": "latest timestamp per (user_id, parent_asin); exact 8-field rows removed first",
    }


def download_dataset(data_dir: Path) -> tuple[Path, Path]:
    try:
        return locate_dataset(data_dir)
    except FileNotFoundError:
        pass
    target = data_dir / "raw"
    target.mkdir(parents=True, exist_ok=True)
    existing = target / REVIEW_NAME, target / META_NAME
    if all(path.is_file() for path in existing):
        LOGGER.info("Reusing existing dataset at %s", target)
        return existing
    for name in (REVIEW_NAME, META_NAME):
        destination = target / name
        if destination.is_file() and destination.stat().st_size:
            continue
        url = f"{DATA_URL}/review_categories/{name}" if name == REVIEW_NAME else (
            f"{DATA_URL}/meta_categories/{name}"
        )
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "beauty-recs/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            with gzip.open(temporary, "rt", encoding="utf-8") as stream:
                first = json.loads(next(stream))
            required = REQUIRED_REVIEW_COLUMNS if name == REVIEW_NAME else {"parent_asin", "title"}
            missing = required.difference(first)
            if missing:
                raise ValueError(f"Downloaded {name} has invalid schema; missing {sorted(missing)}")
            temporary.replace(destination)
        except (urllib.error.URLError, OSError, StopIteration, json.JSONDecodeError, ValueError) as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Unable to download and validate {url}: {exc}") from exc
    return target / REVIEW_NAME, target / META_NAME
