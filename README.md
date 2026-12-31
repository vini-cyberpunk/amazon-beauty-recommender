# Amazon Beauty Recommender

Local, CPU-first recommendation for the Amazon Reviews 2023 `All_Beauty`
catalog.

## Problem and data

This project supports three realistic tasks: related-item retrieval for any
catalog product, next-positive-review ranking for returning reviewers, and
explicit popularity fallbacks for unseen users or items. Reviews are a biased
sample of feedback—not complete purchase histories—so co-review is not called
co-purchase.

The local source files contain 701,528 reviews and 112,590 product metadata
records. The original [EDA notebook](notebooks/01_eda.ipynb) is preserved. Its
findings drive the modeling choices:

- There are 631,986 reviewers; 93.22% reviewed only one distinct product (93.19%
  before per-pair dedup). A 5-core would discard most users and distort this
  problem. 42,823 users reviewed at least two distinct products.
- Exact deduplication of the source's eight review fields removes 7,276 rows,
  leaving 694,252. All 112,565 distinct reviewed `parent_asin` values join to
  metadata (100% product coverage; zero orphan products). Repeated reviewer /
  product pairs are collapsed to their latest timestamp.
- Ratings are skewed: 59.98% are five stars, 71.31% are four or five stars;
  90.52% are verified. The model uses `rating >= 4` as a positive interaction;
  1–3 star reviews do not create positive edges. Verified status is neither a
  filter nor a weight.
- All metadata titles are populated (mean 113.6 characters; median 114; p95
  195); 77 contain leading/trailing/repeated whitespace, with no control
  characters. A simple keyword audit flags 3,077 possibly out-of-domain titles
  (e.g. leather conditioner and tattoo supplies); this is a noise audit, not a classifier.
  Store and details are populated for 89.94% and 95.99% of products, while
  features are empty for 84.57%, descriptions for 82.98%, prices missing for
  84.28%, categories are empty, and `bought_together` is null.
- Reviews span 2000-11 through 2023-09, with a large 2020–2021 peak and lower
  2022–2023 volume. `meta.average_rating` and `meta.rating_number` are excluded:
  they are global snapshots and would leak future feedback.

## System and evaluation

```text
official JSONL.GZ -> schema/dedup audit -> global temporal split
  -> sparse train-only index -> full-catalog ranking/evaluation
  -> versioned reloadable artifacts -> CLI / local Streamlit demo
```

The default UTC cutoff is **2022-01-01**. Training uses positive interactions
before the cutoff. For each returning user, the test target is their earliest
positive interaction on or after it; only users with positive training history
are included in ranking metrics. This yielded 444,867 positive training
interactions and 2,712 test users from 47,167 post-cutoff positive users. Of
those targets, 45.58% were items with no positive training interactions.

Every ranking is over the full 112,590-item catalog, excluding only that user's
positive training history (no sampled negatives). We report macro Recall,
HitRate, NDCG and MRR at K=5/10/20; with one target per user, Recall and HitRate
coincide. Beyond-accuracy measures are catalog coverage@20, long-tail share@20
(fewer than five positive training reviewers), and mean intra-list content
diversity@10. Slices distinguish low-history (1–2 train products) vs. warm
(3+) users and head (5+ train reviewers) vs. tail/cold targets.

The index uses sparse TF-IDF over product title, non-placeholder store, and
selected brand/material/color/type details; sparse item co-review neighbors
(at most 100 per item; users capped at their latest 50 products); and
pre-cutoff popularity, recency-weighted popularity, and Bayesian rating
baselines (Bayesian statistics use training-period review stars only). A fixed
content/CF/popularity hybrid is also evaluated. Review titles/text and the
target review never enter features. No dense item-item matrix is built.
Cold-start requests return structured scores, explanations, and fallback
reasons. The simpler **content** model is the serving default: it leads Recall
at 5/10 and NDCG@10; the hybrid is stronger at Recall@20, so both remain
available.

### Verified full-data results

One real run on the local source files, cutoff 2022-01-01; metrics are
percentages except diversity (0–1) and latency (ms/query). Random is the
fixed-seed baseline. Full report, audit, and run examples:
[reports/real_run.json](reports/real_run.json).

| Model | Recall@5 | Recall@10 | Recall@20 | NDCG@10 | MRR@10 | Coverage@20 | Long-tail@20 | Diversity@10 | Mean score+rank ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 38.32% | 83.71% | 0.993 | 0.71 |
| Popularity | 0.29% | 0.74% | 1.51% | 0.29% | 0.15% | 0.02% | 0.00% | 0.987 | 0.34 |
| Recency popularity | 0.85% | 1.11% | 2.43% | 0.73% | 0.61% | 0.02% | 0.00% | 0.992 | 0.34 |
| Bayesian rating | 0.15% | 0.15% | 0.22% | 0.08% | 0.06% | 0.02% | 0.00% | 0.988 | 0.30 |
| Content (served) | **1.88%** | **2.36%** | 2.69% | **1.45%** | **1.17%** | 29.25% | **75.20%** | 0.684 | 18.56 |
| Collaborative | 0.26% | 0.52% | 1.00% | 0.25% | 0.17% | 7.18% | 48.06% | 0.983 | 2.47 |
| Hybrid | 1.59% | 2.29% | **3.02%** | 1.36% | 1.08% | 23.14% | 56.31% | 0.815 | 18.84 |

Content Recall@10 was 2.60% for 2,307 low-history users and 0.99% for 405 warm
users; it was 2.94% on 954 head-item targets and 2.05% on 1,758 tail/cold
targets. These are one-cutoff offline results, not a claim of production lift.

Index fitting took **28.14 s** (with background CPU load); saved artifacts occupy
**40,578,851 bytes** (down from 43.4 MB after removing the unused pickled
vectorizer); the numeric sparse payload estimate is **39,707,668 bytes**.
In the table above, **`18.56 ms`** (`mean score+rank ms`) and the prior
200-query timing (**`19.98 ms` mean / `28.58 ms` p95**) reflect an **idle-CPU
run**. The latest full-pipeline JSON ([reports/real_run.json](reports/real_run.json),
measured across all `2,712` evaluation queries under pipeline load) records
**`61.76 ms` mean (`183.31 ms` p95)** for content scoring (`61.75 ms` /
`181.56 ms` hybrid; `94.63 ms` mean / `190.72 ms` p95 across 200 end-to-end
`request_latency` calls).
The report and versioned artifact manifest contain the exact configuration
and metrics.

### Examples from the real run

Scores below are model scores, not probabilities.

1. **Related products** — seed *Oral-B Professional Care Deluxe Electric
   Toothbrush* (`B0002KHT8Y`): *Oral-B Professional Care Deluxe Electric
   Toothbrush* (`B0016MQVZO`, **0.9716**); *Oral-B Professional Care 1000 Power
   Toothbrush* (`B0015R1W2M`, **0.5620**). Explanation: title/store/details
   cosine similarity.
2. **Returning reviewer** — two positive training products: *Oral-B
   Professional Care Deluxe Electric Toothbrush* (`B0016MQVZO`, **0.6907**);
   *Philips Norelco 7775X Cool Skin Lotion Dispensing Shaver* (`B0007VW9HO`,
   **0.6907**). Explanation: product-content similarity.
3. **Unseen user** — hybrid popularity-weighted cold-start (scaled `0.20 * pop`): *Salux Nylon Japanese
   Beauty Skin Bath Wash Cloth/towel* (`B085BB7B1M`, **0.2000**); *Godefroy
   Tint Kit for Spot Coloring* (`B0BM4GX6TT`, **0.1477**). The cold-start
   reason is returned with each recommendation.

## Install and run

Python 3.10–3.12; CPU only. The test suite uses a tiny deterministic fixture.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,demo]'
.venv/bin/python -m pytest
```

The raw dataset is not committed. The loader reuses a complete pair in either
`data/` or `data/raw/`; otherwise the download command fetches and validates
the official UCSD/McAuley files into `data/raw/`.

```bash
.venv/bin/beauty-recs download
.venv/bin/beauty-recs --verbose run --data-dir data --artifact-dir artifacts/latest --cutoff 2022-01-01
```

After training, the CLI loads the saved index without retraining:

```bash
.venv/bin/beauty-recs similar --item B00YQ6X8EO --k 3
.venv/bin/beauty-recs recommend --user USER_ID --k 10 --model content
.venv/bin/beauty-recs recommend --user UNKNOWN-DEMO-USER --k 3
.venv/bin/beauty-recs demo --artifact-dir artifacts/latest
```

Runs are versioned under `artifacts/run-*`; `artifacts/LATEST` is the local
pointer. `data/`, `artifacts/`, caches, and serialized model files are ignored
by Git. The Streamlit UI is local-only; install `.[demo]` (included above).

## Limitations and citation

Reviews are not purchases; single-review sparsity leaves only 2,712 qualifying
returning-user test cases; catalog metadata includes out-of-domain/noisy items;
and one historical cutoff cannot establish performance under other periods.
Content breadth comes with less precision than a head-heavy popularity list.
The bounded sparse index trades some collaborative recall for laptop-scale
memory and interactive CPU latency.

Dataset: Hou, Yupeng, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, and Julian
McAuley (2024). “Bridging Language and Items for Retrieval and Recommendation.”
[arXiv:2403.03952](https://arxiv.org/abs/2403.03952). Dataset documentation:
[Amazon Reviews'23](https://amazon-reviews-2023.github.io/).