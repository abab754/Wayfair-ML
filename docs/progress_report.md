# WANDS Search Engine: Progress Report

## What's Done

### Sprint 0: Setup
Repo scaffold, dependency management (uv + Python 3.12), CI pipeline (ruff linting + pytest on GitHub Actions), Makefile with standard commands. Chose JSON files over MLflow for experiment tracking.

### Sprint 1: Data Pipeline + Eval Harness + BM25 Baseline
Built a PySpark processing job that cleans raw WANDS TSVs into parquet with a combined `search_text` field. Loaded data into BigQuery with 5 analysis queries. Created a fixed train/val/test split (by query ID, fixed seed), with 72 val queries used for all tuning.

Implemented NDCG@k, MRR, and Recall@k metrics with 11 unit tests. The eval runner accepts any retriever with a `search(query, k)` interface and outputs per-query-class breakdowns with latency.

**BM25 baseline: NDCG@10=0.6098, MRR=0.7777, Recall@100=0.3066.** EDA identified failure categories where keyword matching breaks down (Bookcases, Desks, Vanities all scored 0.0).

### Sprint 2: Dense + Hybrid Retrieval
Zero-shot `all-MiniLM-L6-v2` with FAISS scored NDCG@10=0.5943. Fine-tuning degraded results (0.2865) due to insufficient training queries (only 336). Hybrid retrieval via Reciprocal Rank Fusion (BM25 + zero-shot dense, k=100) achieved **NDCG@10=0.6709** (+10% over BM25). Every BM25-failure category improved.

### Sprint 3: Learning-to-Rank Reranker (Just Completed)
Built a 10-feature LambdaMART reranker (LightGBM) on top of hybrid retrieval. Features include BM25/dense scores, text overlap metrics, category match, and product metadata (ratings, review counts). Feature generation was split into 3 subprocess stages to work within 18GB local RAM, with heavy compute offloaded to a GCP VM (~$0.10 cost).

**Final result: NDCG@10=0.7233** (+7.8% over hybrid, +18.6% over BM25 baseline). Recall@100 jumped to 0.8017 due to the expanded candidate pool. Top feature by importance: `product_name_overlap` (whether query terms appear in the product name).

### Results Summary

| Stage | NDCG@10 | MRR | Recall@100 | vs. BM25 |
|---|---|---|---|---|
| BM25 | 0.6098 | 0.7777 | 0.3066 | - |
| Hybrid RRF | 0.6709 | 0.8379 | 0.3152 | +10.0% |
| **Hybrid + LTR** | **0.7233** | **0.8417** | **0.8017** | **+18.6%** |

## What's Left

### Sprint 4: LLM Query Understanding (Next Up)
Use an LLM to parse hard queries into structured constraints (price, style, room, material) and generate grounded explanations for search results. Includes a router to skip LLM calls for simple queries, hallucination testing, and cost tracking.

### Sprint 5: Deployment
FastAPI serving endpoint, Docker container, GCP Cloud Run deployment, CI eval gate, simple search UI, and load testing (p50/p95 latency).

### Sprint 6: Analysis and Write-up
Final test-set evaluation (run once), error analysis on 20 remaining failures, business impact framing (NDCG lift to estimated revenue), and the technical write-up with a non-technical summary.
