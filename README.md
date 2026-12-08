# WANDS Hard-Query Search Engine

Search relevance system built on [Wayfair's WANDS dataset](https://github.com/wayfair/WANDS), targeting hard queries: long-tail, vague, style-based, and price-constrained searches.

## Live Demo

**URL:** https://wands-search-356824442623.us-central1.run.app

## Results

### Final Test Set (72 queries, run once)

| Pipeline | NDCG@10 | MRR | Recall@100 |
|---|---|---|---|
| BM25 (baseline) | 0.6547 | 0.8164 | 0.3641 |
| **Full pipeline** | **0.6914** | **0.8629** | **0.3373** |

**+5.6% NDCG@10 over BM25 on held-out test queries.**

### Validation Set (72 queries, used for development)

| Pipeline Stage | NDCG@10 | MRR | Recall@100 | vs BM25 |
|---|---|---|---|---|
| BM25 (baseline) | 0.6098 | 0.7777 | 0.3066 | — |
| Dense zero-shot (MiniLM-L6-v2) | 0.5943 | 0.7997 | 0.2735 | -2.5% |
| Hybrid RRF (BM25 + dense) | 0.6709 | 0.8379 | 0.3152 | +10.0% |
| Hybrid + LambdaMART reranker | 0.7233 | 0.8417 | 0.8017 | +18.6% |
| **Full pipeline (+ LLM)** | **0.7359** | **0.8486** | 0.8092 | **+20.7%** |

### Deployed Latency (Cloud Run, 2 vCPU / 4GB)

| Metric | Value |
|---|---|
| p50 | 496ms |
| p95 | 2,322ms |

### Where It Still Fails

| Failure Cause | Count (top 20) | Avg NDCG |
|---|---|---|
| Brand/model name gaps | 5 | 0.17 |
| Ambiguous/vague queries | 4 | 0.08 |
| Specific attribute combos | 6 | 0.24 |
| Cross-category queries | 3 | 0.38 |
| Near-synonym mismatch | 2 | 0.47 |

Full error analysis and business framing in [docs/writeup.md](docs/writeup.md).

## Architecture

```
Query ──► Hard-Query Router
              │
              ├─ hard ──► LLM Parser (Claude Haiku) ──► Structured Constraints
              │                                              │
              └─ easy ──────────────────────────────────────► │
                                                             ▼
Query ──► BM25 Retriever ──┐                          Constraint Boosts
                           ├─► Hybrid RRF ──► Feature Builder ──► LambdaMART ──► Results
Query ──► Dense Retriever ─┘                                                      │
                                                                                  ▼
                                                                     LLM Explainer (optional)
```

## Dataset

- **Source:** [Wayfair WANDS](https://github.com/wayfair/WANDS)
- ~42,994 products, 480 queries, ~233K human relevance judgments
- Graded relevance: Exact=2, Partial=1, Irrelevant=0
- Split by query_id (seed=42): 336 train / 72 val / 72 test

## Quick start

```bash
make setup            # create venv and install deps (uses uv)
make data             # download WANDS + run processing pipeline
make eval MODEL=bm25  # run eval harness
make test             # pytest
make lint             # ruff linter
make serve            # run FastAPI locally on port 8000
make docker           # build + run Docker container
```

## Deploy to GCP Cloud Run

Prerequisites: `gcloud` CLI installed, a GCP project with billing enabled.

```bash
# 1. Set project and configure Docker auth
gcloud config set project YOUR_PROJECT_ID
gcloud auth configure-docker gcr.io

# 2. Create Artifact Registry repo (first time only)
gcloud artifacts repositories create gcr.io \
  --repository-format=docker --location=us

# 3. Build and push image via Cloud Build
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/wands-search --timeout=1200

# 4. Deploy to Cloud Run
gcloud run deploy wands-search \
  --image gcr.io/YOUR_PROJECT_ID/wands-search \
  --platform managed \
  --region us-central1 \
  --memory 4Gi \
  --cpu 2 \
  --port 8080 \
  --allow-unauthenticated \
  --set-env-vars "ANTHROPIC_API_KEY=your-key,APP_ROOT=/app" \
  --cpu-boost \
  --no-cpu-throttling \
  --min-instances 1
```

## Project structure

```
src/wands/
  data/       # PySpark processing, splits, BigQuery loader
  eval/       # metrics (NDCG, MRR, Recall), eval runner
  retrieval/  # bm25.py, dense.py, hybrid.py, train_dense.py
  rerank/     # features.py, ltr.py, pipeline.py
  llm/        # query_parser.py, explainer.py, router.py, pipeline.py
  serving/    # app.py (FastAPI), ui.html
  utils/      # paths.py (shared path resolution)
tests/        # unit tests for metrics, serving, eval gate
scripts/      # load_test.py
results/      # experiment result JSONs
sql/          # BigQuery analysis queries
notebooks/    # EDA
docs/         # decisions, progress notes, writeup
```

## LLM cost

| Component | Cost per 1,000 queries |
|---|---|
| Query parser (Claude Haiku 5.5) | $0.13 |
| Explainer (top-1 per query) | $0.10 |
| Total | $0.23 |
| With router (33% hard) | ~$0.08 |
