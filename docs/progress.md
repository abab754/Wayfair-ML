# Sprint Progress

## Sprint 0 — Setup

Scaffolded repo structure, pyproject.toml, Makefile, .gitignore, and CI config. Chose JSON over MLflow for experiment tracking. Set up uv with Python 3.12. `make setup && make test && make lint` all pass.

## Sprint 1 — Data pipeline + eval harness + BM25 baseline

Built PySpark data processing job that cleans raw WANDS TSVs and produces parquet files with a combined `search_text` field (name + class + category hierarchy + features). Loaded data into BigQuery and wrote 5 analysis queries covering label distribution, query classes, products per category, hardest queries, and rating/review stats.

Implemented custom evaluation metrics (NDCG@k, MRR, Recall@k) with 11 unit tests on hand-computed examples. Built an eval runner that takes any retriever with a `search(query, k)` interface and produces per-query-class metric breakdowns with latency tracking.

BM25 baseline using `rank_bm25.BM25Okapi`: NDCG@10=0.6098, MRR=0.7777, Recall@100=0.3066 on 72 val queries. EDA notebook identified failure categories: Bookcases, Cabinet/Drawer Pulls, Candle Holders, Desks, Vanities all scored NDCG@10=0.0 — queries where product text lacks the exact keywords users search for.

**Surprise:** BM25 is remarkably strong on WANDS. Most queries are product-type queries (e.g., "dining chairs") where keyword matching works well. The hard cases are semantic/style queries where lexical overlap breaks down.

## Sprint 2 — Dense + hybrid retrieval

Evaluated zero-shot `all-MiniLM-L6-v2` with FAISS: NDCG@10=0.5943, MRR=0.7997. Dense retrieval has higher MRR than BM25 (better at surfacing the first relevant result) but lower NDCG@10 and Recall@100 overall. It improved several BM25-failure categories (Bookcases 0.0->0.33, Desks 0.0->0.18).

Attempted fine-tuning with TripletLoss and BM25-mined hard negatives (~14.5K triplets, 2 epochs). Model degraded significantly (NDCG@10=0.2865). Root cause: only 336 training queries provide insufficient diversity for contrastive learning. Documented as honest result.

Hybrid retrieval via Reciprocal Rank Fusion (RRF) combining BM25 + zero-shot dense: NDCG@10=0.6709 (+10.0% over BM25), MRR=0.8379, Recall@100=0.3152. Swept RRF k parameter (10–150) on val; k=100 was optimal. Built full ablation table sliced by query class across all 4 models.

**Surprise:** The complementarity of BM25 and dense retrieval is striking. Categories where BM25 scored 0.0 (Bookcases, Desks, Vanities) all improved with hybrid. The biggest single-category gain was Beds: 0.61 → 1.00. A few regressions exist (Sofas, Area Rugs) worth investigating in Sprint 3.

## Sprint 3 — Learning-to-rank reranker

Added `get_scores()` methods to BM25 and Dense retrievers so features can be extracted per candidate. Built a 10-feature LambdaMART reranker (LightGBM lambdarank) with: bm25_score, dense_score, query_token_overlap, product_name_overlap, category_match, average_rating, review_count, rating_count, search_text_len, description_len.

Feature generation was split into 3 subprocess stages to avoid OOM on a 18GB local machine: (1) BM25 candidates + scores, (2) dense scores, (3) text/metadata features. Stages 1-3 were run on a GCP e2-highmem-2 VM (16GB RAM, ~$0.10 total cost). Training produced 56K train rows and 12K val rows across 72 val queries.

Results on val (72 queries):

| Model | NDCG@10 | MRR | Recall@100 |
|---|---|---|---|
| BM25 | 0.6098 | 0.7777 | 0.3066 |
| Hybrid RRF | 0.6709 | 0.8379 | 0.3152 |
| **Hybrid + LTR** | **0.7233** | **0.8417** | **0.8017** |

Feature importance (gain): product_name_overlap (5548) >> dense_score (2399) >> query_token_overlap (1692) >> bm25_score (1633) >> category_match (945) >> description_len (601) >> search_text_len (476) >> review_count (395) >> rating_count (310) >> average_rating (167).

**Surprise:** product_name_overlap dominates feature importance — whether query terms appear in the product name matters far more than raw retriever scores. Recall@100 jumped from 0.32 to 0.80 because the LTR pipeline uses a union of BM25+dense top-100 candidates (~170 per query), vastly expanding the candidate pool. Latency not measured locally due to OOM; will measure when deploying (Sprint 5).

## Sprint 4 — LLM query understanding + grounded explanations

Built an LLM-powered query understanding layer using the Claude API (Haiku 5.5 model) with four components:

**1. Query Parser** (`src/wands/llm/query_parser.py`): Sends raw queries to Claude with structured JSON output to extract constraints: product_type, style, room, color, material, price_min/max, brand, size. Uses `output_config.format` with a JSON schema for guaranteed valid output. Effort set to `low` since this is simple extraction.

**2. Hard-Query Router** (`src/wands/llm/router.py`): Heuristic classifier that identifies "hard" queries based on: price words ($, under, cheap), style words (modern, rustic, farmhouse), room words (bathroom, outdoor), vague words (something, looking for), or length (5+ words). Of 72 val queries, 24 (33%) are classified as hard. Only hard queries are sent to the LLM, saving 67% of API calls.

**3. Grounded Explainer** (`src/wands/llm/explainer.py`): Generates one-line "why this matches" explanations for top results using only product attributes. The prompt explicitly prohibits inventing features. Explanations correctly identify poor matches (e.g., "This is a poor match: the Rustic Oak Bar Stool is a rustic, distressed solid oak bar stool, not a modern desk chair.").

**4. Constraint Boosting Pipeline** (`src/wands/llm/pipeline.py`): Applies parsed constraints as score boosts on top of LTR-ranked candidates. Matching product_type in the name/category gives +1.0, style match +0.8, color/material +0.7, etc. Price violations receive a penalty of -1.5.

### Eval results (val, 72 queries)

| Pipeline | NDCG@10 | MRR | Recall@100 | vs LTR |
|---|---|---|---|---|
| LTR baseline | 0.7233 | 0.8417 | 0.8017 | -- |
| LLM + router (24 queries to LLM) | 0.7262 | 0.8432 | 0.8102 | +0.4% |
| LLM all queries | **0.7359** | **0.8486** | 0.8092 | **+1.7%** |

Hard vs easy breakdown:

| Pipeline | Hard NDCG@10 (n=24) | Easy NDCG@10 (n=48) |
|---|---|---|
| LTR baseline | 0.7549 | 0.7075 |
| LLM + router | 0.7636 | 0.7075 |
| LLM all | 0.7636 | 0.7220 |

The LLM layer improves hard queries by +1.2% NDCG when routed, and also improves easy queries when applied universally (+2.0%). The router successfully avoids hurting easy queries (unchanged at 0.7075 when skipped).

### Hallucination audit

Ran 72 (query, top-1 product) explanation pairs through a hallucination checker (also Claude Haiku 5.5):

- Grounded: 61/72 (84.7%)
- Hallucinated: 11/72 (15.3%)

Most flagged "hallucinations" are borderline: the checker flags negative assertions about missing features ("not a Moen-branded product"), claims about query matching rather than product attributes, and truncated outputs. True product-attribute fabrication is rare: only 2-3 of 11 cases involved an actual unsupported claim about a product feature.

### Cost

| Component | Cost per 1,000 queries |
|---|---|
| Query parser | $0.13 |
| Explainer (top-1 per query) | $0.10 |
| Total (parser + explainer) | $0.23 |

Using Haiku 5.5 at $0.10/$0.50 per MTok with effort=low keeps costs extremely low. With the router, only 33% of queries go to the LLM, reducing effective cost to ~$0.08 per 1,000 queries for parsing alone.

### Caching

Both parser and explainer use in-memory caches keyed on (query) and (query, product_id) respectively. Repeated identical queries return instantly with zero API cost. For production, this would be replaced with Redis or similar.

**Surprise:** The LLM helps even on "easy" queries. Applying constraint parsing universally gives a +2.0% NDCG lift on easy queries. The router's value is primarily cost savings, not quality improvement. The structured output format with JSON schema guarantees well-formed responses, but occasional parse failures still occur (~2% of calls) and need graceful fallback. Hallucination rate is higher than expected at 15.3%, but most flags are false positives from the strict checker rather than actual fabricated claims.

## Sprint 5 — Ship it

Deployed the full search pipeline as a FastAPI service on GCP Cloud Run. The `/search` endpoint runs the complete pipeline: hybrid retrieval (BM25 + dense) → LambdaMART reranking → LLM constraint boosting (for hard queries) → results with optional explanations. A simple HTML search UI is served at `/` with dark/light mode, example queries, and expandable explanations.

Key deployment challenges solved: (1) created a shared `wands.utils.paths` module with `APP_ROOT` env var support so path resolution works both in source tree and when installed as a pip package in a Docker container; (2) pre-computed and cached the FAISS index (63MB) to avoid re-encoding 43K products at startup (~2 hours on Cloud Run CPU → ~10 seconds loading from disk); (3) used `--no-cpu-throttling` so the background model loading thread gets CPU between requests; (4) background thread loading with lifespan context manager so health checks pass during model initialization.

Load test results (30 requests, 0 errors):

| Metric | Value |
|---|---|
| p50 | 1,614ms |
| p95 | 4,856ms |
| p99 | 5,352ms |
| Min | 308ms |
| Max | 5,352ms |

Simple queries (e.g., "outdoor rug", "standing desk") run in 300-550ms. High-latency queries are dominated by LLM parser API calls for hard queries like "modern office chair under $300" (3-5s). CI eval gate tests assert NDCG@10 ≥ 0.70 and MRR ≥ 0.80.

**Surprise:** Cloud Run's default CPU allocation mode only gives CPU during active request handling. A background model loading thread gets zero CPU between requests and appears to hang forever — the first `print()` statement never executes. The `--no-cpu-throttling` flag (always-on CPU) was essential. Also, pre-building the FAISS index was critical: encoding 43K products through a sentence transformer on a 2-vCPU Cloud Run instance would have taken ~2 hours per cold start.
