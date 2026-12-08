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

Deployed the full search pipeline as a FastAPI service on GCP Cloud Run with a simple HTML search UI. Pre-computed FAISS index (63MB) reduces cold start from ~2 hours to ~10 seconds. CI eval gate tests assert NDCG@10 ≥ 0.70 and MRR ≥ 0.80. Load test: p50=1,614ms, p95=4,856ms, 30/30 success, 0 errors. High p95 dominated by LLM parser API calls on hard queries.

**Surprise:** Cloud Run's default CPU allocation only gives CPU during active request handling — a background model loading thread gets zero CPU between requests and appears to hang forever. The `--no-cpu-throttling` flag was essential.

## Sprint 6 — Analysis, business framing, write-up

Ran final test-set evaluation (72 queries, one-time): full pipeline NDCG@10=0.6914, MRR=0.8629 (+5.6% NDCG over BM25 baseline of 0.6547). The test-set lift is smaller than val (+20.7%) because the test split has a stronger BM25 baseline and the LTR/LLM parameters were tuned on val.

Error analysis of the 20 worst failures revealed 5 root causes: brand/model name gaps (5 queries, avg NDCG=0.17), ambiguous/vague queries (4, avg 0.08), specific attribute combinations (6, avg 0.24), cross-category queries (3, avg 0.38), and near-synonym mismatches (2, avg 0.47). The biggest improvement opportunity is a brand/model lookup table, which would address the most common failure mode.

Business framing (with stated assumptions): +5.6% NDCG on 330K daily hard queries → estimated ~277 additional conversions/day → ~$25M/year at Wayfair's $250 AOV. Serving cost: ~$29K/year. Full write-up in `docs/writeup.md`.

**Surprise:** The val-to-test gap (+20.7% vs +5.6%) is a good reminder that val-set improvements don't always transfer proportionally. The test BM25 baseline was 7% higher than val (0.6547 vs 0.6098), suggesting the test queries are more keyword-friendly, leaving less room for the pipeline to improve.
