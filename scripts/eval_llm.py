"""Evaluate LLM-enhanced pipeline on val split.

Uses cached LTR features + scores to avoid OOM. Applies LLM constraint boosting
on top of LTR-ranked candidates and measures NDCG impact.

Runs three configs:
1. LTR baseline (from cached features)
2. LLM + router (only hard queries go to LLM)
3. LLM on all queries (no router)
"""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
CACHE_DIR = ROOT / "data" / "processed" / "ltr_cache"
MODEL_DIR = ROOT / "models" / "ltr"
RESULTS_DIR = ROOT / "results"

import sys

sys.path.insert(0, str(ROOT / "src"))

# Load .env file
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

from wands.eval.metrics import mrr, ndcg_at_k, recall_at_k
from wands.llm.query_parser import QueryParser
from wands.llm.router import classify_query_difficulty, is_hard_query


def load_ltr_scores():
    """Load cached val features and score with LambdaMART."""
    val_df = pd.read_parquet(CACHE_DIR / "val_features.parquet")
    model = lgb.Booster(model_file=str(MODEL_DIR / "lambdamart.txt"))

    from wands.rerank.features import FEATURE_NAMES

    X = val_df[FEATURE_NAMES].values
    val_df["ltr_score"] = model.predict(X)

    return val_df


def eval_ranking(query_groups, name):
    """Compute NDCG/MRR/Recall from per-query ranked product lists."""
    per_query = []
    by_class = defaultdict(list)

    for qid, group in query_groups.items():
        qclass = group["query_class"]
        predicted = group["ranked_ids"]
        relevance = group["relevance"]

        metrics = {
            "query_id": int(qid),
            "query_class": qclass,
            "ndcg@10": ndcg_at_k(predicted, relevance, 10),
            "mrr": mrr(predicted, relevance),
            "recall@100": recall_at_k(predicted, relevance, 100),
        }
        per_query.append(metrics)
        by_class[qclass].append(metrics)

    overall = {
        "ndcg@10": np.mean([q["ndcg@10"] for q in per_query]),
        "mrr": np.mean([q["mrr"] for q in per_query]),
        "recall@100": np.mean([q["recall@100"] for q in per_query]),
    }

    by_query_class = {}
    for qc, queries in sorted(by_class.items()):
        by_query_class[qc] = {
            "ndcg@10": np.mean([q["ndcg@10"] for q in queries]),
            "mrr": np.mean([q["mrr"] for q in queries]),
            "recall@100": np.mean([q["recall@100"] for q in queries]),
            "count": len(queries),
        }

    return {
        "model": name,
        "split": "val",
        "num_queries": len(per_query),
        "overall": {k: round(float(v), 4) for k, v in overall.items()},
        "by_query_class": {
            qc: {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m.items()}
            for qc, m in by_query_class.items()
        },
        "per_query": per_query,
    }


def apply_llm_boost(query_groups, parser, use_router, products_df):
    """Re-rank candidates using LLM constraint boosting."""
    products = products_df.set_index("product_id")
    boosted_groups = {}

    for qid, group in query_groups.items():
        query = group["query"]
        candidates = group["ranked_ids"]
        scores = group["scores"]

        if use_router and not is_hard_query(query):
            boosted_groups[qid] = group
            continue

        constraints = parser.parse(query)
        boosts = np.zeros(len(candidates))

        for i, pid in enumerate(candidates):
            try:
                p = products.loc[pid]
            except KeyError:
                continue

            boost = 0.0
            name = str(p.get("product_name", "")).lower()
            desc = str(p.get("product_description", "")).lower()
            features = str(p.get("product_features", "")).lower()
            category = str(p.get("product_class", "")).lower()
            hierarchy = str(p.get("category hierarchy", "")).lower()
            all_text = f"{name} {desc} {features} {category} {hierarchy}"

            if constraints.get("product_type"):
                pt = constraints["product_type"].lower()
                if pt in name or pt in category:
                    boost += 1.0
                elif pt in all_text:
                    boost += 0.5

            if constraints.get("style"):
                if constraints["style"].lower() in all_text:
                    boost += 0.8

            if constraints.get("color"):
                color = constraints["color"].lower()
                if color in name or color in features:
                    boost += 0.7

            if constraints.get("material"):
                mat = constraints["material"].lower()
                if mat in name or mat in features or mat in desc:
                    boost += 0.7

            if constraints.get("room"):
                room = constraints["room"].lower()
                if room in hierarchy or room in desc:
                    boost += 0.5

            if constraints.get("brand"):
                if constraints["brand"].lower() in name:
                    boost += 1.0

            if constraints.get("size"):
                size = constraints["size"].lower()
                if size in name or size in features:
                    boost += 0.6

            boosts[i] = boost

        norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        boost_weight = 0.3
        final = norm_scores + boost_weight * boosts
        ranked_indices = np.argsort(-final)

        boosted_groups[qid] = {
            **group,
            "ranked_ids": [candidates[i] for i in ranked_indices],
            "scores": final[ranked_indices],
        }

    return boosted_groups


def main():
    print("Loading cached LTR features and model...")
    val_df = load_ltr_scores()

    print("Loading query metadata...")
    queries_df = pd.read_parquet(PROCESSED_DIR / "queries.parquet")
    query_meta = {
        row["query_id"]: {"query": row["query"], "query_class": row.get("query_class", "Unknown")}
        for _, row in queries_df.iterrows()
    }

    products_df = pd.read_parquet(PROCESSED_DIR / "products.parquet")

    print("Building per-query rankings from LTR scores...")
    query_groups = {}
    for qid, group in val_df.groupby("query_id", sort=False):
        sorted_group = group.sort_values("ltr_score", ascending=False)
        raw_meta = query_meta.get(qid, {"query": "", "query_class": "Unknown"})
        meta = {
            "query": raw_meta["query"],
            "query_class": raw_meta["query_class"]
            if isinstance(raw_meta["query_class"], str)
            else "Unknown",
        }
        relevance = {
            int(row["product_id"]): int(row["label"]) for _, row in sorted_group.iterrows()
        }
        query_groups[qid] = {
            "query": meta["query"],
            "query_class": meta["query_class"],
            "ranked_ids": sorted_group["product_id"].tolist(),
            "scores": sorted_group["ltr_score"].values,
            "relevance": relevance,
        }

    print(f"\n{'='*60}")
    print("1. LTR BASELINE (from cached features)")
    print(f"{'='*60}")
    ltr_results = eval_ranking(query_groups, "hybrid_ltr_reranker")
    print(json.dumps(ltr_results["overall"], indent=2))

    # Router analysis
    print(f"\n{'='*60}")
    print("ROUTER ANALYSIS")
    print(f"{'='*60}")
    hard_count = 0
    easy_count = 0
    hard_queries = []
    easy_queries = []
    for qid, g in query_groups.items():
        diff = classify_query_difficulty(g["query"])
        if diff["is_hard"]:
            hard_count += 1
            hard_queries.append(g["query"])
        else:
            easy_count += 1
            easy_queries.append(g["query"])

    print(f"Hard queries: {hard_count}/{hard_count + easy_count}")
    print(f"Easy queries: {easy_count}/{hard_count + easy_count}")
    print(f"\nSample hard: {hard_queries[:5]}")
    print(f"Sample easy: {easy_queries[:5]}")

    # LLM with router
    print(f"\n{'='*60}")
    print("2. LLM + ROUTER (only hard queries)")
    print(f"{'='*60}")
    parser_routed = QueryParser()
    start = time.time()
    boosted_routed = apply_llm_boost(
        query_groups, parser_routed, use_router=True, products_df=products_df
    )
    routed_time = time.time() - start
    llm_routed_results = eval_ranking(boosted_routed, "llm_routed")
    print(json.dumps(llm_routed_results["overall"], indent=2))
    print(f"LLM calls: {parser_routed.call_count}")
    print(f"Time: {routed_time:.1f}s")
    print(f"Parser cost: {json.dumps(parser_routed.cost_summary())}")

    # LLM on all queries
    print(f"\n{'='*60}")
    print("3. LLM ON ALL QUERIES (no router)")
    print(f"{'='*60}")
    parser_all = QueryParser()
    start = time.time()
    boosted_all = apply_llm_boost(
        query_groups, parser_all, use_router=False, products_df=products_df
    )
    all_time = time.time() - start
    llm_all_results = eval_ranking(boosted_all, "llm_all")
    print(json.dumps(llm_all_results["overall"], indent=2))
    print(f"LLM calls: {parser_all.call_count}")
    print(f"Time: {all_time:.1f}s")
    print(f"Parser cost: {json.dumps(parser_all.cost_summary())}")

    # Hard vs easy slice comparison
    print(f"\n{'='*60}")
    print("HARD vs EASY QUERY BREAKDOWN")
    print(f"{'='*60}")
    for label, groups_dict, name in [
        ("LTR baseline", query_groups, "ltr"),
        ("LLM + router", boosted_routed, "routed"),
        ("LLM all", boosted_all, "all"),
    ]:
        hard_ndcg = []
        easy_ndcg = []
        for qid, g in groups_dict.items():
            query = g["query"]
            predicted = g["ranked_ids"]
            relevance = g["relevance"]
            ndcg = ndcg_at_k(predicted, relevance, 10)
            if is_hard_query(query):
                hard_ndcg.append(ndcg)
            else:
                easy_ndcg.append(ndcg)

        h_avg = np.mean(hard_ndcg) if hard_ndcg else 0
        e_avg = np.mean(easy_ndcg) if easy_ndcg else 0
        print(
            f"{label:20s}: hard={h_avg:.4f} (n={len(hard_ndcg)})"
            f"  easy={e_avg:.4f} (n={len(easy_ndcg)})"
        )

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    combined = {
        "ltr_baseline": ltr_results["overall"],
        "llm_routed": llm_routed_results["overall"],
        "llm_all": llm_all_results["overall"],
        "router": {
            "hard_queries": hard_count,
            "easy_queries": easy_count,
            "total": hard_count + easy_count,
        },
        "parser_cost_routed": parser_routed.cost_summary(),
        "parser_cost_all": parser_all.cost_summary(),
        "by_query_class_routed": llm_routed_results["by_query_class"],
        "by_query_class_all": llm_all_results["by_query_class"],
    }

    out_path = RESULTS_DIR / "sprint4_llm_pipeline.json"
    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2, default=float)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
