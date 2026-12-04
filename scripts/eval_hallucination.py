"""Generate explanations for top search results and check for hallucinations.

Samples 100 (query, product) pairs from val results, generates explanations,
then runs hallucination audit.
"""

import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

import lightgbm as lgb

from wands.llm.explainer import Explainer, format_product_attributes
from wands.llm.hallucination import run_hallucination_audit
from wands.rerank.features import FEATURE_NAMES

PROCESSED_DIR = ROOT / "data" / "processed"
CACHE_DIR = ROOT / "data" / "processed" / "ltr_cache"
MODEL_DIR = ROOT / "models" / "ltr"
RESULTS_DIR = ROOT / "results"


def main():
    random.seed(42)

    print("Loading data...")
    val_df = pd.read_parquet(CACHE_DIR / "val_features.parquet")
    model = lgb.Booster(model_file=str(MODEL_DIR / "lambdamart.txt"))
    X = val_df[FEATURE_NAMES].values
    val_df["ltr_score"] = model.predict(X)

    queries_df = pd.read_parquet(PROCESSED_DIR / "queries.parquet")
    products_df = pd.read_parquet(PROCESSED_DIR / "products.parquet")
    products = products_df.set_index("product_id")

    query_meta = {
        row["query_id"]: row["query"] for _, row in queries_df.iterrows()
    }

    # Get top-1 result per query
    pairs = []
    for qid, group in val_df.groupby("query_id", sort=False):
        top = group.sort_values("ltr_score", ascending=False).iloc[0]
        pid = int(top["product_id"])
        query = query_meta.get(qid, "")
        if pid in products.index:
            p = products.loc[pid]
            pairs.append({
                "query": query,
                "product_id": pid,
                "product": p.to_dict(),
            })

    # Sample 100 (or all if fewer)
    sample_size = min(100, len(pairs))
    sampled = random.sample(pairs, sample_size)
    print(f"Sampled {sample_size} (query, product) pairs for explanation")

    # Generate explanations
    print("\nGenerating explanations...")
    explainer = Explainer()
    explanations = []

    for i, pair in enumerate(sampled):
        exp = explainer.explain(pair["query"], pair["product"])
        attrs = format_product_attributes(pair["product"])
        explanations.append({
            "query": pair["query"],
            "product_name": pair["product"].get("product_name", ""),
            "explanation": exp,
            "product_attrs": attrs,
        })
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{sample_size} done")

    print(f"\nExplainer cost: {json.dumps(explainer.cost_summary(), indent=2)}")

    # Sample explanations
    print("\n--- Sample explanations ---")
    for item in explanations[:10]:
        print(f"Q: {item['query']}")
        print(f"P: {item['product_name']}")
        print(f"E: {item['explanation']}")
        print()

    # Hallucination audit
    print("Running hallucination audit...")
    audit = run_hallucination_audit(explanations)

    print(f"\n{'='*60}")
    print("HALLUCINATION AUDIT RESULTS")
    print(f"{'='*60}")
    print(f"Total checked: {audit['total_checked']}")
    print(f"Grounded: {audit['grounded_count']}")
    print(f"Hallucinated: {audit['hallucinated_count']}")
    print(f"Hallucination rate: {audit['hallucination_rate']:.1%}")

    if audit["hallucinated_count"] > 0:
        print("\n--- Hallucinated examples ---")
        for d in audit["details"]:
            if not d["grounded"]:
                print(f"Q: {d['query']}")
                print(f"P: {d['product_name']}")
                print(f"E: {d['explanation']}")
                print(f"Claims: {d['hallucinated_claims']}")
                print()

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    result = {
        "sample_size": sample_size,
        "explainer_cost": explainer.cost_summary(),
        "hallucination_rate": audit["hallucination_rate"],
        "grounded_count": audit["grounded_count"],
        "hallucinated_count": audit["hallucinated_count"],
        "sample_explanations": [
            {
                "query": e["query"],
                "product_name": e["product_name"],
                "explanation": e["explanation"],
            }
            for e in explanations[:20]
        ],
        "hallucinated_examples": [
            {
                "query": d["query"],
                "product_name": d["product_name"],
                "explanation": d["explanation"],
                "claims": d["hallucinated_claims"],
            }
            for d in audit["details"]
            if not d["grounded"]
        ],
    }

    out_path = RESULTS_DIR / "sprint4_hallucination.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
