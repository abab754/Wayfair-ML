"""LLM-enhanced search pipeline: LTR reranker + constraint boosting from parsed queries."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from wands.llm.query_parser import QueryParser
from wands.llm.router import is_hard_query

ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = ROOT / "data" / "processed"


class LLMPipeline:
    """Wraps an existing retriever and applies LLM-based constraint boosting.

    For 'hard' queries, parses structured constraints and re-scores candidates
    using attribute matches as boosts on top of the base retriever scores.
    """

    def __init__(self, base_retriever, products_df=None, parser=None, use_router=True):
        self.base = base_retriever
        self.parser = parser or QueryParser()
        self.use_router = use_router

        if products_df is None:
            products_df = pd.read_parquet(PROCESSED_DIR / "products.parquet")
        self.products = products_df.set_index("product_id")

        self.queries_routed = 0
        self.queries_skipped = 0

    def search(self, query: str, k=10) -> list:
        candidates = self.base.search(query, k=100)

        if self.use_router and not is_hard_query(query):
            self.queries_skipped += 1
            return candidates[:k]

        self.queries_routed += 1
        constraints = self.parser.parse(query)

        boosts = self._compute_boosts(candidates, constraints)

        base_scores = np.linspace(1.0, 0.0, len(candidates))
        boost_weight = 0.3
        final_scores = base_scores + boost_weight * boosts

        ranked_indices = np.argsort(-final_scores)
        return [candidates[i] for i in ranked_indices[:k]]

    def _compute_boosts(self, candidates: list, constraints: dict) -> np.ndarray:
        boosts = np.zeros(len(candidates))

        for i, pid in enumerate(candidates):
            try:
                p = self.products.loc[pid]
            except KeyError:
                continue

            score = 0.0
            name = str(p.get("product_name", "")).lower()
            desc = str(p.get("product_description", "")).lower()
            features = str(p.get("product_features", "")).lower()
            category = str(p.get("product_class", "")).lower()
            hierarchy = str(p.get("category hierarchy", "")).lower()
            all_text = f"{name} {desc} {features} {category} {hierarchy}"

            if constraints.get("product_type"):
                pt = constraints["product_type"].lower()
                if pt in name or pt in category:
                    score += 1.0
                elif pt in all_text:
                    score += 0.5

            if constraints.get("style"):
                style = constraints["style"].lower()
                if style in all_text:
                    score += 0.8

            if constraints.get("color"):
                color = constraints["color"].lower()
                if color in name or color in features:
                    score += 0.7

            if constraints.get("material"):
                mat = constraints["material"].lower()
                if mat in name or mat in features or mat in desc:
                    score += 0.7

            if constraints.get("room"):
                room = constraints["room"].lower()
                if room in hierarchy or room in desc:
                    score += 0.5

            if constraints.get("brand"):
                brand = constraints["brand"].lower()
                if brand in name:
                    score += 1.0

            if constraints.get("size"):
                size = constraints["size"].lower()
                if size in name or size in features:
                    score += 0.6

            price = self._extract_price(features)
            if price is not None:
                if constraints.get("price_max") and price > constraints["price_max"]:
                    score -= 1.5
                if constraints.get("price_min") and price < constraints["price_min"]:
                    score -= 0.5

            boosts[i] = score

        return boosts

    def _extract_price(self, features_str: str) -> float | None:
        match = re.search(r"price[:\s]*\$?([\d,]+\.?\d*)", features_str, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                pass
        return None

    def routing_summary(self) -> dict:
        total = self.queries_routed + self.queries_skipped
        return {
            "total_queries": total,
            "routed_to_llm": self.queries_routed,
            "skipped_simple": self.queries_skipped,
            "llm_rate": round(self.queries_routed / max(total, 1), 3),
        }
