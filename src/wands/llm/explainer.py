"""Generate grounded one-line explanations for why a product matches a query."""

import json
import os

import anthropic

EXPLAIN_SYSTEM = """You are a search result explainer for a home furniture store.
Given a customer query and a product's attributes, write ONE short sentence
explaining why this product matches the query.

Rules:
- Use ONLY information from the product attributes provided. Never invent features.
- Reference specific product attributes (name, category, material, color, features).
- Keep it under 30 words.
- If the product is a poor match, say so briefly.

Return ONLY valid JSON: {"explanation": "your one-line explanation"}"""

EXPLAIN_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "explanation": {"type": "string"},
        },
        "required": ["explanation"],
        "additionalProperties": False,
    },
}

MODEL = "claude-haiku-5-5"


def format_product_attributes(product: dict) -> str:
    parts = []
    if product.get("product_name"):
        parts.append(f"Name: {product['product_name']}")
    if product.get("product_class"):
        parts.append(f"Category: {product['product_class']}")
    if product.get("category hierarchy"):
        parts.append(f"Hierarchy: {product['category hierarchy']}")
    if product.get("product_description"):
        desc = str(product["product_description"])[:300]
        parts.append(f"Description: {desc}")
    if product.get("product_features"):
        feats = str(product["product_features"])[:300]
        parts.append(f"Features: {feats}")
    if product.get("average_rating"):
        parts.append(f"Rating: {product['average_rating']}")
    return "\n".join(parts)


class Explainer:
    def __init__(self, api_key=None):
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.cache = {}
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.call_count = 0

    def explain(self, query: str, product: dict) -> str:
        cache_key = (query, product.get("product_id", ""))
        if cache_key in self.cache:
            return self.cache[cache_key]

        attrs = format_product_attributes(product)
        user_msg = f"Query: {query}\n\nProduct attributes:\n{attrs}"

        response = self.client.messages.create(
            model=MODEL,
            max_tokens=128,
            system=EXPLAIN_SYSTEM,
            output_config={"format": EXPLAIN_SCHEMA, "effort": "low"},
            messages=[{"role": "user", "content": user_msg}],
        )

        self.total_input_tokens += response.usage.input_tokens
        self.total_output_tokens += response.usage.output_tokens
        self.call_count += 1

        text_block = next((b for b in response.content if b.type == "text"), None)
        if text_block is None:
            self.cache[cache_key] = ""
            return ""

        try:
            parsed = json.loads(text_block.text)
            explanation = parsed.get("explanation", "")
        except json.JSONDecodeError:
            explanation = text_block.text

        self.cache[cache_key] = explanation
        return explanation

    def cost_summary(self) -> dict:
        input_cost = self.total_input_tokens * 0.10 / 1_000_000
        output_cost = self.total_output_tokens * 0.50 / 1_000_000
        return {
            "model": MODEL,
            "calls": self.call_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "total_cost_usd": round(input_cost + output_cost, 6),
            "cost_per_1000_queries": round(
                (input_cost + output_cost) / max(self.call_count, 1) * 1000, 4
            ),
        }
