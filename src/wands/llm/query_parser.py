"""Parse raw search queries into structured constraints using Claude API."""

import json
import os

import anthropic

PARSE_SYSTEM = """You are a search query parser for a home furniture and decor store.
Given a customer search query, extract structured constraints.
Return ONLY valid JSON matching this schema — no other text.

Fields (use null if not mentioned):
- product_type: the kind of product (e.g. "chair", "table", "rug", "lamp")
- style: aesthetic style (e.g. "modern", "rustic", "farmhouse", "industrial")
- room: intended room or space (e.g. "bedroom", "bathroom", "outdoor", "kitchen")
- color: color mentioned (e.g. "blue", "white", "gold", "teal")
- material: material mentioned (e.g. "wood", "metal", "glass", "leather")
- price_min: minimum price as a number, or null
- price_max: maximum price as a number, or null
- brand: brand name if mentioned, or null
- size: size descriptor if mentioned (e.g. "24 inches", "full", "twin", "large")
- additional: any other specific constraint not covered above, or null"""

PARSE_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "product_type": {"type": ["string", "null"]},
            "style": {"type": ["string", "null"]},
            "room": {"type": ["string", "null"]},
            "color": {"type": ["string", "null"]},
            "material": {"type": ["string", "null"]},
            "price_min": {"type": ["number", "null"]},
            "price_max": {"type": ["number", "null"]},
            "brand": {"type": ["string", "null"]},
            "size": {"type": ["string", "null"]},
            "additional": {"type": ["string", "null"]},
        },
        "required": [
            "product_type",
            "style",
            "room",
            "color",
            "material",
            "price_min",
            "price_max",
            "brand",
            "size",
            "additional",
        ],
        "additionalProperties": False,
    },
}

MODEL = "claude-haiku-5-5"


class QueryParser:
    def __init__(self, api_key=None):
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.cache = {}
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.call_count = 0

    def parse(self, query: str) -> dict:
        if query in self.cache:
            return self.cache[query]

        response = self.client.messages.create(
            model=MODEL,
            max_tokens=256,
            system=PARSE_SYSTEM,
            output_config={"format": PARSE_SCHEMA, "effort": "low"},
            messages=[{"role": "user", "content": query}],
        )

        self.total_input_tokens += response.usage.input_tokens
        self.total_output_tokens += response.usage.output_tokens
        self.call_count += 1

        text_block = next((b for b in response.content if b.type == "text"), None)
        if text_block is None:
            self.cache[query] = {}
            return {}

        try:
            parsed = json.loads(text_block.text)
        except json.JSONDecodeError:
            parsed = {}

        self.cache[query] = parsed
        return parsed

    def cost_summary(self) -> dict:
        input_cost = self.total_input_tokens * 0.10 / 1_000_000
        output_cost = self.total_output_tokens * 0.50 / 1_000_000
        return {
            "model": MODEL,
            "calls": self.call_count,
            "cache_hits": len(self.cache) - self.call_count
            if len(self.cache) < self.call_count
            else 0,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "total_cost_usd": round(input_cost + output_cost, 6),
            "cost_per_1000_queries": round(
                (input_cost + output_cost) / max(self.call_count, 1) * 1000, 4
            ),
        }
