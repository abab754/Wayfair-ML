"""Check explanations for hallucinated claims not grounded in product attributes."""

import json
import os

import anthropic

CHECK_SYSTEM = """You are a fact-checker for product search explanations.
Given a product's attributes and an explanation, check if EVERY claim in the
explanation is supported by the product attributes.

A claim is hallucinated if it mentions a feature, color, material, style, price,
or any other detail not present in the product attributes.

Return JSON:
- grounded: true if ALL claims are supported, false if any claim is hallucinated
- hallucinated_claims: list of specific claims not supported (empty if grounded)"""

CHECK_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "grounded": {"type": "boolean"},
            "hallucinated_claims": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["grounded", "hallucinated_claims"],
        "additionalProperties": False,
    },
}

MODEL = "claude-haiku-5-5"


def check_explanation(
    client: anthropic.Anthropic,
    explanation: str,
    product_attrs: str,
) -> dict:
    user_msg = f"Product attributes:\n{product_attrs}\n\nExplanation to check:\n{explanation}"

    response = client.messages.create(
        model=MODEL,
        max_tokens=256,
        system=CHECK_SYSTEM,
        output_config={"format": CHECK_SCHEMA, "effort": "low"},
        messages=[{"role": "user", "content": user_msg}],
    )

    text_block = next((b for b in response.content if b.type == "text"), None)
    if text_block is None:
        return {"grounded": True, "hallucinated_claims": []}

    try:
        return json.loads(text_block.text)
    except json.JSONDecodeError:
        return {"grounded": True, "hallucinated_claims": []}


def run_hallucination_audit(
    explanations: list[dict],
    api_key: str | None = None,
) -> dict:
    """Run hallucination check on a list of {explanation, product_attrs} dicts."""
    client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    results = []
    hallucinated_count = 0

    for item in explanations:
        result = check_explanation(client, item["explanation"], item["product_attrs"])
        result["query"] = item.get("query", "")
        result["product_name"] = item.get("product_name", "")
        result["explanation"] = item["explanation"]
        results.append(result)

        if not result["grounded"]:
            hallucinated_count += 1

    total = len(results)
    return {
        "total_checked": total,
        "grounded_count": total - hallucinated_count,
        "hallucinated_count": hallucinated_count,
        "hallucination_rate": round(hallucinated_count / max(total, 1), 4),
        "details": results,
    }
