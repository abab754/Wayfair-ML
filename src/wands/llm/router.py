"""Route queries to LLM parser only when they look 'hard'."""

import re

PRICE_PATTERN = re.compile(
    r"(\$|under|over|below|above|cheap|budget|afford|price|less than|more than)",
    re.IGNORECASE,
)

STYLE_WORDS = {
    "modern",
    "rustic",
    "farmhouse",
    "industrial",
    "contemporary",
    "traditional",
    "bohemian",
    "vintage",
    "cozy",
    "minimalist",
    "glam",
    "coastal",
    "scandinavian",
    "mid-century",
    "transitional",
    "art deco",
}

ROOM_WORDS = {
    "bedroom",
    "bathroom",
    "kitchen",
    "living room",
    "dining room",
    "outdoor",
    "patio",
    "nursery",
    "office",
    "entryway",
    "hallway",
    "basement",
    "garage",
    "reading nook",
}

VAGUE_WORDS = {
    "something",
    "looking for",
    "need",
    "want",
    "good",
    "nice",
    "best",
    "great",
    "perfect",
    "ideal",
    "suitable",
}

MIN_HARD_WORD_COUNT = 5


def is_hard_query(query: str) -> bool:
    q_lower = query.lower()
    words = q_lower.split()

    if PRICE_PATTERN.search(q_lower):
        return True

    if any(s in q_lower for s in STYLE_WORDS):
        return True

    if any(r in q_lower for r in ROOM_WORDS):
        return True

    if any(v in q_lower for v in VAGUE_WORDS):
        return True

    if len(words) >= MIN_HARD_WORD_COUNT:
        return True

    return False


def classify_query_difficulty(query: str) -> dict:
    q_lower = query.lower()
    return {
        "query": query,
        "is_hard": is_hard_query(query),
        "has_price": bool(PRICE_PATTERN.search(q_lower)),
        "has_style": any(s in q_lower for s in STYLE_WORDS),
        "has_room": any(r in q_lower for r in ROOM_WORDS),
        "has_vague": any(v in q_lower for v in VAGUE_WORDS),
        "word_count": len(query.split()),
    }
