"""Tests for LLM module: router logic and query parsing schema."""

from wands.llm.router import classify_query_difficulty, is_hard_query


class TestRouter:
    def test_simple_query_is_easy(self):
        assert not is_hard_query("salon chair")
        assert not is_hard_query("desk lamp")
        assert not is_hard_query("bed frame")

    def test_price_query_is_hard(self):
        assert is_hard_query("desk under $200")
        assert is_hard_query("cheap coffee table")
        assert is_hard_query("affordable rug")

    def test_style_query_is_hard(self):
        assert is_hard_query("modern desk")
        assert is_hard_query("rustic pub stools")
        assert is_hard_query("farmhouse sink")
        assert is_hard_query("industrial pipe table")

    def test_room_query_is_hard(self):
        assert is_hard_query("bathroom vanity")
        assert is_hard_query("outdoor rug")
        assert is_hard_query("kitchen table")

    def test_long_query_is_hard(self):
        assert is_hard_query("tufted chair with gold legs")
        assert is_hard_query("large wooden dining table set")

    def test_vague_query_is_hard(self):
        assert is_hard_query("something cozy for reading")
        assert is_hard_query("looking for a nice lamp")

    def test_classify_returns_all_fields(self):
        result = classify_query_difficulty("rustic pub stools under $100")
        assert result["is_hard"] is True
        assert result["has_price"] is True
        assert result["has_style"] is True
        assert result["word_count"] == 5

    def test_classify_simple_query(self):
        result = classify_query_difficulty("desk lamp")
        assert result["is_hard"] is False
        assert result["has_price"] is False
        assert result["has_style"] is False
        assert result["word_count"] == 2
