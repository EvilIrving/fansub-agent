"""Tests for domain schemas, ordered post_replace, and JSON array extraction."""

from __future__ import annotations

from fansub_agent.domain.io import apply_post_replace, extract_json_array
from fansub_agent.domain.models import Glossary


def test_ordered_post_replace_preserves_insertion_order() -> None:
    g = Glossary.model_validate(
        {
            "title": "Test",
            "post_replace": {"乔治卡林": "乔治·卡林", "卡尔林": "卡林"},
        }
    )
    assert list(g.post_replace.items()) == [("乔治卡林", "乔治·卡林"), ("卡尔林", "卡林")]
    assert apply_post_replace("乔治卡林来了。", g) == "乔治·卡林来了"
    assert apply_post_replace("ㅋㅋㅋ 太好笑了。", g) == "哈哈 太好笑了"


def test_extract_json_array_skips_prose_brackets() -> None:
    raw = 'Here is the result [1] as requested:\n[{"id": 1, "zh": "你好"}]'
    arr = extract_json_array(raw)
    assert arr == [{"id": 1, "zh": "你好"}]
