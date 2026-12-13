"""Tests for LLM client retries, AnySearch client, research, and binary-split translate."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from fansub_agent.config.settings import AppConfig
from fansub_agent.domain.errors import ExternalToolError
from fansub_agent.domain.io import atomic_write_json
from fansub_agent.domain.models import CastMember, DialogueUnifiedCue, Glossary
from fansub_agent.engines.llm import OpenAICompatibleClient
from fansub_agent.engines.search import AnySearchClient
from fansub_agent.pipeline.translate import run_translate


def test_llm_client_retries_503_and_fails_fast_401() -> None:
    calls = 0
    seen_sessions: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_sessions.append(req.headers.get("x-opencode-session", ""))
        if calls == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    cfg = AppConfig()
    cfg.llm.api_key = "test-key"
    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OpenAICompatibleClient(cfg, client=client, retry_base_sec=0.001)
    assert llm.complete("hi") == "ok"
    assert calls == 2
    assert len(set(seen_sessions)) == 2

    bad_client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401, text="bad")))
    bad_llm = OpenAICompatibleClient(cfg, client=bad_client, retry_base_sec=0.001)
    with pytest.raises(ExternalToolError, match="401"):
        bad_llm.complete("hi")


def test_anysearch_and_translate_binary_split_recovery(tmp_path: Path) -> None:
    wd = tmp_path / "ep"
    wd.mkdir()
    gp = tmp_path / "glossary.json"
    atomic_write_json(gp, Glossary(title="T", lang="en", cast=[CastMember(zh="甲")]))
    atomic_write_json(
        wd / "dialogue_unified.json",
        [
            DialogueUnifiedCue(id=1, start=0.0, end=2.0, text="Line one", locked_speaker="甲").model_dump(),
            DialogueUnifiedCue(id=2, start=2.0, end=4.0, text="Line two", locked_speaker="甲").model_dump(),
        ],
    )

    class BisectLLM:
        def __init__(self) -> None:
            self.p1_calls = 0

        def complete(self, prompt: str, *, model: str = "", max_retries: int = 4) -> str:
            if "Pass 1" in prompt:
                self.p1_calls += 1
                target_line = next(ln for ln in prompt.splitlines() if ln.startswith("Target shard:"))
                if self.p1_calls == 1:
                    # Simulate dropped cue id=2 on full shard to trigger recursive bisect.
                    return json.dumps([{"id": 1, "speaker_zh": "甲", "source_clean": "Line one", "zh": "第一句"}])
                if '"id": 1' in target_line and '"id": 2' not in target_line:
                    return json.dumps([{"id": 1, "speaker_zh": "甲", "source_clean": "Line one", "zh": "第一句"}])
                return json.dumps([{"id": 2, "speaker_zh": "甲", "source_clean": "Line two", "zh": "第二句"}])
            return json.dumps([
                {"id": 1, "speaker_zh": "甲", "source_clean": "Line one", "zh": "第一句。"},
                {"id": 2, "speaker_zh": "甲", "source_clean": "Line two", "zh": "第二句。"},
            ])

    cfg = AppConfig()
    cfg.search.enabled = False
    llm = BisectLLM()
    res = run_translate(cfg, wd, gp, workers=2, batch_size=2, skip_web_verify=True, llm=llm)
    assert res["cues"] == 2
    assert llm.p1_calls == 3
    final_cues = json.loads((wd / "dialogue_final_zh.json").read_text(encoding="utf-8"))
    assert [c["zh"] for c in final_cues] == ["第一句", "第二句"]

    search_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"results": [{"title": "Wiki", "url": "https://ex", "snippet": "info"}]})
        )
    )
    sc = AnySearchClient(cfg, client=search_client)
    md = sc.search_batch(["Carlin"])
    assert "Wiki" in md
