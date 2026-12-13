"""Tests for ASS v4.00+ timing, dodging, verification, and Carlin 04 baseline parity."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fansub_agent.ass.builder import run_build
from fansub_agent.ass.document import ASSDocument, ASSEvent, format_time
from fansub_agent.ass.verifier import run_verify
from fansub_agent.domain.io import atomic_write_json
from fansub_agent.domain.models import (
    CastMember,
    DialogueFinalCue,
    Glossary,
    GraphicsDoc,
    Meta,
    ScreenItem,
)


def test_format_time_and_overlap_sweep() -> None:
    assert format_time(1235) == "0:00:01.24"
    doc = ASSDocument(
        events=[
            ASSEvent(layer=2, start_ms=1000, end_ms=2050, style="Dialogue", text="A"),
            ASSEvent(layer=2, start_ms=2000, end_ms=3000, style="Dialogue", text="B"),
        ]
    )
    doc.sweep_and_clamp_overlaps(25.0)
    assert doc.check_overlaps(layer_strict=True, tolerate_ms=0) == 0


def test_build_and_verify_with_lower_card_dodge(tmp_path: Path) -> None:
    wd = tmp_path / "ep"
    wd.mkdir()
    gp = tmp_path / "glossary.json"
    atomic_write_json(
        gp,
        Glossary(
            title="Show",
            lang="en",
            cast=[CastMember(zh="甲", color_ass="&H00A8E6FF&"), CastMember(zh="乙", color_ass="&H00FFB0B0&")],
        ),
    )
    atomic_write_json(wd / "meta.json", Meta(path=str(tmp_path / "fake.mp4"), fps=25.0, duration=20.0))
    atomic_write_json(
        wd / "dialogue_final_zh.json",
        [
            DialogueFinalCue(id=1, start=1.0, end=3.0, speaker_zh="甲", source_clean="Hello world", zh="你好世界").model_dump(),
            DialogueFinalCue(id=2, start=5.0, end=7.0, speaker_zh="甲 / 乙", source_clean="Wait - Ready", zh="等等 - 好了").model_dump(),
        ],
    )
    atomic_write_json(
        wd / "graphics_final_zh.json",
        GraphicsDoc(screens=[ScreenItem(band="lower", start=0.8, end=3.2, source="NAME", zh="嘉宾名牌", box=[100, 860, 500, 960])]),
    )
    out_ass = tmp_path / "out.ass"
    res = run_build(wd, gp, out_ass, mode="raw", source_sub="auto", title="Show")
    assert res["same_layer_overlaps"] == 0
    assert res["validate_errors"] == 0

    raw = out_ass.read_text(encoding="utf-8")
    assert raw.startswith("[Script Info]\n")
    assert "SourceSubTop" in raw  # cue 1 dodged lower-third card (y>=850) to top
    assert "SourceSubAbove" in raw  # cue 2 stayed above dialogue
    assert "【甲】" in raw and "【乙】" in raw

    rep = run_verify(tmp_path / "fake.mp4", out_ass, gp, samples=0, require_source_sub=True)
    assert rep.passed is True
    assert rep.same_layer_overlaps == 0
    assert rep.hangul_leaks == 0


def test_verify_parity_on_real_carlin_baseline() -> None:
    ass_path = os.environ.get("FANSUB_PARITY_ASS", "")
    vid_path = os.environ.get("FANSUB_PARITY_VIDEO", "")
    base_path = os.environ.get("FANSUB_PARITY_BASELINE", "")
    if not (ass_path and vid_path and base_path):
        pytest.skip("optional FANSUB_PARITY_{ASS,VIDEO,BASELINE} env vars not set")

    baseline = json.loads(Path(base_path).read_text(encoding="utf-8"))
    rep = run_verify(vid_path, ass_path, samples=0)
    assert rep.passed == baseline["passed"]
    assert rep.total_events == baseline["total_events"]
    assert rep.dialogue_events == baseline["dialogue_events"]
    assert rep.source_sub_events == baseline["source_sub_events"]
    assert rep.speaker_tagged == baseline["speaker_tagged"]
    assert rep.same_layer_overlaps == baseline["same_layer_overlaps"]
    assert rep.hangul_leaks == baseline["hangul_leaks"]
