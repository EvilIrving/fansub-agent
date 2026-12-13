"""Tests for acoustic speaker turn splitting, off-camera voiceprint centroids, and fusion."""

from __future__ import annotations

from pathlib import Path

from fansub_agent.domain.io import atomic_write_json
from fansub_agent.domain.models import (
    ASRCue,
    CastMember,
    Glossary,
    Meta,
    Shot,
    SpeakerSegment,
    WordTiming,
)
from fansub_agent.engines.speaker import run_fuse, split_cues_by_speaker_turns


def test_split_cues_by_speaker_turns_separates_rapid_a_to_b() -> None:
    # Simulates speaker A finishing a sentence and speaker B immediately jumping in
    # inside one merged ASR cue with word timestamps.
    merged_cue = ASRCue(
        id=1,
        start=10.0,
        end=13.2,
        text="I think we should go No way I disagree",
        word_count=9,
        words=[
            WordTiming(text="I", start=10.0, end=10.2),
            WordTiming(text="think", start=10.2, end=10.5),
            WordTiming(text="we", start=10.5, end=10.7),
            WordTiming(text="should", start=10.7, end=11.0),
            WordTiming(text="go", start=11.0, end=11.3),
            WordTiming(text="No", start=11.5, end=11.8),
            WordTiming(text="way", start=11.8, end=12.1),
            WordTiming(text="I", start=12.1, end=12.4),
            WordTiming(text="disagree", start=12.4, end=13.2),
        ],
    )
    segments = [
        SpeakerSegment(start=9.8, end=11.4, cluster="SPK_00"),
        SpeakerSegment(start=11.4, end=13.5, cluster="SPK_01"),
    ]
    split = split_cues_by_speaker_turns([merged_cue], segments)
    assert len(split) == 2
    assert split[0].text == "I think we should go"
    assert split[1].text == "No way I disagree"
    assert split[0].end <= split[1].start


def test_fuse_off_camera_cluster_anchor_and_voiceprint_ranking(tmp_path: Path) -> None:
    wd = tmp_path / "ep"
    wd.mkdir()
    gp = tmp_path / "glossary.json"
    atomic_write_json(
        gp,
        Glossary(
            title="Variety",
            lang="en",
            cast=[CastMember(zh="甲", en="Alice"), CastMember(zh="乙", en="Bob")],
        ),
    )
    atomic_write_json(wd / "meta.json", Meta(path=str(tmp_path / "v.mp4"), fps=25.0, duration=30.0))
    atomic_write_json(
        wd / "shots.json",
        [
            Shot(shot_id=1, start=0.0, end=10.0).model_dump(),
            Shot(shot_id=2, start=10.0, end=20.0).model_dump(),
        ],
    )
    atomic_write_json(
        wd / "asr_cues.json",
        [
            ASRCue(id=1, start=1.0, end=3.0, text="I am Alice").model_dump(),
            ASRCue(id=2, start=12.0, end=14.0, text="Off-camera comment by Alice").model_dump(),
            ASRCue(id=3, start=15.0, end=17.0, text="Reply by Bob").model_dump(),
        ],
    )
    # Shot 1 has an on-screen source badge for Alice; shot 2 has no badge (off-camera).
    atomic_write_json(
        wd / "ocr_sub.json",
        [
            {
                "band": "sub",
                "role": "source_sub",
                "start": 1.0,
                "end": 3.0,
                "full_text": "【Alice】I am Alice",
                "lines": [{"text": "【Alice】I am Alice", "box": [100, 900, 600, 960]}],
            }
        ],
    )
    atomic_write_json(
        wd / "speaker_segments.json",
        [
            SpeakerSegment(start=0.8, end=3.2, cluster="SPK_00").model_dump(),
            SpeakerSegment(start=11.8, end=14.2, cluster="SPK_00").model_dump(),
            SpeakerSegment(start=14.8, end=17.2, cluster="SPK_01").model_dump(),
        ],
    )
    atomic_write_json(
        wd / "voice_embeddings.json",
        {
            "1": [1.0, 0.0, 0.0],
            "2": [0.98, 0.1, 0.0],
            "3": [0.0, 1.0, 0.0],
        },
    )

    res = run_fuse(wd, gp, skip_sheets=True)
    assert res["has_voiceprints"] is True
    assert res["acoustic_segments"] == 3

    import json

    unified = json.loads((wd / "dialogue_unified.json").read_text(encoding="utf-8"))
    assert unified[0]["locked_speaker"] == "甲"
    assert unified[0]["speaker_source"] == "source_badge"
    assert unified[1]["locked_speaker"] == "甲"
    assert unified[1]["speaker_source"] == "cluster_anchor"
    assert unified[1]["voice_top3"][0]["speaker_zh"] == "甲"
    assert unified[1]["voice_top3"][0]["score"] > 0.95
    assert unified[2]["locked_speaker"] == ""
    assert unified[2]["acoustic_cluster"] == "SPK_01"
