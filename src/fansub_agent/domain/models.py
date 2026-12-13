"""Canonical Pydantic v2 domain schemas shared across local and remote stages."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ProfileName = Literal["auto", "gpu", "colab", "mac", "cpu"]
BuildMode = Literal["auto", "raw", "cover", "supplement"]
SourceSubMode = Literal["auto", "above", "top", "none"]
GPUTier = Literal["T4", "L4", "A100", "G4", "H100"]
ColabVariant = Literal["VARIANT_CPU", "VARIANT_GPU"]


class CastMember(BaseModel):
    model_config = ConfigDict(extra="allow")

    zh: str
    source: str = ""
    ko: str = ""
    en: str = ""
    aliases: list[str] = Field(default_factory=list)
    color_ass: str = ""
    role: str = ""


class TermEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: str = ""
    ko: str = ""
    en: str = ""
    zh: str = ""
    raw: str = ""

    @classmethod
    def from_raw(cls, value: Any) -> TermEntry:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(raw=value)
        if isinstance(value, dict):
            return cls.model_validate(value)
        return cls(raw=str(value))


class Glossary(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str = ""
    lang: str = "en"
    has_burned_in_source_subs: bool | None = None
    source_sub_pos: Literal["above", "top", "none", ""] = ""
    cast: list[CastMember] = Field(default_factory=list)
    terms: list[TermEntry] = Field(default_factory=list)
    post_replace: dict[str, str] = Field(default_factory=dict)
    forbidden_terms: list[str] = Field(default_factory=list)

    @field_validator("terms", mode="before")
    @classmethod
    def _coerce_terms(cls, value: Any) -> list[TermEntry]:
        if not value:
            return []
        if isinstance(value, dict):
            return [TermEntry(source=str(k), zh=str(v)) for k, v in value.items()]
        return [TermEntry.from_raw(item) for item in value]

    @field_validator("post_replace", mode="before")
    @classmethod
    def _coerce_post_replace(cls, value: Any) -> dict[str, str]:
        if not value:
            return {}
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items() if k}
        if isinstance(value, list):
            out: dict[str, str] = {}
            for pair in value:
                if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0]:
                    out[str(pair[0])] = str(pair[1])
            return out
        return {}

    def cast_whitelist(self) -> set[str]:
        names = {c.zh.strip() for c in self.cast if c.zh.strip()}
        names.update({"众人", "制作组", "旁白"})
        return names

    def speaker_color(self, speaker_zh: str) -> str:
        for member in self.cast:
            if member.zh == speaker_zh and member.color_ass:
                return member.color_ass
        return "&H00A8E6FF&"


class Meta(BaseModel):
    model_config = ConfigDict(extra="allow")

    path: str
    width: int = 1920
    height: int = 1080
    fps: float = 25.0
    duration: float = 0.0
    has_burned_in_source_subs: bool | None = None
    source_sub_pos: str = ""


class Shot(BaseModel):
    shot_id: int
    start: float
    end: float


class WordTiming(BaseModel):
    text: str
    start: float
    end: float


class ASRCue(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    start: float
    end: float
    text: str
    word_count: int = 0
    words: list[WordTiming] = Field(default_factory=list)


class SpeakerSegment(BaseModel):
    """Acoustic diarization turn produced by pyannote/WeSpeaker/ERes2Net."""

    start: float
    end: float
    cluster: str
    confidence: float = 1.0
    embedding: list[float] = Field(default_factory=list)


class VoiceCandidate(BaseModel):
    speaker_zh: str
    score: float


class DialogueUnifiedCue(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    start: float
    end: float
    text: str
    word_count: int = 0
    shot_id: int = 0
    locked_speaker: str = ""
    speaker_source: str = ""
    acoustic_cluster: str = ""
    voice_top3: list[VoiceCandidate] = Field(default_factory=list)


class DialogueFinalCue(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    start: float
    end: float
    speaker_zh: str
    source_clean: str = ""
    zh: str
    dual_speaker: bool = False


class ScreenItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    band: str = ""
    start: float
    end: float
    source: str = ""
    zh: str = ""
    box: list[int] = Field(default_factory=list)


class SpanItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    start: float
    end: float
    text: str = ""
    zh: str = ""
    box: list[int] = Field(default_factory=list)


class GraphicsDoc(BaseModel):
    model_config = ConfigDict(extra="allow")

    screens: list[ScreenItem] = Field(default_factory=list)
    houses: list[SpanItem] = Field(default_factory=list)
    questions: list[SpanItem] = Field(default_factory=list)


class SubCover(BaseModel):
    model_config = ConfigDict(extra="allow")

    start: float
    end: float
    box: list[int]
    mid_mask: bool = False


class VerifiedTermItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: str
    source_fixed: str = ""
    accepted_zh: str = ""
    status: str = "unconfirmed"
    evidence: str = ""


class VerifiedTermsDoc(BaseModel):
    model_config = ConfigDict(extra="allow")

    terms: list[VerifiedTermItem] = Field(default_factory=list)


class QCReport(BaseModel):
    passed: bool
    ass_file: str
    video: str
    total_events: int
    dialogue_events: int
    source_sub_events: int
    speaker_tagged: str
    unique_speakers: list[str]
    same_layer_overlaps: int
    validate_errors: int
    validate_warnings: int
    hangul_leaks: int
    seconv_info_ok: bool
    rendered_frames: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
