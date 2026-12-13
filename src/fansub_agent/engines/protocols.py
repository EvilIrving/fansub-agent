"""Pluggable Protocol interfaces decoupling pipeline stages from local/cloud backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from fansub_agent.domain.models import ASRCue, Meta, SpeakerSegment


class LLMEngine(Protocol):
    def complete(self, prompt: str, *, model: str = "", max_retries: int = 4) -> str: ...


class SearchEngine(Protocol):
    def search_batch(self, queries: list[str], *, max_results: int = 3) -> str: ...


class AudioPrepEngine(Protocol):
    def prepare(
        self,
        video: Path,
        workdir: Path,
        *,
        scdet_threshold: float = 12.0,
        no_vocals: bool = False,
        no_proxy: bool = False,
        force: bool = False,
    ) -> Meta: ...


class ASREngine(Protocol):
    def transcribe(
        self,
        workdir: Path,
        *,
        glossary_path: Path | None = None,
        lang: str = "en",
        backend: str = "qwen3-1.7b",
        quant: str = "q8_0",
        max_len: int = 44,
        threads: int = 8,
        force: bool = False,
    ) -> list[ASRCue]: ...


class DiarizerEngine(Protocol):
    def diarize(self, workdir: Path, *, force: bool = False) -> list[SpeakerSegment]: ...


class OCREngine(Protocol):
    def run_bands(
        self,
        workdir: Path,
        bands_config: Path,
        *,
        workers: int = 6,
        force: bool = False,
    ) -> dict[str, Any]: ...
