"""Atomic file persistence, deterministic text normalization, and LLM JSON extraction."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from fansub_agent.domain.models import Glossary

_RE_CRY = re.compile(r"[ㅠㅜ]{2,}")
_RE_LAUGH = re.compile(r"[ㅋ]{2,}")
_RE_CHUCKLE = re.compile(r"[ㅎ]{2,}")
_RE_TRAIL_PERIOD = re.compile(r"[。]+$")


def new_uuid4() -> str:
    return str(uuid.uuid4())


def atomic_write_bytes(path: Path, data: bytes, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), mode=mode)


def atomic_write_json(path: Path, payload: Any, mode: int | None = None) -> None:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, raw, mode=mode)


def load_glossary(path: Path) -> Glossary:
    return Glossary.model_validate_json(path.read_text(encoding="utf-8"))


def apply_post_replace(text: str, glossary: Glossary | dict[str, Any]) -> str:
    cleaned = (text or "").strip()
    pairs = (
        glossary.post_replace.items()
        if isinstance(glossary, Glossary)
        else (glossary.get("post_replace") or {}).items()
    )
    for old, new in pairs:
        if old:
            cleaned = cleaned.replace(old, new)
    cleaned = _RE_CRY.sub("呜呜", cleaned)
    cleaned = _RE_LAUGH.sub("哈哈", cleaned)
    cleaned = _RE_CHUCKLE.sub("呵呵", cleaned)
    return _RE_TRAIL_PERIOD.sub("", cleaned)


def extract_json_array(raw: str) -> list[Any]:
    """Decode the first JSON array of objects, skipping prose brackets like [1]."""
    decoder = json.JSONDecoder()
    fallback: list[Any] | None = None
    for idx, ch in enumerate(raw):
        if ch != "[":
            continue
        try:
            obj, _ = decoder.raw_decode(raw[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list):
            if not obj or all(isinstance(item, dict) for item in obj):
                return obj
            if fallback is None:
                fallback = obj
    if fallback is not None:
        return fallback
    raise ValueError(f"no JSON array found in LLM output: {raw[:240]!r}")
