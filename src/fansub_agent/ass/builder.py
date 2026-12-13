"""Broadcast-grade ASS v4.00+ assembly with dual-position SourceSub and card dodging."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fansub_agent.ass.document import (
    ASSDocument,
    ASSEvent,
    ASSStyle,
    load_keyframes_ms,
    store_ms,
)
from fansub_agent.domain.errors import ConfigError
from fansub_agent.domain.io import apply_post_replace, load_glossary
from fansub_agent.domain.models import (
    BuildMode,
    DialogueFinalCue,
    Glossary,
    GraphicsDoc,
    Meta,
    SourceSubMode,
    SubCover,
)

_RE_DASH_SPLIT = re.compile(r"\s*[-—]+\s*")
_RE_SPEAKER_TAG = re.compile(r"【[^】]+】")

VALID_BUILD_MODES: tuple[BuildMode, ...] = ("auto", "raw", "cover", "supplement")
VALID_SOURCE_SUBS: tuple[SourceSubMode, ...] = ("auto", "above", "top", "none")


def default_styles(dialogue_margin_v: int = 26) -> list[ASSStyle]:
    return [
        ASSStyle(name="SubCover", fontname="Hiragino Sans GB", fontsize=20, outline=0, shadow=0, alignment=7, margin_l=0, margin_r=0, margin_v=0),
        ASSStyle(name="Dialogue", fontname="Hiragino Sans GB", fontsize=45, primary_colour="&H00FFFFFF", outline_colour="&H00121212", back_colour="&H78000000", bold=-1, outline=2.6, shadow=1.4, alignment=2, margin_l=40, margin_r=40, margin_v=dialogue_margin_v),
        ASSStyle(name="SourceSubAbove", fontname="Hiragino Sans GB", fontsize=29, primary_colour="&H00DCE8F2", outline_colour="&H00121212", back_colour="&H70000000", bold=0, outline=2.3, shadow=1.0, alignment=2, margin_l=60, margin_r=60, margin_v=80),
        ASSStyle(name="SourceSubTop", fontname="Hiragino Sans GB", fontsize=30, primary_colour="&H00DCE8F2", outline_colour="&H00121212", back_colour="&H70000000", bold=0, outline=2.4, shadow=1.0, alignment=8, margin_l=180, margin_r=180, margin_v=32),
        ASSStyle(name="ScreenCard", fontname="Hiragino Sans GB", fontsize=36, primary_colour="&H00FFF6D6", outline_colour="&H00141414", back_colour="&H78000000", bold=-1, outline=2.6, shadow=1.2, alignment=8, margin_l=40, margin_r=40, margin_v=28),
    ]


def format_speaker_dialogue(cue: DialogueFinalCue, glossary: Glossary) -> str:
    clean_zh = apply_post_replace(cue.zh, glossary)
    speaker = apply_post_replace(cue.speaker_zh, glossary) or "旁白"
    if _RE_SPEAKER_TAG.search(clean_zh):
        return clean_zh
    if "/" in speaker:
        names = [n.strip() for n in speaker.split("/") if n.strip()]
        parts = [p.strip() for p in _RE_DASH_SPLIT.split(clean_zh) if p.strip()]
        if len(names) >= 2 and len(parts) >= 2:
            c1 = glossary.speaker_color(names[0])
            c2 = glossary.speaker_color(names[1])
            return (
                f"{{\\fs39\\c{c1}}}【{names[0]}】{{\\r\\fs45}}{parts[0]}  "
                f"{{\\fs39\\c{c2}}}【{names[1]}】{{\\r\\fs45}}{' '.join(parts[1:])}"
            )
    color = glossary.speaker_color(speaker)
    return f"{{\\fs39\\c{color}}}【{speaker}】{{\\r\\fs45}}{clean_zh}"


def _detect_burned_in_source_subs(workdir: Path, dialogue_count: int) -> bool:
    source_sub_cues = 0
    for ocr_file in sorted(workdir.glob("ocr_*.json")):
        try:
            rows = json.loads(ocr_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict) and row.get("role") == "source_sub" and row.get("lines"):
                source_sub_cues += 1
    threshold = max(15, int(dialogue_count * 0.25))
    return source_sub_cues >= threshold


def resolve_source_sub_mode(
    requested: str,
    build_mode: str,
    glossary: Glossary,
    meta: Meta,
    workdir: Path,
    dialogue_count: int,
) -> SourceSubMode:
    if requested not in VALID_SOURCE_SUBS:
        raise ConfigError(f"invalid source_sub {requested!r} (expected auto|above|top|none)")
    if build_mode == "supplement":
        return "none"
    if requested in ("above", "top", "none"):
        return requested  # type: ignore[return-value]
    if glossary.has_burned_in_source_subs is True or meta.has_burned_in_source_subs is True:
        return "none"
    if glossary.source_sub_pos in ("above", "top", "none"):
        return glossary.source_sub_pos  # type: ignore[return-value]
    if meta.source_sub_pos in ("above", "top", "none"):
        return meta.source_sub_pos  # type: ignore[return-value]
    if _detect_burned_in_source_subs(workdir, dialogue_count):
        return "none"
    return "above"


def _overlaps_any(start_ms: int, end_ms: int, spans: list[tuple[int, int]], min_ms: int = 120) -> bool:
    return any(min(end_ms, se) - max(start_ms, ss) >= min_ms for ss, se in spans)


def _resolve_layer_overlaps(events: list[ASSEvent]) -> list[ASSEvent]:
    by_layer: dict[int, list[ASSEvent]] = {}
    for ev in events:
        by_layer.setdefault(ev.layer, []).append(ev)
    out: list[ASSEvent] = []
    for layer_evs in by_layer.values():
        layer_evs.sort(key=lambda e: (e.start_ms, e.end_ms))
        cleaned: list[ASSEvent] = []
        for ev in layer_evs:
            ev.start_ms = store_ms(ev.start_ms)
            ev.end_ms = store_ms(ev.end_ms)
            if cleaned and cleaned[-1].end_ms > ev.start_ms:
                prev = cleaned[-1]
                if ev.start_ms - prev.start_ms >= 120:
                    prev.end_ms = ev.start_ms
                else:
                    ev.start_ms = prev.end_ms
            if ev.end_ms - ev.start_ms >= 100:
                cleaned.append(ev)
        out.extend(cleaned)
    return out


def _subcover_vector(box: list[int]) -> str:
    x1, y1, x2, y2 = box[:4]
    return (
        f"{{\\an7\\pos(0,0)\\1c&H0C0C0C&\\1a&H00&\\3a&HFF&\\4a&HFF&\\blur6\\p1}}"
        f"m {x1} {y1} l {x2} {y1} {x2} {y2} {x1} {y2}{{\\p0}}"
    )


def run_build(
    workdir: str | Path,
    glossary_path: str | Path,
    out_ass: str | Path,
    mode: str = "auto",
    source_sub: str = "auto",
    title: str = "",
) -> dict[str, Any]:
    if mode not in VALID_BUILD_MODES:
        raise ConfigError(f"invalid mode {mode!r} (expected auto|raw|cover|supplement)")
    if source_sub not in VALID_SOURCE_SUBS:
        raise ConfigError(f"invalid source_sub {source_sub!r} (expected auto|above|top|none)")

    wd = Path(workdir).resolve()
    glossary = load_glossary(Path(glossary_path))
    meta = Meta.model_validate_json((wd / "meta.json").read_text(encoding="utf-8"))

    dlg_raw = json.loads((wd / "dialogue_final_zh.json").read_text(encoding="utf-8"))
    dialogue_cues = [DialogueFinalCue.model_validate(item) for item in dlg_raw]

    graphics = GraphicsDoc()
    g_path = wd / "graphics_final_zh.json"
    if g_path.is_file():
        graphics = GraphicsDoc.model_validate_json(g_path.read_text(encoding="utf-8"))

    subcovers: list[SubCover] = []
    sc_path = wd / "subcovers.json"
    if sc_path.is_file():
        sc_raw = json.loads(sc_path.read_text(encoding="utf-8"))
        subcovers = [SubCover.model_validate(item) for item in sc_raw]

    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "cover" if subcovers else "raw"

    resolved_src_sub = resolve_source_sub_mode(
        source_sub, effective_mode, glossary, meta, wd, len(dialogue_cues)
    )

    dialogue_margin_v = 26 if resolved_src_sub == "above" else 34
    doc = ASSDocument(
        title=title or glossary.title or Path(meta.path).stem,
        styles=default_styles(dialogue_margin_v=dialogue_margin_v),
    )

    lower_cards: list[tuple[int, int]] = []
    top_cards: list[tuple[int, int]] = []
    for item in (*graphics.houses, *graphics.questions):
        lower_cards.append((store_ms(int(item.start * 1000)), store_ms(int(item.end * 1000))))
    for scr in graphics.screens:
        s_ms = store_ms(int(scr.start * 1000))
        e_ms = store_ms(int(scr.end * 1000))
        if len(scr.box) >= 4:
            if scr.box[3] >= 850:
                lower_cards.append((s_ms, e_ms))
            if scr.box[1] <= 140:
                top_cards.append((s_ms, e_ms))

    events: list[ASSEvent] = []

    if effective_mode == "cover":
        for sc in subcovers:
            if len(sc.box) < 4:
                continue
            events.append(
                ASSEvent(
                    layer=0 if sc.mid_mask else 1,
                    start_ms=store_ms(int(sc.start * 1000)),
                    end_ms=store_ms(int(sc.end * 1000)),
                    style="SubCover",
                    text=_subcover_vector(sc.box),
                )
            )

    if effective_mode != "supplement":
        for cue in dialogue_cues:
            s_ms = store_ms(int(cue.start * 1000))
            e_ms = store_ms(int(cue.end * 1000))
            if e_ms <= s_ms:
                continue
            events.append(
                ASSEvent(
                    layer=2,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    style="Dialogue",
                    name=cue.speaker_zh,
                    text=format_speaker_dialogue(cue, glossary),
                )
            )
            if resolved_src_sub != "none" and cue.source_clean.strip():
                use_top = resolved_src_sub == "top" or (
                    resolved_src_sub == "above"
                    and _overlaps_any(s_ms, e_ms, lower_cards, 120)
                    and not _overlaps_any(s_ms, e_ms, top_cards, 120)
                )
                events.append(
                    ASSEvent(
                        layer=6,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        style="SourceSubTop" if use_top else "SourceSubAbove",
                        name=cue.speaker_zh,
                        text=cue.source_clean.strip(),
                    )
                )

    for scr in graphics.screens:
        zh = apply_post_replace(scr.zh, glossary)
        if not zh:
            continue
        s_ms = store_ms(int(scr.start * 1000))
        e_ms = store_ms(int(scr.end * 1000))
        if e_ms <= s_ms:
            continue
        if len(scr.box) >= 4:
            x1, y1, x2, y2 = scr.box[:4]
            px = max(120, min(1800, (x1 + x2) // 2))
            if y1 >= 700:
                cap_y = 900 if resolved_src_sub == "above" else 936
                py = min(cap_y, max(640, y1 - 12))
                tag = f"{{\\an2\\pos({px},{py})}}"
            elif y1 <= 150:
                base_y = max(84, y2 + 8) if resolved_src_sub == "top" else max(42, y2 + 8)
                tag = f"{{\\an8\\pos({px},{base_y})}}"
            else:
                floor_y = 82 if resolved_src_sub == "top" else 46
                py = max(floor_y, y1 - 8)
                tag = f"{{\\an2\\pos({px},{py})}}"
        else:
            tag = "{\\an8\\pos(960,84)}"
        events.append(
            ASSEvent(
                layer=5,
                start_ms=s_ms,
                end_ms=e_ms,
                style="ScreenCard",
                text=f"{tag}{zh}",
            )
        )

    doc.events = _resolve_layer_overlaps(events)
    kf_ms = load_keyframes_ms(wd / "keyframes.txt", meta.fps)
    dlg_indices = [
        i
        for i, ev in enumerate(doc.events)
        if ev.style in ("Dialogue", "SourceSubAbove", "SourceSubTop")
    ]
    doc.snap_to_keyframes(kf_ms, dlg_indices, max_dist_ms=120)
    doc.snap_to_frames(meta.fps)
    doc.sweep_and_clamp_overlaps(meta.fps)

    out_path = Path(out_ass).resolve()
    doc.save(out_path)

    val = doc.validate()
    overlaps = doc.check_overlaps(layer_strict=True, tolerate_ms=0)
    return {
        "ass_file": str(out_path),
        "mode": effective_mode,
        "source_sub": resolved_src_sub,
        "total_events": len(doc.events),
        "same_layer_overlaps": overlaps,
        "validate_errors": len(val.errors),
    }
