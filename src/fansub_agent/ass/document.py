"""Pure-Python ASS v4.00+ document model, snapping, overlap sweeping, and validation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from fansub_agent.domain.io import atomic_write_text

_RE_TIME = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2,3})$")
_RE_BRACES = re.compile(r"\{[^}]*\}")

STYLE_FORMAT = (
    "Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, "
    "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
)
EVENT_FORMAT = "Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


def round_half_away(value: float) -> int:
    if value >= 0:
        return math.floor(value + 0.5)
    return -math.floor(-value + 0.5)


def store_ms(ms: int) -> int:
    """Round milliseconds to ASS centisecond resolution (half away from zero)."""
    return round_half_away(ms / 10.0) * 10


def format_time(ms: int) -> str:
    """Format milliseconds as Aegisub H:MM:SS.cc rounding halves away from zero."""
    clamped = max(0, ms)
    cs = round_half_away(clamped / 10.0)
    hours = cs // 360000
    rem = cs % 360000
    minutes = rem // 6000
    rem %= 6000
    seconds = rem // 100
    centis = rem % 100
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def parse_time_ms(text: str) -> int:
    m = _RE_TIME.match(text.strip())
    if not m:
        raise ValueError(f"invalid ASS timestamp: {text!r}")
    h, mm, ss, frac = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    ms = int(frac) * 10 if len(frac) == 2 else int(frac)
    return ((h * 60 + mm) * 60 + ss) * 1000 + ms


def strip_override_tags(text: str) -> str:
    return _RE_BRACES.sub("", text).replace("\\N", " ").replace("\\n", " ").strip()


@dataclass
class ASSStyle:
    name: str
    fontname: str = "Hiragino Sans GB"
    fontsize: int = 45
    primary_colour: str = "&H00FFFFFF"
    secondary_colour: str = "&H000000FF"
    outline_colour: str = "&H00121212"
    back_colour: str = "&H70000000"
    bold: int = -1
    italic: int = 0
    underline: int = 0
    strikeout: int = 0
    scale_x: int = 100
    scale_y: int = 100
    spacing: float = 0.0
    angle: float = 0.0
    border_style: int = 1
    outline: float = 2.6
    shadow: float = 1.4
    alignment: int = 2
    margin_l: int = 40
    margin_r: int = 40
    margin_v: int = 34
    encoding: int = 1

    def to_line(self) -> str:
        return (
            f"Style: {self.name},{self.fontname},{self.fontsize},{self.primary_colour},"
            f"{self.secondary_colour},{self.outline_colour},{self.back_colour},"
            f"{self.bold},{self.italic},{self.underline},{self.strikeout},"
            f"{self.scale_x},{self.scale_y},{self.spacing:g},{self.angle:g},"
            f"{self.border_style},{self.outline:g},{self.shadow:g},{self.alignment},"
            f"{self.margin_l},{self.margin_r},{self.margin_v},{self.encoding}"
        )


@dataclass
class ASSEvent:
    kind: str = "Dialogue"
    layer: int = 2
    start_ms: int = 0
    end_ms: int = 0
    style: str = "Dialogue"
    name: str = ""
    margin_l: int = 0
    margin_r: int = 0
    margin_v: int = 0
    effect: str = ""
    text: str = ""

    def to_line(self) -> str:
        return (
            f"{self.kind}: {self.layer},{format_time(self.start_ms)},{format_time(self.end_ms)},"
            f"{self.style},{self.name},{self.margin_l},{self.margin_r},{self.margin_v},"
            f"{self.effect},{self.text}"
        )


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ASSDocument:
    title: str = "Fansub"
    play_res_x: int = 1920
    play_res_y: int = 1080
    wrap_style: int = 2
    scaled_border_and_shadow: str = "yes"
    ycbcr_matrix: str = "TV.709"
    styles: list[ASSStyle] = field(default_factory=list)
    events: list[ASSEvent] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            "[Script Info]",
            f"Title: {self.title}",
            "ScriptType: v4.00+",
            f"PlayResX: {self.play_res_x}",
            f"PlayResY: {self.play_res_y}",
            f"WrapStyle: {self.wrap_style}",
            f"ScaledBorderAndShadow: {self.scaled_border_and_shadow}",
            f"YCbCr Matrix: {self.ycbcr_matrix}",
            "",
            "[V4+ Styles]",
            f"Format: {STYLE_FORMAT}",
            *[style.to_line() for style in self.styles],
            "",
            "[Events]",
            f"Format: {EVENT_FORMAT}",
            *[event.to_line() for event in self.events],
            "",
        ]
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        atomic_write_text(path, self.render())

    @classmethod
    def parse(cls, raw: str) -> ASSDocument:
        doc = cls()
        section = ""
        for line in raw.lstrip("\ufeff").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(";"):
                continue
            if stripped.startswith("[") and stripped.endswith("]"):
                section = stripped.lower()
                continue
            if section == "[script info]" and ":" in stripped:
                key, val = stripped.split(":", 1)
                k = key.strip().lower()
                v = val.strip()
                if k == "title":
                    doc.title = v
                elif k == "playresx":
                    doc.play_res_x = int(v)
                elif k == "playresy":
                    doc.play_res_y = int(v)
                elif k == "wrapstyle":
                    doc.wrap_style = int(v)
                elif k == "scaledborderandshadow":
                    doc.scaled_border_and_shadow = v
                elif k == "ycbcr matrix":
                    doc.ycbcr_matrix = v
            elif section == "[v4+ styles]" and stripped.startswith("Style:"):
                parts = [p.strip() for p in stripped[6:].split(",")]
                if len(parts) >= 23:
                    doc.styles.append(
                        ASSStyle(
                            name=parts[0],
                            fontname=parts[1],
                            fontsize=int(float(parts[2])),
                            primary_colour=parts[3],
                            secondary_colour=parts[4],
                            outline_colour=parts[5],
                            back_colour=parts[6],
                            bold=int(parts[7]),
                            italic=int(parts[8]),
                            underline=int(parts[9]),
                            strikeout=int(parts[10]),
                            scale_x=int(float(parts[11])),
                            scale_y=int(float(parts[12])),
                            spacing=float(parts[13]),
                            angle=float(parts[14]),
                            border_style=int(parts[15]),
                            outline=float(parts[16]),
                            shadow=float(parts[17]),
                            alignment=int(parts[18]),
                            margin_l=int(parts[19]),
                            margin_r=int(parts[20]),
                            margin_v=int(parts[21]),
                            encoding=int(parts[22]),
                        )
                    )
            elif section == "[events]" and (
                stripped.startswith("Dialogue:") or stripped.startswith("Comment:")
            ):
                kind, rest = stripped.split(":", 1)
                parts = rest.split(",", 9)
                if len(parts) == 10:
                    doc.events.append(
                        ASSEvent(
                            kind=kind.strip(),
                            layer=int(parts[0].strip()),
                            start_ms=parse_time_ms(parts[1]),
                            end_ms=parse_time_ms(parts[2]),
                            style=parts[3].strip(),
                            name=parts[4].strip(),
                            margin_l=int(parts[5].strip() or 0),
                            margin_r=int(parts[6].strip() or 0),
                            margin_v=int(parts[7].strip() or 0),
                            effect=parts[8].strip(),
                            text=parts[9],
                        )
                    )
        return doc

    def snap_to_keyframes(
        self,
        keyframes_ms: list[int],
        indices: list[int],
        max_dist_ms: int = 120,
    ) -> None:
        if not keyframes_ms:
            return
        kfs = sorted(keyframes_ms)
        for idx in indices:
            if idx < 0 or idx >= len(self.events):
                continue
            ev = self.events[idx]
            for attr in ("start_ms", "end_ms"):
                val = getattr(ev, attr)
                best = min(kfs, key=lambda k: abs(k - val))
                if abs(best - val) <= max_dist_ms:
                    setattr(ev, attr, store_ms(best))
            if ev.end_ms <= ev.start_ms:
                ev.end_ms = ev.start_ms + 200

    def snap_to_frames(self, fps: float) -> None:
        if fps <= 0:
            return
        for ev in self.events:
            s_frame = round_half_away((ev.start_ms / 1000.0) * fps)
            e_frame = round_half_away((ev.end_ms / 1000.0) * fps)
            ev.start_ms = store_ms(round_half_away((s_frame / fps) * 1000.0))
            ev.end_ms = store_ms(round_half_away((e_frame / fps) * 1000.0))
            if ev.end_ms <= ev.start_ms:
                ev.end_ms = store_ms(ev.start_ms + max(20, round_half_away(1000.0 / fps)))

    def sweep_and_clamp_overlaps(self, fps: float) -> None:
        frame_ms = max(20, round_half_away(1000.0 / fps)) if fps > 0 else 40
        by_layer: dict[int, list[ASSEvent]] = {}
        for ev in self.events:
            if ev.kind != "Dialogue":
                continue
            by_layer.setdefault(ev.layer, []).append(ev)
        for layer_events in by_layer.values():
            layer_events.sort(key=lambda e: (e.start_ms, e.end_ms))
            for ev in layer_events:
                ev.start_ms = store_ms(ev.start_ms)
                ev.end_ms = store_ms(ev.end_ms)
                if ev.end_ms - ev.start_ms <= 90:
                    ev.end_ms = store_ms(ev.start_ms + 200)
            for i in range(len(layer_events) - 1):
                cur = layer_events[i]
                nxt = layer_events[i + 1]
                if cur.end_ms > nxt.start_ms:
                    clamped_end = store_ms(nxt.start_ms)
                    if clamped_end - cur.start_ms >= frame_ms:
                        cur.end_ms = clamped_end
                    else:
                        nxt.start_ms = store_ms(cur.start_ms + frame_ms)
                        cur.end_ms = nxt.start_ms
                        if nxt.end_ms <= nxt.start_ms:
                            nxt.end_ms = store_ms(nxt.start_ms + max(200, frame_ms))

    def check_overlaps(self, *, layer_strict: bool = True, tolerate_ms: int = 0) -> int:
        groups: dict[int, list[ASSEvent]] = {}
        for ev in self.events:
            if ev.kind != "Dialogue":
                continue
            key = ev.layer if layer_strict else 0
            groups.setdefault(key, []).append(ev)
        overlaps = 0
        for group in groups.values():
            ordered = sorted(group, key=lambda e: (store_ms(e.start_ms), store_ms(e.end_ms)))
            for i in range(len(ordered) - 1):
                if store_ms(ordered[i].end_ms) - store_ms(ordered[i + 1].start_ms) > tolerate_ms:
                    overlaps += 1
        return overlaps

    def validate(self) -> ValidationResult:
        res = ValidationResult()
        style_names = {s.name for s in self.styles}
        if self.play_res_x <= 0 or self.play_res_y <= 0:
            res.errors.append("invalid PlayRes dimensions")
        for idx, ev in enumerate(self.events):
            if ev.kind != "Dialogue":
                continue
            if ev.style not in style_names:
                res.errors.append(f"event {idx}: unknown style {ev.style!r}")
            if ev.end_ms <= ev.start_ms:
                res.errors.append(f"event {idx}: non-positive duration ({ev.start_ms}..{ev.end_ms})")
            if not ev.text.strip():
                res.warnings.append(f"event {idx}: empty text")
        return res


def load_keyframes_ms(path: Path, fps: float) -> list[int]:
    if not path.is_file() or fps <= 0:
        return []
    out: list[int] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            frame = int(line)
        except ValueError:
            continue
        out.append(store_ms(round_half_away((frame / fps) * 1000.0)))
    return sorted(set(out))
