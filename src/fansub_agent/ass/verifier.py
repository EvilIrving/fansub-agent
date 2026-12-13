"""Programmatic ASS quality gates and real libass rendered frame verification."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from fansub_agent.ass.document import ASSDocument, strip_override_tags
from fansub_agent.config.settings import resolve_bin
from fansub_agent.domain.errors import ExternalToolError
from fansub_agent.domain.io import atomic_write_json, load_glossary
from fansub_agent.domain.models import QCReport

_RE_HANGUL = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F]")
_RE_SPEAKER = re.compile(r"【([^】]+)】")


def _escape_ffmpeg_filter_path(path: Path) -> str:
    raw = str(path.resolve())
    for ch in ("\\", ":", "'", "[", "]", ","):
        raw = raw.replace(ch, f"\\{ch}")
    return raw


def _render_frame(ffmpeg: str, video: Path, ass_file: Path, ts_sec: float, out_jpg: Path) -> bool:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    # Stage ASS under a punctuation-free path so quotes/brackets in video filenames never break libass filter parsing.
    staged_ass = out_jpg.parent / ".verify_render.ass"
    staged_ass.write_bytes(ass_file.read_bytes())
    escaped = _escape_ffmpeg_filter_path(staged_ass)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, ts_sec):.3f}",
        "-copyts",
        "-i",
        str(video),
        "-vf",
        f"ass={escaped}",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out_jpg),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return res.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0
    finally:
        staged_ass.unlink(missing_ok=True)


def _build_contact_strip(
    ffmpeg: str,
    video: Path,
    ass_file: Path,
    center_ts: float,
    out_dir: Path,
) -> Path | None:
    offsets = (-0.4, -0.2, 0.0, 0.2, 0.4)
    thumbs: list[tuple[float, Image.Image]] = []
    for idx, off in enumerate(offsets):
        ts = max(0.0, center_ts + off)
        tmp = out_dir / f".strip_{idx}.jpg"
        if _render_frame(ffmpeg, video, ass_file, ts, tmp):
            with Image.open(tmp) as im:
                thumbs.append((ts, im.resize((480, 270)).convert("RGB")))
            tmp.unlink(missing_ok=True)
    if not thumbs:
        return None
    strip = Image.new("RGB", (480 * len(thumbs), 270), (16, 16, 16))
    draw = ImageDraw.Draw(strip)
    for i, (ts, im) in enumerate(thumbs):
        strip.paste(im, (i * 480, 0))
        draw.rectangle([i * 480 + 6, 6, i * 480 + 130, 28], fill=(0, 0, 0))
        draw.text((i * 480 + 12, 10), f"{ts:.2f}s", fill=(255, 255, 160))
    out_path = out_dir / f"contact_strip_{int(center_ts)}s.jpg"
    strip.save(out_path, format="JPEG", quality=88)
    return out_path


def run_verify(
    video: str | Path,
    ass_file: str | Path,
    glossary_path: str | Path = "",
    outdir: str | Path = "",
    samples: int = 8,
    contact_ts: float | None = None,
    allow_hangul: bool = False,
    require_source_sub: bool = False,
) -> QCReport:
    vpath = Path(video).resolve()
    apath = Path(ass_file).resolve()
    raw_bytes = apath.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace")

    failures: list[str] = []
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        failures.append("UTF-8 BOM detected at byte 0")
    if not raw_text.startswith("[Script Info]"):
        failures.append("byte 0 must start with [Script Info]")
    if "PingFang SC" in raw_text:
        failures.append("forbidden font PingFang SC found (fails macOS libass)")

    doc = ASSDocument.parse(raw_text)
    val = doc.validate()
    failures.extend(val.errors)
    overlaps = doc.check_overlaps(layer_strict=True, tolerate_ms=0)
    if overlaps > 0:
        failures.append(f"same_layer_overlaps={overlaps} (must be 0)")

    whitelist: set[str] = set()
    forbidden: list[str] = []
    if glossary_path and Path(glossary_path).is_file():
        glossary = load_glossary(Path(glossary_path))
        whitelist = glossary.cast_whitelist()
        forbidden = [t for t in glossary.forbidden_terms if t.strip()]

    dialogue_events = [e for e in doc.events if e.kind == "Dialogue" and e.style == "Dialogue"]
    source_sub_events = [
        e
        for e in doc.events
        if e.kind == "Dialogue" and e.style in ("SourceSubAbove", "SourceSubTop")
    ]
    tagged = 0
    unique_speakers: set[str] = set()
    hangul_leaks = 0

    for ev in doc.events:
        if ev.kind != "Dialogue":
            continue
        plain = strip_override_tags(ev.text)
        if ev.style == "Dialogue":
            speakers = _RE_SPEAKER.findall(plain)
            if speakers:
                tagged += 1
                unique_speakers.update(speakers)
                if whitelist:
                    unknown = [s for s in speakers if s not in whitelist]
                    if unknown:
                        failures.append(f"unknown speaker outside glossary whitelist: {unknown}")
        if ev.style not in ("SourceSubAbove", "SourceSubTop", "SubCover"):
            if not allow_hangul and _RE_HANGUL.search(plain):
                hangul_leaks += 1
            for bad in forbidden:
                if bad in plain:
                    failures.append(f"forbidden term {bad!r} found in {ev.style}")

    dlg_count = len(dialogue_events)
    if dlg_count > 0 and tagged < dlg_count:
        failures.append(f"speaker tag coverage incomplete: {tagged}/{dlg_count}")
    if require_source_sub and dlg_count > 0:
        ratio = len(source_sub_events) / dlg_count
        if ratio < 0.95:
            failures.append(
                f"SourceSub coverage below 95%: {len(source_sub_events)}/{dlg_count} ({ratio:.1%})"
            )
    if hangul_leaks > 0:
        failures.append(f"hangul_leaks={hangul_leaks} on Chinese styles")

    ffprobe = resolve_bin("ffprobe")
    if ffprobe:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(apath)],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            failures.append(f"ffprobe rejected ASS: {probe.stderr.strip()}")
        else:
            try:
                streams = json.loads(probe.stdout).get("streams", [])
                if not any(s.get("codec_name") == "ass" for s in streams):
                    failures.append("ffprobe did not recognize codec_name=ass")
            except json.JSONDecodeError:
                failures.append("ffprobe returned invalid JSON")

    seconv_ok = False
    seconv = resolve_bin("seconv")
    if seconv:
        res = subprocess.run(
            [seconv, "info", str(apath), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        seconv_ok = res.returncode == 0

    rendered_frames: list[str] = []
    if outdir and samples > 0 and vpath.is_file():
        ffmpeg = resolve_bin("ffmpeg")
        if not ffmpeg:
            raise ExternalToolError("ffmpeg not found for verification frame rendering")
        out_path = Path(outdir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        pick_events = dialogue_events
        if pick_events:
            n = min(samples, len(pick_events))
            step = max(1, len(pick_events) // n)
            chosen = [pick_events[min(i * step, len(pick_events) - 1)] for i in range(n - 1)]
            chosen.append(pick_events[-1])
            for idx, ev in enumerate(chosen, start=1):
                mid_s = ((ev.start_ms + ev.end_ms) / 2.0) / 1000.0
                label = "late_act_sync" if idx == len(chosen) else f"dialogue_{idx:04d}"
                jpg = out_path / f"r{idx:02d}_{label}_{int(mid_s)}s.jpg"
                if _render_frame(ffmpeg, vpath, apath, mid_s, jpg):
                    rendered_frames.append(str(jpg))
        if contact_ts is not None:
            strip = _build_contact_strip(ffmpeg, vpath, apath, contact_ts, out_path)
            if strip is not None:
                rendered_frames.append(str(strip))

    pct = (tagged / dlg_count * 100.0) if dlg_count else 100.0
    report = QCReport(
        passed=len(failures) == 0,
        ass_file=str(apath),
        video=str(vpath),
        total_events=len(doc.events),
        dialogue_events=dlg_count,
        source_sub_events=len(source_sub_events),
        speaker_tagged=f"{tagged}/{dlg_count} ({pct:.1f}%)",
        unique_speakers=sorted(unique_speakers),
        same_layer_overlaps=overlaps,
        validate_errors=len(val.errors),
        validate_warnings=len(val.warnings),
        hangul_leaks=hangul_leaks,
        seconv_info_ok=seconv_ok,
        rendered_frames=rendered_frames,
        failures=failures,
    )
    if outdir:
        atomic_write_json(Path(outdir).resolve() / "qc_report.json", report)
    return report
