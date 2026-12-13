from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from aegisub_mcp.tools import lines as L
from aegisub_mcp.tools import styles as S
from aegisub_mcp.tools import timing as T

from .prep import probe_media


HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
ASS_TAG_RE = re.compile(r"\{[^}]*\}")
SPEAKER_BRACKET_RE = re.compile(r"【([^】]+)】")
SOURCE_SUB_STYLES = {"SourceSub", "SourceSubAbove", "SourceSubTop"}


def _pick_verification_timestamps(events: list, duration: float, n_samples: int = 8) -> list[tuple[str, float]]:
    """Select diverse high-density timestamps including graphic+dialogue overlaps, dual speakers, and late-act sync."""
    dlg = [e for e in events if e.get("Style") in ("Dialogue", "Host", "Whisper")]
    gfx = [
        e
        for e in events
        if e.get("Style") not in ({"Dialogue", "Host", "Whisper", "SubCover", "Default"} | SOURCE_SUB_STYLES)
        and "\\p1" not in (e.get("Text") or "")
    ]

    picked: list[tuple[str, float]] = []

    def add_unique(tag: str, ts: float) -> None:
        if ts <= 0.5 or ts >= duration - 0.5:
            return
        if all(abs(ts - prev_ts) >= 18.0 for _, prev_ts in picked):
            picked.append((tag, round(ts, 3)))

    # 1. Simultaneous graphic + dialogue frames
    for g in gfx:
        gs, ge = g.start_ms / 1000.0, g.end_ms / 1000.0
        for d in dlg:
            ds, de = d.start_ms / 1000.0, d.end_ms / 1000.0
            ov_s, ov_e = max(gs, ds), min(ge, de)
            if ov_e - ov_s >= 0.35:
                add_unique("card_plus_dialogue", 0.5 * (ov_s + ov_e))
                break
        if len(picked) >= max(2, n_samples // 3):
            break

    # 2. Dual-speaker dialogue line
    for d in dlg:
        plain = ASS_TAG_RE.sub("", d.get("Text") or "")
        if len(SPEAKER_BRACKET_RE.findall(plain)) >= 2:
            add_unique("dual_speaker", 0.5 * (d.start_ms + d.end_ms) / 1000.0)
            break

    # 3. Late-act drift check (85%-96% of total duration)
    late_dlg = [d for d in dlg if 0.85 * duration <= (d.start_ms / 1000.0) <= 0.97 * duration]
    if late_dlg:
        mid_late = late_dlg[len(late_dlg) // 2]
        add_unique("late_act_sync", 0.5 * (mid_late.start_ms + mid_late.end_ms) / 1000.0)

    # 4. Fill remaining slots evenly across spoken dialogue timeline
    if dlg and len(picked) < n_samples:
        step = max(1, len(dlg) // (n_samples + 1))
        for idx in range(step // 2, len(dlg), step):
            d = dlg[idx]
            add_unique(f"dialogue_{idx:04d}", 0.5 * (d.start_ms + d.end_ms) / 1000.0)
            if len(picked) >= n_samples:
                break

    picked.sort(key=lambda x: x[1])
    return picked[:n_samples]


def render_5frame_contact_strip(video: str, safe_ass: str, center_ts: float, out_jpg: Path, step_sec: float = 0.2) -> None:
    frames = []
    for k in (-2, -1, 0, 1, 2):
        ts = max(0.0, center_ts + k * step_sec)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tmp_jpg = tf.name
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-copyts",
                    "-i",
                    video,
                    "-vf",
                    f"ass={safe_ass},scale=640:360",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    tmp_jpg,
                ],
                check=True,
            )
            img = cv2.imread(tmp_jpg)
            if img is not None:
                cv2.rectangle(img, (0, 0), (220, 32), (0, 0, 0), -1)
                cv2.putText(
                    img,
                    f"t={ts:.2f}s ({k:+d})",
                    (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (80, 240, 255),
                    2,
                    cv2.LINE_AA,
                )
                frames.append(img)
        finally:
            if os.path.exists(tmp_jpg):
                os.unlink(tmp_jpg)
    if frames:
        strip = np.hstack(frames)
        cv2.imwrite(str(out_jpg), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def run_verify(
    video: str,
    ass_file: str,
    glossary_path: str | None = None,
    outdir: str | None = None,
    samples: int = 8,
    contact_ts: float | None = None,
    allow_hangul: bool = False,
    require_source_sub: bool = False,
) -> dict:
    vpath = str(Path(video).expanduser().resolve())
    apath = Path(ass_file).expanduser().resolve()
    if not apath.exists():
        raise FileNotFoundError(f"ASS file not found: {apath}")

    failures: list[str] = []
    raw_bytes = apath.read_bytes()

    # Gate 1: No UTF-8 BOM & byte-0 `[Script Info]`
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        failures.append("UTF-8 BOM present at byte 0 (must be UTF-8 without BOM)")
    if not raw_bytes.startswith(b"[Script Info]"):
        failures.append(f"Byte 0 is not `[Script Info]`: got {raw_bytes[:32]!r}")

    text = raw_bytes.decode("utf-8", errors="replace")

    # Gate 2: Resolution, Color Matrix & PingFang SC ban
    if "PlayResX: 1920" not in text or "PlayResY: 1080" not in text:
        failures.append("Missing PlayResX: 1920 / PlayResY: 1080")
    if "PingFang SC" in text:
        failures.append("Forbidden font `PingFang SC` detected (breaks libass on macOS; use `Hiragino Sans GB`)")

    # Gate 3: ffprobe format & codec recognition
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", str(apath)],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0 or '"ass"' not in probe.stdout:
        failures.append(f"ffprobe failed to recognize ASS stream: {probe.stderr.strip() or probe.stdout.strip()}")

    # Gate 4: aegisub-mcp validation & strict same-layer overlap check
    open_res = L.ass_open(path=str(apath))
    doc_id = open_res["doc_id"]
    val_res = S.ass_validate(doc_id=doc_id)
    ov_res = T.ass_check_overlaps(doc_id=doc_id, layer_strict=True, tolerate_ms=0)
    if val_res.get("error_count", 0) > 0:
        failures.append(f"ass_validate reported {val_res['error_count']} error(s)")
    if ov_res.get("count", 0) > 0:
        failures.append(f"ass_check_overlaps(layer_strict=True) reported {ov_res['count']} same-layer overlap(s)")

    # Gate 5: 100% visible speaker tags, optional SourceSub pairing & Hangul / forbidden-term audit
    doc = T.workspace.get(doc_id)
    events = [ev for ev in doc.events() if not ev.is_comment]
    dlg_styles = {"Dialogue", "Default", "Host", "Whisper"}
    dlg_events = [
        ev
        for ev in events
        if (ev.get("Style") in dlg_styles) and "\\p1" not in (ev.get("Text") or "")
    ]
    src_sub_events = [ev for ev in events if ev.get("Style") in SOURCE_SUB_STYLES]
    untagged_ids: list[int] = []
    hangul_leaks: list[str] = []
    speaker_seen: set[str] = set()

    for idx, ev in enumerate(dlg_events):
        plain = ASS_TAG_RE.sub("", ev.get("Text") or "").strip()
        if not plain:
            continue
        tags = SPEAKER_BRACKET_RE.findall(plain)
        if not tags:
            untagged_ids.append(idx)
        else:
            for tg in tags:
                speaker_seen.add(tg.strip())

    if not allow_hangul:
        for idx, ev in enumerate(events):
            if ev.get("Style") in SOURCE_SUB_STYLES:
                continue
            raw_t = ev.get("Text") or ""
            if "\\p1" in raw_t:
                continue
            plain = ASS_TAG_RE.sub("", raw_t)
            if HANGUL_RE.search(plain):
                hangul_leaks.append(f"event#{idx}: {plain[:60]}")

    if not dlg_events:
        failures.append("Zero spoken Dialogue events found in ASS file")
    elif untagged_ids:
        failures.append(
            f"{len(untagged_ids)}/{len(dlg_events)} Dialogue events lack visible `【讲话人】` prefix (first: {untagged_ids[:5]})"
        )
    if require_source_sub and len(src_sub_events) < max(1, int(0.95 * len(dlg_events))):
        failures.append(
            f"Missing original-language SourceSub lines: got {len(src_sub_events)} for {len(dlg_events)} Dialogue lines"
        )
    if hangul_leaks:
        failures.append(f"{len(hangul_leaks)} untranslated Hangul leak(s) detected: {hangul_leaks[:3]}")

    # Optional glossary whitelist & forbidden-synonym check
    if glossary_path and os.path.exists(glossary_path):
        glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8"))
        valid_speakers = {c["zh"] for c in glossary.get("cast", [])} | {"众人", "制作组", "旁白"}
        unknown_spk = sorted(speaker_seen - valid_speakers)
        if unknown_spk:
            failures.append(f"Speakers outside glossary whitelist: {unknown_spk}")
        bad_terms_found = []
        for bad_term in glossary.get("forbidden_terms", []):
            if bad_term and bad_term in text:
                bad_terms_found.append(bad_term)
        if bad_terms_found:
            failures.append(f"Forbidden non-canonical terms present: {bad_terms_found}")

    # Gate 6: seconv info
    seconv_bin = os.path.expanduser("~/.local/bin/seconv")
    seconv_ok = False
    if os.path.exists(seconv_bin):
        sp = subprocess.run([seconv_bin, "info", str(apath), "--json"], capture_output=True, text=True)
        seconv_ok = sp.returncode == 0

    # Gate 7: Render real 1080p libass verification frames
    rendered_files: list[str] = []
    if samples > 0 and os.path.exists(vpath):
        vmeta = probe_media(vpath)
        rdir = Path(outdir).expanduser().resolve() if outdir else Path(tempfile.mkdtemp(prefix="fansub_verify_"))
        rdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix="fansub_safe_", suffix=".ass", dir="/tmp", delete=False) as tf:
            safe_ass = tf.name
        shutil.copyfile(str(apath), safe_ass)
        try:
            pts = _pick_verification_timestamps(events, vmeta["duration"], n_samples=samples)
            for k, (label, ts) in enumerate(pts, 1):
                out_jpg = rdir / f"r{k:02d}_{label}_{int(ts)}s.jpg"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        f"{ts:.3f}",
                        "-copyts",
                        "-i",
                        vpath,
                        "-vf",
                        f"ass={safe_ass}",
                        "-frames:v",
                        "1",
                        "-q:v",
                        "3",
                        str(out_jpg),
                    ],
                    check=True,
                )
                if not out_jpg.exists() or out_jpg.stat().st_size < 5000:
                    failures.append(f"Rendered frame {out_jpg} is empty or corrupted")
                else:
                    rendered_files.append(str(out_jpg))
            if contact_ts is not None:
                strip_jpg = rdir / f"contact_strip_{int(contact_ts)}s.jpg"
                render_5frame_contact_strip(vpath, safe_ass, contact_ts, strip_jpg)
                if strip_jpg.exists():
                    rendered_files.append(str(strip_jpg))
        finally:
            if os.path.exists(safe_ass):
                os.unlink(safe_ass)

    tagged_count = len(dlg_events) - len(untagged_ids)
    report = {
        "passed": len(failures) == 0,
        "ass_file": str(apath),
        "video": vpath,
        "total_events": len(events),
        "dialogue_events": len(dlg_events),
        "source_sub_events": len(src_sub_events),
        "speaker_tagged": f"{tagged_count}/{len(dlg_events)} ({100.0 * tagged_count / max(1, len(dlg_events)):.1f}%)",
        "unique_speakers": sorted(speaker_seen),
        "same_layer_overlaps": ov_res.get("count", 0),
        "validate_errors": val_res.get("error_count", 0),
        "validate_warnings": val_res.get("warning_count", 0),
        "hangul_leaks": len(hangul_leaks),
        "seconv_info_ok": seconv_ok,
        "rendered_frames": rendered_files,
        "failures": failures,
    }
    if outdir:
        (Path(outdir).expanduser().resolve() / "qc_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return report
