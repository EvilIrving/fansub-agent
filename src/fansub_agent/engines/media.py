"""FFmpeg PTS-locked audio/keyframe prep and CrispASR runner with prompt-echo filtering."""

from __future__ import annotations

import json
import platform
import re
import subprocess
from pathlib import Path

from fansub_agent.config.settings import home_dir, resolve_bin
from fansub_agent.domain.errors import ExternalToolError
from fansub_agent.domain.io import atomic_write_json, atomic_write_text, load_glossary
from fansub_agent.domain.models import ASRCue, Glossary, Meta, Shot, WordTiming

_RE_SRT_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})")
_RE_SCDET = re.compile(r"lavfi\.scd\.time[:=]\s*([0-9.]+)")


def _require_bin(name: str, *extra: str | Path) -> str:
    exe = resolve_bin(name, *extra)
    if not exe:
        raise ExternalToolError(f"{name} binary not found on PATH")
    return exe


def probe_media(path: Path) -> Meta:
    ffprobe = _require_bin("ffprobe")
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise ExternalToolError(f"ffprobe failed on {path}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    width, height, fps = 1920, 1080, 25.0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or 1920)
            height = int(stream.get("height") or 1080)
            rate = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "25/1")
            if "/" in rate:
                num, den = rate.split("/", 1)
                if float(den) > 0:
                    fps = float(num) / float(den)
            else:
                fps = float(rate)
            if duration <= 0 and stream.get("duration"):
                duration = float(stream["duration"])
            break
    return Meta(path=str(path.resolve()), width=width, height=height, fps=round(fps, 4), duration=duration)


def _probe_duration(path: Path) -> float:
    ffprobe = _require_bin("ffprobe")
    res = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return 0.0
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def run_prep(
    video: str | Path,
    workdir: str | Path,
    *,
    scdet_threshold: float = 12.0,
    no_vocals: bool = False,
    no_proxy: bool = False,
    force: bool = False,
    max_drift_sec: float = 0.15,
    vocal_model: str = "htdemucs.yaml",
) -> Meta:
    vpath = Path(video).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"video not found: {vpath}")
    wd = Path(workdir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    ffmpeg = _require_bin("ffmpeg")

    meta = probe_media(vpath)
    atomic_write_json(wd / "meta.json", meta)

    wav16 = wd / "audio_16k_pts.wav"
    if force or not wav16.is_file():
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(vpath), "-vn",
                "-af", "aresample=async=1:first_pts=0",
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav16),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"ffmpeg audio_16k_pts failed: {res.stderr.strip()}")

    if meta.duration > 0:
        wav_dur = _probe_duration(wav16)
        if wav_dur > 0 and abs(wav_dur - meta.duration) > max_drift_sec:
            raise ExternalToolError(
                f"PTS drift exceeded {max_drift_sec}s: video={meta.duration:.3f}s wav={wav_dur:.3f}s"
            )

    wav44 = wd / "audio_44k_pts.wav"
    if not no_vocals and (force or not wav44.is_file()):
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(vpath), "-vn",
                "-af", "aresample=async=1:first_pts=0",
                "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(wav44),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"ffmpeg audio_44k_pts failed: {res.stderr.strip()}")

    kf_path = wd / "keyframes.txt"
    shots_path = wd / "shots.json"
    if force or not kf_path.is_file() or not shots_path.is_file():
        sc = subprocess.run(
            [
                ffmpeg, "-v", "info", "-i", str(vpath), "-an",
                "-vf", f"scale=320:180,scdet=threshold={scdet_threshold},metadata=print:file=-",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        times: list[float] = [0.0]
        for m in _RE_SCDET.finditer(sc.stdout + "\n" + sc.stderr):
            ts = float(m.group(1))
            if ts - times[-1] >= 0.25:
                times.append(ts)
        frames = sorted({round(t * meta.fps) for t in times})
        kf_lines = ["# keyframe format v1", *[str(f) for f in frames]]
        atomic_write_text(kf_path, "\n".join(kf_lines) + "\n")

        bounds = [*times, max(meta.duration, times[-1] + 0.1)]
        shots = [
            Shot(shot_id=idx, start=round(bounds[idx], 3), end=round(bounds[idx + 1], 3))
            for idx in range(len(bounds) - 1)
            if bounds[idx + 1] > bounds[idx]
        ]
        atomic_write_json(shots_path, [s.model_dump() for s in shots])

    vocals = wd / "vocals_16k.wav"
    if not no_vocals and (force or not vocals.is_file()):
        sep_bin = resolve_bin(
            "audio-separator",
            home_dir() / ".local" / "share" / "fansub-v2" / "venv" / "bin" / "audio-separator",
        )
        if not sep_bin:
            raise ExternalToolError(
                "audio-separator not found for local vocal stem (install `uv sync --extra audio` or use --no-vocals / cloud mode)"
            )
        sep_out = wd / ".sep_tmp"
        sep_out.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [sep_bin, str(wav44), "-m", vocal_model, "--output_dir", str(sep_out), "--single_stem", "Vocals"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"audio-separator failed: {res.stderr.strip()}")
        cands = [p for p in sorted(sep_out.glob("*")) if p.is_file() and "vocal" in p.name.lower()]
        if not cands:
            cands = [p for p in sorted(sep_out.glob("*.wav")) if p.is_file()]
        if not cands:
            raise ExternalToolError(f"audio-separator produced no vocals stem in {sep_out}")
        dec = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(cands[0]), "-ac", "1", "-ar", "16000", str(vocals)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dec.returncode != 0:
            raise ExternalToolError(f"ffmpeg vocal resample failed: {dec.stderr.strip()}")

    proxy = wd / "proxy_540p.mp4"
    if not no_proxy and (force or not proxy.is_file()):
        codec = "h264_videotoolbox" if platform.system() == "Darwin" else "libx264"
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(vpath), "-an",
                "-vf", "scale=-2:540", "-c:v", codec, "-g", "30", str(proxy),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"ffmpeg proxy_540p failed: {res.stderr.strip()}")

    return meta


def build_hotword_context(glossary: Glossary, lang: str = "en") -> str:
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip()
        if v and v.lower() not in seen:
            seen.add(v.lower())
            tokens.append(v)

    for member in glossary.cast:
        _add(member.source)
        _add(member.ko if lang == "ko" else member.en)
        for alias in member.aliases:
            _add(alias)
    for term in glossary.terms:
        _add(term.source or term.raw)
        if lang == "ko":
            _add(term.ko)
        else:
            _add(term.en)
    return ", ".join(tokens[:120])


def _srt_ts_to_sec(text: str) -> float:
    m = _RE_SRT_TIME.search(text)
    if not m:
        return 0.0
    h, mm, ss, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return h * 3600 + mm * 60 + ss + ms / 1000.0


def parse_srt_cues(srt_text: str) -> list[ASRCue]:
    cues: list[ASRCue] = []
    blocks = re.split(r"\r?\n\r?\n+", srt_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
        if ts_idx < 0:
            continue
        start_s, end_s = lines[ts_idx].split("-->", 1)
        body = " ".join(lines[ts_idx + 1 :]).strip()
        if not body:
            continue
        cues.append(
            ASRCue(
                id=len(cues) + 1,
                start=round(_srt_ts_to_sec(start_s), 3),
                end=round(_srt_ts_to_sec(end_s), 3),
                text=body,
                word_count=len(body.split()),
            )
        )
    return cues


def is_prompt_echo_cue(text: str, context: str) -> bool:
    if not context.strip():
        return False
    norm_text = re.sub(r"[\s,，·•/|]+", " ", text.strip().lower())
    ctx_terms = [t.strip().lower() for t in context.split(",") if t.strip()]
    if not ctx_terms:
        return False
    if norm_text in " ".join(ctx_terms) and len(norm_text) >= 12:
        return True
    parts = [p.strip().lower() for p in re.split(r"[,，·•/|]+", text) if p.strip()]
    return bool(len(parts) >= 3 and all(p in ctx_terms for p in parts))


def parse_asr_outputs(srt_path: Path, json_path: Path, context: str = "") -> list[ASRCue]:
    cues = parse_srt_cues(srt_path.read_text(encoding="utf-8", errors="replace"))
    words: list[WordTiming] = []
    if json_path.is_file():
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            raw_words = raw.get("words") if isinstance(raw, dict) else None
            if isinstance(raw_words, list):
                for item in raw_words:
                    if not isinstance(item, dict):
                        continue
                    w_txt = str(item.get("word") or item.get("text") or "").strip()
                    raw_off = item.get("offsets")
                    offsets: dict[str, float] = raw_off if isinstance(raw_off, dict) else {}
                    w_start = float(item.get("start") or (offsets.get("from", 0.0) / 1000.0))
                    w_end = float(item.get("end") or (offsets.get("to", 0.0) / 1000.0))
                    if w_txt and w_end > w_start:
                        words.append(WordTiming(text=w_txt, start=round(w_start, 3), end=round(w_end, 3)))
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    filtered: list[ASRCue] = []
    for cue in cues:
        if is_prompt_echo_cue(cue.text, context):
            continue
        cue_words = [
            w for w in words if min(w.end, cue.end) - max(w.start, cue.start) >= 0.02
        ]
        cue.id = len(filtered) + 1
        cue.words = cue_words
        if cue_words:
            cue.word_count = len(cue_words)
        filtered.append(cue)
    return filtered


def run_asr(
    workdir: str | Path,
    *,
    glossary_path: str | Path = "",
    lang: str = "en",
    backend: str = "qwen3-1.7b",
    quant: str = "q8_0",
    max_len: int = 44,
    threads: int = 8,
    force: bool = False,
) -> list[ASRCue]:
    wd = Path(workdir).resolve()
    cues_path = wd / "asr_cues.json"
    if not force and cues_path.is_file():
        raw = json.loads(cues_path.read_text(encoding="utf-8"))
        return [ASRCue.model_validate(item) for item in raw]

    wav16 = wd / "audio_16k_pts.wav"
    if not wav16.is_file():
        raise FileNotFoundError(f"missing {wav16}; run `fansub prep` first")

    context = ""
    if glossary_path and Path(glossary_path).is_file():
        context = build_hotword_context(load_glossary(Path(glossary_path)), lang)

    srt_path = wd / "asr_raw.srt"
    json_path = wd / "asr_raw.json"
    if force or not srt_path.is_file() or not json_path.is_file():
        crisp = _require_bin("crispasr")
        aligner = "wav2vec2-aligner" if lang == "en" else "auto"
        cmd = [
            crisp,
            "--backend", backend,
            "-m", "auto",
            "--model-quant", quant,
            "--auto-download",
            "-f", str(wav16),
            "-l", lang,
            "--vad",
            "-vm", "firered",
            "-vt", "0.35",
            "-vp", "180",
            "-vsd", "200",
            "-am", aligner,
            "--force-aligner",
            "-sp",
            "-ml", str(max_len),
            "-t", str(threads),
            "-of", str(wd / "asr_raw"),
            "-ojf",
            "-osrt",
        ]
        if context:
            cmd.extend(["--context", context])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise ExternalToolError(f"crispasr failed: {res.stderr.strip()}")

    cues = parse_asr_outputs(srt_path, json_path, context)
    atomic_write_json(cues_path, [c.model_dump() for c in cues])
    return cues
