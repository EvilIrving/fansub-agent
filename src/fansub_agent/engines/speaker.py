"""First-class speaker diarization, ERes2Net/WeSpeaker voiceprints, and multimodal fusion."""

from __future__ import annotations

import json
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from fansub_agent.config.settings import home_dir, load_config, resolve_bin, resolve_hf_token
from fansub_agent.domain.io import atomic_write_json, load_glossary
from fansub_agent.domain.models import (
    ASRCue,
    DialogueUnifiedCue,
    GraphicsDoc,
    Meta,
    ScreenItem,
    Shot,
    SpeakerSegment,
    VoiceCandidate,
)

_RE_BADGE_PREFIX = re.compile(r"^\s*(?:【([^】]{1,18})】|\[([^\]]{1,18})\]|([^\s:：]{1,16})\s*[:：])")


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = l2_normalize(a)
    nb = l2_normalize(b)
    return float(np.dot(na, nb))


def _dominant_cluster(start: float, end: float, segments: list[SpeakerSegment]) -> str:
    scores: dict[str, float] = {}
    for seg in segments:
        ov = min(end, seg.end) - max(start, seg.start)
        if ov > 0.02:
            scores[seg.cluster] = scores.get(seg.cluster, 0.0) + ov
    if not scores:
        return ""
    return max(scores.items(), key=lambda kv: kv[1])[0]


def split_cues_by_speaker_turns(
    cues: list[ASRCue],
    segments: list[SpeakerSegment],
    *,
    min_side_sec: float = 0.40,
) -> list[ASRCue]:
    """Split an ASR cue when word timestamps cross a clear acoustic speaker switch (e.g. A->B)."""
    if not segments:
        return cues

    result: list[ASRCue] = []
    for cue in cues:
        if len(cue.words) < 3:
            result.append(cue)
            continue

        word_clusters = [_dominant_cluster(w.start, w.end, segments) for w in cue.words]
        # Fill tiny unlabelled gaps with their immediate neighbour cluster.
        for i in range(len(word_clusters)):
            if not word_clusters[i] and i > 0:
                word_clusters[i] = word_clusters[i - 1]
        for i in range(len(word_clusters) - 2, -1, -1):
            if not word_clusters[i] and word_clusters[i + 1]:
                word_clusters[i] = word_clusters[i + 1]

        runs: list[tuple[str, int, int]] = []
        run_start = 0
        for i in range(1, len(word_clusters) + 1):
            if i == len(word_clusters) or word_clusters[i] != word_clusters[run_start]:
                runs.append((word_clusters[run_start], run_start, i))
                run_start = i

        valid_runs = [
            (cl, s_i, e_i)
            for cl, s_i, e_i in runs
            if cl and (cue.words[e_i - 1].end - cue.words[s_i].start >= min_side_sec or e_i - s_i >= 2)
        ]
        distinct = {cl for cl, _, _ in valid_runs}
        if len(distinct) < 2:
            result.append(cue)
            continue

        # Merge adjacent runs that belong to the same cluster after tiny noise filtering.
        merged_runs: list[tuple[str, int, int]] = []
        for cl, s_i, e_i in runs:
            if not merged_runs:
                merged_runs.append((cl, s_i, e_i))
                continue
            prev_cl, prev_s, _prev_e = merged_runs[-1]
            dur = cue.words[e_i - 1].end - cue.words[s_i].start
            if cl == prev_cl or (dur < min_side_sec and e_i - s_i < 2):
                merged_runs[-1] = (prev_cl or cl, prev_s, e_i)
            else:
                merged_runs.append((cl, s_i, e_i))

        if len(merged_runs) < 2:
            result.append(cue)
            continue

        for _, s_i, e_i in merged_runs:
            sub_words = cue.words[s_i:e_i]
            sub_text = " ".join(w.text for w in sub_words).strip()
            if not sub_text:
                continue
            result.append(
                ASRCue(
                    id=len(result) + 1,
                    start=round(sub_words[0].start, 3),
                    end=round(sub_words[-1].end, 3),
                    text=sub_text,
                    word_count=len(sub_words),
                    words=sub_words,
                )
            )

    for idx, c in enumerate(result, start=1):
        c.id = idx
    return result


def merge_orphan_cues(
    cues: list[ASRCue],
    segments: list[SpeakerSegment],
    *,
    max_orphan_sec: float = 1.15,
    max_orphan_chars: int = 6,
    max_gap_sec: float = 0.45,
    max_merged_sec: float = 5.8,
) -> list[ASRCue]:
    """Fold tiny orphan trailing fragments (<=1.15s & <=6 chars) into their same-speaker neighbor."""
    if len(cues) < 2:
        return cues
    out: list[ASRCue] = []
    for cue in cues:
        dur = cue.end - cue.start
        text_len = len(cue.text.replace(" ", ""))
        is_orphan = dur <= max_orphan_sec and text_len <= max_orphan_chars
        if out and is_orphan:
            prev = out[-1]
            gap = cue.start - prev.end
            same_spk = (
                not segments
                or _dominant_cluster(prev.start, prev.end, segments)
                == _dominant_cluster(cue.start, cue.end, segments)
            )
            if gap <= max_gap_sec and same_spk and (cue.end - prev.start) <= max_merged_sec:
                prev.end = cue.end
                prev.text = f"{prev.text} {cue.text}".strip()
                prev.words = [*prev.words, *cue.words]
                prev.word_count = len(prev.words) or len(prev.text.split())
                continue
        out.append(cue.model_copy(deep=True))
    for idx, c in enumerate(out, start=1):
        c.id = idx
    return out


def _read_wav_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sr


def _cue_window(
    cue_start: float,
    cue_end: float,
    shot_start: float,
    shot_end: float,
    max_sec: float = 2.4,
    min_sec: float = 1.1,
) -> tuple[float, float]:
    dur = cue_end - cue_start
    mid = 0.5 * (cue_start + cue_end)
    if dur > max_sec:
        return max(0.0, mid - max_sec / 2.0), mid + max_sec / 2.0
    if dur < min_sec:
        half = min_sec / 2.0
        lo = max(0.0, shot_start, mid - half)
        hi = min(shot_end if shot_end > shot_start else mid + half, mid + half)
        return lo, max(lo + 0.2, hi)
    return max(0.0, cue_start), cue_end


def _find_eres2net_model() -> Path | None:
    env_model = os.environ.get("FANSUB_VOICEPRINT_MODEL", "").strip()
    if env_model and Path(env_model).is_file():
        return Path(env_model)
    for cand in (
        home_dir() / "models" / "sherpa-onnx" / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        home_dir() / ".cache" / "fansub" / "eres2net.onnx",
    ):
        if cand.is_file():
            return cand
    return None


def extract_local_cue_embeddings(
    vocals_wav: Path,
    cues: list[DialogueUnifiedCue],
    shots_by_id: dict[int, Shot],
) -> dict[int, list[float]]:
    """Extract L2-normalized ERes2Net embeddings locally when sherpa-onnx + model are available."""
    model_path = _find_eres2net_model()
    if model_path is None or not vocals_wav.is_file():
        return {}
    try:
        import sherpa_onnx  # type: ignore[import-not-found]
    except ImportError:
        return {}

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model_path),
        num_threads=4,
        debug=False,
        provider="cpu",
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    samples, sr = _read_wav_mono_float32(vocals_wav)
    total_sec = len(samples) / float(sr) if sr > 0 else 0.0
    embeddings: dict[int, list[float]] = {}
    for cue in cues:
        shot = shots_by_id.get(cue.shot_id)
        s_lo = shot.start if shot else cue.start
        s_hi = shot.end if shot else cue.end
        w_start, w_end = _cue_window(cue.start, cue.end, s_lo, s_hi)
        w_end = min(total_sec, w_end)
        i0, i1 = int(w_start * sr), int(w_end * sr)
        if i1 - i0 < int(0.3 * sr):
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(sr, samples[i0:i1].tolist())
        stream.input_finished()
        if extractor.is_ready(stream):
            vec = np.asarray(extractor.compute(stream), dtype=np.float32)
            embeddings[cue.id] = l2_normalize(vec).tolist()
    return embeddings


def run_diarize(
    workdir: str | Path,
    *,
    backend: str = "auto",
    force: bool = False,
) -> dict[str, Any]:
    """Run acoustic speaker diarization (pyannote) and/or ERes2Net voiceprint extraction."""
    wd = Path(workdir).resolve()
    seg_path = wd / "speaker_segments.json"
    if not force and seg_path.is_file():
        raw = json.loads(seg_path.read_text(encoding="utf-8"))
        return {"segments": len(raw), "cached": True, "path": str(seg_path)}

    audio = wd / "vocals_16k.wav"
    if not audio.is_file():
        audio = wd / "audio_16k_pts.wav"
    if not audio.is_file():
        raise FileNotFoundError(f"missing vocals_16k.wav / audio_16k_pts.wav in {wd}")

    segments: list[SpeakerSegment] = []
    used_backend = "none"

    if backend in ("auto", "pyannote"):
        hf_token = resolve_hf_token(load_config())
        try:
            from pyannote.audio import Pipeline  # type: ignore[import-not-found]
        except ImportError:
            Pipeline = None
        if Pipeline is not None and hf_token:
            pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
            diarization = pipe(str(audio))
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                if turn.end - turn.start >= 0.15:
                    segments.append(
                        SpeakerSegment(
                            start=round(float(turn.start), 3),
                            end=round(float(turn.end), 3),
                            cluster=str(speaker),
                        )
                    )
            used_backend = "pyannote"

    atomic_write_json(seg_path, [s.model_dump() for s in segments])
    return {"segments": len(segments), "backend": used_backend, "path": str(seg_path)}


def rank_voiceprints(
    cues: list[DialogueUnifiedCue],
    embeddings: dict[int, list[float]],
) -> bool:
    """Build anchored cast centroids and score top-3 voiceprint candidates on every cue."""
    if not embeddings:
        return False

    by_speaker: dict[str, list[np.ndarray]] = {}
    for cue in cues:
        if cue.locked_speaker and cue.id in embeddings:
            vec = l2_normalize(np.asarray(embeddings[cue.id], dtype=np.float32))
            by_speaker.setdefault(cue.locked_speaker, []).append(vec)

    if not by_speaker:
        return False

    centroids: dict[str, np.ndarray] = {
        spk: l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))
        for spk, vecs in by_speaker.items()
    }

    for cue in cues:
        raw_vec = embeddings.get(cue.id)
        if not raw_vec:
            continue
        vec = np.asarray(raw_vec, dtype=np.float32)
        ranked = sorted(
            ((spk, round(cosine_similarity(vec, cen), 4)) for spk, cen in centroids.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
        cue.voice_top3 = [VoiceCandidate(speaker_zh=spk, score=sc) for spk, sc in ranked]
    return True


def _union_ocr_box(lines: list[dict[str, Any]]) -> list[int]:
    xs1, ys1, xs2, ys2 = [], [], [], []
    for ln in lines:
        bx = ln.get("box") or []
        if len(bx) >= 4:
            xs1.append(int(bx[0]))
            ys1.append(int(bx[1]))
            xs2.append(int(bx[2]))
            ys2.append(int(bx[3]))
    if not xs1:
        return []
    return [min(xs1), min(ys1), max(xs2), max(ys2)]


def render_unresolved_contact_sheets(
    video: Path,
    workdir: Path,
    shots_by_id: dict[int, Shot],
    unresolved_shot_ids: list[int],
) -> list[str]:
    ffmpeg = resolve_bin("ffmpeg")
    if not ffmpeg or not video.is_file() or not unresolved_shot_ids:
        return []
    sheets_dir = workdir / "shot_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = sheets_dir / ".thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    thumbs: list[tuple[int, Image.Image]] = []
    for sh_id in unresolved_shot_ids:
        sh = shots_by_id.get(sh_id)
        if not sh:
            continue
        mid = 0.5 * (sh.start + sh.end)
        jpg = thumbs_dir / f"sh_{sh_id:05d}.jpg"
        res = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-ss", f"{mid:.3f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=384:216", str(jpg)],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and jpg.is_file():
            with Image.open(jpg) as im:
                thumbs.append((sh_id, im.convert("RGB")))

    sheet_paths: list[str] = []
    per_sheet = 20
    for page in range(0, len(thumbs), per_sheet):
        batch = thumbs[page : page + per_sheet]
        canvas = Image.new("RGB", (384 * 5, 216 * 4), (16, 16, 16))
        draw = ImageDraw.Draw(canvas)
        for idx, (sh_id, im) in enumerate(batch):
            r, c = divmod(idx, 5)
            x0, y0 = c * 384, r * 216
            canvas.paste(im, (x0, y0))
            draw.rectangle([x0 + 4, y0 + 4, x0 + 110, y0 + 26], fill=(0, 0, 0))
            draw.text((x0 + 10, y0 + 8), f"S{sh_id}", fill=(255, 230, 120))
        out = sheets_dir / f"sheet_{page // per_sheet + 1:02d}.jpg"
        canvas.save(out, format="JPEG", quality=85)
        sheet_paths.append(str(out))
    return sheet_paths


def run_fuse(
    workdir: str | Path,
    glossary_path: str | Path,
    *,
    skip_sheets: bool = False,
) -> dict[str, Any]:
    wd = Path(workdir).resolve()
    meta = Meta.model_validate_json((wd / "meta.json").read_text(encoding="utf-8"))
    shots_raw = json.loads((wd / "shots.json").read_text(encoding="utf-8"))
    shots = [Shot.model_validate(s) for s in shots_raw]
    shots_by_id = {s.shot_id: s for s in shots}

    asr_raw = json.loads((wd / "asr_cues.json").read_text(encoding="utf-8"))
    asr_cues = [ASRCue.model_validate(c) for c in asr_raw]

    segments: list[SpeakerSegment] = []
    seg_path = wd / "speaker_segments.json"
    if seg_path.is_file():
        seg_raw = json.loads(seg_path.read_text(encoding="utf-8"))
        segments = [SpeakerSegment.model_validate(s) for s in seg_raw]
        asr_cues = split_cues_by_speaker_turns(asr_cues, segments)
    asr_cues = merge_orphan_cues(asr_cues, segments)

    glossary = load_glossary(Path(glossary_path))
    alias_to_zh: dict[str, str] = {}
    for member in glossary.cast:
        alias_to_zh[member.zh.lower()] = member.zh
        for key in (member.source, member.ko, member.en, *member.aliases):
            if key.strip():
                alias_to_zh[key.strip().lower()] = member.zh

    cues: list[DialogueUnifiedCue] = []
    for ac in asr_cues:
        mid = 0.5 * (ac.start + ac.end)
        sh_id = 0
        for sh in shots:
            if sh.start <= mid <= sh.end:
                sh_id = sh.shot_id
                break
        cluster = _dominant_cluster(ac.start, ac.end, segments) if segments else ""
        cues.append(
            DialogueUnifiedCue(
                id=ac.id,
                start=ac.start,
                end=ac.end,
                text=ac.text,
                word_count=ac.word_count,
                shot_id=sh_id,
                acoustic_cluster=cluster,
            )
        )

    source_subs: list[dict[str, Any]] = []
    screens: list[ScreenItem] = []
    for ocr_file in sorted(wd.glob("ocr_*.json")):
        try:
            rows = json.loads(ocr_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(rows, list):
            continue
        for item in rows:
            if not isinstance(item, dict) or not item.get("lines"):
                continue
            role = item.get("role", "")
            if role == "subcover":
                continue
            if role == "source_sub":
                source_subs.append(item)
            else:
                bx = _union_ocr_box(item["lines"])
                if len(bx) >= 4:
                    screens.append(
                        ScreenItem(
                            band=str(item.get("band") or ""),
                            start=float(item["start"]),
                            end=float(item["end"]),
                            source=str(item.get("full_text") or ""),
                            box=bx,
                        )
                    )

    clean_source_subs: list[dict[str, Any]] = []
    for ss in source_subs:
        dur = float(ss["end"]) - float(ss["start"])
        ov_cues = sum(
            1 for a in asr_cues if min(float(ss["end"]), a.end) - max(float(ss["start"]), a.start) >= 0.35
        )
        if dur >= 6.5 and ov_cues >= 2:
            bx = _union_ocr_box(ss["lines"])
            if len(bx) >= 4:
                screens.append(
                    ScreenItem(
                        band="editorial_banner",
                        start=float(ss["start"]),
                        end=float(ss["end"]),
                        source=str(ss.get("full_text") or ""),
                        box=bx,
                    )
                )
        else:
            clean_source_subs.append(ss)

    for cue in cues:
        for ss in clean_source_subs:
            if min(float(ss["end"]), cue.end) - max(float(ss["start"]), cue.start) >= 0.25:
                m = _RE_BADGE_PREFIX.match(str(ss.get("full_text") or ""))
                if m:
                    raw_name = (m.group(1) or m.group(2) or m.group(3) or "").strip().lower()
                    if raw_name in alias_to_zh:
                        cue.locked_speaker = alias_to_zh[raw_name]
                        cue.speaker_source = "source_badge"
                        break

    shot_locks: dict[int, set[str]] = {}
    for cue in cues:
        if cue.locked_speaker and cue.shot_id > 0:
            shot_locks.setdefault(cue.shot_id, set()).add(cue.locked_speaker)
    for cue in cues:
        if not cue.locked_speaker and cue.shot_id in shot_locks and len(shot_locks[cue.shot_id]) == 1:
            cue.locked_speaker = next(iter(shot_locks[cue.shot_id]))
            cue.speaker_source = "shot_propagation"

    # Optional verified cluster_map.json (e.g. {"SPK_00": "秋瓷炫"}) locks every cue in that acoustic cluster.
    cmap_path = wd / "cluster_map.json"
    if cmap_path.is_file():
        try:
            cmap = json.loads(cmap_path.read_text(encoding="utf-8"))
            if isinstance(cmap, dict):
                for cue in cues:
                    if not cue.locked_speaker and cue.acoustic_cluster in cmap:
                        mapped = str(cmap[cue.acoustic_cluster] or "").strip()
                        if mapped:
                            cue.locked_speaker = mapped
                            cue.speaker_source = "cluster_map"
        except (OSError, json.JSONDecodeError):
            pass

    # Propagate unambiguous acoustic cluster anchors (solves off-camera speaker attribution).
    cluster_locks: dict[str, set[str]] = {}
    for cue in cues:
        if cue.locked_speaker and cue.acoustic_cluster:
            cluster_locks.setdefault(cue.acoustic_cluster, set()).add(cue.locked_speaker)
    for cue in cues:
        if (
            not cue.locked_speaker
            and cue.acoustic_cluster in cluster_locks
            and len(cluster_locks[cue.acoustic_cluster]) == 1
        ):
            cue.locked_speaker = next(iter(cluster_locks[cue.acoustic_cluster]))
            cue.speaker_source = "cluster_anchor"

    embeddings: dict[int, list[float]] = {}
    emb_path = wd / "voice_embeddings.json"
    if emb_path.is_file():
        try:
            raw_emb = json.loads(emb_path.read_text(encoding="utf-8"))
            if isinstance(raw_emb, list):
                # Timestamped embeddings [{"start", "end", "vec"}]: immune to cue re-indexing after split/merge.
                ts_rows = [
                    (float(r["start"]), float(r["end"]), r["vec"])
                    for r in raw_emb
                    if isinstance(r, dict) and isinstance(r.get("vec"), list)
                ]
                for cue in cues:
                    best_vec: list[float] | None = None
                    best_ov = 0.0
                    for s_e, e_e, vec in ts_rows:
                        ov = min(cue.end, e_e) - max(cue.start, s_e)
                        if ov > best_ov:
                            best_ov = ov
                            best_vec = vec
                    if best_vec is not None:
                        embeddings[cue.id] = best_vec
            elif isinstance(raw_emb, dict):
                embeddings = {int(k): v for k, v in raw_emb.items() if isinstance(v, list)}
        except (OSError, json.JSONDecodeError, ValueError, KeyError):
            pass
    if not embeddings and (wd / "vocals_16k.wav").is_file():
        embeddings = extract_local_cue_embeddings(wd / "vocals_16k.wav", cues, shots_by_id)
        if embeddings:
            atomic_write_json(emb_path, {str(k): v for k, v in embeddings.items()})

    has_voiceprints = rank_voiceprints(cues, embeddings)

    unresolved_shots = sorted({c.shot_id for c in cues if not c.locked_speaker and c.shot_id > 0})
    sheets: list[str] = []
    if not skip_sheets and unresolved_shots:
        sheets = render_unresolved_contact_sheets(Path(meta.path), wd, shots_by_id, unresolved_shots)

    atomic_write_json(wd / "dialogue_unified.json", [c.model_dump() for c in cues])
    atomic_write_json(wd / "graphics_unified.json", GraphicsDoc(screens=screens))
    atomic_write_json(wd / "unresolved_sheets.json", {"shots": unresolved_shots, "sheets": sheets})

    locked_count = sum(1 for c in cues if c.locked_speaker)
    return {
        "cues": len(cues),
        "locked_speakers": locked_count,
        "acoustic_segments": len(segments),
        "has_voiceprints": has_voiceprints,
        "screens": len(screens),
        "unresolved_shots": len(unresolved_shots),
        "sheets": len(sheets),
    }
