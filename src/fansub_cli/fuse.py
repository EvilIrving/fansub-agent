from __future__ import annotations

import json
import os
import re
import wave
from pathlib import Path

import cv2
import numpy as np
import sherpa_onnx


def _load_wav_mono16k(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16000Hz WAV, got {sr}Hz in {wav_path}")
    return pcm


def extract_voice_embeddings(
    cues: list[dict],
    shots: list[dict],
    vocals_wav: Path,
    model_path: str,
    max_window_sec: float = 2.4,
    min_window_sec: float = 1.1,
) -> np.ndarray:
    samples = _load_wav_mono16k(vocals_wav)
    total_sec = len(samples) / 16000.0
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=model_path,
        num_threads=4,
        provider="cpu",
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    embs = np.zeros((len(cues), 512), dtype=np.float32)

    shot_bounds = [(s["start"], s["end"]) for s in shots]

    def find_shot_window(mid_t: float) -> tuple[float, float]:
        for s_t, e_t in shot_bounds:
            if s_t <= mid_t <= e_t:
                return s_t, e_t
        return 0.0, total_sec

    for idx, c in enumerate(cues):
        st, en = float(c["start"]), float(c["end"])
        mid = 0.5 * (st + en)
        dur = en - st
        if dur > max_window_sec:
            st = mid - 0.5 * max_window_sec
            en = mid + 0.5 * max_window_sec
        elif dur < min_window_sec:
            sh_s, sh_e = find_shot_window(mid)
            pad = 0.5 * (min_window_sec - dur)
            st = max(sh_s, st - pad)
            en = min(sh_e, en + pad)
        i0 = max(0, int(round(st * 16000)))
        i1 = min(len(samples), int(round(en * 16000)))
        if i1 - i0 < 4800:
            continue
        clip = samples[i0:i1]
        stream = extractor.create_stream()
        stream.accept_waveform(16000, clip.tolist())
        stream.input_finished()
        if extractor.is_ready(stream):
            vec = np.asarray(extractor.compute(stream), dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                embs[idx] = vec / norm
    return embs


def render_unresolved_contact_sheets(
    video_path: str,
    unresolved_shots: list[dict],
    outdir: Path,
    fps: float,
    cols: int = 4,
    rows: int = 5,
) -> list[dict]:
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    per_page = cols * rows
    tw, th = 480, 270
    sheets_meta: list[dict] = []

    for page_idx in range(0, len(unresolved_shots), per_page):
        batch = unresolved_shots[page_idx : page_idx + per_page]
        canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        cells = []
        for k, item in enumerate(batch):
            r, c = divmod(k, cols)
            mid_t = 0.5 * (item["start"] + item["end"])
            fno = int(round(mid_t * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
            ok, frm = cap.read()
            if ok and frm is not None:
                thumb = cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA)
            else:
                thumb = np.zeros((th, tw, 3), dtype=np.uint8)
            label = f"S:{item['shot_id']} @{mid_t:.1f}s C#{item['first_cue_id']}"
            cv2.rectangle(thumb, (0, 0), (265, 30), (0, 0, 0), -1)
            cv2.putText(thumb, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 235, 255), 2, cv2.LINE_AA)
            canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = thumb
            cells.append({"cell": k, "shot_id": item["shot_id"], "mid_sec": round(mid_t, 2), "cue_ids": item["cue_ids"]})

        sheet_file = outdir / f"sheet_{page_idx // per_page:02d}.jpg"
        cv2.imwrite(str(sheet_file), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        sheets_meta.append({"sheet": str(sheet_file), "cells": cells})

    cap.release()
    return sheets_meta


def run_fuse(workdir: str, glossary_path: str, force: bool = False) -> dict:
    wd = Path(workdir).expanduser().resolve()
    meta = json.loads((wd / "meta.json").read_text(encoding="utf-8"))
    shots = json.loads((wd / "shots.json").read_text(encoding="utf-8"))
    asr_cues = json.loads((wd / "asr_cues.json").read_text(encoding="utf-8"))
    glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8"))

    alias_to_zh: dict[str, str] = {}
    for c in glossary.get("cast", []):
        zh = c["zh"]
        alias_to_zh[zh.lower()] = zh
        for k in ("source", "ko", "en"):
            if c.get(k):
                alias_to_zh[str(c[k]).strip().lower()] = zh
        for al in c.get("aliases", []):
            alias_to_zh[str(al).strip().lower()] = zh

    # Map every ASR cue to its primary shot_id
    for c in asr_cues:
        mid = 0.5 * (c["start"] + c["end"])
        sid = 0
        for s in shots:
            if s["start"] <= mid <= s["end"]:
                sid = s["shot_id"]
                break
        c["shot_id"] = sid

    # Collect OCR bands if present
    graphics_screens: list[dict] = []
    source_subs: list[dict] = []
    for ocr_file in sorted(wd.glob("ocr_*.json")):
        items = json.loads(ocr_file.read_text(encoding="utf-8"))
        for it in items:
            if not it.get("lines"):
                continue
            role = it.get("role", "card")
            if role == "subcover":
                continue
            if role == "source_sub":
                source_subs.append(it)
            else:
                bx = [
                    min(g["box"][0] for g in it["lines"]),
                    min(g["box"][1] for g in it["lines"]),
                    max(g["box"][2] for g in it["lines"]),
                    max(g["box"][3] for g in it["lines"]),
                ]
                graphics_screens.append(
                    {
                        "band": it.get("band", "card"),
                        "start": it["start"],
                        "end": it["end"],
                        "source": it["full_text"],
                        "box": bx,
                    }
                )

    # Separate unchanging editorial banners inside source_subs that span >=2 distinct spoken ASR sentences
    clean_source_subs: list[dict] = []
    for ss in source_subs:
        ov_asr = [
            a
            for a in asr_cues
            if min(ss["end"], a["end"]) - max(ss["start"], a["start"]) >= 0.35
        ]
        dur = ss["end"] - ss["start"]
        if dur >= 6.5 and len(ov_asr) >= 2:
            bx = [
                min(g["box"][0] for g in ss["lines"]),
                min(g["box"][1] for g in ss["lines"]),
                max(g["box"][2] for g in ss["lines"]),
                max(g["box"][3] for g in ss["lines"]),
            ]
            graphics_screens.append(
                {
                    "band": "editorial_banner",
                    "start": ss["start"],
                    "end": ss["end"],
                    "source": ss["full_text"],
                    "box": bx,
                }
            )
        else:
            clean_source_subs.append(ss)

    # Lock speakers from burned-in badges (`NAME | text` or `[NAME] text`) or matching confessional cards
    for c in asr_cues:
        c["speaker_zh"] = c.get("speaker_zh") or ""
        c["speaker_source"] = ""
        for ss in clean_source_subs:
            if min(ss["end"], c["end"]) - max(ss["start"], c["start"]) >= 0.25:
                ft = ss["full_text"]
                m = re.match(r"^\s*\[?([^|\]:：/]{1,16})\]?\s*[|｜:：]\s*(.+)$", ft)
                if m:
                    cand = m.group(1).strip().lower()
                    if cand in alias_to_zh:
                        c["speaker_zh"] = alias_to_zh[cand]
                        c["speaker_source"] = "source_badge"
                        break

    # Extract ERes2Net voiceprints only when at least one pre-locked speaker anchor exists to form centroids
    vocals_wav = wd / "vocals_16k.wav"
    emb_path = wd / "asr_embeddings.npz"
    eres_model = os.path.expanduser(
        "~/.local/share/fansub-v2/models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    )
    has_anchors = any(c.get("speaker_zh") and "/" not in c.get("speaker_zh", "") for c in asr_cues)
    if has_anchors and vocals_wav.exists() and os.path.exists(eres_model) and asr_cues:
        if force or not emb_path.exists():
            embs = extract_voice_embeddings(asr_cues, shots, vocals_wav, eres_model)
            np.savez_compressed(emb_path, embeddings=embs)
        else:
            embs = np.load(emb_path)["embeddings"]

        centroids: dict[str, np.ndarray] = {}
        by_spk: dict[str, list[np.ndarray]] = {}
        for idx, c in enumerate(asr_cues):
            spk = c.get("speaker_zh") or ""
            if spk and "/" not in spk and np.linalg.norm(embs[idx]) > 0.1:
                by_spk.setdefault(spk, []).append(embs[idx])
        for spk, vecs in by_spk.items():
            mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
            nrm = float(np.linalg.norm(mean_v))
            if nrm > 1e-6:
                centroids[spk] = mean_v / nrm

        if centroids:
            spk_names = list(centroids.keys())
            mat = np.stack([centroids[s] for s in spk_names], axis=0)
            for idx, c in enumerate(asr_cues):
                v = embs[idx]
                if float(np.linalg.norm(v)) < 0.1:
                    c["voice_top5"] = []
                    continue
                sims = mat @ v
                order = np.argsort(-sims)[:5]
                c["voice_top5"] = [
                    {"spk": spk_names[int(j)], "sim": round(float(sims[int(j)]), 3)} for j in order
                ]
                if not c["speaker_zh"] and len(order) >= 1 and float(sims[int(order[0])]) >= 0.72:
                    gap = float(sims[int(order[0])]) - (float(sims[int(order[1])]) if len(order) > 1 else 0.0)
                    if gap >= 0.08:
                        c["speaker_zh"] = spk_names[int(order[0])]
                        c["speaker_source"] = "eres2net_high_conf"

    # Intra-shot single-speaker propagation
    by_shot: dict[int, list[dict]] = {}
    for c in asr_cues:
        by_shot.setdefault(c["shot_id"], []).append(c)
    for sid, group in by_shot.items():
        locked = {c["speaker_zh"] for c in group if c.get("speaker_zh") and "/" not in c["speaker_zh"]}
        if len(locked) == 1:
            only_spk = next(iter(locked))
            for c in group:
                if not c.get("speaker_zh"):
                    c["speaker_zh"] = only_spk
                    c["speaker_source"] = "shot_propagation"

    # Build 4x5 contact sheets for remaining unresolved dialogue shots
    shot_lookup = {s["shot_id"]: s for s in shots}
    unresolved_shots = []
    for sid, group in sorted(by_shot.items()):
        if any(not c.get("speaker_zh") for c in group):
            s_info = shot_lookup.get(sid, {"shot_id": sid, "start": group[0]["start"], "end": group[-1]["end"]})
            unresolved_shots.append(
                {
                    "shot_id": sid,
                    "start": s_info["start"],
                    "end": s_info["end"],
                    "first_cue_id": group[0]["id"],
                    "cue_ids": [c["id"] for c in group],
                }
            )

    sheets_meta = []
    if unresolved_shots and os.environ.get("FANSUB_SKIP_SHEETS") != "1":
        sheets_meta = render_unresolved_contact_sheets(
            meta["path"],
            unresolved_shots,
            wd / "shot_sheets",
            float(meta["fps"]),
        )
    (wd / "unresolved_sheets.json").write_text(json.dumps(sheets_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    (wd / "dialogue_unified.json").write_text(json.dumps(asr_cues, ensure_ascii=False, indent=2), encoding="utf-8")
    graphics_out = {"screens": graphics_screens, "houses": [], "questions": []}
    (wd / "graphics_unified.json").write_text(json.dumps(graphics_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "total_dialogue_cues": len(asr_cues),
        "pre_locked_speakers": sum(1 for c in asr_cues if c.get("speaker_zh")),
        "unresolved_shots": len(unresolved_shots),
        "contact_sheets": len(sheets_meta),
        "graphics_count": len(graphics_screens),
    }
