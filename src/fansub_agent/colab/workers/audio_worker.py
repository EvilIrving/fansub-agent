"""Remote Colab GPU worker: RoFormer vocal separation, CUDA CrispASR, and speaker diarization."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

JOB_DIR = Path("/content/fansub_job")
LOCAL_CACHE = Path("/content/fansub-cache")
BIN_DIR = LOCAL_CACHE / "bin"
UVR_DIR = LOCAL_CACHE / "uvr-models"
CRISPASR_DIR = LOCAL_CACHE / "crispasr"
SHERPA_DIR = LOCAL_CACHE / "sherpa-onnx"
CRISPASR_VERSION = "v0.8.59"
CRISPASR_URL = (
    f"https://github.com/crispstrobe/crispasr/releases/download/{CRISPASR_VERSION}/"
    "crispasr-linux-x86_64-cuda13.tar.gz"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [audio_worker] {msg}", flush=True)


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    log("EXEC " + " ".join(cmd[:8]))
    return subprocess.run(cmd, check=check, text=True)


def ensure_crispasr() -> Path:
    for cand in BIN_DIR.rglob("crispasr"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            return cand
    archive = BIN_DIR / "crispasr-linux-x86_64-cuda13.tar.gz"
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        log(f"Downloading {CRISPASR_URL}")
        urllib.request.urlretrieve(CRISPASR_URL, archive)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(BIN_DIR)
    for cand in BIN_DIR.rglob("crispasr"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            return cand
    raise FileNotFoundError("crispasr binary not found after extraction")


def ensure_audio_separator() -> str:
    exe = shutil.which("audio-separator")
    if exe:
        return exe
    if shutil.which("uv"):
        run(["uv", "pip", "install", "--system", "-q", "audio-separator[gpu]"])
    else:
        run([sys.executable, "-m", "pip", "install", "-q", "audio-separator[gpu]"])
    exe = shutil.which("audio-separator")
    if not exe:
        raise RuntimeError("audio-separator still missing after install")
    return exe


def decode_inputs() -> tuple[Path, Path]:
    src_mka = JOB_DIR / "source_audio.mka"
    wav16 = JOB_DIR / "audio_16k.wav"
    wav44 = JOB_DIR / "audio_44k.wav"
    if src_mka.is_file():
        if not wav16.is_file():
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src_mka), "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", str(wav16)])
        if not wav44.is_file():
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src_mka), "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", "44100", str(wav44)])
    else:
        fl16 = JOB_DIR / "audio_16k.flac"
        fl44 = JOB_DIR / "audio_44k.flac"
        if fl16.is_file() and not wav16.is_file():
            run(["ffmpeg", "-y", "-v", "error", "-i", str(fl16), "-ac", "1", "-ar", "16000", str(wav16)])
        if fl44.is_file() and not wav44.is_file():
            run(["ffmpeg", "-y", "-v", "error", "-i", str(fl44), "-ac", "2", "-ar", "44100", str(wav44)])
    return wav16, wav44


def run_gpu_diarization(vocals_wav: Path, cfg: dict[str, Any]) -> dict[str, int]:
    """Run pyannote diarization and/or sherpa-onnx ERes2Net embeddings on the Colab GPU/VM."""
    diarize_done = JOB_DIR / "diarize.done"
    if diarize_done.is_file() or not vocals_wav.is_file():
        return {"segments": 0, "embeddings": 0}

    segments: list[dict[str, Any]] = []
    hf_token = str(cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
    if hf_token:
        try:
            import torch  # type: ignore[import-not-found]
            from pyannote.audio import Pipeline  # type: ignore[import-not-found]

            try:
                pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
            except TypeError:
                pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
            if torch.cuda.is_available():
                pipe.to(torch.device("cuda"))
            diar = pipe(str(vocals_wav))
            for turn, _, spk in diar.itertracks(yield_label=True):
                if turn.end - turn.start >= 0.15:
                    segments.append({"start": round(float(turn.start), 3), "end": round(float(turn.end), 3), "cluster": str(spk)})
            (JOB_DIR / "speaker_segments.json").write_text(json.dumps(segments, indent=2), encoding="utf-8")
            log(f"pyannote diarization segments={len(segments)}")
        except Exception as exc:
            log(f"pyannote skipped: {exc}")

    embeddings_count = 0
    onnx_models = sorted(SHERPA_DIR.glob("*.onnx")) if SHERPA_DIR.is_dir() else []
    if not onnx_models:
        try:
            SHERPA_DIR.mkdir(parents=True, exist_ok=True)
            eres_url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
            eres_dst = SHERPA_DIR / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
            log(f"Downloading ERes2Net voiceprint model -> {eres_dst.name}")
            urllib.request.urlretrieve(eres_url, eres_dst)
            onnx_models = [eres_dst]
        except Exception as exc:
            log(f"ERes2Net download skipped: {exc}")
    srt_path = JOB_DIR / "asr_raw.srt"
    if onnx_models and srt_path.is_file():
        try:
            import numpy as np
            import sherpa_onnx  # type: ignore[import-not-found]

            extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(onnx_models[0]), num_threads=4, provider="cpu")
            )
            with wave.open(str(vocals_wav), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            import re

            ts_re = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})")
            blocks = re.split(r"\r?\n\r?\n+", srt_path.read_text(encoding="utf-8", errors="replace").strip())
            emb_rows: list[dict[str, Any]] = []
            for blk in blocks:
                lns = [x.strip() for x in blk.splitlines() if x.strip()]
                if len(lns) < 2 or "-->" not in lns[1]:
                    continue
                m = ts_re.findall(lns[1])
                if len(m) < 2:
                    continue
                s_sec = int(m[0][0]) * 3600 + int(m[0][1]) * 60 + int(m[0][2]) + int(m[0][3]) / 1000.0
                e_sec = int(m[1][0]) * 3600 + int(m[1][1]) * 60 + int(m[1][2]) + int(m[1][3]) / 1000.0
                mid = 0.5 * (s_sec + e_sec)
                dur = min(2.4, max(1.1, e_sec - s_sec))
                i0 = max(0, int((mid - dur / 2.0) * sr))
                i1 = min(len(pcm), int((mid + dur / 2.0) * sr))
                if i1 - i0 < int(0.3 * sr):
                    continue
                stream = extractor.create_stream()
                stream.accept_waveform(sr, pcm[i0:i1].tolist())
                stream.input_finished()
                if extractor.is_ready(stream):
                    vec = np.asarray(extractor.compute(stream), dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-12:
                        vec = vec / norm
                    emb_rows.append({"start": round(s_sec, 3), "end": round(e_sec, 3), "vec": vec.tolist()})
            if emb_rows:
                (JOB_DIR / "voice_embeddings.json").write_text(json.dumps(emb_rows), encoding="utf-8")
                embeddings_count = len(emb_rows)
                log(f"ERes2Net embeddings={embeddings_count}")
        except Exception as exc:
            log(f"ERes2Net skipped: {exc}")

    diarize_done.write_text("OK", encoding="utf-8")
    return {"segments": len(segments), "embeddings": embeddings_count}


def main() -> None:
    t0 = time.time()
    cfg = json.loads((JOB_DIR / "job_config.json").read_text(encoding="utf-8"))
    wav16, wav44 = decode_inputs()

    vocals_wav = JOB_DIR / "vocals_16k.wav"
    if not cfg.get("skip_vocals") and not (JOB_DIR / "vocals.done").is_file():
        sep = ensure_audio_separator()
        out_dir = JOB_DIR / "sep_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        run([
            sep, str(wav44),
            "-m", str(cfg.get("vocal_model") or "vocals_mel_band_roformer.ckpt"),
            "--model_file_dir", str(UVR_DIR),
            "--output_dir", str(out_dir),
            "--single_stem", "Vocals",
        ])
        cands = [p for p in sorted(out_dir.glob("*")) if p.is_file() and "vocal" in p.name.lower()]
        if not cands:
            cands = [p for p in sorted(out_dir.glob("*.wav")) if p.is_file()]
        if not cands:
            raise FileNotFoundError(f"audio-separator did not produce vocals stem in {out_dir} (files={[p.name for p in out_dir.iterdir()]})")
        run(["ffmpeg", "-y", "-v", "error", "-i", str(cands[0]), "-ac", "1", "-ar", "16000", str(vocals_wav)])
        run(["ffmpeg", "-y", "-v", "error", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", str(JOB_DIR / "vocals_16k.flac")])
        (JOB_DIR / "vocals.done").write_text("OK", encoding="utf-8")

    if not cfg.get("skip_asr") and not (JOB_DIR / "asr.done").is_file():
        crisp = ensure_crispasr()
        asr_in = vocals_wav if (cfg.get("use_vocal_stem") and vocals_wav.is_file()) else wav16
        lang = str(cfg.get("lang") or "en")
        aligner = "wav2vec2-aligner" if lang == "en" else "auto"
        cmd = [
            str(crisp),
            "--gpu-backend",
            "cuda",
            "--backend",
            str(cfg.get("backend") or "qwen3-1.7b"),
            "-m",
            "auto",
            "--model-quant",
            str(cfg.get("quant") or "f16"),
            "--auto-download",
            "-f",
            str(asr_in),
            "-l",
            lang,
            "--vad",
            "-vm",
            "firered",
            "-vt",
            "0.35",
            "-vp",
            "180",
            "-vsd",
            "200",
            "-am",
            aligner,
            "--force-aligner",
            "-sp",
            "-ml",
            str(int(cfg.get("max_len") or 44)),
            "-of",
            str(JOB_DIR / "asr_raw"),
            "-ojf",
            "-osrt",
        ]
        if int(cfg.get("beam_size") or 0) > 0:
            cmd.extend(["-bs", str(int(cfg["beam_size"]))])
        if cfg.get("context"):
            cmd.extend(["--context", str(cfg["context"])])
        env = dict(os.environ)
        env["CRISPASR_CACHE_DIR"] = str(CRISPASR_DIR)
        env["XDG_CACHE_HOME"] = str(LOCAL_CACHE)
        subprocess.run(cmd, check=True, env=env)
        (JOB_DIR / "asr.done").write_text("OK", encoding="utf-8")

    diar_summary = run_gpu_diarization(vocals_wav, cfg)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "vocals_done": (JOB_DIR / "vocals.done").is_file(),
        "asr_done": (JOB_DIR / "asr.done").is_file(),
        "diarization": diar_summary,
    }
    (JOB_DIR / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (JOB_DIR / "worker.done").write_text("OK", encoding="utf-8")
    log(f"DONE {summary}")


if __name__ == "__main__":
    main()
