#!/usr/bin/env python3
"""Self-contained Colab CUDA worker for fansub HTDemucs vocal separation + CrispASR.

Runs inside a Colab Linux GPU runtime (/content/fansub_job/). Resolves model weights and
the CrispASR CUDA binary from persistent storage in priority order:
  1. Mounted Google Drive (/content/drive/MyDrive/fansub-cloud-cache)
  2. GCS bucket via short-lived token (if job_config sets gcs_bucket + token file exists)
  3. Direct download from pinned upstream URLs (only on cold boot; saved back to Drive if mounted)
"""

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
from pathlib import Path

JOB_DIR = Path("/content/fansub_job")
LOCAL_CACHE = Path("/content/fansub-cache")
DRIVE_CACHE = Path("/content/drive/MyDrive/fansub-cloud-cache")
CRISPASR_VERSION = "v0.8.59"
CRISPASR_URL = (
    f"https://github.com/crispstrobe/crispasr/releases/download/{CRISPASR_VERSION}/"
    "crispasr-linux-x86_64-cuda13.tar.gz"
)
CRISPASR_MODELS_DIR = LOCAL_CACHE / "crispasr"
UVR_MODELS_DIR = LOCAL_CACHE / "uvr-models"
BIN_DIR = LOCAL_CACHE / "bin"


def log(msg: str) -> None:
    print(f"[fansub-cloud] {msg}", flush=True)


def run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, env=env, check=check)


def gcs_download_object(bucket: str, obj_path: str, dest: Path, token: str) -> bool:
    quoted = urllib.parse.quote(obj_path, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quoted}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            with open(dest, "wb") as fh:
                shutil.copyfileobj(resp, fh)
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def gcs_sync_prefix(bucket: str, prefix: str, dest_dir: Path, token: str) -> int:
    params = urllib.parse.urlencode({"prefix": prefix})
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{params}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("items", [])
    count = 0
    for item in items:
        name = item["name"]
        if name.endswith("/"):
            continue
        rel = name[len(prefix) :].lstrip("/")
        target = dest_dir / rel
        if target.exists() and target.stat().st_size == int(item.get("size", -1)):
            continue
        if gcs_download_object(bucket, name, target, token):
            count += 1
            log(f"GCS cached: {rel} ({target.stat().st_size / 1e6:.1f} MB)")
    return count


def gcs_upload_object(bucket: str, obj_path: str, src: Path, token: str) -> None:
    params = urllib.parse.urlencode({"uploadType": "media", "name": obj_path})
    url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{params}"
    size = src.stat().st_size
    with open(src, "rb") as fh:
        req = urllib.request.Request(
            url,
            data=fh,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(size),
            },
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            resp.read()


def gcs_persist_dir(bucket: str, prefix: str, sub: str, local_dir: Path, token: str) -> int:
    """Upload any files in local_dir not yet present in GCS back to the persistent bucket."""
    if not bucket or not token or not local_dir.exists():
        return 0
    params = urllib.parse.urlencode({"prefix": f"{prefix.strip('/')}/{sub}/"})
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{params}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    existing = {item["name"]: int(item.get("size", -1)) for item in data.get("items", [])}
    uploaded = 0
    for f in local_dir.iterdir():
        if not f.is_file() or f.name.endswith(".src"):
            continue
        obj_name = f"{prefix.strip('/')}/{sub}/{f.name}"
        if existing.get(obj_name) == f.stat().st_size:
            continue
        gcs_upload_object(bucket, obj_name, f, token)
        uploaded += 1
        log(f"Persisted to GCS: {obj_name} ({f.stat().st_size / 1e6:.1f} MB)")
    return uploaded


def warm_cache(cfg: dict) -> tuple[str, str, str]:
    for d in (CRISPASR_MODELS_DIR, UVR_MODELS_DIR, BIN_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Google Drive warm copy (fast internal Google network -> local NVMe)
    if DRIVE_CACHE.exists():
        log(f"Warming local NVMe cache from Drive: {DRIVE_CACHE}")
        for sub, target in (
            ("crispasr", CRISPASR_MODELS_DIR),
            ("uvr-models", UVR_MODELS_DIR),
            ("bin", BIN_DIR),
        ):
            src = DRIVE_CACHE / sub
            if src.exists():
                for item in src.iterdir():
                    dst = target / item.name
                    if item.is_file() and (not dst.exists() or dst.stat().st_size != item.stat().st_size):
                        shutil.copy2(item, dst)
                        log(f"Drive -> NVMe: {sub}/{item.name} ({dst.stat().st_size / 1e6:.1f} MB)")

    # 2. GCS warm copy (unattended, zero interactive mount)
    bucket = (cfg.get("gcs_bucket") or "").replace("gs://", "").strip("/")
    prefix = (cfg.get("gcs_prefix") or "fansub-cloud-cache").strip("/")
    token = ""
    token_file = JOB_DIR / ".gcs_token"
    if bucket and token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
        try:
            token_file.unlink()
        except OSError:
            pass
        log(f"Warming local NVMe cache from GCS: gs://{bucket}/{prefix}/")
        n = gcs_sync_prefix(bucket, prefix + "/", LOCAL_CACHE, token)
        log(f"GCS sync complete ({n} files downloaded)")
    return bucket, prefix, token


def ensure_crispasr() -> Path:
    for cand in BIN_DIR.rglob("crispasr"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            return cand

    archive = LOCAL_CACHE / "crispasr-linux-x86_64-cuda13.tar.gz"
    if not archive.exists():
        log(f"Downloading CrispASR CUDA {CRISPASR_VERSION} from GitHub Releases...")
        urllib.request.urlretrieve(CRISPASR_URL, archive)
    log(f"Extracting {archive.name}...")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(BIN_DIR)
    for cand in BIN_DIR.rglob("crispasr"):
        if cand.is_file():
            os.chmod(cand, 0o755)
            if DRIVE_CACHE.exists():
                drive_archive = DRIVE_CACHE / archive.name
                if not drive_archive.exists():
                    drive_archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(archive, drive_archive)
            return cand
    raise FileNotFoundError("Failed to locate crispasr binary after extraction")


def ensure_audio_separator() -> str:
    exe = shutil.which("audio-separator")
    if exe:
        return exe
    log("Installing audio-separator[gpu] via uv/pip...")
    if shutil.which("uv"):
        run(["uv", "pip", "install", "--system", "-q", "audio-separator[gpu]"])
    else:
        run([sys.executable, "-m", "pip", "install", "-q", "audio-separator[gpu]"])
    exe = shutil.which("audio-separator")
    if not exe:
        raise RuntimeError("audio-separator still not found after install")
    return exe


def detect_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        return out
    except Exception:
        return "CPU (no nvidia-smi)"


def main() -> int:
    t0 = time.time()
    cfg_path = JOB_DIR / "job_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    gpu_info = detect_gpu()
    log(f"Runtime hardware: {gpu_info}")

    bucket, prefix, gcs_token = warm_cache(cfg)

    outputs: dict[str, str] = {}
    timings: dict[str, float] = {}

    # Step 0: If compact source_audio.mka/.m4a was uploaded, decode PTS-aligned WAVs right on Colab
    src_audio = JOB_DIR / "source_audio.mka"
    if not src_audio.exists():
        src_audio = JOB_DIR / "source_audio.m4a"
    wav44 = JOB_DIR / "audio_44k_pts.wav"
    wav16 = JOB_DIR / "audio_16k_pts.wav"
    if src_audio.exists():
        if not cfg.get("skip_vocals") and not wav44.exists():
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src_audio), "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", "44100", str(wav44)])
        if not cfg.get("skip_asr") and not wav16.exists():
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src_audio), "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", str(wav16)])

    # Step 1: Vocal separation (MDXC RoFormer / HTDemucs on CUDA)
    if not cfg.get("skip_vocals"):
        flac44 = JOB_DIR / "audio_44k.flac"
        voc_wav = JOB_DIR / "vocals_16k.wav"
        voc_flac = JOB_DIR / "vocals_16k.flac"
        voc_done = JOB_DIR / "vocals.done"
        vocal_model = cfg.get("vocal_model") or "vocals_mel_band_roformer.ckpt"
        if voc_done.exists() and voc_flac.exists() and voc_flac.stat().st_size > 1000:
            log("Skipping vocal separation (vocals.done checkpoint found)")
            outputs["vocals_flac"] = str(voc_flac)
            outputs["vocal_model"] = vocal_model
            timings["vocals_sec"] = 0.0
        else:
            if not wav44.exists():
                if not flac44.exists():
                    raise FileNotFoundError(f"Missing {src_audio} and {flac44}")
                run(["ffmpeg", "-y", "-v", "error", "-i", str(flac44), "-ac", "2", "-ar", "44100", str(wav44)])
            t_v = time.time()
            audio_sep = ensure_audio_separator()
            run(
                [
                    audio_sep,
                    str(wav44),
                    "-m",
                    vocal_model,
                    "--model_file_dir",
                    str(UVR_MODELS_DIR),
                    "--single_stem",
                    "Vocals",
                    "--output_format",
                    "WAV",
                    "--sample_rate",
                    "16000",
                    "--chunk_duration",
                    "600",
                    "--output_dir",
                    str(JOB_DIR),
                    "--custom_output_names",
                    '{"Vocals": "vocals_16k"}',
                ]
            )
            if not voc_wav.exists():
                cands = sorted(JOB_DIR.glob("*vocals*.wav")) + sorted(JOB_DIR.glob("*Vocals*.wav"))
                if cands:
                    shutil.move(str(cands[0]), str(voc_wav))
                else:
                    raise FileNotFoundError(f"audio-separator did not produce vocals wav in {JOB_DIR}")
            run(["ffmpeg", "-y", "-v", "error", "-i", str(voc_wav), "-ac", "1", "-ar", "16000", str(voc_flac)])
            if DRIVE_CACHE.exists():
                dst = DRIVE_CACHE / "uvr-models"
                dst.mkdir(parents=True, exist_ok=True)
                for item in UVR_MODELS_DIR.iterdir():
                    if item.is_file() and not (dst / item.name).exists():
                        shutil.copy2(item, dst / item.name)
            outputs["vocals_flac"] = str(voc_flac)
            outputs["vocal_model"] = vocal_model
            timings["vocals_sec"] = round(time.time() - t_v, 2)
            voc_done.write_text(json.dumps({"sec": timings["vocals_sec"], "bytes": voc_flac.stat().st_size}), encoding="utf-8")
            log(f"Vocal separation ({vocal_model}) finished in {timings['vocals_sec']}s -> {voc_flac.stat().st_size / 1e6:.1f} MB")

    # Step 2: CrispASR CUDA + VAD + word alignment
    if not cfg.get("skip_asr"):
        asr_srt = JOB_DIR / "asr_raw.srt"
        asr_json = JOB_DIR / "asr_raw.json"
        asr_done = JOB_DIR / "asr.done"
        lang = cfg.get("lang", "ko")
        backend = cfg.get("backend", "qwen3-1.7b")
        quant = cfg.get("quant", "f16")
        model_spec = f"auto:{quant}" if quant and quant != "auto" else "auto"
        if asr_done.exists() and asr_srt.exists() and asr_json.exists() and asr_json.stat().st_size > 100:
            log("Skipping CrispASR (asr.done checkpoint found)")
            outputs["asr_srt"] = str(asr_srt)
            outputs["asr_json"] = str(asr_json)
            outputs["asr_model_spec"] = f"{backend}:{model_spec}"
            timings["asr_sec"] = 0.0
        else:
            flac16 = JOB_DIR / "audio_16k.flac"
            if not wav16.exists():
                if not flac16.exists():
                    raise FileNotFoundError(f"Missing {src_audio} and {flac16}")
                run(["ffmpeg", "-y", "-v", "error", "-i", str(flac16), "-ac", "1", "-ar", "16000", str(wav16)])
            t_a = time.time()
            crispasr = ensure_crispasr()
            asr_input = JOB_DIR / "vocals_16k.wav" if cfg.get("use_vocal_stem") and (JOB_DIR / "vocals_16k.wav").exists() else wav16
            max_len = int(cfg.get("max_len", 44))
            beam_size = int(cfg.get("beam_size", 0) or 0)
            aligner = "wav2vec2-aligner" if lang == "en" else "auto"
            prefix = JOB_DIR / "asr_raw"
            cmd = [
                str(crispasr),
                "--gpu-backend",
                "cuda",
                "--backend",
                backend,
                "-m",
                model_spec,
                "--auto-download",
                "-f",
                str(asr_input),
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
                str(max_len),
                "-ojf",
                "-osrt",
                "-of",
                str(prefix),
            ]
            if beam_size > 0:
                cmd.extend(["-bs", str(beam_size)])
            ctx = (cfg.get("context") or "").strip()
            if ctx:
                cmd.extend(["--context", ctx])
            env = os.environ.copy()
            env["CRISPASR_CACHE_DIR"] = str(CRISPASR_MODELS_DIR)
            env["XDG_CACHE_HOME"] = str(LOCAL_CACHE)
            run(cmd, env=env)
            outputs["asr_srt"] = str(asr_srt)
            outputs["asr_json"] = str(asr_json)
            outputs["asr_model_spec"] = f"{backend}:{model_spec}"
            timings["asr_sec"] = round(time.time() - t_a, 2)
            asr_done.write_text(json.dumps({"sec": timings["asr_sec"], "bytes": asr_json.stat().st_size}), encoding="utf-8")
            log(f"CrispASR ({backend}:{model_spec}) finished in {timings['asr_sec']}s")

    # Persist any newly downloaded binaries/weights back to GCS for instant future cold starts
    if bucket and gcs_token:
        try:
            for sub, d in (
                ("uvr-models", UVR_MODELS_DIR),
                ("crispasr", CRISPASR_MODELS_DIR),
            ):
                gcs_persist_dir(bucket, prefix, sub, d, gcs_token)
            archive = LOCAL_CACHE / "crispasr-linux-x86_64-cuda13.tar.gz"
            if archive.exists():
                obj = f"{prefix}/bin/{archive.name}"
                gcs_upload_object(bucket, obj, archive, gcs_token)
        except Exception as exc:
            log(f"Warning: GCS cache persist skipped ({exc})")

    summary = {
        "gpu": gpu_info,
        "timings": timings,
        "total_sec": round(time.time() - t0, 2),
        "outputs": outputs,
    }
    (JOB_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FANSUB_CLOUD_SUMMARY=" + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise RuntimeError(f"fansub cloud worker exited with status {rc}")
