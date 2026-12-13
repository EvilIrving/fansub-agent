from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path


def probe_media(path: str) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    dur = float(data.get("format", {}).get("duration", 0.0))
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    fps = 30.0
    fps_str = "30/1"
    width, height = 1920, 1080
    if vstream:
        width = int(vstream.get("width", 1920))
        height = int(vstream.get("height", 1080))
        fps_str = vstream.get("r_frame_rate") or vstream.get("avg_frame_rate") or "30/1"
        if "/" in fps_str:
            num, den = fps_str.split("/", 1)
            fps = float(num) / max(1.0, float(den))
        else:
            fps = float(fps_str)
    return {
        "path": os.path.abspath(path),
        "width": width,
        "height": height,
        "fps": round(fps, 6),
        "fps_rational": fps_str,
        "duration": round(dur, 4),
    }


def run_prep(
    video: str,
    workdir: str,
    scdet_threshold: float = 12.0,
    no_vocals: bool = False,
    no_proxy: bool = False,
    force: bool = False,
    max_pts_drift_sec: float = 0.15,
) -> dict:
    wd = Path(workdir).expanduser().resolve()
    wd.mkdir(parents=True, exist_ok=True)
    vpath = str(Path(video).expanduser().resolve())
    if not os.path.exists(vpath):
        raise FileNotFoundError(f"Video not found: {vpath}")

    meta = probe_media(vpath)
    wav16 = wd / "audio_16k_pts.wav"
    wav44 = wd / "audio_44k_pts.wav"

    if force or not wav16.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                vpath,
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav16),
            ],
            check=True,
        )

    if (not no_vocals) and (force or not wav44.exists()):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                vpath,
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "2",
                "-ar",
                "44100",
                str(wav44),
            ],
            check=True,
        )

    wav_meta = probe_media(str(wav16))
    drift = abs(wav_meta["duration"] - meta["duration"])
    meta["audio_16k_duration"] = wav_meta["duration"]
    meta["pts_drift_sec"] = round(drift, 4)
    if drift > max_pts_drift_sec:
        raise RuntimeError(
            f"PTS audio drift gate failed: video={meta['duration']}s vs wav={wav_meta['duration']}s "
            f"(drift={drift:.4f}s > {max_pts_drift_sec}s)"
        )

    kf_path = wd / "keyframes.txt"
    shots_path = wd / "shots.json"
    if force or not kf_path.exists() or not shots_path.exists():
        p = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "info",
                "-i",
                vpath,
                "-vf",
                f"scale=320:180,scdet=threshold={scdet_threshold}",
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cut_times = [0.0]
        for m in re.finditer(r"lavfi\.scd\.time:\s*([0-9.]+)", p.stderr):
            t = float(m.group(1))
            if t - cut_times[-1] >= 0.25:
                cut_times.append(round(t, 4))
        fps = meta["fps"]
        frames = sorted({int(round(t * fps)) for t in cut_times})
        with open(kf_path, "w", encoding="utf-8") as fh:
            fh.write(f"# keyframe format v1\nfps {fps:.6f}\n")
            for fno in frames:
                fh.write(f"{fno}\n")

        shots = []
        bounds = cut_times + [meta["duration"]]
        for idx in range(len(bounds) - 1):
            s_t, e_t = bounds[idx], bounds[idx + 1]
            if e_t <= s_t:
                continue
            shots.append(
                {
                    "shot_id": idx,
                    "start": round(s_t, 4),
                    "end": round(e_t, 4),
                    "start_frame": int(round(s_t * fps)),
                    "end_frame": int(round(e_t * fps)),
                }
            )
        shots_path.write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["shot_count"] = len(json.loads(shots_path.read_text(encoding="utf-8")))

    vocals_wav = wd / "vocals_16k.wav"
    if not no_vocals and (force or not vocals_wav.exists()):
        audio_sep = os.path.expanduser("~/.local/share/fansub-v2/venv/bin/audio-separator")
        model_dir = os.path.expanduser("~/.local/share/fansub-tools/uvr-models")
        subprocess.run(
            [
                audio_sep,
                str(wav44),
                "-m",
                "htdemucs.yaml",
                "--model_file_dir",
                model_dir,
                "--single_stem",
                "Vocals",
                "--output_format",
                "WAV",
                "--sample_rate",
                "16000",
                "--chunk_duration",
                "600",
                "--output_dir",
                str(wd),
                "--custom_output_names",
                '{"Vocals": "vocals_16k"}',
            ],
            check=True,
        )

    proxy_mp4 = wd / "proxy_540p.mp4"
    if not no_proxy and (force or not proxy_mp4.exists()):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                vpath,
                "-vf",
                "scale=960:540",
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                "1800k",
                "-g",
                "30",
                "-an",
                str(proxy_mp4),
            ],
            check=True,
        )

    meta_path = wd / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
