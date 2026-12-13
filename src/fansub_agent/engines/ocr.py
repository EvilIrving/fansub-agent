"""Multi-band VideoSubFinder temporal detection, 1080p midpoint crops, and Vision/RapidOCR."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from fansub_agent.config.settings import resolve_bin
from fansub_agent.domain.errors import ExternalToolError
from fansub_agent.domain.io import atomic_write_json, atomic_write_text
from fansub_agent.domain.models import Meta, SubCover
from fansub_agent.engines.media import parse_srt_cues


def top_left_box_to_vsf_fractions(
    box: list[int],
    width: int = 1920,
    height: int = 1080,
) -> tuple[float, float, float, float]:
    """Convert top-left pixel [x1, y1, x2, y2] to VideoSubFinder bottom-relative fractions."""
    x1, y1, x2, y2 = box[:4]
    te = round(1.0 - y1 / float(height), 4)
    be = round(1.0 - y2 / float(height), 4)
    le = round(x1 / float(width), 4)
    re_ = round(x2 / float(width), 4)
    return te, be, le, re_


def load_bands_config(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    if isinstance(doc, dict) and isinstance(doc.get("bands"), list):
        return doc["bands"]
    if isinstance(doc, list):
        return doc
    raise ValueError(f"invalid bands config in {path}")


def _extract_crop(
    ffmpeg: str,
    video: Path,
    ts: float,
    box: list[int],
    out_jpg: Path,
) -> bool:
    x1, y1, x2, y2 = box[:4]
    w, h = max(2, x2 - x1), max(2, y2 - y1)
    res = subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(video),
            "-frames:v", "1", "-vf", f"crop={w}:{h}:{x1}:{y1}", "-q:v", "2", str(out_jpg),
        ],
        capture_output=True,
        check=False,
    )
    return res.returncode == 0 and out_jpg.is_file()


def _run_ocr_batch(crop_paths: list[Path], langs: str, out_jsonl: Path) -> dict[str, list[dict[str, Any]]]:
    vision = resolve_bin("vision-ocr")
    if vision:
        list_file = out_jsonl.with_suffix(".list.txt")
        atomic_write_text(list_file, "\n".join(str(p) for p in crop_paths) + "\n")
        res = subprocess.run(
            [vision, "--langs", langs, "--list", str(list_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"vision-ocr failed: {res.stderr.strip()}")
        atomic_write_text(out_jsonl, res.stdout)
        parsed: dict[str, list[dict[str, Any]]] = {}
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            parsed[str(row.get("image") or row.get("path") or "")] = list(row.get("lines") or [])
        return parsed

    ocr_bin = resolve_bin("ocr")
    if not ocr_bin:
        raise ExternalToolError("neither vision-ocr nor ocr binary found on PATH")
    parsed = {}
    lines_out: list[str] = []
    for p in crop_paths:
        res = subprocess.run([ocr_bin, "--json", str(p)], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            lines_out.append(res.stdout.strip())
            try:
                row = json.loads(res.stdout)
                parsed[str(p)] = list(row.get("lines") or [])
            except json.JSONDecodeError:
                pass
    atomic_write_text(out_jsonl, "\n".join(lines_out) + "\n")
    return parsed


def run_ocr_bands(
    workdir: str | Path,
    bands_config: str | Path,
    *,
    workers: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    wd = Path(workdir).resolve()
    meta = Meta.model_validate_json((wd / "meta.json").read_text(encoding="utf-8"))
    bands = load_bands_config(Path(bands_config))

    ffmpeg = resolve_bin("ffmpeg")
    vsf = resolve_bin("videosubfinder")
    if not ffmpeg:
        raise ExternalToolError("ffmpeg not found on PATH")
    if not vsf:
        raise ExternalToolError("videosubfinder not found on PATH")

    detect_src = wd / "proxy_540p.mp4" if (wd / "proxy_540p.mp4").is_file() else Path(meta.path)
    subcovers: list[SubCover] = []
    band_counts: dict[str, int] = {}

    for band in bands:
        name = str(band["name"])
        role = str(band.get("role") or "screen")
        box = [int(v) for v in band["box"]]
        min_glyph_h = int(band.get("min_glyph_h") or 16)
        langs = str(band.get("langs") or "ko-KR,en-US")
        mid_mask = bool(band.get("mid_mask", False))

        out_json = wd / f"ocr_{name}.json"
        if not force and out_json.is_file():
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            band_counts[name] = len(existing)
            continue

        srt_out = wd / f"vsf_{name}.srt"
        vsf_work = wd / f"vsf_work_{name}"
        vsf_work.mkdir(parents=True, exist_ok=True)
        te, be, le, re_ = top_left_box_to_vsf_fractions(box, meta.width, meta.height)
        res = subprocess.run(
            [
                vsf, "-c", "-r", "-i", str(detect_src), "-o", str(vsf_work),
                "-te", str(te), "-be", str(be), "-le", str(le), "-re", str(re_),
                "-dsi", "-ces", str(srt_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"videosubfinder failed on band {name}: {res.stderr.strip()}")

        cues = parse_srt_cues(srt_out.read_text(encoding="utf-8", errors="replace")) if srt_out.is_file() else []
        crops_dir = wd / f"crops_{name}"
        crops_dir.mkdir(parents=True, exist_ok=True)

        jobs = [
            (cue, crops_dir / f"c_{cue.id:04d}.jpg")
            for cue in cues
        ]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [
                (cue, jpg, pool.submit(_extract_crop, ffmpeg, Path(meta.path), 0.5 * (cue.start + cue.end), box, jpg))
                for cue, jpg in jobs
            ]
            ok_jobs = [(cue, jpg) for cue, jpg, fut in futs if fut.result()]

        ocr_map = _run_ocr_batch([jpg for _, jpg in ok_jobs], langs, wd / f"raw_ocr_{name}.jsonl") if ok_jobs else {}
        ox, oy = box[0], box[1]
        rows: list[dict[str, Any]] = []
        for cue, jpg in ok_jobs:
            raw_lines = ocr_map.get(str(jpg), [])
            kept: list[dict[str, Any]] = []
            for ln in raw_lines:
                lb = ln.get("box") or []
                if len(lb) >= 4 and (int(lb[3]) - int(lb[1])) >= min_glyph_h:
                    kept.append({
                        "text": str(ln.get("text") or "").strip(),
                        "box": [int(lb[0]) + ox, int(lb[1]) + oy, int(lb[2]) + ox, int(lb[3]) + oy],
                    })
            if not kept:
                continue
            full_text = " ".join(k["text"] for k in kept if k["text"]).strip()
            rows.append({
                "band": name,
                "role": role,
                "start": cue.start,
                "end": cue.end,
                "full_text": full_text,
                "lines": kept,
            })
            if role == "subcover":
                xs1 = [k["box"][0] for k in kept]
                ys1 = [k["box"][1] for k in kept]
                xs2 = [k["box"][2] for k in kept]
                ys2 = [k["box"][3] for k in kept]
                subcovers.append(
                    SubCover(
                        start=cue.start,
                        end=cue.end,
                        box=[
                            max(0, min(xs1) - 26),
                            max(0, min(ys1) - 4),
                            min(meta.width, max(xs2) + 26),
                            min(meta.height, max(ys2) + 8),
                        ],
                        mid_mask=mid_mask,
                    )
                )

        atomic_write_json(out_json, rows)
        band_counts[name] = len(rows)

    if subcovers:
        atomic_write_json(wd / "subcovers.json", [s.model_dump() for s in subcovers])
    return {"bands": band_counts, "subcovers": len(subcovers)}
