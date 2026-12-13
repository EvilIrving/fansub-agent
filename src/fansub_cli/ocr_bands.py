from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

import cv2
import yaml

from .asr import parse_srt_cues


def load_bands_config(config_path: str) -> dict:
    p = Path(config_path).expanduser().resolve()
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        return yaml.safe_load(raw)
    return json.loads(raw)


def top_left_box_to_vsf_fractions(box: list[int], width: int, height: int) -> dict[str, float]:
    """Convert top-left canvas pixel box [x1, y1, x2, y2] to VideoSubFinder bottom-origin fractions."""
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(width), x1))
    x2 = max(x1 + 4.0, min(float(width), x2))
    y1 = max(0.0, min(float(height), y1))
    y2 = max(y1 + 4.0, min(float(height), y2))
    return {
        "le": round(x1 / width, 5),
        "re": round(x2 / width, 5),
        "te": round(1.0 - (y1 / height), 5),
        "be": round(1.0 - (y2 / height), 5),
    }


def _extract_crops_worker(args: tuple[str, list[dict]]) -> int:
    video_path, tasks_slice = args
    cap = cv2.VideoCapture(video_path)
    last_f = -999
    img = None
    done = 0
    for t in tasks_slice:
        fno = t["mid_frame"]
        if fno != last_f:
            if 0 < fno - last_f <= 8 and img is not None:
                for _ in range(fno - last_f):
                    _, img = cap.read()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
                _, img = cap.read()
            last_f = fno
        if img is not None:
            x1, y1, x2, y2 = t["crop"]
            sub = img[y1:y2, x1:x2]
            cv2.imwrite(t["img_path"], sub, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            done += 1
    cap.release()
    return done


def run_ocr_bands(
    workdir: str,
    config_path: str,
    workers: int = 6,
    force: bool = False,
) -> dict[str, str]:
    wd = Path(workdir).expanduser().resolve()
    meta_path = wd / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}; run `fansub prep` first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    orig_video = meta["path"]
    proxy_video = str(wd / "proxy_540p.mp4") if (wd / "proxy_540p.mp4").exists() else orig_video
    width, height, fps = int(meta["width"]), int(meta["height"]), float(meta["fps"])

    cfg = load_bands_config(config_path)
    bands: list[dict] = cfg.get("bands", [])
    if not bands:
        raise ValueError(f"No `bands` list defined in {config_path}")

    vsf_bin = os.path.expanduser("~/.local/bin/videosubfinder")
    vision_bin = os.path.expanduser("~/.local/bin/vision-ocr")
    rapid_bin = os.path.expanduser("~/.local/bin/ocr")

    all_tasks: list[dict] = []
    band_intervals: dict[str, list[dict]] = {}

    for b in bands:
        bname = b["name"]
        crop = [int(v) for v in b["crop"]]
        frac = top_left_box_to_vsf_fractions(crop, width, height)
        srt_out = wd / f"vsf_{bname}.srt"
        vsf_dir = wd / f"vsf_work_{bname}"
        vsf_dir.mkdir(parents=True, exist_ok=True)

        if force or not srt_out.exists():
            subprocess.run(
                [
                    vsf_bin,
                    "-c",
                    "-r",
                    "-i",
                    proxy_video,
                    "-o",
                    str(vsf_dir),
                    "-dsi",
                    "-ces",
                    str(srt_out),
                    "-te",
                    str(frac["te"]),
                    "-be",
                    str(frac["be"]),
                    "-le",
                    str(frac["le"]),
                    "-re",
                    str(frac["re"]),
                ],
                check=True,
            )

        raw_cues = parse_srt_cues(srt_out)
        cdir = wd / f"crops_{bname}"
        cdir.mkdir(parents=True, exist_ok=True)
        items = []
        for idx, rc in enumerate(raw_cues):
            mid_f = int(round(0.5 * (rc["start"] + rc["end"]) * fps))
            img_p = str(cdir / f"c_{idx:04d}.jpg")
            it = {
                "idx": idx,
                "band": bname,
                "start": rc["start"],
                "end": rc["end"],
                "mid_frame": mid_f,
                "crop": crop,
                "img_path": img_p,
            }
            items.append(it)
            if force or not os.path.exists(img_p):
                all_tasks.append(it)
        band_intervals[bname] = items

    if all_tasks:
        all_tasks.sort(key=lambda x: x["mid_frame"])
        csz = max(1, (len(all_tasks) + workers - 1) // workers)
        slices = [
            (orig_video, all_tasks[i * csz : (i + 1) * csz])
            for i in range(workers)
            if all_tasks[i * csz : (i + 1) * csz]
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_extract_crops_worker, slices))

    outputs: dict[str, str] = {}
    subcovers: list[dict] = []

    for b in bands:
        bname = b["name"]
        crop = [int(v) for v in b["crop"]]
        x_off, y_off = crop[0], crop[1]
        engine = b.get("engine", "vision")
        langs = b.get("langs", "ko-KR,en-US")
        min_glyph_h = float(b.get("min_glyph_h", 0.0))
        role = b.get("role", "card")

        items = [it for it in band_intervals[bname] if os.path.exists(it["img_path"])]
        list_file = wd / f"list_{bname}.txt"
        raw_jsonl = wd / f"raw_ocr_{bname}.jsonl"
        list_file.write_text("\n".join(it["img_path"] for it in items) + ("\n" if items else ""), encoding="utf-8")

        if items and (force or not raw_jsonl.exists()):
            if engine == "rapidocr":
                rapid_cmd = [rapid_bin, "--json", "--list", str(list_file), "--out", str(raw_jsonl)]
                if b.get("rapid_lang"):
                    rapid_cmd.extend(["--lang", str(b["rapid_lang"])])
                subprocess.run(rapid_cmd, check=True)
            else:
                subprocess.run(
                    [vision_bin, "--langs", langs, "--list", str(list_file), "--out", str(raw_jsonl)],
                    check=True,
                )

        by_file: dict[str, list[dict]] = {}
        if raw_jsonl.exists():
            for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    by_file[rec["file"]] = rec.get("lines", [])

        enriched: list[dict] = []
        for it in items:
            glines = []
            for rl in by_file.get(it["img_path"], []):
                txt = (rl.get("text") or "").strip()
                if not txt:
                    continue
                bx = rl["box"]
                gh = float(bx[3]) - float(bx[1])
                if min_glyph_h > 0 and gh < min_glyph_h:
                    continue
                conf = float(rl.get("confidence", rl.get("score", 1.0)))
                glines.append(
                    {
                        "text": txt,
                        "conf": round(conf, 3),
                        "box": [
                            round(float(bx[0]) + x_off, 1),
                            round(float(bx[1]) + y_off, 1),
                            round(float(bx[2]) + x_off, 1),
                            round(float(bx[3]) + y_off, 1),
                        ],
                    }
                )
            rec_out = {
                "idx": it["idx"],
                "band": bname,
                "role": role,
                "start": it["start"],
                "end": it["end"],
                "mid_frame": it["mid_frame"],
                "lines": glines,
                "full_text": " / ".join(x["text"] for x in glines),
            }
            enriched.append(rec_out)
            if role == "subcover" and glines:
                subcovers.append(
                    {
                        "start": it["start"],
                        "end": it["end"],
                        "x1": int(round(min(g["box"][0] for g in glines) - 26)),
                        "y1": int(round(min(g["box"][1] for g in glines) - 4)),
                        "x2": int(round(max(g["box"][2] for g in glines) + 26)),
                        "y2": int(round(max(g["box"][3] for g in glines) + 8)),
                        "mid_mask": bool(b.get("mid_mask", False)),
                        "mt_zh": rec_out["full_text"],
                    }
                )

        out_json = wd / f"ocr_{bname}.json"
        out_json.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs[bname] = str(out_json)

    if subcovers:
        sc_path = wd / "subcovers.json"
        sc_path.write_text(json.dumps(subcovers, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs["subcovers"] = str(sc_path)
    return outputs
