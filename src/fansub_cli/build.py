from __future__ import annotations

import json
import re
from pathlib import Path

from aegisub_mcp.tools import lines as L
from aegisub_mcp.tools import styles as S
from aegisub_mcp.tools import timing as T

from .translate import apply_post_replace


DEFAULT_PALETTE = [
    "&H8CE4FF&",
    "&HFFC888&",
    "&HA8F0B0&",
    "&HFFB4D8&",
    "&H98D8FF&",
    "&HB8E8A0&",
    "&HFFD6A5&",
    "&HD8B8FF&",
]


def build_speaker_colors(glossary: dict) -> dict[str, str]:
    colors: dict[str, str] = {}
    for idx, c in enumerate(glossary.get("cast", [])):
        colors[c["zh"]] = c.get("color_ass") or DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)]
    colors.setdefault("众人", "&HD8E4EE&")
    colors.setdefault("制作组", "&HD8D8D8&")
    colors.setdefault("旁白", "&HE2E2E2&")
    return colors


def format_speaker_dialogue(zh: str, spk: str, colors: dict[str, str], glossary: dict) -> str:
    clean_zh = re.sub(r"^【[^】]+】\s*", "", apply_post_replace(zh, glossary)).strip()
    if "/" in spk:
        parts_spk = [apply_post_replace(p, glossary) for p in spk.split("/") if p.strip()]
        m_dash = re.split(r"\s*[-—]+\s*", clean_zh.lstrip("-— ").strip(), maxsplit=1)
        if len(parts_spk) >= 2 and len(m_dash) == 2 and m_dash[0] and m_dash[1]:
            c1 = colors.get(parts_spk[0], "&H90E4FF&")
            c2 = colors.get(parts_spk[1], "&H90E4FF&")
            return (
                f"{{\\fs38\\c{c1}}}【{parts_spk[0]}】{{\\r\\fs44}}{m_dash[0].rstrip('。')}  "
                f"{{\\fs38\\c{c2}}}【{parts_spk[1]}】{{\\r\\fs44}}{m_dash[1].rstrip('。')}"
            )
        spk = parts_spk[0]
    else:
        spk = apply_post_replace(spk, glossary)
    if spk not in colors:
        raise ValueError(f"Non-canonical speaker {spk!r} is not in glossary whitelist {sorted(colors.keys())}")
    return f"{{\\fs39\\c{colors[spk]}}}【{spk}】{{\\r\\fs45}}{clean_zh}"


def _clean_source_line(src: str) -> str:
    """Normalize original-language subtitle text for clean single-line display."""
    s = re.sub(r"\s+", " ", (src or "").strip())
    # Strip burned-in speaker badge prefixes like `루나 | ` or `[CLAIRE] ` if present
    s = re.sub(r"^\s*\[?[^|\]:：/]{1,16}\]?\s*[|｜]\s*", "", s).strip()
    return s


def _detect_has_burned_in_source_subs(wd: Path, glossary: dict, meta: dict, dialogue_count: int) -> bool:
    """Detect whether the source video already carries burned-in original-language dialogue subtitles."""
    if "has_burned_in_source_subs" in glossary:
        return bool(glossary["has_burned_in_source_subs"])
    if "has_burned_in_source_subs" in meta:
        return bool(meta["has_burned_in_source_subs"])
    source_band_cues = 0
    for ocr_file in wd.glob("ocr_*.json"):
        try:
            items = json.loads(ocr_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        for it in items:
            if it.get("role") == "source_sub" and it.get("lines"):
                source_band_cues += 1
    return dialogue_count > 0 and source_band_cues >= max(15, int(0.25 * dialogue_count))


def _resolve_source_sub_mode(
    source_sub: str,
    wd: Path,
    glossary: dict,
    meta: dict,
    dialogue_count: int,
) -> str:
    """Resolve `auto|above|top|none` into concrete placement `above`, `top`, or `none`."""
    req = (source_sub or "auto").strip().lower()
    if req in ("none", "above", "top"):
        return req
    cfg_pref = str(glossary.get("source_sub_pos") or meta.get("source_sub_pos") or "").strip().lower()
    if cfg_pref in ("none", "above", "top"):
        return cfg_pref
    if _detect_has_burned_in_source_subs(wd, glossary, meta, dialogue_count):
        return "none"
    return "above"


def _resolve_layer_overlaps(events: list[dict]) -> list[dict]:
    events.sort(key=lambda e: (e["start_ms"], e["end_ms"]))
    out: list[dict] = []
    for ev in events:
        if out and ev["start_ms"] < out[-1]["end_ms"]:
            prev = out[-1]
            boundary = max(prev["start_ms"] + 120, ev["start_ms"])
            prev["end_ms"] = boundary
            ev["start_ms"] = boundary
            if prev["end_ms"] <= prev["start_ms"]:
                out.pop()
        if ev["end_ms"] - ev["start_ms"] >= 100:
            out.append(ev)
    return out


def run_build(
    workdir: str,
    glossary_path: str,
    out_ass: str,
    mode: str = "auto",
    source_sub: str = "auto",
    title: str | None = None,
) -> dict:
    wd = Path(workdir).expanduser().resolve()
    out_path = Path(out_ass).expanduser().resolve()
    meta = json.loads((wd / "meta.json").read_text(encoding="utf-8"))
    fps = float(meta["fps"])
    glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8"))
    colors = build_speaker_colors(glossary)

    dialogues = json.loads((wd / "dialogue_final_zh.json").read_text(encoding="utf-8"))
    graphics = (
        json.loads((wd / "graphics_final_zh.json").read_text(encoding="utf-8"))
        if (wd / "graphics_final_zh.json").exists()
        else {"screens": [], "houses": [], "questions": []}
    )
    subcovers = (
        json.loads((wd / "subcovers.json").read_text(encoding="utf-8"))
        if (wd / "subcovers.json").exists()
        else []
    )
    if mode == "auto":
        mode = "cover" if subcovers else "raw"

    resolved_src_sub = (
        "none"
        if mode == "supplement"
        else _resolve_source_sub_mode(source_sub, wd, glossary, meta, len(dialogues))
    )
    dlg_margin_v = 26 if resolved_src_sub == "above" else 34

    doc_res = L.ass_new_document(play_res_x=1920, play_res_y=1080, script_type="v4.00+")
    doc_id = doc_res["doc_id"]
    for k, v in [
        ("Title", title or glossary.get("title", "Broadcast ASS Fansub")),
        ("YCbCr Matrix", "TV.709"),
        ("ScaledBorderAndShadow", "yes"),
        ("WrapStyle", "2"),
    ]:
        S.ass_set_script_info(key=k, value=v, doc_id=doc_id)

    S.ass_add_style(
        name="SubCover",
        doc_id=doc_id,
        font="Hiragino Sans GB",
        font_size=40.0,
        primary_colour="&H000D0D0D&",
        secondary_colour="&H000000FF&",
        outline_colour="&H00000000&",
        back_colour="&H00000000&",
        bold=0,
        border_style=1,
        outline=0.0,
        shadow=0.0,
        alignment=7,
        margin_l=0,
        margin_r=0,
        margin_v=0,
        overwrite=True,
    )
    S.ass_add_style(
        name="Dialogue",
        doc_id=doc_id,
        font="Hiragino Sans GB",
        font_size=45.0,
        primary_colour="&H00FFFFFF&",
        secondary_colour="&H000000FF&",
        outline_colour="&H00101010&",
        back_colour="&H88000000&",
        bold=-1,
        border_style=1,
        outline=3.2,
        shadow=1.2,
        alignment=2,
        margin_l=140,
        margin_r=140,
        margin_v=dlg_margin_v,
        overwrite=True,
    )
    S.ass_add_style(
        name="SourceSubAbove",
        doc_id=doc_id,
        font="Hiragino Sans GB",
        font_size=29.0,
        primary_colour="&H00DCE8F2&",
        secondary_colour="&H000000FF&",
        outline_colour="&H00101216&",
        back_colour="&H84000000&",
        bold=-1,
        border_style=1,
        outline=2.3,
        shadow=1.0,
        alignment=2,
        margin_l=150,
        margin_r=150,
        margin_v=80,
        overwrite=True,
    )
    S.ass_add_style(
        name="SourceSubTop",
        doc_id=doc_id,
        font="Hiragino Sans GB",
        font_size=30.0,
        primary_colour="&H00DCE8F2&",
        secondary_colour="&H000000FF&",
        outline_colour="&H00101216&",
        back_colour="&H84000000&",
        bold=-1,
        border_style=1,
        outline=2.4,
        shadow=1.0,
        alignment=8,
        margin_l=180,
        margin_r=180,
        margin_v=32,
        overwrite=True,
    )
    S.ass_add_style(
        name="NameCard",
        doc_id=doc_id,
        font="Hiragino Sans GB",
        font_size=34.0,
        primary_colour="&H0090E4FF&",
        secondary_colour="&H000000FF&",
        outline_colour="&H00101014&",
        back_colour="&H90000000&",
        bold=-1,
        border_style=1,
        outline=3.2,
        shadow=1.4,
        alignment=1,
        margin_l=76,
        margin_r=80,
        margin_v=380,
        overwrite=True,
    )
    S.ass_add_style(
        name="ScreenCard",
        doc_id=doc_id,
        font="Hiragino Sans GB",
        font_size=37.0,
        primary_colour="&H00C8F2FF&",
        secondary_colour="&H000000FF&",
        outline_colour="&H00121216&",
        back_colour="&H92000000&",
        bold=-1,
        border_style=1,
        outline=3.4,
        shadow=1.5,
        alignment=8,
        margin_l=90,
        margin_r=90,
        margin_v=48,
        overwrite=True,
    )

    layers: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: [], 4: [], 5: [], 6: []}

    # Collect lower-third & top graphic intervals so bilingual SourceSub avoids colliding with active cards
    lower_card_spans: list[tuple[int, int]] = []
    top_card_spans: list[tuple[int, int]] = []
    for hc in graphics.get("houses", []):
        lower_card_spans.append((int(round(hc["start"] * 1000)), int(round(hc["end"] * 1000))))
    for qc in graphics.get("questions", []):
        lower_card_spans.append((int(round(qc["start"] * 1000)), int(round(qc["end"] * 1000))))
    for sc in graphics.get("screens", []):
        bx = sc.get("box", [460, 120, 1460, 220])
        s_ms, e_ms = int(round(sc["start"] * 1000)), int(round(sc["end"] * 1000))
        if bx[3] >= 850:
            lower_card_spans.append((s_ms, e_ms))
        if bx[1] <= 140:
            top_card_spans.append((s_ms, e_ms))

    if mode == "cover":
        for sc in subcovers:
            is_mid = bool(sc.get("mid_mask"))
            x1 = max(80, int(sc["x1"]) - 10)
            y1 = (int(sc["y1"]) - 4) if is_mid else max(958, int(sc["y1"]) - 4)
            x2 = min(1840, int(sc["x2"]) + 10)
            y2 = (int(sc["y2"]) + 4) if is_mid else min(1062, int(sc["y2"]) + 4)
            draw = f"{{\\an7\\pos(0,0)\\1c&H0C0C0C&\\1a&H00&\\blur6\\p1}}m {x1} {y1} l {x2} {y1} l {x2} {y2} l {x1} {y2}{{\\p0}}"
            lyr = 0 if is_mid else 1
            layers[lyr].append(
                {
                    "layer": lyr,
                    "start_ms": int(round(sc["start"] * 1000)),
                    "end_ms": int(round(sc["end"] * 1000)),
                    "style": "SubCover",
                    "actor": "SubCover",
                    "effect": "mask",
                    "text": draw,
                }
            )

    if mode != "supplement":
        for c in dialogues:
            zh = (c.get("zh") or "").strip()
            if not zh:
                continue
            spk = (c.get("speaker_zh") or "").strip()
            if not spk:
                raise ValueError(f"Dialogue cue #{c.get('id')} has empty speaker_zh")
            norm_spk = (
                " / ".join(apply_post_replace(p, glossary) for p in spk.split("/") if p.strip())
                if "/" in spk
                else apply_post_replace(spk, glossary)
            )
            disp = format_speaker_dialogue(zh, norm_spk, colors, glossary)
            st_ms = int(round(c["start"] * 1000))
            en_ms = int(round(c["end"] * 1000))
            layers[2].append(
                {
                    "layer": 2,
                    "start_ms": st_ms,
                    "end_ms": en_ms,
                    "style": "Dialogue",
                    "actor": norm_spk,
                    "effect": "",
                    "text": disp,
                }
            )

            if resolved_src_sub in ("above", "top"):
                src_txt = _clean_source_line(c.get("source") or c.get("text") or "")
                if src_txt:
                    cue_pos = resolved_src_sub
                    # If `above` collides with a lower-third graphic at y>=850 and top is free, promote this cue to `top`
                    if cue_pos == "above" and any(min(en_ms, ce) - max(st_ms, cs) >= 120 for cs, ce in lower_card_spans):
                        if not any(min(en_ms, te) - max(st_ms, ts) >= 120 for ts, te in top_card_spans):
                            cue_pos = "top"
                    style_name = "SourceSubTop" if cue_pos == "top" else "SourceSubAbove"
                    layers[6].append(
                        {
                            "layer": 6,
                            "start_ms": st_ms,
                            "end_ms": en_ms,
                            "style": style_name,
                            "actor": norm_spk,
                            "effect": f"source_{cue_pos}",
                            "text": src_txt,
                        }
                    )

    for sc in graphics.get("screens", []):
        szh = apply_post_replace(str(sc.get("zh") or ""), glossary)
        if not szh:
            continue
        bx = sc.get("box", [460, 120, 1460, 220])
        cx = int(round(max(220, min(1700, 0.5 * (bx[0] + bx[2])))))
        if bx[1] >= 700:
            min_bottom_y = 900 if resolved_src_sub == "above" else 936
            py = min(min_bottom_y, int(round(bx[3] + 10)))
            txt = f"{{\\an8\\pos({cx},{py})\\fad(140,140)\\fs36}}{szh}"
        elif bx[1] > 150:
            min_top_y = 82 if resolved_src_sub == "top" else 46
            py = max(min_top_y, int(round(bx[1] - 12)))
            txt = f"{{\\an2\\pos({cx},{py})\\fad(140,140)}}{szh}"
        else:
            base_y = max(84, int(round(bx[3] + 12))) if resolved_src_sub == "top" else int(round(bx[3] + 12))
            py = min(680, base_y)
            txt = f"{{\\an8\\pos({cx},{py})\\fad(140,140)}}{szh}"
        layers[5].append(
            {
                "layer": 5,
                "start_ms": int(round(sc["start"] * 1000)),
                "end_ms": int(round(sc["end"] * 1000)),
                "style": "ScreenCard",
                "actor": "ScreenText",
                "effect": "screen_card",
                "text": txt,
            }
        )

    all_events: list[dict] = []
    for lyr in sorted(layers.keys()):
        all_events.extend(_resolve_layer_overlaps(layers[lyr]))
    all_events.sort(key=lambda x: (x["start_ms"], x["layer"], x["end_ms"]))
    L.ass_add_lines(doc_id=doc_id, lines=all_events)

    # Selective keyframe snapping on spoken Dialogue (Layer 2) and paired SourceSub (Layer 6)
    kf_file = wd / "keyframes.txt"
    if kf_file.exists():
        kf_fps = fps
        kf_ms: list[int] = []
        for raw_ln in kf_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            if ln.startswith("fps "):
                kf_fps = float(ln.split(None, 1)[1])
            elif ln.isdigit():
                kf_ms.append(int(round(int(ln) * 1000.0 / max(1.0, kf_fps))))
        if kf_ms:
            T.ass_load_keyframes(times_ms=kf_ms, doc_id=doc_id)
            doc = T.workspace.get(doc_id)
            spoken_styles = {"Dialogue", "SourceSubAbove", "SourceSubTop"}
            dlg_indices = [i for i, ev in enumerate(doc.events()) if ev.get("Style") in spoken_styles]
            if dlg_indices:
                T.ass_snap_to_keyframes(selection=dlg_indices, which="both", mode="nearest", max_distance_ms=120, doc_id=doc_id)

    # Snap all layers to native video frames, then sweep centisecond rounding overlaps
    T.ass_snap_to_frames(doc_id=doc_id, fps=fps)
    doc = T.workspace.get(doc_id)
    by_layer: dict[str, list] = {}
    frame_ms = max(20, int(round(1000.0 / fps)))
    for ev in doc.events():
        if ev.end_ms <= ev.start_ms + 90:
            T._write_time(ev, "End", ev.start_ms + 200)
        by_layer.setdefault(str(ev.get("Layer") or "0"), []).append(ev)

    for group in by_layer.values():
        group.sort(key=lambda e: (e.start_ms, e.end_ms))
        for j in range(len(group) - 1):
            cur, nxt = group[j], group[j + 1]
            if cur.end_ms > nxt.start_ms:
                if nxt.start_ms >= cur.start_ms + frame_ms:
                    T._write_time(cur, "End", nxt.start_ms)
                else:
                    # Keep both cues non-empty and strictly non-overlapping when they share a single frame.
                    new_start = cur.start_ms + frame_ms
                    T._write_time(cur, "End", new_start)
                    T._write_time(nxt, "Start", new_start)
                    if nxt.end_ms < new_start + frame_ms:
                        T._write_time(nxt, "End", new_start + frame_ms)

    ov = T.ass_check_overlaps(doc_id=doc_id, layer_strict=True, tolerate_ms=0)
    val = S.ass_validate(doc_id=doc_id)
    if ov.get("count", 0) != 0:
        raise RuntimeError(f"Same-layer overlaps remain after build: {ov}")
    if val.get("error_count", 0) != 0:
        raise RuntimeError(f"ASS validation errors: {val}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    L.ass_save(doc_id=doc_id, path=str(out_path), bom=False)

    raw_bytes = out_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raw_bytes = raw_bytes[3:]
    clean_lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if not ln.startswith(";")]
    clean_text = "\n".join(clean_lines) + "\n"
    if not clean_text.startswith("[Script Info]\n"):
        raise RuntimeError(f"Invalid ASS header at byte 0: {clean_text[:40]!r}")
    out_path.write_bytes(clean_text.encode("utf-8"))

    return {
        "out_ass": str(out_path),
        "mode": mode,
        "source_sub": resolved_src_sub,
        "source_sub_events": len(layers[6]),
        "total_events": len(all_events),
        "overlaps": ov.get("count", 0),
        "errors": val.get("error_count", 0),
    }
