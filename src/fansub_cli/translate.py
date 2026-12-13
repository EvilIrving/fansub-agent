from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
from pathlib import Path


from .llm_client import call_llm


def _call_pi(prompt: str, model: str, timeout: int = 240) -> str:
    """Call configured LLM (direct opencode-go HTTP fast-path with pi subprocess fallback)."""
    return call_llm(prompt, model=model, timeout=timeout)


def _extract_json_array(raw: str) -> list[dict]:
    dec = json.JSONDecoder()
    idx = raw.find("[")
    while idx >= 0:
        try:
            obj, _ = dec.raw_decode(raw[idx:])
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass
        idx = raw.find("[", idx + 1)
    raise ValueError(f"No valid JSON array found in LLM output: {raw[:240]!r}")


def apply_post_replace(text: str, glossary: dict) -> str:
    t = text.strip()
    for old, new in glossary.get("post_replace", {}).items():
        t = t.replace(old, new)
    t = re.sub(r"[ㅠㅜ]{2,}", "呜呜", t)
    t = re.sub(r"[ㅋ]{2,}", "哈哈", t)
    t = re.sub(r"[ㅎ]{2,}", "呵呵", t)
    t = re.sub(r"[。]+$", "", t)
    return t


def _translate_shard_pass1(
    shard: list[dict],
    all_cues: list[dict],
    glossary: dict,
    shot_vlm_map: dict[str, str],
    model: str,
    cache_file: Path,
) -> list[dict]:
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(cached) == len(shard):
            return cached

    cast_names = [c["zh"] for c in glossary.get("cast", [])] + ["众人", "制作组", "旁白"]
    id_set = {c["id"] for c in shard}
    min_id, max_id = min(id_set), max(id_set)
    ctx_before = [c for c in all_cues if min_id - 5 <= c["id"] < min_id]
    ctx_after = [c for c in all_cues if max_id < c["id"] <= max_id + 5]

    payload = []
    for c in shard:
        sid = str(c.get("shot_id", ""))
        payload.append(
            {
                "id": c["id"],
                "start": c["start"],
                "end": c["end"],
                "source": c["text"],
                "locked_speaker": c.get("speaker_zh") or "",
                "voice_top3": c.get("voice_top5", [])[:3],
                "shot_hint": shot_vlm_map.get(sid, ""),
            }
        )

    prompt = (
        "你是资深综艺/纪录片字幕组主译与听译校对。请对 target_cues 完成：\n"
        "1. 结合角色表、剧情术语与联网考据先修正源文本中的 ASR 同音误听词与大小写标点，输出修正后的干净原文 `source_clean`；\n"
        "2. 为每一行确定唯一规范中文讲话人 `speaker_zh`（只能取自合法讲话人白名单；双人同句用 `甲 / 乙`；若 locked_speaker 非空则优先保留）；\n"
        "3. 忠实翻译为自然口语简体中文 `zh`，不删句、不合并行号、句尾不加句号 `。`，正文内不重复写讲话人名字。\n\n"
        f"合法讲话人白名单：{json.dumps(cast_names, ensure_ascii=False)}\n"
        f"术语表与背景：{json.dumps(glossary.get('terms', []), ensure_ascii=False)}\n"
        f"联网考据确认的公认译名与误听修正：{json.dumps(glossary.get('_web_verified', []), ensure_ascii=False)}\n"
        f"前文参考：{json.dumps([{'id': x['id'], 'text': x['text']} for x in ctx_before], ensure_ascii=False)}\n"
        f"待译 target_cues（共 {len(payload)} 条，返回的 JSON 数组必须逐条包含相同 id）：\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n"
        f"后文参考：{json.dumps([{'id': x['id'], 'text': x['text']} for x in ctx_after], ensure_ascii=False)}\n\n"
        '仅输出严格 JSON 数组：[{"id": 0, "source_clean": "...", "speaker_zh": "...", "zh": "..."}]'
    )

    try:
        arr = _extract_json_array(_call_pi(prompt, model=model))
        by_id = {int(item["id"]): item for item in arr if "id" in item}
        if set(by_id.keys()) != id_set:
            raise ValueError(f"ID mismatch: got {len(by_id)} vs expected {len(id_set)}")
        out = [
            {
                "id": c["id"],
                "source_clean": str(by_id[c["id"]].get("source_clean") or c["text"]).strip(),
                "speaker_zh": (c.get("speaker_zh") or by_id[c["id"]].get("speaker_zh") or "众人").strip(),
                "zh": apply_post_replace(str(by_id[c["id"]].get("zh", "")), glossary),
            }
            for c in shard
        ]
        cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return out
    except Exception:
        if len(shard) <= 1:
            raise
        mid = len(shard) // 2
        left = _translate_shard_pass1(
            shard[:mid], all_cues, glossary, shot_vlm_map, model, cache_file.with_suffix(".L.json")
        )
        right = _translate_shard_pass1(
            shard[mid:], all_cues, glossary, shot_vlm_map, model, cache_file.with_suffix(".R.json")
        )
        merged = left + right
        cache_file.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        return merged


def _proofread_shard_pass2(
    shard: list[dict],
    glossary: dict,
    model: str,
    cache_file: Path,
) -> list[dict]:
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(cached) == len(shard):
            return cached

    cast_names = [c["zh"] for c in glossary.get("cast", [])] + ["众人", "制作组", "旁白"]
    id_set = {c["id"] for c in shard}
    prompt = (
        "你是字幕组终审校对。请逐条审校以下初译字幕：\n"
        "1. 消除生硬翻译腔，改成符合人物语气的自然中文口语，单行简练易读，句尾去掉句号 `。`；\n"
        "2. 严格对齐术语表与角色译名，`speaker_zh` 必须在白名单内，且 `zh` 正文开头严禁重复携带讲话人前缀；\n"
        "3. 行数与 `id` 必须 100% 一一对应，禁止漏行或合并。\n\n"
        f"合法讲话人白名单：{json.dumps(cast_names, ensure_ascii=False)}\n"
        f"联网考据确认的公认译名与误听修正：{json.dumps(glossary.get('_web_verified', []), ensure_ascii=False)}\n"
        f"强制替换表：{json.dumps(glossary.get('post_replace', {}), ensure_ascii=False)}\n"
        f"待审条目：\n{json.dumps(shard, ensure_ascii=False)}\n\n"
        '仅输出严格 JSON 数组：[{"id": 0, "speaker_zh": "...", "zh": "..."}]'
    )
    try:
        arr = _extract_json_array(_call_pi(prompt, model=model))
        by_id = {int(item["id"]): item for item in arr if "id" in item}
        if set(by_id.keys()) != id_set:
            raise ValueError("Pass 2 ID mismatch")
        out = []
        for c in shard:
            item = by_id[c["id"]]
            spk = apply_post_replace(str(item.get("speaker_zh") or c["speaker_zh"]), glossary)
            zh = apply_post_replace(str(item.get("zh") or c["zh"]), glossary)
            out.append({**c, "speaker_zh": spk, "zh": zh})
        cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return out
    except Exception:
        if len(shard) <= 1:
            raise
        mid = len(shard) // 2
        left = _proofread_shard_pass2(shard[:mid], glossary, model, cache_file.with_suffix(".L.json"))
        right = _proofread_shard_pass2(shard[mid:], glossary, model, cache_file.with_suffix(".R.json"))
        merged = left + right
        cache_file.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        return merged


def run_translate(
    workdir: str,
    glossary_path: str,
    model: str = "opencode-go/deepseek-v4.1-flash",
    workers: int = 40,
    batch_size: int = 45,
    skip_web_verify: bool = False,
) -> dict:
    wd = Path(workdir).expanduser().resolve()
    glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8"))

    verified_file = wd / "verified_terms.json"
    if not skip_web_verify and not verified_file.exists():
        from .research import run_research

        run_research(str(wd), glossary_path, model=model)

    if verified_file.exists():
        vdata = json.loads(verified_file.read_text(encoding="utf-8"))
        glossary["_web_verified"] = [
            {
                "raw": it["term"],
                "verified_source": it["source_fixed"],
                "accepted_zh": it["accepted_zh"],
            }
            for it in vdata.get("items", [])
            if it.get("status") == "confirmed" and it.get("accepted_zh")
        ]
    else:
        glossary["_web_verified"] = []

    cues = json.loads((wd / "dialogue_unified.json").read_text(encoding="utf-8"))
    shot_vlm_path = wd / "shot_vlm_map.json"
    shot_vlm_map = json.loads(shot_vlm_path.read_text(encoding="utf-8")) if shot_vlm_path.exists() else {}

    bdir = wd / "batches"
    bdir.mkdir(parents=True, exist_ok=True)

    shards = [cues[i : i + batch_size] for i in range(0, len(cues), batch_size)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        p1_futures = [
            ex.submit(
                _translate_shard_pass1,
                sh,
                cues,
                glossary,
                shot_vlm_map,
                model,
                bdir / f"p1_{idx:03d}.json",
            )
            for idx, sh in enumerate(shards)
        ]
        p1_map = {item["id"]: item for fut in p1_futures for item in fut.result()}

    pass1_cues = [
        {
            "id": c["id"],
            "start": c["start"],
            "end": c["end"],
            "source": p1_map[c["id"]].get("source_clean") or c["text"],
            "speaker_zh": p1_map[c["id"]]["speaker_zh"],
            "zh": p1_map[c["id"]]["zh"],
        }
        for c in cues
    ]

    p2_shards = [pass1_cues[i : i + batch_size] for i in range(0, len(pass1_cues), batch_size)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        p2_futures = [
            ex.submit(_proofread_shard_pass2, sh, glossary, model, bdir / f"p2_{idx:03d}.json")
            for idx, sh in enumerate(p2_shards)
        ]
        final_cues = [item for fut in p2_futures for item in fut.result()]

    final_cues.sort(key=lambda x: x["id"])
    (wd / "dialogue_final_zh.json").write_text(json.dumps(final_cues, ensure_ascii=False, indent=2), encoding="utf-8")

    # Translate graphics_unified.json screens if present
    g_uni_path = wd / "graphics_unified.json"
    g_final_path = wd / "graphics_final_zh.json"
    g_count = 0
    if g_uni_path.exists():
        g_data = json.loads(g_uni_path.read_text(encoding="utf-8"))
        screens = g_data.get("screens", [])
        if screens:
            g_payload = [{"idx": i, "source": s.get("source", "")} for i, s in enumerate(screens)]
            g_prompt = (
                "请将以下综艺画面花字/规则看板忠实简洁译为简体中文，严格遵循术语表与联网确认的公认译名，去掉句尾句号，仅输出 JSON 数组 "
                '[{"idx": 0, "zh": "..."}]：\n'
                f"术语表：{json.dumps(glossary.get('terms', []), ensure_ascii=False)}\n"
                f"联网考据公认译名：{json.dumps(glossary.get('_web_verified', []), ensure_ascii=False)}\n"
                f"强制替换表：{json.dumps(glossary.get('post_replace', {}), ensure_ascii=False)}\n"
                f"条目：{json.dumps(g_payload, ensure_ascii=False)}"
            )
            g_arr = _extract_json_array(_call_pi(g_prompt, model=model))
            g_by_idx = {int(x["idx"]): apply_post_replace(str(x.get("zh", "")), glossary) for x in g_arr}
            for i, s in enumerate(screens):
                s["zh"] = g_by_idx.get(i, s.get("zh", ""))
            g_count = len(screens)
        g_final_path.write_text(json.dumps(g_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"dialogue_translated": len(final_cues), "graphics_translated": g_count}
