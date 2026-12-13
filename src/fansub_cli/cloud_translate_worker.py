#!/usr/bin/env python3
"""Self-contained Colab worker for AnySearch term verification + concurrent 2-pass LLM translation.

Runs inside /content/fansub_tr/ on either a cheap CPU runtime (VARIANT_CPU) or a warm GPU runtime.
Design guarantees:
  1. Direct HTTP to opencode-go with curl UA, fresh per-request x-opencode-session UUID,
     and reasoning_effort='none' (eliminates 403/1010, routing queues, and thinking stalls).
  2. Shard-level atomic checkpoints: verified_terms.json, batches/p1_XXX.json, batches/p2_XXX.json.
     If a runtime dies mid-job, uploading the already-pulled local checkpoints skips completed shards.
  3. Deletes .auth.json on completion or exit.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

WORK = Path("/content/fansub_tr")
AUTH_FILE = WORK / ".auth.json"
JOB_FILE = WORK / "job.json"
ANYSEARCH = str(WORK / "anysearch_cli.py")
STATUS_FILE = WORK / "status.json"
DONE_FILE = WORK / "all.done"

OPENCODE_ENDPOINT = "https://opencode.ai/zen/go/v1/chat/completions"
OPENCODE_UA = "curl/8.7.1"
_LLM_CFG: dict = {}
_SEARCH_API_KEY: str = ""


def write_status(data: dict) -> None:
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS_FILE)


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def llm_call(prompt: str, api_key: str, model: str, timeout: int = 120) -> str:
    base_url = str(_LLM_CFG.get("base_url") or OPENCODE_ENDPOINT).strip()
    ua = str(_LLM_CFG.get("user_agent") or OPENCODE_UA).strip()
    temperature = float(_LLM_CFG.get("temperature", 0.2))
    reasoning_effort = str(_LLM_CFG.get("reasoning_effort", "none"))
    per_req_sess = bool(_LLM_CFG.get("per_request_session_header", True))
    sess_header = str(_LLM_CFG.get("session_header_name") or "x-opencode-session").strip()

    payload_dict: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if reasoning_effort:
        payload_dict["reasoning_effort"] = reasoning_effort
    payload = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
    last_err = None
    for attempt in range(4):
        headers = {
            "Content-Type": "application/json",
            "User-Agent": ua,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if per_req_sess and sess_header:
            headers[sess_header] = str(uuid.uuid4())
        req = urllib.request.Request(base_url, data=payload, method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str(body["choices"][0]["message"]["content"]).strip()
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="ignore")[:240]
            last_err = f"HTTP {exc.code}: {raw}"
            if exc.code in (408, 429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(last_err) from exc
        except Exception as exc:
            last_err = repr(exc)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after retries: {last_err}")


def extract_json_array(raw: str) -> list:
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
    raise ValueError(f"No valid JSON array found: {raw[:240]!r}")


def apply_post_replace(text: str, glossary: dict) -> str:
    t = text.strip()
    for old, new in glossary.get("post_replace", {}).items():
        t = t.replace(old, new)
    t = re.sub(r"[ㅠㅜ]{2,}", "呜呜", t)
    t = re.sub(r"[ㅋ]{2,}", "哈哈", t)
    t = re.sub(r"[ㅎ]{2,}", "呵呵", t)
    t = re.sub(r"[。]+$", "", t)
    return t


def run_anysearch(queries: list, max_results: int = 3) -> str:
    if not queries or not Path(ANYSEARCH).exists():
        return ""
    chunks = []
    for i in range(0, len(queries), 5):
        batch = queries[i : i + 5]
        cmd = [
            "python3",
            ANYSEARCH,
            "batch_search",
            "--queries",
            json.dumps(batch, ensure_ascii=False),
            "--max_results",
            str(max_results),
        ]
        if _SEARCH_API_KEY:
            cmd.extend(["--api_key", _SEARCH_API_KEY])
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if res.stdout.strip():
                chunks.append(res.stdout.strip())
        except Exception as exc:
            chunks.append(f"ERR: {exc}")
    return "\n\n".join(chunks)


def research_ep(ep_dir: Path, glossary: dict, api_key: str, model: str, skip_web_verify: bool) -> list:
    vt_file = ep_dir / "verified_terms.json"
    if vt_file.exists():
        data = json.loads(vt_file.read_text(encoding="utf-8"))
        return [
            {
                "raw": it.get("term"),
                "verified_source": it.get("source_fixed"),
                "accepted_zh": it.get("accepted_zh"),
            }
            for it in data.get("items", [])
            if it.get("status") == "confirmed" and it.get("accepted_zh")
        ]
    if skip_web_verify:
        atomic_write_json(vt_file, {"show": glossary.get("title", ""), "items": []})
        return []

    cues = json.loads((ep_dir / "dialogue_unified.json").read_text(encoding="utf-8"))
    show_hint = glossary.get("title") or glossary.get("show") or ""
    sample_lines = [{"id": c["id"], "text": c["text"]} for c in cues[:800]]
    p_cand = (
        f"你正在校对节目《{show_hint}》的 ASR 字幕，请挑出最多 18 个最可能需要联网核实公认中文译名或修正 ASR 同音误听的专有名词、人名、作品名或固定术语。\n"
        f"已知角色表：{json.dumps([c.get('zh') for c in glossary.get('cast', [])], ensure_ascii=False)}\n"
        f"已知术语表：{json.dumps(glossary.get('terms', []), ensure_ascii=False)}\n"
        f"字幕样本：{json.dumps(sample_lines, ensure_ascii=False)}\n"
        '仅输出严格 JSON 数组：[{"term": "原文词", "query": "用于英文/中文搜索的关键词", "reason": "简短原因"}]'
    )
    try:
        cands = extract_json_array(llm_call(p_cand, api_key, model, timeout=120))[:18]
    except Exception:
        cands = []
    queries = [
        {"query": str(c.get("query") or c.get("term") or "").strip()}
        for c in cands
        if c.get("query") or c.get("term")
    ]
    evidence = run_anysearch(queries, max_results=3) if queries else ""
    items = []
    if cands and evidence:
        p_adj = (
            "根据以下联网搜索证据，核定每个候选词的正确原文拼写 `source_fixed` 与广泛认可的简体中文译名 `accepted_zh`（无明确结论则 status 设 uncertain）。\n"
            f"候选词：{json.dumps(cands, ensure_ascii=False)}\n"
            f"搜索证据（截取前 16000 字）：\n{evidence[:16000]}\n\n"
            '仅输出严格 JSON 数组：[{"term": "...", "source_fixed": "...", "accepted_zh": "...", "status": "confirmed|uncertain"}]'
        )
        for _ in range(2):
            try:
                items = extract_json_array(llm_call(p_adj, api_key, model, timeout=120))
                break
            except Exception:
                pass
    atomic_write_json(vt_file, {"show": show_hint, "candidates": cands, "items": items})
    return [
        {
            "raw": it.get("term"),
            "verified_source": it.get("source_fixed"),
            "accepted_zh": it.get("accepted_zh"),
        }
        for it in items
        if it.get("status") == "confirmed" and it.get("accepted_zh")
    ]


def translate_p1_shard(shard, all_cues, glossary, web_verified, api_key, model, cache_file: Path):
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if len(cached) == len(shard):
                return cached
        except Exception:
            pass

    cast_names = [c["zh"] for c in glossary.get("cast", [])] + ["众人", "制作组", "旁白"]
    id_set = {c["id"] for c in shard}
    min_id, max_id = min(id_set), max(id_set)
    ctx_before = [c for c in all_cues if min_id - 5 <= c["id"] < min_id]
    ctx_after = [c for c in all_cues if max_id < c["id"] <= max_id + 5]
    payload = [
        {
            "id": c["id"],
            "start": c["start"],
            "end": c["end"],
            "source": c["text"],
            "locked_speaker": c.get("speaker_zh") or "",
            "voice_top3": c.get("voice_top5", [])[:3],
            "shot_hint": "",
        }
        for c in shard
    ]
    prompt = (
        "你是资深综艺/纪录片字幕组主译与听译校对。请对 target_cues 完成：\n"
        "1. 结合角色表、剧情术语与联网考据先修正源文本中的 ASR 同音误听词与大小写标点，输出修正后的干净原文 `source_clean`；\n"
        "2. 为每一行确定唯一规范中文讲话人 `speaker_zh`（只能取自合法讲话人白名单；双人同句用 `甲 / 乙`；若 locked_speaker 非空则优先保留）；\n"
        "3. 忠实翻译为自然口语简体中文 `zh`，不删句、不合并行号、句尾不加句号 `。`，正文内不重复写讲话人名字。\n\n"
        f"合法讲话人白名单：{json.dumps(cast_names, ensure_ascii=False)}\n"
        f"术语表与背景：{json.dumps(glossary.get('terms', []), ensure_ascii=False)}\n"
        f"联网考据确认的公认译名与误听修正：{json.dumps(web_verified, ensure_ascii=False)}\n"
        f"前文参考：{json.dumps([{'id': x['id'], 'text': x['text']} for x in ctx_before], ensure_ascii=False)}\n"
        f"待译 target_cues（共 {len(payload)} 条，返回的 JSON 数组必须逐条包含相同 id）：\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n"
        f"后文参考：{json.dumps([{'id': x['id'], 'text': x['text']} for x in ctx_after], ensure_ascii=False)}\n\n"
        '仅输出严格 JSON 数组：[{"id": 0, "source_clean": "...", "speaker_zh": "...", "zh": "..."}]'
    )
    try:
        arr = extract_json_array(llm_call(prompt, api_key, model))
        by_id = {int(item["id"]): item for item in arr if "id" in item}
        if set(by_id.keys()) != id_set:
            raise ValueError(f"ID mismatch {len(by_id)} vs {len(id_set)}")
        out = [
            {
                "id": c["id"],
                "source_clean": str(by_id[c["id"]].get("source_clean") or c["text"]).strip(),
                "speaker_zh": (c.get("speaker_zh") or by_id[c["id"]].get("speaker_zh") or "众人").strip(),
                "zh": apply_post_replace(str(by_id[c["id"]].get("zh", "")), glossary),
            }
            for c in shard
        ]
        atomic_write_json(cache_file, out)
        return out
    except Exception:
        if len(shard) <= 1:
            raise
        mid = len(shard) // 2
        left = translate_p1_shard(shard[:mid], all_cues, glossary, web_verified, api_key, model, cache_file.with_suffix(".L.json"))
        right = translate_p1_shard(shard[mid:], all_cues, glossary, web_verified, api_key, model, cache_file.with_suffix(".R.json"))
        merged = left + right
        atomic_write_json(cache_file, merged)
        return merged


def translate_p2_shard(shard, glossary, web_verified, api_key, model, cache_file: Path):
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if len(cached) == len(shard):
                return cached
        except Exception:
            pass

    cast_names = [c["zh"] for c in glossary.get("cast", [])] + ["众人", "制作组", "旁白"]
    id_set = {c["id"] for c in shard}
    prompt = (
        "你是字幕组总监与终审校对。请逐条复核并润色以下已译字幕：\n"
        "1. 修正任何漏译、误译、术语不统一或生硬翻译腔，严格遵循联网考据确认的公认译名；\n"
        "2. 保证 `speaker_zh` 严格属于合法白名单且逻辑连贯；\n"
        "3. `zh` 去掉句尾句号 `。`，不含韩文/残留英文乱码（专有名词除外），保留全部 `id` 与 `source`。\n\n"
        f"合法讲话人白名单：{json.dumps(cast_names, ensure_ascii=False)}\n"
        f"术语表：{json.dumps(glossary.get('terms', []), ensure_ascii=False)}\n"
        f"联网考据公认译名：{json.dumps(web_verified, ensure_ascii=False)}\n"
        f"待校对条目（共 {len(shard)} 条）：\n{json.dumps(shard, ensure_ascii=False)}\n\n"
        '仅输出严格 JSON 数组：[{"id": 0, "speaker_zh": "...", "zh": "..."}]'
    )
    try:
        arr = extract_json_array(llm_call(prompt, api_key, model))
        by_id = {int(item["id"]): item for item in arr if "id" in item}
        if set(by_id.keys()) != id_set:
            raise ValueError(f"ID mismatch {len(by_id)} vs {len(id_set)}")
        out = [
            {
                **c,
                "speaker_zh": str(by_id[c["id"]].get("speaker_zh") or c["speaker_zh"]).strip(),
                "zh": apply_post_replace(str(by_id[c["id"]].get("zh") or c["zh"]), glossary),
            }
            for c in shard
        ]
        atomic_write_json(cache_file, out)
        return out
    except Exception:
        if len(shard) <= 1:
            raise
        mid = len(shard) // 2
        left = translate_p2_shard(shard[:mid], glossary, web_verified, api_key, model, cache_file.with_suffix(".L.json"))
        right = translate_p2_shard(shard[mid:], glossary, web_verified, api_key, model, cache_file.with_suffix(".R.json"))
        merged = left + right
        atomic_write_json(cache_file, merged)
        return merged


def main() -> None:
    global _LLM_CFG, _SEARCH_API_KEY
    t0 = time.time()
    job = json.loads(JOB_FILE.read_text(encoding="utf-8"))
    auth_payload = json.loads(AUTH_FILE.read_text(encoding="utf-8"))
    api_key = str(auth_payload.get("key") or "")
    _SEARCH_API_KEY = str(auth_payload.get("search_api_key") or "")
    _LLM_CFG = dict(job.get("llm") or {})
    model = str(job.get("model") or "deepseek-v4.1-flash")
    if "/" in model:
        model = model.split("/", 1)[1]
    batch_size = int(job.get("batch_size", 45))
    max_workers = int(job.get("workers", 40))
    skip_web_verify = bool(job.get("skip_web_verify", False))
    ep_tags: list[str] = list(job["episodes"])
    glossary = json.loads((WORK / "glossary.json").read_text(encoding="utf-8"))

    state: dict = {
        "stage": "research",
        "started_at": t0,
        "done": {},
        "completed_shards": [],
    }
    write_status(state)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(ep_tags), 8))) as ex:
            web_futs = {
                ep: ex.submit(research_ep, WORK / ep, glossary, api_key, model, skip_web_verify)
                for ep in ep_tags
            }
            web_verified = {ep: f.result() for ep, f in web_futs.items()}

        state["stage"] = "pass1"
        state["research_sec"] = round(time.time() - t0, 1)
        write_status(state)

        all_cues: dict[str, list] = {}
        p1_jobs = []
        for ep in ep_tags:
            ep_dir = WORK / ep
            (ep_dir / "batches").mkdir(parents=True, exist_ok=True)
            cues = json.loads((ep_dir / "dialogue_unified.json").read_text(encoding="utf-8"))
            all_cues[ep] = cues
            for idx, i in enumerate(range(0, len(cues), batch_size)):
                p1_jobs.append((ep, idx, cues[i : i + batch_size]))

        p1_maps: dict[str, dict] = {ep: {} for ep in ep_tags}
        state["total_p1_shards"] = len(p1_jobs)
        state["done_p1_shards"] = 0
        write_status(state)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(
                    translate_p1_shard,
                    sh,
                    all_cues[ep],
                    glossary,
                    web_verified[ep],
                    api_key,
                    model,
                    WORK / ep / "batches" / f"p1_{idx:03d}.json",
                ): (ep, f"batches/p1_{idx:03d}.json")
                for ep, idx, sh in p1_jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                ep, rel_shard = futs[fut]
                for item in fut.result():
                    p1_maps[ep][item["id"]] = item
                state["done_p1_shards"] += 1
                state["completed_shards"].append(f"{ep}/{rel_shard}")
                if state["done_p1_shards"] % 5 == 0 or state["done_p1_shards"] == state["total_p1_shards"]:
                    write_status(state)

        state["stage"] = "pass2"
        p2_jobs = []
        for ep in ep_tags:
            p1_cues = [
                {
                    "id": c["id"],
                    "start": c["start"],
                    "end": c["end"],
                    "source": p1_maps[ep][c["id"]].get("source_clean") or c["text"],
                    "speaker_zh": p1_maps[ep][c["id"]]["speaker_zh"],
                    "zh": p1_maps[ep][c["id"]]["zh"],
                }
                for c in all_cues[ep]
            ]
            for idx, i in enumerate(range(0, len(p1_cues), batch_size)):
                p2_jobs.append((ep, idx, p1_cues[i : i + batch_size]))

        state["total_p2_shards"] = len(p2_jobs)
        state["done_p2_shards"] = 0
        write_status(state)

        p2_results: dict[str, list] = {ep: [] for ep in ep_tags}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(
                    translate_p2_shard,
                    sh,
                    glossary,
                    web_verified[ep],
                    api_key,
                    model,
                    WORK / ep / "batches" / f"p2_{idx:03d}.json",
                ): (ep, f"batches/p2_{idx:03d}.json")
                for ep, idx, sh in p2_jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                ep, rel_shard = futs[fut]
                p2_results[ep].extend(fut.result())
                state["done_p2_shards"] += 1
                state["completed_shards"].append(f"{ep}/{rel_shard}")
                if state["done_p2_shards"] % 5 == 0 or state["done_p2_shards"] == state["total_p2_shards"]:
                    write_status(state)

        for ep in ep_tags:
            ep_dir = WORK / ep
            p2_results[ep].sort(key=lambda x: x["id"])
            atomic_write_json(ep_dir / "dialogue_final_zh.json", p2_results[ep])
            g_out = {"screens": [], "houses": [], "questions": []}
            if not (ep_dir / "graphics_final_zh.json").exists():
                atomic_write_json(ep_dir / "graphics_final_zh.json", g_out)
            state["done"][ep] = len(p2_results[ep])

        state["stage"] = "done"
        state["total_sec"] = round(time.time() - t0, 1)
        write_status(state)
        atomic_write_json(DONE_FILE, state)
    finally:
        try:
            if AUTH_FILE.exists():
                AUTH_FILE.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
