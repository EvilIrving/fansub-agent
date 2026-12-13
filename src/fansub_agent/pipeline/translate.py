"""High-concurrency 2-pass LLM translation with shard checkpoints and recursive binary split."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fansub_agent.config.settings import AppConfig
from fansub_agent.domain.io import (
    apply_post_replace,
    atomic_write_json,
    extract_json_array,
    load_glossary,
)
from fansub_agent.domain.models import (
    DialogueFinalCue,
    DialogueUnifiedCue,
    Glossary,
    GraphicsDoc,
    VerifiedTermsDoc,
)
from fansub_agent.engines.llm import OpenAICompatibleClient
from fansub_agent.engines.protocols import LLMEngine, SearchEngine
from fansub_agent.pipeline.research import run_research


def _load_verified_terms(workdir: Path) -> list[dict[str, Any]]:
    vt_path = workdir / "verified_terms.json"
    if not vt_path.is_file():
        return []
    doc = VerifiedTermsDoc.model_validate_json(vt_path.read_text(encoding="utf-8"))
    return [t.model_dump() for t in doc.terms if t.status == "confirmed"]


def _load_shot_vlm_map(workdir: Path) -> dict[str, str]:
    p = workdir / "shot_vlm_map.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _translate_p1_shard(
    all_cues: list[DialogueUnifiedCue],
    shard: list[DialogueUnifiedCue],
    cache_file: Path,
    glossary: Glossary,
    verified_terms: list[dict[str, Any]],
    shot_vlm: dict[str, str],
    llm: LLMEngine,
    model: str,
) -> list[dict[str, Any]]:
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) == len(shard):
            return cached

    id_to_idx = {c.id: idx for idx, c in enumerate(all_cues)}
    first_idx = id_to_idx.get(shard[0].id, 0)
    last_idx = id_to_idx.get(shard[-1].id, len(all_cues) - 1)
    ctx_before = [
        {"id": c.id, "text": c.text, "locked_speaker": c.locked_speaker, "acoustic_cluster": c.acoustic_cluster}
        for c in all_cues[max(0, first_idx - 5) : first_idx]
    ]
    ctx_after = [
        {"id": c.id, "text": c.text, "locked_speaker": c.locked_speaker, "acoustic_cluster": c.acoustic_cluster}
        for c in all_cues[last_idx + 1 : min(len(all_cues), last_idx + 6)]
    ]

    shard_payload = []
    for c in shard:
        item: dict[str, Any] = {
            "id": c.id,
            "text": c.text,
            "shot_id": c.shot_id,
            "locked_speaker": c.locked_speaker,
            "acoustic_cluster": c.acoustic_cluster,
            "voice_top3": [vc.model_dump() for vc in c.voice_top3],
        }
        if str(c.shot_id) in shot_vlm:
            item["shot_hint"] = shot_vlm[str(c.shot_id)]
        shard_payload.append(item)

    prompt = (
        "Pass 1 fansub translation: repair ASR homophone typos into `source_clean`, resolve `speaker_zh` strictly "
        "from the glossary cast whitelist (or 众人/制作组/旁白), and translate faithfully into natural Chinese `zh`.\n"
        "Preserve every cue id 1:1 without merging or dropping ids.\n"
        f"Glossary: {json.dumps(glossary.model_dump(mode='json'), ensure_ascii=False)}\n"
        f"Verified terms: {json.dumps(verified_terms, ensure_ascii=False)}\n"
        f"Context before: {json.dumps(ctx_before, ensure_ascii=False)}\n"
        f"Target shard: {json.dumps(shard_payload, ensure_ascii=False)}\n"
        f"Context after: {json.dumps(ctx_after, ensure_ascii=False)}\n"
        'Return ONLY a JSON array: [{"id":1,"speaker_zh":"...","source_clean":"...","zh":"..."}].'
    )
    try:
        raw = llm.complete(prompt, model=model)
        arr = extract_json_array(raw)
        by_id = {int(it["id"]): it for it in arr if isinstance(it, dict) and "id" in it}
        expected_ids = [c.id for c in shard]
        if all(cid in by_id for cid in expected_ids):
            out = [
                {
                    "id": cid,
                    "speaker_zh": apply_post_replace(str(by_id[cid].get("speaker_zh") or ""), glossary),
                    "source_clean": str(by_id[cid].get("source_clean") or shard[i].text).strip(),
                    "zh": apply_post_replace(str(by_id[cid].get("zh") or ""), glossary),
                }
                for i, cid in enumerate(expected_ids)
            ]
            atomic_write_json(cache_file, out)
            return out
    except Exception:
        if len(shard) == 1:
            raise

    if len(shard) == 1:
        raise ValueError(f"Pass 1 failed to return id {shard[0].id}")

    mid = len(shard) // 2
    left = _translate_p1_shard(
        all_cues, shard[:mid], cache_file.with_suffix(".L.json"), glossary, verified_terms, shot_vlm, llm, model
    )
    right = _translate_p1_shard(
        all_cues, shard[mid:], cache_file.with_suffix(".R.json"), glossary, verified_terms, shot_vlm, llm, model
    )
    merged = left + right
    atomic_write_json(cache_file, merged)
    return merged


def _translate_p2_shard(
    shard: list[dict[str, Any]],
    cache_file: Path,
    glossary: Glossary,
    verified_terms: list[dict[str, Any]],
    llm: LLMEngine,
    model: str,
) -> list[dict[str, Any]]:
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) == len(shard):
            return cached

    prompt = (
        "Pass 2 editorial polish: refine `zh` into concise, natural spoken Chinese (no trailing 。, "
        "do not repeat speaker name inside `zh`), enforce glossary and verified terms, preserve `id`, `speaker_zh`, and `source_clean` 1:1.\n"
        f"Glossary post_replace: {json.dumps(glossary.post_replace, ensure_ascii=False)}\n"
        f"Verified terms: {json.dumps(verified_terms, ensure_ascii=False)}\n"
        f"Draft shard: {json.dumps(shard, ensure_ascii=False)}\n"
        'Return ONLY a JSON array: [{"id":1,"speaker_zh":"...","source_clean":"...","zh":"..."}].'
    )
    try:
        raw = llm.complete(prompt, model=model)
        arr = extract_json_array(raw)
        by_id = {int(it["id"]): it for it in arr if isinstance(it, dict) and "id" in it}
        expected_ids = [int(c["id"]) for c in shard]
        if all(cid in by_id for cid in expected_ids):
            out = [
                {
                    "id": cid,
                    "speaker_zh": apply_post_replace(
                        str(by_id[cid].get("speaker_zh") or shard[i]["speaker_zh"]), glossary
                    ),
                    "source_clean": str(by_id[cid].get("source_clean") or shard[i]["source_clean"]).strip(),
                    "zh": apply_post_replace(str(by_id[cid].get("zh") or shard[i]["zh"]), glossary),
                }
                for i, cid in enumerate(expected_ids)
            ]
            atomic_write_json(cache_file, out)
            return out
    except Exception:
        if len(shard) == 1:
            raise

    if len(shard) == 1:
        raise ValueError(f"Pass 2 failed to return id {shard[0]['id']}")

    mid = len(shard) // 2
    left = _translate_p2_shard(
        shard[:mid], cache_file.with_suffix(".L.json"), glossary, verified_terms, llm, model
    )
    right = _translate_p2_shard(
        shard[mid:], cache_file.with_suffix(".R.json"), glossary, verified_terms, llm, model
    )
    merged = left + right
    atomic_write_json(cache_file, merged)
    return merged


def run_translate(
    cfg: AppConfig,
    workdir: str | Path,
    glossary_path: str | Path,
    *,
    model: str = "",
    workers: int = 0,
    batch_size: int = 0,
    skip_web_verify: bool = False,
    llm: LLMEngine | None = None,
    search: SearchEngine | None = None,
) -> dict[str, Any]:
    wd = Path(workdir).resolve()
    gp = Path(glossary_path).resolve()
    glossary = load_glossary(gp)
    eff_model = model or cfg.llm.model
    eff_workers = workers if workers > 0 else max(1, cfg.llm.workers)
    eff_batch = batch_size if batch_size > 0 else max(1, cfg.llm.batch_size)
    llm_client = llm or OpenAICompatibleClient(cfg)

    if not skip_web_verify and cfg.search.enabled and not (wd / "verified_terms.json").is_file():
        run_research(cfg, wd, gp, model=eff_model, llm=llm_client, search=search)

    verified_terms = _load_verified_terms(wd)
    shot_vlm = _load_shot_vlm_map(wd)

    raw_cues = json.loads((wd / "dialogue_unified.json").read_text(encoding="utf-8"))
    all_cues = [DialogueUnifiedCue.model_validate(item) for item in raw_cues]
    batches_dir = wd / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    p1_shards = [all_cues[i : i + eff_batch] for i in range(0, len(all_cues), eff_batch)]
    p1_results: list[list[dict[str, Any]]] = [[] for _ in p1_shards]
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [
            (
                idx,
                pool.submit(
                    _translate_p1_shard,
                    all_cues,
                    shard,
                    batches_dir / f"p1_{idx:03d}.json",
                    glossary,
                    verified_terms,
                    shot_vlm,
                    llm_client,
                    eff_model,
                ),
            )
            for idx, shard in enumerate(p1_shards)
        ]
        for idx, fut in futs:
            p1_results[idx] = fut.result()

    p1_flat = [row for grp in p1_results for row in grp]
    p2_shards = [p1_flat[i : i + eff_batch] for i in range(0, len(p1_flat), eff_batch)]
    p2_results: list[list[dict[str, Any]]] = [[] for _ in p2_shards]
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [
            (
                idx,
                pool.submit(
                    _translate_p2_shard,
                    shard,
                    batches_dir / f"p2_{idx:03d}.json",
                    glossary,
                    verified_terms,
                    llm_client,
                    eff_model,
                ),
            )
            for idx, shard in enumerate(p2_shards)
        ]
        for idx, fut in futs:
            p2_results[idx] = fut.result()

    by_id = {int(row["id"]): row for grp in p2_results for row in grp}
    final_cues: list[DialogueFinalCue] = []
    for cue in all_cues:
        p2 = by_id[cue.id]
        final_cues.append(
            DialogueFinalCue(
                id=cue.id,
                start=cue.start,
                end=cue.end,
                speaker_zh=apply_post_replace(str(p2["speaker_zh"]), glossary) or "旁白",
                source_clean=str(p2.get("source_clean") or cue.text).strip(),
                zh=apply_post_replace(str(p2["zh"]), glossary),
                dual_speaker="/" in str(p2["speaker_zh"]),
            )
        )
    atomic_write_json(wd / "dialogue_final_zh.json", [c.model_dump() for c in final_cues])

    screens_translated = 0
    g_path = wd / "graphics_unified.json"
    g_out = wd / "graphics_final_zh.json"
    if g_path.is_file() and not g_out.is_file():
        g_doc = GraphicsDoc.model_validate_json(g_path.read_text(encoding="utf-8"))
        if g_doc.screens:
            scr_payload = [{"idx": i, "source": s.source} for i, s in enumerate(g_doc.screens)]
            scr_prompt = (
                "Translate on-screen TV graphics into concise Chinese using the glossary and verified terms.\n"
                f"Glossary: {json.dumps(glossary.model_dump(mode='json'), ensure_ascii=False)}\n"
                f"Verified terms: {json.dumps(verified_terms, ensure_ascii=False)}\n"
                f"Items: {json.dumps(scr_payload, ensure_ascii=False)}\n"
                'Return ONLY JSON array: [{"idx":0,"zh":"..."}].'
            )
            arr = extract_json_array(llm_client.complete(scr_prompt, model=eff_model))
            scr_map = {int(x["idx"]): str(x.get("zh") or "") for x in arr if isinstance(x, dict) and "idx" in x}
            for i, scr in enumerate(g_doc.screens):
                if i in scr_map:
                    scr.zh = apply_post_replace(scr_map[i], glossary)
                    screens_translated += 1
        atomic_write_json(g_out, g_doc)

    return {
        "cues": len(final_cues),
        "p1_shards": len(p1_shards),
        "p2_shards": len(p2_shards),
        "screens_translated": screens_translated,
    }
