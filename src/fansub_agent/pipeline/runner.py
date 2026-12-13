"""Top-level doctor diagnostics and end-to-end local/Colab orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fansub_agent.ass.builder import VALID_BUILD_MODES, run_build
from fansub_agent.ass.verifier import run_verify
from fansub_agent.config.settings import (
    AppConfig,
    config_path,
    redact_config,
    resolve_llm_api_key,
    resolve_profile,
    resolve_search_config,
)
from fansub_agent.domain.errors import ConfigError
from fansub_agent.domain.io import atomic_write_json
from fansub_agent.domain.models import Glossary
from fansub_agent.engines.media import run_asr, run_prep
from fansub_agent.engines.speaker import run_diarize, run_fuse
from fansub_agent.pipeline.translate import run_translate


def doctor(cfg: AppConfig, requested_profile: str = "") -> dict[str, Any]:
    res = resolve_profile(requested_profile, cfg)
    cfg_file = config_path()
    api_key = resolve_llm_api_key(cfg)
    search_key, _ = resolve_search_config(cfg)
    return {
        "config_path": str(cfg_file),
        "config_exists": cfg_file.is_file(),
        "resolved_profile": res.resolved_profile,
        "is_degraded": res.is_degraded,
        "audio_strategy": res.audio_strategy.model_dump(mode="json"),
        "llm": {
            "base_url": cfg.llm.base_url,
            "model": cfg.llm.model,
            "workers": cfg.llm.workers,
            "api_key_configured": bool(api_key),
        },
        "search": {
            "enabled": cfg.search.enabled,
            "api_key_configured": bool(search_key),
        },
        "colab": {
            "project": cfg.colab.project,
            "gcs_bucket": cfg.colab.gcs_bucket,
            "gpu": cfg.colab.gpu,
        },
        "hardware": res.hardware.model_dump(mode="json"),
        "config_redacted": redact_config(cfg).model_dump(mode="json"),
    }


def run_end_to_end(
    cfg: AppConfig,
    video: str | Path,
    *,
    workdir: str | Path = "",
    glossary_path: str | Path = "",
    out_ass: str | Path = "",
    profile: str = "",
    lang: str = "en",
    mode: str = "raw",
    skip_web_verify: bool = False,
    force: bool = False,
    keep_workdir: bool = False,
) -> dict[str, Any]:
    if mode not in VALID_BUILD_MODES:
        raise ConfigError(f"invalid mode {mode!r} (expected auto|raw|cover|supplement)")
    res = resolve_profile(profile, cfg)

    vpath = Path(video).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"video not found: {vpath}")
    stem = vpath.stem
    wd = Path(workdir).resolve() if workdir else (vpath.parent / "_sub_work" / stem)
    wd.mkdir(parents=True, exist_ok=True)
    target_ass = Path(out_ass).resolve() if out_ass else vpath.with_suffix(".ass")
    gp = Path(glossary_path).resolve() if glossary_path else (wd / "glossary.json")
    if not gp.is_file():
        atomic_write_json(gp, Glossary(title=stem, lang=lang))

    if res.use_colab:
        from fansub_agent.colab.backend import run_pipeline

        run_prep(vpath, wd, no_vocals=True, no_proxy=(mode == "raw"), force=force)
        pipe_res = run_pipeline(
            cfg,
            [wd],
            gp,
            gpu=cfg.colab.gpu,
            lang=lang,
            model=cfg.llm.model,
            workers=cfg.llm.workers,
            batch_size=cfg.llm.batch_size,
            mode=mode,
            out_ass=str(target_ass),
            skip_web_verify=(skip_web_verify or not cfg.search.enabled),
            max_restarts=cfg.colab.max_restarts,
            keep_workdir=keep_workdir,
        )
        return {"profile": res.resolved_profile, "ass": str(target_ass), "pipeline": pipe_res}

    run_prep(
        vpath,
        wd,
        no_vocals=False,
        no_proxy=(mode == "raw"),
        force=force,
        vocal_model=res.audio_strategy.vocal_model,
    )
    run_asr(
        wd,
        glossary_path=gp,
        lang=lang,
        backend=res.audio_strategy.asr_backend,
        quant=res.audio_strategy.asr_quant,
        force=force,
    )
    run_diarize(wd, backend="auto", force=force)
    run_fuse(wd, gp, skip_sheets=True)
    run_translate(
        cfg,
        wd,
        gp,
        model=cfg.llm.model,
        workers=cfg.llm.workers,
        batch_size=cfg.llm.batch_size,
        skip_web_verify=(skip_web_verify or not cfg.search.enabled),
    )
    run_build(wd, gp, target_ass, mode=mode, source_sub="auto", title=stem)
    ver = run_verify(vpath, target_ass, gp, outdir=wd / "verify_renders", samples=4)
    return {
        "profile": res.resolved_profile,
        "degraded": res.is_degraded,
        "ass": str(target_ass),
        "passed": ver.passed,
        "overlaps": ver.same_layer_overlaps,
    }
