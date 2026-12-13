from __future__ import annotations

import json
import os
from pathlib import Path

from .config import (
    CONFIG_PATH,
    VENDOR_ANYSEARCH_PY,
    load_config,
    redact_config,
    resolve_llm_api_key,
    resolve_profile,
)


def run_doctor(requested_profile: str | None = None) -> dict:
    cfg = load_config()
    prof = resolve_profile(requested_profile, cfg)
    llm_key = resolve_llm_api_key(cfg)
    search_key = str(cfg.get("search", {}).get("api_key") or "").strip()
    return {
        "config_path": str(CONFIG_PATH),
        "config_exists": CONFIG_PATH.exists(),
        "resolved_profile": prof["profile"],
        "is_degraded": prof["is_degraded"],
        "audio_strategy": prof["audio"],
        "llm": {
            "base_url": cfg["llm"]["base_url"],
            "model": cfg["llm"]["model"],
            "workers": cfg["llm"]["workers"],
            "api_key_configured": bool(llm_key),
        },
        "search": {
            "enabled": bool(cfg["search"]["enabled"]),
            "bundled_anysearch_cli": str(VENDOR_ANYSEARCH_PY),
            "bundled_exists": VENDOR_ANYSEARCH_PY.exists(),
            "api_key_configured": bool(search_key),
        },
        "colab": {
            "project": cfg["colab"]["project"],
            "gcs_bucket": cfg["colab"]["gcs_bucket"],
            "gpu": cfg["colab"]["gpu"],
        },
        "hardware": prof["hardware"],
        "config_redacted": redact_config(cfg),
    }


def _ensure_default_glossary(wd: Path, video: Path, lang: str) -> Path:
    gpath = wd / "glossary.json"
    if not gpath.exists():
        default_glossary = {
            "title": video.stem,
            "lang": lang,
            "cast": [],
            "terms": [],
            "post_replace": {},
            "forbidden_terms": [],
        }
        gpath.write_text(json.dumps(default_glossary, ensure_ascii=False, indent=2), encoding="utf-8")
    return gpath


def run_end_to_end(
    video: str,
    workdir: str | None = None,
    glossary_path: str | None = None,
    out_ass: str | None = None,
    profile: str | None = None,
    lang: str = "en",
    mode: str = "raw",
    skip_web_verify: bool = False,
    force: bool = False,
) -> dict:
    """Single portable entrypoint: turn any raw video into a verified .ass using the best available profile."""
    from .asr import run_asr
    from .build import run_build
    from .cloud import run_cloud_pipeline
    from .fuse import run_fuse
    from .prep import run_prep
    from .translate import run_translate
    from .verify import run_verify

    vid = Path(video).expanduser().resolve()
    if not vid.exists():
        raise FileNotFoundError(f"Video not found: {vid}")

    wd = Path(workdir).expanduser().resolve() if workdir else (vid.parent / "_sub_work" / vid.stem)
    wd.mkdir(parents=True, exist_ok=True)
    target_ass = Path(out_ass).expanduser().resolve() if out_ass else vid.with_suffix(".ass")
    gpath = Path(glossary_path).expanduser().resolve() if glossary_path else _ensure_default_glossary(wd, vid, lang)

    cfg = load_config()
    prof = resolve_profile(profile, cfg)
    lcfg = cfg["llm"]
    ccfg = cfg["colab"]

    if prof["use_colab"]:
        run_prep(str(vid), str(wd), no_vocals=True, no_proxy=(mode == "raw"), force=force)
        res = run_cloud_pipeline(
            workdirs=[str(wd)],
            glossary_path=str(gpath),
            gpu=str(ccfg.get("gpu") or "H100"),
            lang=lang,
            model=str(lcfg["model"]),
            workers=int(lcfg["workers"]),
            batch_size=int(lcfg["batch_size"]),
            mode=mode,
            skip_web_verify=skip_web_verify or (not cfg["search"]["enabled"]),
            max_restarts=int(ccfg.get("max_restarts", 3)),
        )
        return {"profile": prof["profile"], "is_degraded": False, "workdir": str(wd), "out_ass": str(target_ass), "result": res}

    # Local execution lane: full CUDA GPU server OR degraded Mac/CPU fallback
    run_prep(str(vid), str(wd), no_vocals=False, no_proxy=(mode == "raw"), force=force)
    audio_cfg = prof["audio"]
    run_asr(
        str(wd),
        glossary_path=str(gpath),
        lang=lang,
        backend=str(audio_cfg.get("asr_backend") or "qwen3-1.7b"),
        force=force,
    )
    os.environ["FANSUB_SKIP_SHEETS"] = "1"
    run_fuse(str(wd), str(gpath), force=force)
    tr_res = run_translate(
        str(wd),
        str(gpath),
        model=str(lcfg["model"]),
        workers=int(lcfg["workers"]),
        batch_size=int(lcfg["batch_size"]),
        skip_web_verify=skip_web_verify or (not cfg["search"]["enabled"]),
    )
    bld_res = run_build(str(wd), str(gpath), str(target_ass), mode=mode, title=vid.stem)
    ver_res = run_verify(str(vid), str(target_ass), glossary_path=str(gpath), outdir=str(wd / "verify_renders"), samples=4)
    return {
        "profile": prof["profile"],
        "is_degraded": prof["is_degraded"],
        "workdir": str(wd),
        "out_ass": str(target_ass),
        "translate": tr_res,
        "build": bld_res,
        "verify": {"passed": ver_res["passed"], "overlaps": ver_res.get("overlaps", 0)},
    }
