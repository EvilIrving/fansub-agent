"""Unified `fansub` CLI entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

from fansub_agent.ass.builder import VALID_BUILD_MODES, VALID_SOURCE_SUBS, run_build
from fansub_agent.ass.verifier import run_verify
from fansub_agent.colab.backend import (
    GPU_TIERS,
    run_audio,
    run_cloud_translate,
    run_pipeline,
    status,
    stop,
    sync_models,
)
from fansub_agent.config.settings import VALID_PROFILES, init_config, load_config, redact_config
from fansub_agent.domain.errors import FansubError
from fansub_agent.engines.media import run_asr, run_prep
from fansub_agent.engines.ocr import run_ocr_bands
from fansub_agent.engines.speaker import run_diarize, run_fuse
from fansub_agent.pipeline.research import run_research
from fansub_agent.pipeline.runner import doctor, run_end_to_end
from fansub_agent.pipeline.translate import run_translate


def _print_json(payload: Any, *, pretty: bool = True) -> None:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    print(json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None))


def _gpu_type(val: str) -> str:
    up = val.strip().upper()
    if up not in GPU_TIERS:
        raise argparse.ArgumentTypeError(f"invalid --gpu {val!r} (expected {'|'.join(GPU_TIERS)})")
    return up


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fansub",
        description="Broadcast-grade ASS fansub production agent & typed pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cfg = sub.add_parser("config", help="Initialize or inspect portable configuration")
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", required=True)
    p_cfg_init = cfg_sub.add_parser("init", help="Create default ~/.config/fansub/config.json")
    p_cfg_init.add_argument("--force", action="store_true", help="Overwrite existing config")
    cfg_sub.add_parser("show", help="Show redacted active configuration")

    p_doc = sub.add_parser("doctor", help="Inspect hardware, external binaries, keys, and profile")
    p_doc.add_argument("--profile", default="", choices=("", *VALID_PROFILES))

    p_run = sub.add_parser("run", help="One-command pipeline: video -> verified .ass")
    p_run.add_argument("video")
    p_run.add_argument("-w", "--workdir", default="")
    p_run.add_argument("-g", "--glossary", default="")
    p_run.add_argument("-o", "--out", default="")
    p_run.add_argument("--profile", default="", choices=("", *VALID_PROFILES))
    p_run.add_argument("-l", "--lang", default="en")
    p_run.add_argument("--mode", default="raw", choices=VALID_BUILD_MODES)
    p_run.add_argument("--skip-web-verify", action="store_true")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--keep-workdir", action="store_true")

    p_prep = sub.add_parser("prep", help="Extract PTS-locked WAVs, keyframes, shots, and optional vocals/proxy")
    p_prep.add_argument("video")
    p_prep.add_argument("-w", "--workdir", required=True)
    p_prep.add_argument("--scdet-threshold", type=float, default=12.0)
    p_prep.add_argument("--no-vocals", action="store_true")
    p_prep.add_argument("--no-proxy", action="store_true")
    p_prep.add_argument("--force", action="store_true")

    p_asr = sub.add_parser("asr", help="Run CrispASR and parse cues with prompt-echo filtering")
    p_asr.add_argument("-w", "--workdir", required=True)
    p_asr.add_argument("-g", "--glossary", default="")
    p_asr.add_argument("-l", "--lang", default="en")
    p_asr.add_argument("--backend", default="qwen3-1.7b")
    p_asr.add_argument("--quant", default="q8_0")
    p_asr.add_argument("--max-len", type=int, default=44)
    p_asr.add_argument("-t", "--threads", type=int, default=8)
    p_asr.add_argument("--force", action="store_true")

    p_diar = sub.add_parser("diarize", help="Run acoustic speaker diarization on vocals_16k.wav")
    p_diar.add_argument("-w", "--workdir", required=True)
    p_diar.add_argument("--backend", default="auto", choices=("auto", "pyannote", "none"))
    p_diar.add_argument("--force", action="store_true")

    p_ocr = sub.add_parser("ocr-bands", help="Run multi-band VideoSubFinder + crops + Vision/RapidOCR")
    p_ocr.add_argument("-w", "--workdir", required=True)
    p_ocr.add_argument("-c", "--config", required=True)
    p_ocr.add_argument("--workers", type=int, default=6)
    p_ocr.add_argument("--force", action="store_true")

    p_fuse = sub.add_parser("fuse", help="Merge ASR, shots, acoustic speaker turns, voiceprints, and OCR")
    p_fuse.add_argument("-w", "--workdir", required=True)
    p_fuse.add_argument("-g", "--glossary", required=True)
    p_fuse.add_argument("--skip-sheets", action="store_true", default=(os.environ.get("FANSUB_SKIP_SHEETS") == "1"))

    p_res = sub.add_parser("research", help="Verify proper nouns and accepted translations via AnySearch")
    p_res.add_argument("-w", "--workdir", required=True)
    p_res.add_argument("-g", "--glossary", required=True)
    p_res.add_argument("--model", default="")
    p_res.add_argument("--max-candidates", type=int, default=18)
    p_res.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("translate", help="2-pass concurrent LLM translation with shard checkpoints")
    p_tr.add_argument("-w", "--workdir", required=True)
    p_tr.add_argument("-g", "--glossary", required=True)
    p_tr.add_argument("--model", default="")
    p_tr.add_argument("--workers", type=int, default=0)
    p_tr.add_argument("--batch-size", type=int, default=0)
    p_tr.add_argument("--skip-web-verify", action="store_true")

    p_build = sub.add_parser("build", help="Assemble zero-overlap ASS v4.00+ with SourceSub auto/above/top/none")
    p_build.add_argument("-w", "--workdir", required=True)
    p_build.add_argument("-g", "--glossary", required=True)
    p_build.add_argument("-o", "--out", required=True)
    p_build.add_argument("--mode", default="auto", choices=VALID_BUILD_MODES)
    p_build.add_argument("--source-sub", default="auto", choices=VALID_SOURCE_SUBS)
    p_build.add_argument("--title", default="")

    p_ver = sub.add_parser("verify", help="Programmatic quality gates + libass rendered frame check")
    p_ver.add_argument("video")
    p_ver.add_argument("ass_file")
    p_ver.add_argument("-g", "--glossary", default="")
    p_ver.add_argument("-o", "--outdir", default="")
    p_ver.add_argument("-n", "--samples", type=int, default=8)
    p_ver.add_argument("--contact-ts", type=float, default=None)
    p_ver.add_argument("--allow-hangul", action="store_true")
    p_ver.add_argument("--require-source-sub", action="store_true")

    p_cloud = sub.add_parser("cloud", help="Offload audio, diarization & 40-worker translation to Google Colab")
    c_sub = p_cloud.add_subparsers(dest="cloud_cmd", required=True)
    c_sub.add_parser("status", help="Inspect Colab MCP runtimes and local model cache")

    p_sync = c_sub.add_parser("sync-models", help="Sync local models to GCS cache")
    p_sync.add_argument("--bucket", default="")
    p_sync.add_argument("--prefix", default="")
    p_sync.add_argument("--dry-run", action="store_true")

    p_ca = c_sub.add_parser("run-audio", help="Run RoFormer + CUDA CrispASR + diarization on Colab GPU")
    p_ca.add_argument("-w", "--workdir", required=True)
    p_ca.add_argument("-g", "--glossary", default="")
    p_ca.add_argument("--gpu", type=_gpu_type, default="H100")
    p_ca.add_argument("-l", "--lang", default="en")
    p_ca.add_argument("--backend", default="qwen3-1.7b")
    p_ca.add_argument("--quant", default="f16")
    p_ca.add_argument("--vocal-model", default="vocals_mel_band_roformer.ckpt")
    p_ca.add_argument("--beam-size", type=int, default=0)
    p_ca.add_argument("--use-vocal-stem", action="store_true")
    p_ca.add_argument("--max-len", type=int, default=44)
    p_ca.add_argument("--bucket", default="")
    p_ca.add_argument("--session", default="")
    p_ca.add_argument("--max-restarts", type=int, default=0)
    p_ca.add_argument("--skip-vocals", action="store_true")
    p_ca.add_argument("--skip-asr", action="store_true")
    p_ca.add_argument("--keep", action="store_true")
    p_ca.add_argument("--force", action="store_true")

    p_ct = c_sub.add_parser("run-translate", help="Run AnySearch + 40-worker 2-pass translation on Colab")
    p_ct.add_argument("-w", "--workdir", action="append", required=True)
    p_ct.add_argument("-g", "--glossary", required=True)
    p_ct.add_argument("--model", default="")
    p_ct.add_argument("--workers", type=int, default=0)
    p_ct.add_argument("--batch-size", type=int, default=0)
    p_ct.add_argument("--variant", default="VARIANT_CPU", choices=("VARIANT_CPU", "VARIANT_GPU"))
    p_ct.add_argument("--gpu", type=_gpu_type, default="H100")
    p_ct.add_argument("--session", default="")
    p_ct.add_argument("--max-restarts", type=int, default=0)
    p_ct.add_argument("--skip-web-verify", action="store_true")
    p_ct.add_argument("--keep", action="store_true")
    p_ct.add_argument("--force", action="store_true")

    p_cp = c_sub.add_parser("pipeline", help="End-to-end multi-episode Colab pipeline")
    p_cp.add_argument("-w", "--workdir", action="append", required=True)
    p_cp.add_argument("-g", "--glossary", required=True)
    p_cp.add_argument("--gpu", type=_gpu_type, default="H100")
    p_cp.add_argument("-l", "--lang", default="en")
    p_cp.add_argument("--model", default="")
    p_cp.add_argument("--workers", type=int, default=0)
    p_cp.add_argument("--batch-size", type=int, default=0)
    p_cp.add_argument("--mode", default="raw", choices=VALID_BUILD_MODES)
    p_cp.add_argument("-o", "--out", default="")
    p_cp.add_argument("--max-restarts", type=int, default=0)
    p_cp.add_argument("--skip-web-verify", action="store_true")
    p_cp.add_argument("--keep-workdir", action="store_true")

    p_stop = c_sub.add_parser("stop", help="Delete one or all active Colab runtimes")
    p_stop.add_argument("-s", "--session", default="")
    p_stop.add_argument("--all", dest="stop_all", action="store_true")

    return parser


def run(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config()

    cmd = args.command
    if cmd == "config":
        if args.config_cmd == "init":
            p = init_config(force=args.force)
            _print_json({"config_path": str(p)}, pretty=False)
            return 0
        _print_json(redact_config(cfg))
        return 0

    if cmd == "doctor":
        _print_json(doctor(cfg, args.profile))
        return 0

    if cmd == "run":
        _print_json(
            run_end_to_end(
                cfg,
                args.video,
                workdir=args.workdir,
                glossary_path=args.glossary,
                out_ass=args.out,
                profile=args.profile,
                lang=args.lang,
                mode=args.mode,
                skip_web_verify=args.skip_web_verify,
                force=args.force,
                keep_workdir=args.keep_workdir,
            )
        )
        return 0

    if cmd == "prep":
        _print_json(
            run_prep(
                args.video,
                args.workdir,
                scdet_threshold=args.scdet_threshold,
                no_vocals=args.no_vocals,
                no_proxy=args.no_proxy,
                force=args.force,
            )
        )
        return 0

    if cmd == "asr":
        cues = run_asr(
            args.workdir,
            glossary_path=args.glossary,
            lang=args.lang,
            backend=args.backend,
            quant=args.quant,
            max_len=args.max_len,
            threads=args.threads,
            force=args.force,
        )
        _print_json({"cues": len(cues)}, pretty=False)
        return 0

    if cmd == "diarize":
        _print_json(run_diarize(args.workdir, backend=args.backend, force=args.force))
        return 0

    if cmd == "ocr-bands":
        _print_json(run_ocr_bands(args.workdir, args.config, workers=args.workers, force=args.force))
        return 0

    if cmd == "fuse":
        _print_json(run_fuse(args.workdir, args.glossary, skip_sheets=args.skip_sheets))
        return 0

    if cmd == "research":
        _print_json(
            run_research(
                cfg,
                args.workdir,
                args.glossary,
                model=args.model,
                max_candidates=args.max_candidates,
                force=args.force,
            )
        )
        return 0

    if cmd == "translate":
        _print_json(
            run_translate(
                cfg,
                args.workdir,
                args.glossary,
                model=args.model,
                workers=args.workers,
                batch_size=args.batch_size,
                skip_web_verify=args.skip_web_verify,
            )
        )
        return 0

    if cmd == "build":
        _print_json(
            run_build(
                args.workdir,
                args.glossary,
                args.out,
                mode=args.mode,
                source_sub=args.source_sub,
                title=args.title,
            )
        )
        return 0

    if cmd == "verify":
        rep = run_verify(
            args.video,
            args.ass_file,
            glossary_path=args.glossary,
            outdir=args.outdir,
            samples=args.samples,
            contact_ts=args.contact_ts,
            allow_hangul=args.allow_hangul,
            require_source_sub=args.require_source_sub,
        )
        _print_json(rep)
        return 0 if rep.passed else 1

    if cmd == "cloud":
        cc = args.cloud_cmd
        if cc == "status":
            _print_json(status(cfg))
            return 0
        if cc == "sync-models":
            _print_json(sync_models(cfg, bucket=args.bucket, prefix=args.prefix, dry_run=args.dry_run))
            return 0
        if cc == "run-audio":
            _print_json(
                run_audio(
                    cfg,
                    args.workdir,
                    gpu=args.gpu,
                    lang=args.lang,
                    backend=args.backend,
                    quant=args.quant,
                    vocal_model=args.vocal_model,
                    beam_size=args.beam_size,
                    use_vocal_stem=args.use_vocal_stem,
                    glossary_path=args.glossary,
                    max_len=args.max_len,
                    bucket=args.bucket,
                    skip_vocals=args.skip_vocals,
                    skip_asr=args.skip_asr,
                    keep=args.keep,
                    session=args.session,
                    max_restarts=args.max_restarts,
                    force=args.force,
                )
            )
            return 0
        if cc == "run-translate":
            _print_json(
                run_cloud_translate(
                    cfg,
                    args.workdir,
                    args.glossary,
                    model=args.model,
                    workers=args.workers,
                    batch_size=args.batch_size,
                    skip_web_verify=args.skip_web_verify,
                    variant=args.variant,
                    gpu=args.gpu,
                    session=args.session,
                    keep=args.keep,
                    max_restarts=args.max_restarts,
                    force=args.force,
                )
            )
            return 0
        if cc == "pipeline":
            _print_json(
                run_pipeline(
                    cfg,
                    args.workdir,
                    args.glossary,
                    gpu=args.gpu,
                    lang=args.lang,
                    model=args.model,
                    workers=args.workers,
                    batch_size=args.batch_size,
                    mode=args.mode,
                    out_ass=args.out,
                    skip_web_verify=args.skip_web_verify,
                    max_restarts=args.max_restarts,
                    keep_workdir=args.keep_workdir,
                )
            )
            return 0
        if cc == "stop":
            _print_json(stop(cfg, session=args.session, stop_all=args.stop_all))
            return 0

    return 1


def main() -> None:
    try:
        code = run()
    except FansubError as exc:
        print(f"fansub: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    sys.exit(code)


if __name__ == "__main__":
    main()
