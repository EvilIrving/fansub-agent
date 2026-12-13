from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fansub",
        description="Deterministic broadcast-grade ASS subtitle production & verification CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 0. config / doctor / unified run
    p_cfg = sub.add_parser("config", help="Initialize or inspect unified portable fansub configuration")
    cfg_sub = p_cfg.add_subparsers(dest="cfg_cmd", required=True)
    p_cfg_init = cfg_sub.add_parser("init", help="Create starter ~/.config/fansub/config.json (mode 0600)")
    p_cfg_init.add_argument("--force", action="store_true")
    cfg_sub.add_parser("show", help="Show effective configuration with secrets redacted")

    p_doc = sub.add_parser("doctor", help="Inspect hardware, bundled tools, LLM/Search keys, and resolved execution profile")
    p_doc.add_argument("--profile", choices=["auto", "gpu", "colab", "mac", "cpu"], default=None)

    p_run = sub.add_parser("run", help="One-command portable pipeline: raw video -> verified .ass using best available profile")
    p_run.add_argument("video", help="Source video file")
    p_run.add_argument("-w", "--workdir", default=None)
    p_run.add_argument("-g", "--glossary", default=None)
    p_run.add_argument("-o", "--out", default=None, help="Output .ass path (default: next to video)")
    p_run.add_argument("--profile", choices=["auto", "gpu", "colab", "mac", "cpu"], default=None)
    p_run.add_argument("-l", "--lang", default="en")
    p_run.add_argument("--mode", choices=["auto", "raw", "cover", "supplement"], default="raw")
    p_run.add_argument("--skip-web-verify", action="store_true")
    p_run.add_argument("--force", action="store_true")

    # 1. prep
    p_prep = sub.add_parser("prep", help="Probe container, extract PTS-locked WAVs (<0.15s drift), keyframes, vocals & 540p proxy")
    p_prep.add_argument("video", help="Source video file")
    p_prep.add_argument("-w", "--workdir", required=True, help="Episode working directory")
    p_prep.add_argument("--scdet-threshold", type=float, default=12.0)
    p_prep.add_argument("--no-vocals", action="store_true")
    p_prep.add_argument("--no-proxy", action="store_true")
    p_prep.add_argument("--force", action="store_true")

    # 2. asr
    p_asr = sub.add_parser("asr", help="Run CrispASR with glossary hotwords and parse fine-grained SRT + word tokens")
    p_asr.add_argument("-w", "--workdir", required=True)
    p_asr.add_argument("-g", "--glossary", default=None)
    p_asr.add_argument("-l", "--lang", default="ko")
    p_asr.add_argument("--backend", default="qwen3-1.7b")
    p_asr.add_argument("--max-len", type=int, default=44)
    p_asr.add_argument("-t", "--threads", type=int, default=8)
    p_asr.add_argument("--force", action="store_true")

    # 3. ocr-bands
    p_ocr = sub.add_parser("ocr-bands", help="Run multi-band VideoSubFinder + 1080p midpoint crops + Apple Vision / RapidOCR")
    p_ocr.add_argument("-w", "--workdir", required=True)
    p_ocr.add_argument("-c", "--config", required=True, help="YAML or JSON band definition file")
    p_ocr.add_argument("--workers", type=int, default=6)
    p_ocr.add_argument("--force", action="store_true")

    # 4. fuse
    p_fuse = sub.add_parser("fuse", help="Fuse ASR, shots, chyrons, ERes2Net voiceprints, and render 4x5 unresolved shot sheets")
    p_fuse.add_argument("-w", "--workdir", required=True)
    p_fuse.add_argument("-g", "--glossary", required=True)
    p_fuse.add_argument("--force", action="store_true")

    # 4.5 research (AnySearch web-grounded verification of proper nouns, idioms & ASR mishearings)
    p_res = sub.add_parser("research", help="Verify proper nouns, widely-accepted translations & ASR mishearings via AnySearch")
    p_res.add_argument("-w", "--workdir", required=True)
    p_res.add_argument("-g", "--glossary", required=True)
    p_res.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    p_res.add_argument("--max-candidates", type=int, default=18)
    p_res.add_argument("--force", action="store_true")

    # 5. translate
    p_tr = sub.add_parser("translate", help="AnySearch-grounded, shard-cached 2-pass LLM translation (direct HTTP fast-path)")
    p_tr.add_argument("-w", "--workdir", required=True)
    p_tr.add_argument("-g", "--glossary", required=True)
    p_tr.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    p_tr.add_argument("--workers", type=int, default=40)
    p_tr.add_argument("--batch-size", type=int, default=45)
    p_tr.add_argument("--skip-web-verify", action="store_true", help="Skip automatic AnySearch term verification")

    # 6. build
    p_bld = sub.add_parser("build", help="Assemble frame- & keyframe-snapped ASS v4.00+ with zero same-layer overlaps")
    p_bld.add_argument("-w", "--workdir", required=True)
    p_bld.add_argument("-g", "--glossary", required=True)
    p_bld.add_argument("-o", "--out", required=True, help="Output .ass path")
    p_bld.add_argument("--mode", choices=["auto", "raw", "cover", "supplement"], default="auto")
    p_bld.add_argument(
        "--source-sub",
        choices=["auto", "above", "top", "none"],
        default="auto",
        help="Supplement original-language subtitles when video lacks them (`auto` omits if video already has burned-in source subs; otherwise places `above` Chinese or at `top`)",
    )
    p_bld.add_argument("--title", default=None)

    # 7. verify
    p_ver = sub.add_parser("verify", help="Run hard programmatic gates and render 1080p libass verification frames")
    p_ver.add_argument("video", help="Source video file")
    p_ver.add_argument("ass_file", help="Target .ass subtitle file")
    p_ver.add_argument("-g", "--glossary", default=None, help="Optional glossary.json for speaker/term audit")
    p_ver.add_argument("-o", "--outdir", default=None, help="Directory for rendered verification JPEGs & qc_report.json")
    p_ver.add_argument("-n", "--samples", type=int, default=8, help="Number of rendered verification frames (0 to skip rendering)")
    p_ver.add_argument("--contact-ts", type=float, default=None, help="Optional center timestamp for a 5-frame 0.2s timing strip")
    p_ver.add_argument("--allow-hangul", action="store_true")
    p_ver.add_argument("--require-source-sub", action="store_true", help="Assert bilingual original-language SourceSub lines are present")

    # 8. cloud (Colab GPU offload for HTDemucs + CrispASR with persistent Drive/GCS cache)
    p_cloud = sub.add_parser("cloud", help="Offload HTDemucs vocal separation & CrispASR to Google Colab GPU")
    csub = p_cloud.add_subparsers(dest="cloud_cmd", required=True)

    csub.add_parser("status", help="Show Colab compute balance, active sessions & persistent cache status")

    p_csync = csub.add_parser("sync-models", help="Upload local CrispASR/UVR model weights to a GCS bucket once")
    p_csync.add_argument("--bucket", default=None, help="GCS bucket name (or gs://bucket)")
    p_csync.add_argument("--prefix", default="fansub-cloud-cache", help="Object prefix inside the bucket")
    p_csync.add_argument("--dry-run", action="store_true")

    p_crun = csub.add_parser("run-audio", help="Run high-precision RoFormer vocal separation + CrispASR CUDA on Colab GPU (auto-restart resumable)")
    p_crun.add_argument("-w", "--workdir", required=True)
    p_crun.add_argument("-g", "--glossary", default=None)
    p_crun.add_argument("--gpu", choices=["T4", "L4", "A100", "G4", "H100"], default="H100")
    p_crun.add_argument("-l", "--lang", default="en")
    p_crun.add_argument("--backend", default="qwen3-1.7b", help="qwen3-1.7b|cohere|parakeet|voxtral4b|whisper|mega-asr|canary|granite")
    p_crun.add_argument("--quant", default="f16", help="Model precision on cloud GPU (default: f16; also q8_0|q4_k|auto)")
    p_crun.add_argument("--vocal-model", default="vocals_mel_band_roformer.ckpt", help="audio-separator model (default: vocals_mel_band_roformer.ckpt; also model_bs_roformer_ep_317_sdr_12.9755.ckpt or htdemucs_ft.yaml)")
    p_crun.add_argument("--beam-size", type=int, default=0, help="Optional beam search size (e.g. 5)")
    p_crun.add_argument("--use-vocal-stem", action="store_true", help="Transcribe isolated vocal stem instead of raw mix")
    p_crun.add_argument("--max-len", type=int, default=44)
    p_crun.add_argument("--bucket", default=None, help="Optional GCS cache bucket override")
    p_crun.add_argument("--session", default=None, help="Optional explicit Colab runtime name (runtimes/...)")
    p_crun.add_argument("--max-restarts", type=int, default=3, help="Auto-recreate runtime retries if Colab kills GPU mid-job")
    p_crun.add_argument("--skip-vocals", action="store_true")
    p_crun.add_argument("--skip-asr", action="store_true")
    p_crun.add_argument("--keep", action="store_true", help="Keep the Colab GPU runtime alive after finishing")
    p_crun.add_argument("--force", action="store_true", help="Ignore existing cloud.done checkpoint")

    p_ctr = csub.add_parser("run-translate", help="Run AnySearch + 40-concurrency 2-pass translation on Colab (shard-resumable, zero Mac load)")
    p_ctr.add_argument("-w", "--workdir", action="append", required=True, help="Episode workdir (repeat -w for batch)")
    p_ctr.add_argument("-g", "--glossary", required=True)
    p_ctr.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    p_ctr.add_argument("--workers", type=int, default=40)
    p_ctr.add_argument("--batch-size", type=int, default=45)
    p_ctr.add_argument("--variant", choices=["VARIANT_CPU", "VARIANT_GPU"], default="VARIANT_CPU")
    p_ctr.add_argument("--gpu", choices=["T4", "L4", "A100", "G4", "H100"], default="H100")
    p_ctr.add_argument("--session", default=None, help="Optional explicit Colab runtime name (runtimes/...)")
    p_ctr.add_argument("--max-restarts", type=int, default=3)
    p_ctr.add_argument("--skip-web-verify", action="store_true")
    p_ctr.add_argument("--keep", action="store_true")
    p_ctr.add_argument("--force", action="store_true")

    p_cpip = csub.add_parser("pipeline", help="End-to-end resumable pipeline: GPU audio -> fast fuse -> cloud translate -> build -> verify")
    p_cpip.add_argument("-w", "--workdir", action="append", required=True, help="Episode workdir (repeat -w for batch)")
    p_cpip.add_argument("-g", "--glossary", required=True)
    p_cpip.add_argument("--gpu", choices=["T4", "L4", "A100", "G4", "H100"], default="H100")
    p_cpip.add_argument("-l", "--lang", default="en")
    p_cpip.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    p_cpip.add_argument("--workers", type=int, default=40)
    p_cpip.add_argument("--batch-size", type=int, default=45)
    p_cpip.add_argument("--mode", choices=["auto", "raw", "cover", "supplement"], default="raw")
    p_cpip.add_argument("--max-restarts", type=int, default=3)
    p_cpip.add_argument("--skip-web-verify", action="store_true")
    p_cpip.add_argument("--keep-workdir", action="store_true", help="Keep local intermediate workdir after verified .ass output")

    p_cstop = csub.add_parser("stop", help="Stop and release a kept Colab runtime")
    p_cstop.add_argument("-s", "--session", default=None)
    p_cstop.add_argument("--all", action="store_true", help="Delete all active Colab runtimes on this account")

    args = parser.parse_args(argv)

    if args.cmd == "config":
        from .config import init_config, load_config, redact_config

        if args.cfg_cmd == "init":
            p = init_config(force=args.force)
            print(json.dumps({"config_path": str(p)}, ensure_ascii=False))
            return 0
        if args.cfg_cmd == "show":
            print(json.dumps(redact_config(load_config()), ensure_ascii=False, indent=2))
            return 0

    if args.cmd == "doctor":
        from .runner import run_doctor

        print(json.dumps(run_doctor(requested_profile=args.profile), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "run":
        from .runner import run_end_to_end

        res = run_end_to_end(
            args.video,
            workdir=args.workdir,
            glossary_path=args.glossary,
            out_ass=args.out,
            profile=args.profile,
            lang=args.lang,
            mode=args.mode,
            skip_web_verify=args.skip_web_verify,
            force=args.force,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "prep":
        from .prep import run_prep

        res = run_prep(
            args.video,
            args.workdir,
            scdet_threshold=args.scdet_threshold,
            no_vocals=args.no_vocals,
            no_proxy=args.no_proxy,
            force=args.force,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "asr":
        from .asr import run_asr

        cues = run_asr(
            args.workdir,
            glossary_path=args.glossary,
            lang=args.lang,
            backend=args.backend,
            max_len=args.max_len,
            threads=args.threads,
            force=args.force,
        )
        print(json.dumps({"cues": len(cues)}, ensure_ascii=False))
        return 0

    if args.cmd == "ocr-bands":
        from .ocr_bands import run_ocr_bands

        res = run_ocr_bands(args.workdir, args.config, workers=args.workers, force=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "fuse":
        from .fuse import run_fuse

        res = run_fuse(args.workdir, args.glossary, force=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "research":
        from .research import run_research

        res = run_research(
            args.workdir,
            args.glossary,
            model=args.model,
            max_candidates=args.max_candidates,
            force=args.force,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "translate":
        from .translate import run_translate

        res = run_translate(
            args.workdir,
            args.glossary,
            model=args.model,
            workers=args.workers,
            batch_size=args.batch_size,
            skip_web_verify=args.skip_web_verify,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "build":
        from .build import run_build

        res = run_build(
            args.workdir,
            args.glossary,
            args.out,
            mode=args.mode,
            source_sub=args.source_sub,
            title=args.title,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "verify":
        from .verify import run_verify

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
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["passed"] else 1

    if args.cmd == "cloud":
        from .cloud import (
            cloud_status,
            cloud_stop,
            cloud_sync_models,
            run_cloud_audio,
            run_cloud_pipeline,
            run_cloud_translate,
        )

        if args.cloud_cmd == "status":
            print(json.dumps(cloud_status(), ensure_ascii=False, indent=2))
            return 0
        if args.cloud_cmd == "sync-models":
            print(
                json.dumps(
                    cloud_sync_models(bucket=args.bucket, prefix=args.prefix, dry_run=args.dry_run),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.cloud_cmd == "run-audio":
            print(
                json.dumps(
                    run_cloud_audio(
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
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.cloud_cmd == "run-translate":
            print(
                json.dumps(
                    run_cloud_translate(
                        args.workdir,
                        glossary_path=args.glossary,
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
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.cloud_cmd == "pipeline":
            print(
                json.dumps(
                    run_cloud_pipeline(
                        args.workdir,
                        glossary_path=args.glossary,
                        gpu=args.gpu,
                        lang=args.lang,
                        model=args.model,
                        workers=args.workers,
                        batch_size=args.batch_size,
                        mode=args.mode,
                        skip_web_verify=args.skip_web_verify,
                        max_restarts=args.max_restarts,
                        keep_workdir=args.keep_workdir,
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.cloud_cmd == "stop":
            print(json.dumps(cloud_stop(session=args.session, stop_all=args.all), ensure_ascii=False, indent=2))
            return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
