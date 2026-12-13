# fansub-agent

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

An end-to-end **Agent workflow + deterministic production pipeline** for broadcast-grade ASS subtitle production (`.ass`).

Unlike a plain Whisper wrapper script, `fansub-agent` ships both layers together:

1. **Agent Workflow (`skills/fansub-ass/SKILL.md`)** — Instructions any AI coding agent (Claude Code, Codex, Antigravity, Cursor) can load to inspect real video frames, choose `raw` / `cover` / `supplement` mode, verify canonical cast names & proper nouns from primary sources, orchestrate the CLI, visually inspect rendered verification frames, and deliver clean subtitles.
2. **Deterministic Execution Engine (`src/fansub_cli/`)** — A portable Python CLI (`fansub`) that runs the same production standard across local NVIDIA CUDA GPUs, Google Colab GPUs, Apple Silicon Macs, and CPU machines with automatic hardware profile selection and atomic checkpoint recovery.

## Repository Layout

```text
fansub-agent/
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent workflow & quality gates
├── src/
│   └── fansub_cli/
│       ├── cli.py                # Unified CLI entrypoint (`fansub`)
│       ├── runner.py             # `doctor` & end-to-end `run`
│       ├── config.py             # Portable config & hardware profile resolver
│       ├── config.example.json   # Starter config template
│       ├── colab_mcp.py          # Official Colab MCP + Runtime Proxy lease/retry client
│       ├── cloud.py              # Resumable GPU audio + CPU translation orchestrator
│       ├── cloud_worker.py       # Detached CUDA RoFormer + CrispASR worker
│       ├── cloud_translate_worker.py # Detached AnySearch + high-concurrency LLM worker
│       ├── prep.py               # PTS-locked audio, shot cuts, vocals, proxy
│       ├── asr.py                # Local CrispASR wrapper & word-boundary re-segmentation
│       ├── ocr_bands.py          # Multi-band VideoSubFinder + OCR helper
│       ├── fuse.py               # Speaker attribution fusion
│       ├── research.py           # Post-ASR proper-noun & idiom verification
│       ├── llm_client.py         # Generic OpenAI-compatible HTTP client
│       ├── translate.py          # 2-pass shard-cached translation
│       ├── build.py              # ASS v4.00+ assembly with zero same-layer overlaps
│       ├── verify.py             # Hard programmatic gates + libass frame renderer
│       └── vendor/
│           └── anysearch_cli.py  # Bundled standalone web verification client
├── swift/
│   └── vision_ocr.swift          # Optional macOS Apple Vision OCR helper source
├── pyproject.toml
├── LICENSE
└── README.md
```

## Architecture: Two Decoupled Cloud Lanes

When running via `fansub cloud pipeline`, heavy work stays off your local machine:

- **GPU Audio Lane (`H100` / `A100` / `L4` / `G4` / `T4`)**
  - Stream-copies compact `source_audio.mka` (`-c:a copy`, supporting Opus, AAC, Vorbis, FLAC, and MP3 without local re-encoding).
  - Uploads via idempotent 4 MB resumable chunks with proxy TLS retry backoff.
  - Warms a persistent GCS cache (`gs://<your-gcs-bucket>/<prefix>/`) onto NVMe once per warm runtime and isolates episodes via `episode_key.txt`.
  - Runs `vocals_mel_band_roformer.ckpt` + CUDA 13 `crispasr` (`qwen3-1.7b-f16`) + `firered-vad` + `wav2vec2-aligner` detached from SSE drops, with atomic `vocals.done` / `asr.done` checkpoints and automatic restart recovery.
- **CPU / API Translation Lane (`VARIANT_CPU`)**
  - Runs bundled `vendor/anysearch_cli.py` for proper-noun and idiom verification.
  - Runs 40-concurrency direct HTTP 2-pass translation against any OpenAI-compatible endpoint (`reasoning_effort: "none"`, per-request session headers).
  - Pulls shard checkpoints (`verified_terms.json`, `batches/p[12]_*.json`) back incrementally during polling, wipes `.auth.json`, and releases runtimes automatically on exit.
- **Final Output & Local Cleanup**
  - Auto-supplements proofread original-language subtitles (`SourceSubAbove` / `SourceSubTop` on `Layer 6`) only when the source video lacks burned-in captions, and skips them when already present (`--source-sub auto|above|top|none`).
  - Builds and verifies `.ass` files right next to each source video (`100%` speaker tag coverage, `0` same-layer overlaps, `0` untranslated Hangul leaks on Chinese styles, rendered `libass` QC frames).
  - Automatically removes local intermediate workdirs and empty `_sub_work` folders once verification passes (pass `--keep-workdir` to inspect intermediate artifacts).

## Quick Start

### 1. Install

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
pip install -e .
fansub config init
fansub doctor
```

Edit `~/.config/fansub/config.json` (mode `0600`) with your own endpoint and keys:

- `llm.base_url`, `llm.api_key`, `llm.model`
- Optional: `search.api_key`
- Optional (for Colab mode): `colab.project`, `colab.gcs_bucket`, `colab.gcs_prefix`, `colab.region`

Environment variables also override config values: `FANSUB_PROFILE`, `FANSUB_LLM_BASE_URL`, `FANSUB_LLM_API_KEY`, `FANSUB_LLM_MODEL`, `ANYSEARCH_API_KEY`, `FANSUB_GCS_BUCKET`, `GOOGLE_CLOUD_PROJECT`.

### 2. Optional macOS Vision OCR helper

```bash
mkdir -p bin
swiftc -O swift/vision_ocr.swift -o bin/vision-ocr
```

### 3. Hardware Profiles

`profile` defaults to `auto`:

- `gpu`: Local NVIDIA CUDA GPU (`vocals_mel_band_roformer.ckpt` + `qwen3-1.7b-f16`).
- `colab`: Google Colab GPU offload via official Colab MCP + Runtime Proxy (when `gcloud` and `colab.gcs_bucket` are configured).
- `mac` / `cpu`: Local fallback (`htdemucs.yaml` + `qwen3-1.7b-q8_0`) sharing the same web verification and concurrent translation engine.

### 4. Run

Single video (auto profile):

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

Multi-episode cloud batch (reuses one warm GPU across episodes, auto-cleans local temp workdirs after verified `.ass` output):

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

Inspect active Colab runtimes or release strays:

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. Use as an Agent Skill

Copy or symlink `skills/fansub-ass/` into your agent's skills directory (for example `~/.agents/skills/fansub-ass/` or `~/.claude/skills/fansub-ass/`) so the agent follows the full inspection → glossary → ASR/translation → verification workflow automatically.

## License

MIT — see [LICENSE](LICENSE).
