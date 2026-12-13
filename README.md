# fansub-agent

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

An Agent workflow and zero-CGO static Go CLI for producing broadcast-grade ASS subtitles (`.ass`).

`fansub-agent` ships both layers in one repository.

1. **Agent workflow (`skills/fansub-ass/SKILL.md`)**. AI coding agents (Claude Code, Codex, Antigravity, Cursor) read this skill to inspect real video frames, choose `raw`, `cover`, or `supplement` mode, verify cast names and proper nouns from primary sources, drive the CLI, inspect rendered frames, and remove intermediate files.
2. **Single static Go binary (`cmd/fansub` + `internal/`)**. The `fansub` executable runs locally without a Python runtime. It resolves local GPU, Google Colab GPU, Apple Silicon Mac, or CPU execution profiles, embeds remote Colab workers via `go:embed`, handles web research, concurrent translation, ASS v4.00+ assembly, and `libass` visual gating.

## Repository layout

```text
fansub-agent/
├── cmd/
│   └── fansub/
│       └── main.go               # CLI entrypoint (`fansub`)
├── internal/
│   ├── ass/                      # Pure-Go ASS parser, builder, overlap sweep, verifier, 5x7 badge renderer
│   ├── colab/
│   │   ├── cloud.go              # Resumable GPU audio + CPU translate orchestrator
│   │   ├── gcs.go                # GCS JSON API cache sync
│   │   ├── mcp.go                # Colab MCP JSON-RPC + Runtime Proxy retry client
│   │   └── workers/              # Embedded remote Colab Python workers
│   ├── config/                   # Config loader, redaction, hardware and profile resolver
│   ├── domain/                   # Shared typed schemas and ordered text normalization
│   ├── llm/                      # OpenAI-compatible HTTP client and AnySearch HTTP client
│   ├── media/                    # ffprobe, PTS WAV extraction, CrispASR, VideoSubFinder/OCR, contact sheets
│   ├── pipeline/                 # Web-grounded term research and 2-pass shard-cached translation
│   └── runner/                   # `doctor` and end-to-end `run`
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent workflow and quality gates
├── swift/
│   └── vision_ocr.swift          # Optional macOS Apple Vision OCR helper source
├── go.mod
├── go.sum
├── LICENSE
└── README.md
```

## Architecture

When you run `fansub cloud pipeline`, heavy processing runs off your local computer in two decoupled lanes.

- **GPU audio lane (`H100`, `A100`, `L4`, `G4`, `T4`)**
  - Stream-copies compact `source_audio.mka` (`-c:a copy`, supporting Opus, AAC, Vorbis, FLAC, and MP3 without local re-encoding).
  - Uploads in idempotent 4 MB resumable chunks with proxy TLS retry backoff.
  - Warms a persistent GCS cache onto NVMe once per warm runtime and isolates episodes with `episode_key.txt`.
  - Runs `vocals_mel_band_roformer.ckpt` and CUDA 13 `crispasr` (`qwen3-1.7b-f16`) detached from SSE disconnects, with atomic `vocals.done` and `asr.done` checkpoints and automatic runtime recovery.
- **CPU / API translation lane (`VARIANT_CPU`)**
  - Runs inline AnySearch HTTP verification and 40-concurrency 2-pass translation (`reasoning_effort: "none"`, per-request session headers) with recursive bisect recovery.
  - Pulls `verified_terms.json` and `batches/p[12]_*.json` shards back during polling, deletes `.auth.json`, and releases runtimes on exit.
- **Output and cleanup**
  - Supplements proofread original-language subtitles (`SourceSubAbove` and `SourceSubTop` on `Layer 6`) only when the source video lacks burned-in captions, and skips them when already present (`--source-sub auto|above|top|none`).
  - Builds and verifies `.ass` files beside each source video (100% speaker tag coverage, 0 same-layer overlaps, 0 untranslated Hangul leaks on Chinese styles, rendered `libass` QC frames).
  - Deletes local intermediate workdirs and empty `_sub_work` folders after verification passes, unless you pass `--keep-workdir`.

## Quick start

### 1. Build and initialize

Requires Go 1.26 or later plus external media binaries (`ffmpeg`, `ffprobe`, and optional `crispasr`, `videosubfinder`, `vision-ocr`, `ocr`, `seconv`, `gcloud`).

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
CGO_ENABLED=0 go build -ldflags="-s -w" -o ~/.local/bin/fansub ./cmd/fansub
fansub config init
fansub doctor
```

Edit `~/.config/fansub/config.json` (mode `0600`) to set your own endpoints and keys.

- `llm.base_url`, `llm.api_key`, `llm.model`
- Optional: `search.api_key`
- Optional for Colab mode: `colab.project`, `colab.gcs_bucket`, `colab.gcs_prefix`, `colab.region`

Environment variables override config values: `FANSUB_PROFILE`, `FANSUB_LLM_BASE_URL`, `FANSUB_LLM_API_KEY`, `FANSUB_LLM_MODEL`, `ANYSEARCH_API_KEY`, `FANSUB_GCS_BUCKET`, `FANSUB_COLAB_PROJECT`.

### 2. Optional macOS Vision OCR helper

```bash
mkdir -p ~/.local/bin
swiftc -O swift/vision_ocr.swift -o ~/.local/bin/vision-ocr
```

### 3. Hardware profiles

`profile` defaults to `auto`.

- `gpu` selects a local NVIDIA CUDA GPU (`vocals_mel_band_roformer.ckpt` and `qwen3-1.7b-f16`).
- `colab` offloads audio and translation to Google Colab when `gcloud` and `colab.gcs_bucket` are configured.
- `mac` and `cpu` fall back to local `htdemucs.yaml` and `qwen3-1.7b-q8_0` while sharing the same Go web verification and concurrent translation engine.

### 4. Commands

Run end-to-end on one video.

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

Run a multi-episode Colab batch, reusing one warm GPU across episodes and deleting temporary local workdirs after verified `.ass` output.

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

Check active runtimes or delete strays.

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. Install the Agent skill

Copy or symlink `skills/fansub-ass/` into your agent's skills directory, such as `~/.agents/skills/fansub-ass/` or `~/.claude/skills/fansub-ass/`.

## License

MIT. See [LICENSE](LICENSE).
