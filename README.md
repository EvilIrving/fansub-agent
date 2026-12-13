# fansub-agent

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

Broadcast-grade `.ass` fansub production workflow combining an **Agent Skill** (`skills/fansub-ass/SKILL.md`) with a **typed Python 3.12 package** (`fansub`, managed via `uv` and `uv.lock`). It runs locally on NVIDIA CUDA, Apple Silicon Mac, CPU, Docker, or offloads heavy audio separation, speaker diarization, and 40-worker translation to Google Colab.

## Architecture

1. **Agent Skill (`skills/fansub-ass/SKILL.md`)**: Guides the agent through frame inspection, terminology research, visual placement craft, and rendered frame QA without embedding business algorithms inside prompts.
2. **Typed Python Package (`src/fansub_agent/`)**:
   - `domain/`: Pydantic v2 schemas (`Glossary`, `Meta`, `Shot`, `ASRCue`, `SpeakerSegment`, `DialogueUnifiedCue`, `DialogueFinalCue`, `GraphicsDoc`, `SubCover`, `QCReport`), typed error hierarchy, atomic I/O, and deterministic `post_replace`.
   - `config/`: Layered settings (`Default < fansub-cloud.json < config.json < env`), hardware probing, and automatic execution profile resolution (`gpu` / `colab` / `mac` / `cpu`).
   - `engines/`: Pluggable `Protocol` interfaces for PTS-locked `ffmpeg` prep, `crispasr`, multi-band `VideoSubFinder` + `vision-ocr`/`ocr`, first-class **acoustic speaker diarization (`pyannote`) and `ERes2Net` voiceprint ranking (`sherpa-onnx`)**, OpenAI-compatible HTTP LLM, and AnySearch.
   - `ass/`: Pure-Python ASS v4.00+ model, selective keyframe snapping, centisecond overlap sweeping, `SourceSub` (`auto|above|top|none`) with lower-third card dodging, dynamic `SubCover` masks, and `libass` rendered frame verification.
   - `pipeline/`: Pass 0 web term verification, 40-worker shard-cached 2-pass translation with recursive binary split recovery, and end-to-end orchestration.
   - `colab/`: Resumable Colab MCP + Runtime Proxy + GCS cache backend with `H100 -> A100 -> L4 -> G4 -> T4` GPU fallback, multi-episode GPU leak protection, and linted/tested remote worker modules (`audio_worker.py`, `translate_worker.py`).

```
python-fansub-agent/
├── pyproject.toml / uv.lock          # Reproducible uv dependency lock + optional extras
├── Dockerfile                        # Containerized CPU/CLI runtime with ffmpeg
├── .github/workflows/ci.yml          # ruff + pyright + pytest CI gate
├── skills/fansub-ass/SKILL.md        # Agent workflow protocol
├── swift/vision_ocr.swift            # macOS Neural Engine OCR helper
├── src/fansub_agent/
│   ├── domain/                       # Pydantic v2 models, errors, atomic I/O
│   ├── config/                       # Settings, credentials, hardware/profile resolver
│   ├── engines/                      # Media, ASR, speaker diarization/voiceprints, OCR, LLM, Search
│   ├── ass/                          # Pure-Python ASS v4.00+ builder & libass verifier
│   ├── pipeline/                     # Research, 2-pass concurrent translate, runner
│   ├── colab/                        # MCP, Runtime Proxy, GCS, remote GPU/CPU workers
│   └── cli/                          # Unified `fansub` CLI
└── tests/                            # Unit, contract, diarization, Colab mock & parity tests
```

## Quick Start

Requires Python 3.11–3.13, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg`/`ffprobe` (plus optional external binaries `crispasr`, `videosubfinder`, `vision-ocr`/`ocr`, `seconv`, `gcloud` checked by `fansub doctor`).

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent

# Install core CLI globally with uv
uv tool install --editable .

# Optional local AI extras (install only what your machine needs)
uv sync --extra voiceprint    # Lightweight ONNX ERes2Net voiceprints (sherpa-onnx)
uv sync --extra audio         # Local vocal separation (audio-separator)
uv sync --extra diarize       # Acoustic speaker diarization (pyannote-audio)
uv sync --extra ocr           # Cross-platform RapidOCR fallback

# Initialize ~/.config/fansub/config.json (0600) and inspect environment
fansub config init
fansub doctor
```

Environment variables override config values: `FANSUB_PROFILE`, `FANSUB_LLM_BASE_URL`, `FANSUB_LLM_API_KEY` (or `OPENCODE_API_KEY`), `FANSUB_LLM_MODEL`, `ANYSEARCH_API_KEY`, `FANSUB_GCS_BUCKET`, `FANSUB_COLAB_PROJECT` (with `GOOGLE_CLOUD_PROJECT` used only as fallback when no project is configured), and `HF_TOKEN` (for `pyannote/speaker-diarization-3.1`).

## Usage

```bash
# End-to-end auto-routed run (local GPU / Colab / Mac / CPU)
fansub run /path/to/video.mp4 -l en --mode raw

# Step-by-step control (including acoustic speaker diarization + voiceprints)
fansub prep video.mp4 -w workdir
fansub asr -w workdir -g glossary.json -l en
fansub diarize -w workdir --backend auto
fansub fuse -w workdir -g glossary.json
fansub translate -w workdir -g glossary.json --workers 40
fansub build -w workdir -g glossary.json -o video.ass --mode raw --source-sub auto
fansub verify video.mp4 video.ass -g glossary.json --require-source-sub -o workdir/verify_renders

# Google Colab multi-episode batch offload
fansub cloud status
fansub cloud pipeline -w ep1 -w ep2 -g glossary.json --gpu H100 --lang en --workers 40
fansub cloud stop --all
```

## Development Gates

```bash
uv sync
uv run ruff check src tests
uv run pyright
uv run pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
