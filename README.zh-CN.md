# fansub-agent

[English](README.md) | 简体中文 | [日本語](README.ja.md) | [한국어](README.ko.md)

面向广播级特效字幕（`.ass`）生产的开源工作流，由 **Agent Skill**（`skills/fansub-ass/SKILL.md`）与 **强类型 Python 3.12 工程包**（`fansub`，基于 `uv` 与 `uv.lock` 管理）共同组成。支持本机 NVIDIA CUDA、Apple Silicon Mac、纯 CPU、Docker 与 Google Colab GPU/CPU 远端卸载。

## 架构

1. **Agent Skill（`skills/fansub-ass/SKILL.md`）**：指导 Agent 完成画面抽帧、术语查证、视觉排版与实帧验收，不把业务算法塞进提示词。
2. **强类型 Python 工程（`src/fansub_agent/`）**：
   - `domain/`：Pydantic v2 数据模型（`Glossary`、`Meta`、`Shot`、`ASRCue`、`SpeakerSegment`、`DialogueUnifiedCue`、`DialogueFinalCue`、`GraphicsDoc`、`SubCover`、`QCReport`）、分层异常、原子落写与保序 `post_replace`。
   - `config/`：分层配置叠加（`默认 < fansub-cloud.json < config.json < 环境变量`）、硬件与可选包探测、执行档位解析（`gpu` / `colab` / `mac` / `cpu`）。
   - `engines/`：可插拔 `Protocol` 接口，涵盖 PTS 对齐 `ffmpeg` 预处理、`crispasr`、多区域 `VideoSubFinder` + `vision-ocr`/`ocr`、一等公民 **声学说话人切分（`pyannote`）与 `ERes2Net` 声纹打分（`sherpa-onnx`）**（直接处理画外音与 A/B 紧贴抢话场景）、OpenAI 兼容 HTTP 客户端与 AnySearch 检索。
   - `ass/`：纯 Python ASS v4.00+ 引擎，包含选择性关键帧对齐、厘秒防重叠扫描、原文字幕双位置自动补齐（`auto|above|top|none`）与下三分之一花字避让、动态 `SubCover` 遮罩及 `libass` 实帧门禁。
   - `pipeline/`：Pass 0 联网术语查证、40 并发分片两轮翻译（漏号自动二分重试）与端到端编排。
   - `colab/`：可断点续传的 Colab MCP、Runtime Proxy 与 GCS 模型缓存后端，支持 `H100 -> A100 -> L4 -> G4 -> T4` 顺延降级、多集尾部跳过防 GPU 泄漏，以及可直接 lint/单测的远端 worker 模块（`audio_worker.py`、`translate_worker.py`）。

## 快速开始

需要 Python 3.11–3.13、[`uv`](https://docs.astral.sh/uv/) 以及 `ffmpeg`/`ffprobe`（其余外部二进制 `crispasr`、`videosubfinder`、`vision-ocr`/`ocr`、`seconv`、`gcloud` 可通过 `fansub doctor` 统一检查）。

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent

# 通过 uv 全局安装 CLI
uv tool install --editable .

# 按需安装可选本地 AI 依赖分组
uv sync --extra voiceprint    # 轻量级 ONNX ERes2Net 声纹（sherpa-onnx）
uv sync --extra audio         # 本地人声分离（audio-separator）
uv sync --extra diarize       # 声学说话人日志（pyannote-audio）
uv sync --extra ocr           # 跨平台 RapidOCR

# 初始化 ~/.config/fansub/config.json（0600 权限）并检查环境
fansub config init
fansub doctor
```

支持的环境变量：`FANSUB_PROFILE`、`FANSUB_LLM_BASE_URL`、`FANSUB_LLM_API_KEY`（或 `OPENCODE_API_KEY`）、`FANSUB_LLM_MODEL`、`ANYSEARCH_API_KEY`、`FANSUB_GCS_BUCKET`、`FANSUB_COLAB_PROJECT`（仅在未配置项目号时回退读取 `GOOGLE_CLOUD_PROJECT`）以及 `HF_TOKEN`（用于 `pyannote/speaker-diarization-3.1`）。

## 常用命令

```bash
# 端到端自动路由执行（本机 GPU / Colab / Mac / CPU）
fansub run /path/to/video.mp4 -l en --mode raw

# 分步执行（含声学说话人日志与声纹融合）
fansub prep video.mp4 -w workdir
fansub asr -w workdir -g glossary.json -l en
fansub diarize -w workdir --backend auto
fansub fuse -w workdir -g glossary.json
fansub translate -w workdir -g glossary.json --workers 40
fansub build -w workdir -g glossary.json -o video.ass --mode raw --source-sub auto
fansub verify video.mp4 video.ass -g glossary.json --require-source-sub -o workdir/verify_renders

# Google Colab 多集批处理卸载
fansub cloud status
fansub cloud pipeline -w ep1 -w ep2 -g glossary.json --gpu H100 --lang en --workers 40
fansub cloud stop --all
```

## 工程检查门禁

```bash
uv sync
uv run ruff check src tests
uv run pyright
uv run pytest -v
```

## 开源协议

MIT，详见 [LICENSE](LICENSE)。
