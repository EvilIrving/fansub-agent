# fansub-agent

[English](README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md)

面向广播级 `.ass` 字幕生产的 **完整 Agent 工作流 + 确定性执行流水线**。

与简单的 Whisper 封装脚本不同，`fansub-agent` 将两层能力打包在同一个仓库中：

1. **Agent 工作流（`skills/fansub-ass/SKILL.md`）**：供 Claude Code、Codex、Antigravity、Cursor 等 AI 编程助手加载，自动完成原片抽帧判别、模式选择（`raw` / `cover` / `supplement`）、一手资料术语与人名查证、流水线调度、渲染帧视觉核验与清理收尾。
2. **确定性执行引擎（`src/fansub_cli/`）**：可移植的 Python 命令行工具（`fansub`），按硬件自动切换本机 NVIDIA CUDA GPU、Google Colab GPU、Apple Silicon Mac 与 CPU 档位，每阶段自带原子检查点与断连恢复。

## 仓库结构

```text
fansub-agent/
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent 工作流与质量门禁规范
├── src/
│   └── fansub_cli/
│       ├── cli.py                # 统一命令行入口（`fansub`）
│       ├── runner.py             # `doctor` 与一键 `run`
│       ├── config.py             # 可移植配置与硬件档位探测
│       ├── config.example.json   # 配置模板
│       ├── colab_mcp.py          # 官方 Colab MCP 与代理重试客户端
│       ├── cloud.py              # 可恢复 GPU 音频 + CPU 翻译编排器
│       ├── cloud_worker.py       # 后台 CUDA RoFormer + CrispASR 执行器
│       ├── cloud_translate_worker.py # 后台 AnySearch + 高并发翻译执行器
│       ├── prep.py               # PTS 对齐音频、镜头切点、人声分离、代理视频
│       ├── asr.py                # 本地 CrispASR 封装与词级切分重排
│       ├── ocr_bands.py          # 分带 VideoSubFinder 与 OCR
│       ├── fuse.py               # 讲话人归属融合
│       ├── research.py           # 专有名词与固定译名联网核验
│       ├── llm_client.py         # 通用 OpenAI 兼容 HTTP 客户端
│       ├── translate.py          # 双轮分片缓存翻译
│       ├── build.py              # 零同层重叠 ASS v4.00+ 组装
│       ├── verify.py             # 硬校验门禁与 libass 渲染抽检
│       └── vendor/
│           └── anysearch_cli.py  # 内置独立联网检索客户端
├── swift/
│   └── vision_ocr.swift          # 可选 macOS Apple Vision OCR 源码
├── pyproject.toml
├── LICENSE
└── README.zh-CN.md
```

## 架构设计：双通道云端解耦

使用 `fansub cloud pipeline` 时，高负载任务全部卸载至远端执行：

- **GPU 音频通道（`H100` / `A100` / `L4` / `G4` / `T4`）**
  - 使用 `source_audio.mka` 零转码直出封装（支持 Opus、AAC、Vorbis、FLAC、MP3），免除本地重编码开销。
  - 通过幂等 4 MB 分块断点上传，并内置代理 TLS 断连重试退避。
  - 同一台热机将持久 GCS 缓存（`gs://<your-gcs-bucket>/<prefix>/`）预热至 NVMe 后跨集复用，以 `episode_key.txt` 隔离每集状态。
  - 脱离 SSE 连接后台运行 `vocals_mel_band_roformer.ckpt` 与 CUDA 13 `crispasr`（`qwen3-1.7b-f16`）加 `firered-vad` 与 `wav2vec2-aligner`，写入 `vocals.done` / `asr.done` 原子检查点并支持自动重启恢复。
- **CPU / API 翻译通道（`VARIANT_CPU`）**
  - 运行内置 `vendor/anysearch_cli.py` 核验专有名词、梗词与固定译名。
  - 针对任意 OpenAI 兼容接口发起 40 并发双轮翻译（`reasoning_effort: "none"`，每次请求独立会话头）。
  - 轮询期间增量回拉分片检查点（`verified_terms.json`、`batches/p[12]_*.json`），退出时自动擦除 `.auth.json` 并释放云端实例。
- **成品输出与本地清理**
  - 无原文字幕时自动在 `Layer 6` 补齐经第一轮纠错标点修复的原文字幕（`SourceSubAbove` / `SourceSubTop`），遇到底部名牌或题卡时自动避让至顶部；已有烧录原文字幕时自动解析为 `none` 不重复输出（`--source-sub auto|above|top|none`）。
  - 在原视频同级目录生成并校验 `.ass`（100% 讲话人标注覆盖、0 同层重叠、中文样式 0 韩语残留及 `libass` 渲染帧抽检）。
  - 校验通过后默认自动删除本地临时工作目录与空 `_sub_work` 父目录，仅保留成品字幕（显式传入 `--keep-workdir` 可保留中间产物）。

## 快速开始

### 1. 安装与配置

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
pip install -e .
fansub config init
fansub doctor
```

编辑 `~/.config/fansub/config.json`（权限 `0600`），填入自己的接口与配置：

- `llm.base_url`、`llm.api_key`、`llm.model`
- 可选：`search.api_key`
- 可选（Colab 云端模式）：`colab.project`、`colab.gcs_bucket`、`colab.gcs_prefix`、`colab.region`

同样支持环境变量覆盖：`FANSUB_PROFILE`、`FANSUB_LLM_BASE_URL`、`FANSUB_LLM_API_KEY`、`FANSUB_LLM_MODEL`、`ANYSEARCH_API_KEY`、`FANSUB_GCS_BUCKET`、`GOOGLE_CLOUD_PROJECT`。

### 2. 可选：编译 macOS Vision OCR 辅助工具

```bash
mkdir -p bin
swiftc -O swift/vision_ocr.swift -o bin/vision-ocr
```

### 3. 硬件执行档位

`profile` 默认为 `auto`：

- `gpu`：检测到本机 NVIDIA CUDA GPU，直接运行 `vocals_mel_band_roformer.ckpt` + `qwen3-1.7b-f16`。
- `colab`：已配置 `gcloud` 与 `colab.gcs_bucket` 时，自动卸载至 Google Colab GPU 并带断线恢复。
- `mac` / `cpu`：本地降级档位（`htdemucs.yaml` + `qwen3-1.7b-q8_0`），复用同一套联网核验与高并发翻译引擎。

### 4. 运行命令

单视频一键执行：

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

多集云端批处理（跨集复用热机，校验通过后自动清理本地临时目录）：

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

查看实例状态或释放残留实例：

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. 作为 Agent 技能接入

将 `skills/fansub-ass/` 复制或软链到你的 Agent 技能目录（如 `~/.agents/skills/fansub-ass/` 或 `~/.claude/skills/fansub-ass/`），Agent 即可按完整生产标准自动驱动抽帧、词表核验、识别翻译与质量门禁。

## 许可证

MIT — 见 [LICENSE](LICENSE)。
