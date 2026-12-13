# fansub-agent

[English](README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md)

面向广播级 `.ass` 字幕生产的 Agent 工作流与零 CGO 静态 Go 命令行工具。

`fansub-agent` 将两层组件打包在同一仓库中。

1. **Agent 工作流（`skills/fansub-ass/SKILL.md`）**。供 Claude Code、Codex、Antigravity、Cursor 等 AI 编程助手读取，负责抽帧判别片源模式（`raw`、`cover`、`supplement`）、核查一手资料与人物术语、调度命令行、复核渲染帧并清理中间文件。
2. **零 CGO 静态 Go 单二进制（`cmd/fansub` 与 `internal/`）**。本机运行无需配置 Python 环境，自动探测本机 NVIDIA CUDA、Google Colab、Apple Silicon Mac 与纯 CPU 档位，通过 `go:embed` 内嵌远端 Colab 作业脚本，原生承担联网检索、40 并发翻译、ASS v4.00+ 组装与 `libass` 视觉门禁。

## 仓库结构

```text
fansub-agent/
├── cmd/
│   └── fansub/
│       └── main.go               # 统一命令行入口（`fansub`）
├── internal/
│   ├── ass/                      # 纯 Go ASS 解析、组装、重叠压平、校验与 5x7 标签绘制
│   ├── colab/
│   │   ├── cloud.go              # 可恢复 GPU 音频与 CPU 翻译编排
│   │   ├── gcs.go                # GCS 缓存同步接口
│   │   ├── mcp.go                # Colab MCP JSON-RPC 与代理重试客户端
│   │   └── workers/              # 内嵌远端 Colab Python 执行脚本
│   ├── config/                   # 统一配置加载、脱敏与硬件档位解析
│   ├── domain/                   # 共享强类型结构与确定性文本规范化
│   ├── llm/                      # OpenAI 兼容接口客户端与 AnySearch HTTP 客户端
│   ├── media/                    # ffprobe、PTS 音频、CrispASR、分带 OCR 与 4x5 拼图
│   ├── pipeline/                 # 联网术语查证与双轮分片缓存翻译
│   └── runner/                   # `doctor` 与一键 `run`
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent 生产规范与质量门禁
├── swift/
│   └── vision_ocr.swift          # 可选 macOS Apple Vision OCR 源码
├── go.mod
├── go.sum
├── LICENSE
└── README.zh-CN.md
```

## 双通道云端架构

执行 `fansub cloud pipeline` 时，计算密集型与高并发请求全部卸载至云端运行。

- **GPU 音频通道（`H100`、`A100`、`L4`、`G4`、`T4`）**
  - 使用 `source_audio.mka` 零转码直出封装（支持 Opus、AAC、Vorbis、FLAC、MP3），免除本机重编码开销。
  - 通过幂等 4 MB 分块断点上传并内置代理 TLS 断连重试退避。
  - 同一热机将持久 GCS 缓存预热至 NVMe 后跨集复用，并通过 `episode_key.txt` 隔离各集目录。
  - 脱离 SSE 连接后台执行 `vocals_mel_band_roformer.ckpt` 与 CUDA 13 `crispasr`（`qwen3-1.7b-f16`），写入 `vocals.done` 与 `asr.done` 检查点并支持自动重建恢复。
- **CPU / API 翻译通道（`VARIANT_CPU`）**
  - 在云端运行内置 AnySearch 核验与 40 并发双轮翻译（`reasoning_effort: "none"`、每次请求独立会话头），分片缺失 ID 时自动二分递归补救。
  - 轮询期间增量回拉 `verified_terms.json` 与 `batches/p[12]_*.json` 检查点，退出时自动销毁 `.auth.json` 并释放实例。
- **输出与自动清理**
  - 无原文字幕时自动在 `Layer 6` 补齐校对后的原文字幕（`SourceSubAbove` 与 `SourceSubTop`），遇到底部名牌或题卡时自动上移避让；原片已有烧录原文字幕时自动设为 `none` 不重复生成（`--source-sub auto|above|top|none`）。
  - 在原视频同级目录输出并校验 `.ass`（100% 讲话人标注覆盖、0 同层重叠、中文样式 0 韩语残留与 `libass` 渲染帧抽检）。
  - 校验通过后默认删除本机临时工作目录与空 `_sub_work` 父目录，仅保留成品字幕；需要保留中间文件时可传 `--keep-workdir`。

## 快速开始

### 1. 编译与初始化

需要 Go 1.26 及以上版本以及外部音视频命令行工具（`ffmpeg`、`ffprobe`，按需配置 `crispasr`、`videosubfinder`、`vision-ocr`、`ocr`、`seconv`、`gcloud`）。

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
CGO_ENABLED=0 go build -ldflags="-s -w" -o ~/.local/bin/fansub ./cmd/fansub
fansub config init
fansub doctor
```

编辑 `~/.config/fansub/config.json`（权限 `0600`），填入自己的接口与配置。

- `llm.base_url`、`llm.api_key`、`llm.model`
- 可选：`search.api_key`
- 可选（Colab 云端模式）：`colab.project`、`colab.gcs_bucket`、`colab.gcs_prefix`、`colab.region`

支持环境变量覆盖：`FANSUB_PROFILE`、`FANSUB_LLM_BASE_URL`、`FANSUB_LLM_API_KEY`、`FANSUB_LLM_MODEL`、`ANYSEARCH_API_KEY`、`FANSUB_GCS_BUCKET`、`FANSUB_COLAB_PROJECT`。

### 2. 可选：编译 macOS Vision OCR 工具

```bash
mkdir -p ~/.local/bin
swiftc -O swift/vision_ocr.swift -o ~/.local/bin/vision-ocr
```

### 3. 硬件档位

`profile` 默认值为 `auto`。

- `gpu` 在检测到本机 NVIDIA CUDA GPU 时启用 `vocals_mel_band_roformer.ckpt` 与 `qwen3-1.7b-f16`。
- `colab` 在已配置 `gcloud` 与 `colab.gcs_bucket` 时将高负载卸载至 Google Colab。
- `mac` 与 `cpu` 本地降级采用 `htdemucs.yaml` 与 `qwen3-1.7b-q8_0`，同时共享同一套 Go 联网核验与高并发翻译逻辑。

### 4. 运行示例

单视频一键处理。

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

多集云端批处理（跨集复用热机并在校验后清理临时工作目录）。

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

查看活跃云端实例或清理残留实例。

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. 接入 Agent 技能

将 `skills/fansub-ass/` 复制或软链到你的 Agent 技能目录（如 `~/.agents/skills/fansub-ass/` 或 `~/.claude/skills/fansub-ass/`）。

## 许可证

MIT，见 [LICENSE](LICENSE)。
