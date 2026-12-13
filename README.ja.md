# fansub-agent

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語 | [한국어](README.ko.md)

放送品質の `.ass` 字幕を制作するための **Agent Skill**（`skills/fansub-ass/SKILL.md`）と **型付き Python 3.12 パッケージ**（`fansub`、`uv` + `uv.lock` 管理）を組み合わせたオープンソースプロジェクトです。ローカル NVIDIA CUDA、Apple Silicon Mac、CPU、Docker、Google Colab GPU/CPU オフロードに対応しています。

## アーキテクチャ

- `domain/`：Pydantic v2 スキーマ、型付き例外、原子的ファイル書き込み、順序保持 `post_replace`。
- `config/`：階層設定（`Default < fansub-cloud.json < config.json < 環境変数`）とハードウェア自動判定。
- `engines/`：`ffmpeg` PTS 同期、`crispasr`、マルチバンド OCR、音響話者分離（`pyannote`）と `ERes2Net` 声紋ランキング（`sherpa-onnx`）、OpenAI 互換 LLM、AnySearch クライアント。
- `ass/`：純粋 Python ASS v4.00+ エンジン、`SourceSub`（`auto|above|top|none`）の自動配置とカード回避、`libass` レンダリング検証。
- `pipeline/` & `colab/`：40 並列 2 パス翻訳（二分分割リトライ付き）および Google Colab MCP / Runtime Proxy による中断再開パイプライン。

## クイックスタート

Python 3.11–3.13、`uv`、`ffmpeg`/`ffprobe` が必要です。

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
uv tool install --editable .
fansub config init
fansub doctor
```

ローカル AI 機能はオプションで追加できます：`uv sync --extra voiceprint`、`--extra audio`、`--extra diarize`、`--extra ocr`。

## 開発チェック

```bash
uv sync
uv run ruff check src tests
uv run pyright
uv run pytest -v
```

## ライセンス

MIT（[LICENSE](LICENSE)）。
