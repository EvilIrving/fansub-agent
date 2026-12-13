# fansub-agent

[English](README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md)

放送品質の `.ass` 字幕を制作する Agent ワークフローと、ゼロ CGO 静的 Go CLI ツールの統合リポジトリです。

1. **Agent ワークフロー（`skills/fansub-ass/SKILL.md`）**。Claude Code、Codex、Antigravity、Cursor などの AI エージェントが読み込み、実フレーム確認、モード判定（`raw`、`cover`、`supplement`）、一次情報による固有名詞検証、CLI 実行、描画チェック、中間ファイル削除を一貫して行います。
2. **単一静的 Go バイナリ（`cmd/fansub`、`internal/`）**。ローカル実行に Python ランタイムは不要です。ローカル NVIDIA CUDA、Google Colab GPU、Apple Silicon Mac、CPU プロファイルを自動選択し、`go:embed` で Colab 用ワーカーを内包しつつ、Web 検証、並列翻訳、ASS v4.00+ 生成、`libass` 検査を純粋な Go で実行します。

## リポジトリ構成

```text
fansub-agent/
├── cmd/
│   └── fansub/
│       └── main.go               # CLI エントリポイント（`fansub`）
├── internal/
│   ├── ass/                      # 純粋 Go の ASS 解析、構築、重複解消、検証、5x7 ラベル描画
│   ├── colab/
│   │   ├── cloud.go              # 再開可能な GPU 音声 + CPU 翻訳オーケストレーション
│   │   ├── gcs.go                # GCS キャッシュ同期クライアント
│   │   ├── mcp.go                # 公式 Colab MCP・プロキシ再試行クライアント
│   │   └── workers/              # バイナリ同梱の Colab リモートワーカー
│   ├── config/                   # 設定読み込み、秘匿情報マスク、ハードウェア判定
│   ├── domain/                   # 共有データ型と確定順の正規化処理
│   ├── llm/                      # OpenAI 互換 HTTP クライアントと AnySearch クライアント
│   ├── media/                    # ffprobe、PTS 同期音声、CrispASR、帯別 OCR、4x5 接触シート
│   ├── pipeline/                 # Web 用語検証と 2 パス分割キャッシュ翻訳
│   └── runner/                   # `doctor` および一括 `run`
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent ワークフローと品質基準
├── swift/
│   └── vision_ocr.swift          # オプションの macOS Apple Vision OCR ソース
├── go.mod
├── go.sum
├── LICENSE
└── README.ja.md
```

## アーキテクチャ

`fansub cloud pipeline` は重い処理をローカル環境から切り離し、2 本のレーンで実行します。

- **GPU 音声レーン（`H100`、`A100`、`L4`、`G4`、`T4`）**
  - `source_audio.mka` へ無変換ストリームコピー（Opus、AAC、Vorbis、FLAC、MP3 対応）します。
  - 冪等な 4 MB チャンクアップロードとプロキシ TLS 再試行バックオフを備えます。
  - 永続 GCS キャッシュを 1 度 NVMe に展開して複数話で再利用し、`episode_key.txt` で話数ごとに状態を分離します。
  - `vocals_mel_band_roformer.ckpt` と CUDA 13 `crispasr`（`qwen3-1.7b-f16`）をバックグラウンド実行し、`vocals.done` と `asr.done` で自動復旧します。
- **CPU / API 翻訳レーン（`VARIANT_CPU`）**
  - リモートで AnySearch 検証と 40 並列 2 パス翻訳（`reasoning_effort: "none"`、リクエスト単位セッションヘッダー）を実行し、欠落時は自動二分分割で再試行します。
  - 実行中に `verified_terms.json` と `batches/p[12]_*.json` を順次ローカルへ回収し、終了時に `.auth.json` 削除とランタイム解放を行います。
- **出力とローカル自動掃除**
  - 原語字幕が焼き込まれていない映像では校正済み原語字幕（`SourceSubAbove`、`SourceSubTop`、`Layer 6`）を補完し、既にある映像では重複生成をスキップします（`--source-sub auto|above|top|none`）。
  - 元動画と同じフォルダに `.ass` を生成・検証（話者タグ 100%、同一レイヤー重複 0、ハングル残留 0、`libass` 描画検査）します。
  - 検証通過後に一時作業フォルダと空の `_sub_work` を自動削除します（保持したい場合のみ `--keep-workdir` を指定）。

## クイックスタート

### 1. ビルドと初期設定

Go 1.26 以上と外部メディアコマンド（`ffmpeg`、`ffprobe`、および必要に応じて `crispasr`、`videosubfinder`、`vision-ocr`、`ocr`、`seconv`、`gcloud`）が必要です。

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
CGO_ENABLED=0 go build -ldflags="-s -w" -o ~/.local/bin/fansub ./cmd/fansub
fansub config init
fansub doctor
```

`~/.config/fansub/config.json`（権限 `0600`）を編集してエンドポイントとキーを設定します。

- `llm.base_url`、`llm.api_key`、`llm.model`
- オプション：`search.api_key`
- オプション（Colab モード）：`colab.project`、`colab.gcs_bucket`、`colab.gcs_prefix`、`colab.region`

環境変数による上書きに対応します：`FANSUB_PROFILE`、`FANSUB_LLM_BASE_URL`、`FANSUB_LLM_API_KEY`、`FANSUB_LLM_MODEL`、`ANYSEARCH_API_KEY`、`FANSUB_GCS_BUCKET`、`FANSUB_COLAB_PROJECT`。

### 2. オプション：macOS Vision OCR のビルド

```bash
mkdir -p ~/.local/bin
swiftc -O swift/vision_ocr.swift -o ~/.local/bin/vision-ocr
```

### 3. ハードウェアプロファイル

`profile` の既定値は `auto` です。

- `gpu` はローカル NVIDIA CUDA GPU（`vocals_mel_band_roformer.ckpt` と `qwen3-1.7b-f16`）を使用します。
- `colab` は `gcloud` と `colab.gcs_bucket` 設定時に Google Colab へ処理をオフロードします。
- `mac` と `cpu` はローカルの `htdemucs.yaml` と `qwen3-1.7b-q8_0` へフォールバックし、Web 検証と並列翻訳エンジンは共通です。

### 4. 実行例

単一動画の一括実行です。

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

複数話のクラウド処理です（同一 GPU を再利用し、検証後に一時フォルダを自動削除します）。

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

ランタイム状態の確認と一括停止です。

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. Agent スキル導入

`skills/fansub-ass/` を `~/.agents/skills/fansub-ass/` または `~/.claude/skills/fansub-ass/` にコピーまたはリンクします。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。
