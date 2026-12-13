# fansub-agent

[English](README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md)

放送品質の `.ass` 字幕制作に向けた、**完全な Agent ワークフロー + 決定論的プロダクションパイプライン** です。

単なる Whisper ラッパーとは異なり、`fansub-agent` は次の 2 層を 1 つのリポジトリで提供します。

1. **Agent ワークフロー（`skills/fansub-ass/SKILL.md`）**：Claude Code、Codex、Antigravity、Cursor などの AI エージェントが読み込み、実フレーム確認、モード判定（`raw` / `cover` / `supplement`）、一次情報に基づく用語・人名検証、CLI 実行、レンダリングフレーム検査、後片付けまでを一貫して実行します。
2. **決定論的実行エンジン（`src/fansub_cli/`）**：ローカル NVIDIA CUDA GPU、Google Colab GPU、Apple Silicon Mac、CPU 環境を自動判定し、各工程にアトミックなチェックポイントと再開機能を備えた可搬 Python CLI（`fansub`）です。

## リポジトリ構成

```text
fansub-agent/
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent ワークフローと品質ゲート規約
├── src/
│   └── fansub_cli/
│       ├── cli.py                # 統合 CLI エントリポイント（`fansub`）
│       ├── runner.py             # `doctor` および一括 `run`
│       ├── config.py             # 可搬設定とハードウェア判定
│       ├── config.example.json   # 設定テンプレート
│       ├── colab_mcp.py          # 公式 Colab MCP・プロキシ再試行クライアント
│       ├── cloud.py              # 再開可能な GPU 音声 + CPU 翻訳オーケストレーター
│       ├── cloud_worker.py       # バックグラウンド CUDA RoFormer + CrispASR ワーカー
│       ├── cloud_translate_worker.py # バックグラウンド AnySearch + 高並列翻訳ワーカー
│       ├── prep.py               # PTS 同期音声、カット点、ボーカル分離、プロキシ生成
│       ├── asr.py                # ローカル CrispASR ラッパーと語境界再分割
│       ├── ocr_bands.py          # 帯別 VideoSubFinder + OCR
│       ├── fuse.py               # 話者帰属の統合
│       ├── research.py           # 固有名詞・定番訳語の Web 検証
│       ├── llm_client.py         # 汎用 OpenAI 互換 HTTP クライアント
│       ├── translate.py          # 2 パス・シャードキャッシュ翻訳
│       ├── build.py              # 同一レイヤー重複ゼロの ASS v4.00+ 組み立て
│       ├── verify.py             # 厳格ゲート検証 + libass フレーム描画
│       └── vendor/
│           └── anysearch_cli.py  # 同梱スタンドアロン Web 検索クライアント
├── swift/
│   └── vision_ocr.swift          # オプションの macOS Apple Vision OCR ソース
├── pyproject.toml
├── LICENSE
└── README.ja.md
```

## アーキテクチャ：2 レーン分離クラウド実行

`fansub cloud pipeline` 利用時は、重い処理をすべてリモート側で実行します。

- **GPU 音声レーン（`H100` / `A100` / `L4` / `G4` / `T4`）**
  - `source_audio.mka` へ無変換ストリームコピー（Opus / AAC / Vorbis / FLAC / MP3 対応）し、ローカルでの再エンコードを回避します。
  - 冪等な 4 MB チャンクアップロードとプロキシ TLS 再試行バックオフに対応します。
  - 永続 GCS キャッシュ（`gs://<your-gcs-bucket>/<prefix>/`）を NVMe に 1 度展開して複数話で再利用し、`episode_key.txt` で話数ごとに状態を分離します。
  - SSE 切断から独立して `vocals_mel_band_roformer.ckpt` と CUDA 13 `crispasr`（`qwen3-1.7b-f16`）+ `firered-vad` + `wav2vec2-aligner` を実行し、`vocals.done` / `asr.done` チェックポイントによる自動復旧を行います。
- **CPU / API 翻訳レーン（`VARIANT_CPU`）**
  - 同梱 `vendor/anysearch_cli.py` で固有名詞と定番訳を検証します。
  - 任意の OpenAI 互換エンドポイントへ 40 並列の 2 パス翻訳を実行します（`reasoning_effort: "none"`、リクエスト単位セッションヘッダー）。
  - シャードチェックポイント（`verified_terms.json`、`batches/p[12]_*.json`）を順次回収し、終了時に `.auth.json` 削除とランタイム解放を自動実行します。
- **出力とローカル自動掃除**
  - 焼き込み原語字幕がない映像では校正済み原語字幕（`SourceSubAbove` / `SourceSubTop`、`Layer 6`）を自動補完し、既にある映像では重複生成をスキップします（`--source-sub auto|above|top|none`）。
  - 元動画と同じフォルダに `.ass` を出力・検証（話者タグ 100%、同一レイヤー重複 0、中国語スタイルのハングル残留 0、`libass` 描画検査）します。
  - 検証通過後にローカルの一時作業ディレクトリと空の `_sub_work` フォルダを自動削除します（中間ファイルが必要な場合のみ `--keep-workdir` を指定）。

## クイックスタート

### 1. インストールと設定

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
pip install -e .
fansub config init
fansub doctor
```

`~/.config/fansub/config.json`（権限 `0600`）を編集して、ご自身のエンドポイントとキーを設定してください。

- `llm.base_url`、`llm.api_key`、`llm.model`
- オプション：`search.api_key`
- オプション（Colab 利用時）：`colab.project`、`colab.gcs_bucket`、`colab.gcs_prefix`、`colab.region`

環境変数でも上書き可能です：`FANSUB_PROFILE`、`FANSUB_LLM_BASE_URL`、`FANSUB_LLM_API_KEY`、`FANSUB_LLM_MODEL`、`ANYSEARCH_API_KEY`、`FANSUB_GCS_BUCKET`、`GOOGLE_CLOUD_PROJECT`。

### 2. オプション：macOS Vision OCR のビルド

```bash
mkdir -p bin
swiftc -O swift/vision_ocr.swift -o bin/vision-ocr
```

### 3. ハードウェアプロファイル

`profile` の既定値は `auto` です。

- `gpu`：ローカル NVIDIA CUDA GPU（`vocals_mel_band_roformer.ckpt` + `qwen3-1.7b-f16`）。
- `colab`：`gcloud` と `colab.gcs_bucket` 設定時に Google Colab GPU へオフロード。
- `mac` / `cpu`：ローカルフォールバック（`htdemucs.yaml` + `qwen3-1.7b-q8_0`）。Web 検証と高並列翻訳は共通です。

### 4. 実行例

単一動画（自動プロファイル）：

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

複数話のクラウド一括処理（同一 GPU 再利用・検証後に一時フォルダ自動削除）：

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

ランタイム状態の確認と一括停止：

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. Agent スキルとして導入

`skills/fansub-ass/` をエージェントのスキルディレクトリ（例：`~/.agents/skills/fansub-ass/`、`~/.claude/skills/fansub-ass/`）へコピーまたはシンボリックリンクして利用します。

## ライセンス

MIT — [LICENSE](LICENSE) を参照してください。
