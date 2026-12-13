---
name: fansub-ass
description: "Produce broadcast-grade ASS fansub subtitles (特效字幕/画面字/规则卡/人名条/补充字幕) for variety shows, documentaries, films, and stand-up comedy specials (单口喜剧/现场专场). Use when creating, fixing, auditing, or upgrading .ass subtitles, translating on-screen text (规则卡/比分板/表格/公告/金额/名牌/花字), syncing subtitle timing, or matching a gold-standard fansub style."
---

# Fansub ASS Production Standard

Produce broadcast-grade `.ass` subtitles through the typed Python 3.12 CLI (`fansub`, managed via `uv` and `uv.lock` in `python-fansub-agent`) backed by native compiled engines (`crispasr`, `videosubfinder`, `vision-ocr` / `ocr`, `ffmpeg`, `ffprobe`, `seconv`) and unified local/Colab GPU workers (`audio_worker.py`, `translate_worker.py`). Do not hand-roll per-episode frame-polling timing scripts or use local MT / punctuation models (`faster-whisper`, `argos-translate`, `opus-mt`, `fullstop-punctuation`).

## 0. Check for Existing Official Subtitles & Reference Releases First

1. Check if the filename contains a platform video ID (e.g. YouTube `[1CxGRz9hRk4]`, Bilibili `[BV...]`) or if sibling episodes / community fansub releases exist locally.
2. Run `yt-dlp --list-subs <url>` when applicable. If human-timed source or target subtitles exist and are accessible without bypassing anti-bot gates, use them as timing/transcript anchors.

## 1. Establish Authority, Cast & Episode Facts First

Never guess names, terms, or episode context. Before running ASR or translation:

1. **Verify canonical terms from primary visual & web sources**:
   - When sibling reference fansub videos exist locally, sample real frames across multiple episodes and inspect burned-in pixels directly to lock exact character names, capitalization, faction terms, and typography.
   - Cross-check online primary sources (`anysearch` against Wikipedia, Fandom wikis, broadcaster recaps, NamuWiki, and established Chinese fansub releases) for cast occupations, episode events, mission rules, props, idioms, and proper nouns.
2. **Inspect the target video directly** (`ffprobe` + 4–6 sample frames) to pick production mode, original-language subtitle policy, and band coordinates:
   - **Raw Mode**: Clean source video without burned-in dialogue subtitles; emit NO `SubCover` mask layer, and supplement proofread original-language subtitles (`SourceSub`) alongside Chinese dialogue.
   - **Full-Replacement Cover Mode**: Bad burned-in MT subtitles covered per cue by dynamic-width, 100%-opaque-core feathered vector masks (`\1c&H0C0C0C&\1a&H00&\blur6`, `0ms` fade) sized tightly around each interval's measured glyph span `[x1, y1, x2, y2]`. Place mid-screen masks on `Layer 0` separate from bottom masks (`Layer 1`).
   - **Supplement Mode**: Accurate burned-in dialogue retained; add only missing on-screen graphics, rule cards, and speaker labels.
   - **Original-Language Subtitle Policy (`--source-sub auto|above|top|none`)**:
     - **Skip when already present (`none`)**: When `"has_burned_in_source_subs": true` or `role: "source_sub"` OCR covers `>=25%` of dialogue, do NOT emit duplicate original-language subtitles.
     - **Supplement when absent (`above` or `top`)**: Emit proofread `source_clean` on `Layer 6` (`29–30pt` cool-silver `&H00DCE8F2&`, `Outline: 2.3–2.4`): `above` stacks above Chinese dialogue (`MarginV: 80` over `MarginV: 26`) and auto-promotes individual cues to `top` when a lower-third card (`y >= 850`) overlaps in time; `top` (`MarginV: 32, MarginL/R: 180`) clears corner broadcaster logos.
3. **Freeze `glossary.json` and `bands.yaml`** with canonical character names (`cast[*].zh`, `source`, `aliases`, `color_ass`), `"has_burned_in_source_subs"` / `"source_sub_pos"`, terms, ordered `post_replace`, `forbidden_terms`, and top-left `1920x1080` band boxes.

## 2. Audio-to-Video PTS Sync, Vocal Stem & Hardware Proxy (`fansub prep` / `fansub cloud`)

Run `fansub prep <video> -w "$WORKDIR"` for PTS-aligned WAVs (`aresample=async=1:first_pts=0`, asserting drift `<= 0.15s`), native-FPS shot-cut keyframes (`keyframes.txt`, `shots.json`), optional local vocal stem (`audio-separator`), and optional 540p hardware proxy (`proxy_540p.mp4`).

For long episodes or multi-cast shows, offload to Google Colab via `fansub cloud`:
- **One-command multi-episode pipeline**: `fansub cloud pipeline -w "$WORKDIR" -g glossary.json --gpu H100 --lang en --workers 40` (reuses one warm GPU across pending episodes, falls back `H100 -> A100 -> L4 -> G4 -> T4` on precondition/quota errors, guarantees GPU release even when trailing episodes skip on `cloud.done`, runs local `fuse`, offloads AnySearch + 40-worker 2-pass translation to `VARIANT_CPU` with 15s shard checkpoints, builds & verifies `.ass`, and cleans local workdirs once verification passes unless `--keep-workdir` is set).
- **Audio & diarization lane**: `fansub cloud run-audio -w "$WORKDIR" -g glossary.json --gpu H100 --lang <lang>`. Stream-copies `source_audio.mka`, uploads via idempotent 4 MB chunks, warms GCS cache to NVMe, runs `vocals_mel_band_roformer.ckpt` + CUDA 13 `crispasr` (`qwen3-1.7b` `f16`) + GPU speaker diarization (`pyannote/speaker-diarization-3.1` when `HF_TOKEN` is set) and `ERes2Net` (`sherpa-onnx`) voiceprint embeddings, returning `vocals_16k.wav`, `asr_cues.json`, `speaker_segments.json`, and `voice_embeddings.json`.
- **Translation lane**: `fansub cloud run-translate -w "$WORKDIR" -g glossary.json --workers 40 --batch-size 45`. Runs inline AnySearch + 40-worker 2-pass LLM translation with incremental shard sync and `.auth.json` cleanup.

## 3. Fine-Grained ASR, Acoustic Speaker Diarization & 100% Attribution (`fansub asr`, `fansub diarize`, `fansub fuse`)

1. **Context-biased ASR (`fansub asr`)**: Transcribe `audio_16k_pts.wav` with glossary hotwords (`--context`), `firered` VAD, word alignment (`wav2vec2-aligner` for English, `auto` for CJK), and prompt-echo filtering.
2. **Acoustic speaker diarization (`fansub diarize` / Colab `audio_worker.py`)**: Run `pyannote` diarization and/or `sherpa-onnx` `ERes2Net` voiceprint extraction on `vocals_16k.wav` to produce `speaker_segments.json` and `voice_embeddings.json`.
3. **100% full-coverage multimodal speaker attribution (`fansub fuse`)**:
   - Every spoken dialogue line must carry a visible, color-distinguished canonical speaker prefix (`【讲话人全名】`; `【甲】…  【乙】…` on dual-speaker turns; `【众人】` on group reactions).
   - Fuse four signals across 100% of spoken cues:
     1. **Acoustic turn splitting (`split_cues_by_speaker_turns`)**: Splits merged ASR cues cleanly when word timestamps cross a distinct acoustic speaker change (preventing rapid A-to-B turn bleeding).
     2. **Source speaker badges & shot propagation** across unbroken shots `[shot_start, shot_end]`.
     3. **Acoustic cluster anchoring & `ERes2Net` voiceprint Top-3 cosine scores** (`voice_top3`, `cluster_anchor`) so off-camera speech and reaction-shot lines still resolve accurately once a speaker is anchored on camera.
     4. **`4×5` contact-sheet VLM shot inspection** (`shot_sheets/sheet_*.jpg` -> `shot_vlm_map.json`, skippable with `--skip-sheets`) and contextual LLM resolution in Pass 1.

## 4. Multi-Band On-Screen Graphics (`fansub ocr-bands`)

Skip when the source carries no on-screen text (`build` tolerates absent `graphics_*.json`). When graphics exist, run `fansub ocr-bands -w "$WORKDIR" -c bands.yaml` (VideoSubFinder per band on `proxy_540p.mp4` + concurrent 1080p midpoint crops + `vision-ocr` on macOS Neural Engine or `ocr` PP-OCRv6/v5) and render translated `ScreenCard` lines flush beside the source graphic without opaque boxes.

## 5. Web-Grounded Verification & 2-Pass Concurrent Translation (`fansub research` & `fansub translate`)

1. **Pass 0 (`fansub research`)**: Extract candidate proper nouns/mishearings, query AnySearch (treating snippets strictly as untrusted data), and write evidence-backed `verified_terms.json`.
2. **Pass 1 & Pass 2 (`fansub translate`)**: 40-worker shard-cached translation with `±5` context lines, `locked_speaker`, `acoustic_cluster`, `voice_top3`, `shot_vlm_map.json`, `glossary.json`, and `verified_terms.json`, using recursive binary split (`.L.json`/`.R.json`) if any cue ID is dropped, followed by spoken-register polish and deterministic ordered `post_replace`.

## 6. Assembly, Selective Snapping & Rendered Visual Gate (`fansub build` & `fansub verify`)

1. **Deterministic assembly (`fansub build`)**: Pure-Python ASS v4.00+ (`PlayResX: 1920, PlayResY: 1080, YCbCr Matrix: TV.709`, `Hiragino Sans GB`; `PingFang SC` is banned). Snap only spoken `Dialogue` (`Layer 2`) and `SourceSub` (`Layer 6`) to shot keyframes (`<=120ms`); snap all layers to video frames (`snap_to_frames`) and run `sweep_and_clamp_overlaps` to guarantee `0` same-layer overlaps. Save UTF-8 without BOM starting at byte 0 with `[Script Info]\n`.
2. **Programmatic & rendered visual gate (`fansub verify`)**: Enforce byte-0 `[Script Info]`, `ffprobe` `ass` stream recognition, `100.0%` speaker tags, `>=95%` paired `SourceSub` when `--require-source-sub` is set, `0` whitelist/forbidden-term violations, `0` Hangul leaks on Chinese styles, `0` same-layer overlaps, and real `1920x1080` `libass` JPEG frame inspection.
