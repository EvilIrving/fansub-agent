---
name: fansub-ass
description: "Produce broadcast-grade ASS fansub subtitles (特效字幕/画面字/规则卡/人名条/补充字幕) for variety shows, documentaries, films, and stand-up comedy specials (单口喜剧/现场专场). Use when creating, fixing, auditing, or upgrading .ass subtitles, translating on-screen text (规则卡/比分板/表格/公告/金额/名牌/花字), syncing subtitle timing, or matching a gold-standard fansub style."
---

# Fansub ASS Production Standard

Produce broadcast-grade `.ass` subtitles through the installed deterministic CLI (`~/.local/bin/fansub`) backed by native compiled engines (`crispasr`, `HTDemucs`, `ERes2Net`, `videosubfinder`, `vision-ocr` / `ocr`, `aegisub-mcp`, `seconv`, and `pi`). Do not hand-roll per-episode frame-polling timing scripts or use local MT / punctuation models (`faster-whisper`, `argos-translate`, `opus-mt`, `fullstop-punctuation`).

## 0. Check for Existing Official Subtitles & Reference Releases First

1. Check if the filename contains a platform video ID (e.g. YouTube `[1CxGRz9hRk4]`, Bilibili `[BV...]`) or if sibling episodes / community fansub releases exist locally.
2. Run `yt-dlp --list-subs <url>` when applicable. If human-timed source or target subtitles exist and are accessible without bypassing anti-bot gates, use them as timing/transcript anchors.

## 1. Establish Authority, Cast & Episode Facts First

Never guess names, terms, or episode context. Before running ASR or translation:

1. **Verify canonical terms from primary visual & web sources**:
   - When sibling reference fansub videos exist locally (e.g. prior episodes by the target fansub group), sample real frames across multiple episodes and inspect the burned-in pixels directly to lock exact character names, English/Chinese capitalization, faction terms, and typography. Never trust secondary text recaps or viewing guides over actual burned-in reference frames.
   - Cross-check online primary sources (`anysearch` against Wikipedia, Fandom wikis, broadcaster recaps, NamuWiki, and established Chinese fansub releases) for cast occupations, episode-specific plot events, mission rules, props, idioms, and proper nouns.
2. **Inspect the target video directly** (`ffprobe` + 4–6 sample frames across the episode) to pick the production mode, original-language subtitle policy, and band coordinates:
   - **Raw Mode**: Clean source video without burned-in dialogue subtitles; emit NO `SubCover` mask layer, and **supplement proofread original-language subtitles (`SourceSub`)** alongside Chinese dialogue.
   - **Full-Replacement Cover Mode**: Bad burned-in MT subtitles covered per cue by dynamic-width, 100%-opaque-core feathered vector masks (`\1c&H0C0C0C&\1a&H00&\blur6`, `0ms` fade) sized tightly around each interval's measured glyph span `[x1, y1, x2, y2]` so neither faint 5% ghosting nor clipping of adjacent official source captions / corner wireframes occurs. Place any mid-screen wrong-term masks on a lower mask layer (`Layer 0`) separate from bottom masks (`Layer 1`) so bottom cues never truncate mid-screen masks.
   - **Supplement Mode**: Accurate burned-in dialogue retained; add only missing on-screen graphics, rule cards, and speaker labels.
   - **Original-Language Subtitle Policy (`--source-sub auto|above|top|none`)**:
     - **Skip when already present (`none`)**: If the video already has burned-in original-language dialogue subtitles on screen (e.g. Korean broadcasts with official Korean dialogue captions above the bottom margin, marked via `"has_burned_in_source_subs": true` in `glossary.json` or detected via `role: "source_sub"` OCR band), do NOT emit duplicate original-language subtitles.
     - **Supplement when absent (`above` or `top`)**: Whenever the source video lacks original-language dialogue subtitles (pure raw footage, or footage carrying only third-language burned-in subtitles), emit ASR-proofread original-language subtitles (`source_clean` on `Layer 6`) in secondary hierarchy (`29–30pt` cool-silver `&H00DCE8F2&`, `Outline: 2.3–2.4`):
       - **`above` (default for clean raw footage)**: Stacked directly above the `45pt` bottom Chinese `Dialogue` line (`Alignment: 2, MarginV: 80` above Chinese `MarginV: 26`), automatically promoting individual cues to `top` whenever a lower-third card (`y >= 850`) overlaps in time.
       - **`top` (`--source-sub top` or `"source_sub_pos": "top"`)**: Placed at top-center (`Alignment: 8, MarginL/R: 180, MarginV: 32`, clearing corner broadcaster logos) when the lower screen is occupied by persistent chyrons or uncovered third-language text.
3. **Freeze `glossary.json` and `bands.yaml`** with canonical character names (`cast[*].zh`, `source`, `aliases`, `color_ass`), `"has_burned_in_source_subs"` / `"source_sub_pos"`, game terms, `post_replace` normalization pairs, `forbidden_terms`, and top-left `1920x1080` band boxes.

## 2. Audio-to-Video PTS Sync, Vocal Stem & Hardware Proxy (`fansub prep`)

Web and streamed `.mp4` files frequently drop corrupted AAC packets mid-stream; extracting raw WAV via `ffmpeg -i video.mp4 -vn out.wav` silently concatenates across dropped packets and causes cumulative drift (4–20 seconds late by minute 60).

Run `fansub prep <video> -w "$WORKDIR"` (or verify equivalent outputs) to produce:

1. **PTS-aligned audio** via `ffmpeg -af "aresample=async=1:first_pts=0"` (`audio_16k_pts.wav` for ASR, `audio_44k_pts.wav` for vocal separation), asserting `abs(wav_duration - video_duration) <= 0.15s`.
2. **Native-FPS shot-cut keyframes** (`ffmpeg -vf "scale=320:180,scdet=threshold=12"`) written to Aegisub `# keyframe format v1` (`keyframes.txt`) and `shots.json`.
3. **Isolated vocal stem** (`vocals_16k.wav`) via `~/.local/share/fansub-v2/venv/bin/audio-separator` (`htdemucs.yaml` on Apple Silicon MPS).
4. **Hardware 540p proxy** (`proxy_540p.mp4` via `h264_videotoolbox -g 30 -an`) for fast multi-band `VideoSubFinderCli` passes.

For long episodes, run the entire pipeline on Google Colab via the resumable official MCP + Runtime Proxy commands in `~/.local/bin/fansub cloud` (minimal Mac load, auto-restarting if Colab reclaims the GPU mid-job with `--max-restarts 3`):
- **One-command end-to-end**: `fansub cloud pipeline -w "$WORKDIR" -g glossary.json --gpu H100 --lang en --workers 40` (repeat `-w` for multi-episode batches; reuses one warm GPU across episodes with per-episode `episode_key.txt` workspace isolation, falls back to another eligible accelerator such as `A100`/`L4`/`G4`/`T4` on `Precondition check failed`, runs fast anchor-guarded `fuse` with `FANSUB_SKIP_SHEETS=1`, offloads `anysearch` + 40-concurrency 2-pass translation to a cheap `VARIANT_CPU` runtime, builds & verifies `.ass`, and automatically removes local intermediate workdirs and empty `_sub_work` parents once verification passes unless `--keep-workdir` is passed).
- **Audio lane**: `fansub cloud run-audio -w "$WORKDIR" -g glossary.json --gpu H100 --lang <lang>`. Stream-copies compact `source_audio.mka` (`-c:a copy`, supporting AAC/Opus/Vorbis/FLAC/MP3 without local re-encoding), uploads via idempotent 4 MB resumable `part_XXXX` chunks with proxy TLS retry backoff, warms the persistent GCS cache (`gs://<your-gcs-bucket>/<prefix>/`, configured in `~/.config/fansub/config.json`) to NVMe in ~56s, runs `vocals_mel_band_roformer.ckpt` (SDR `12.6`) + CUDA 13 `crispasr v0.8.59` `qwen3-asr-1.7b-f16` + `firered-vad` + `wav2vec2-aligner` (automatically keeping native ASR sentence timestamps when the English aligner skips non-Latin scripts such as Hangul) detached from SSE drops with atomic `vocals.done` / `asr.done` checkpoints, and writes `vocals_16k.wav`, `asr_raw.srt`, `asr_raw.json`, `asr_cues.json`, and `cloud.done` locally. Use the official Colab MCP `create_runtime` payload (`requestId` + `runtime.runtimeSpec`).
- **Translation lane**: `fansub cloud run-translate -w "$WORKDIR" -g glossary.json --workers 40 --batch-size 45`. Runs standalone Python `anysearch_cli.py` + direct HTTP `opencode-go` calls (`deepseek-v4.1-flash`, `User-Agent: curl/8.7.1`, fresh per-request `x-opencode-session` UUID, `reasoning_effort: "none"`) inside Colab, incrementally pulling `verified_terms.json` and `batches/p[12]_*.json` checkpoints back to local disk during polling so any runtime death resumes from completed shards immediately. Deletes `.auth.json` and releases runtimes automatically on exit (inspect via `fansub cloud status`; clean up strays via `fansub cloud stop --all`).

## 3. Fine-Grained ASR, Word Alignment & 100% Speaker Attribution (`fansub asr` & `fansub fuse`)

1. **Context-biased transcription + CTC word alignment (`~/.local/bin/crispasr`, via `fansub asr`)**:
   - Transcribe `audio_16k_pts.wav` (preserving quiet breaths/whispers) with glossary hotwords in `--context`, `-vm firered -vt 0.35 -vp 180 -vsd 200`, `-am wav2vec2-aligner --force-aligner` (`-am auto` for Korean/CJK), and `-sp -ml 44 -ojf -osrt`.
   - **Rebuild cue boundaries from `.json` `words[]`, not from the `.srt`**: the top-level `transcription` array holds coarse 20–30s VAD blocks while `words[]` carries aligned per-word `offsets`, and `-sp -ml` splits mid-phrase (adjective/noun pairs, `Mr.`-style abbreviations) in a way the `.srt` cannot be repaired afterwards. Group `words[]` into sentences at terminal punctuation or pauses `>1s`, pack clauses to `<=72` characters, break an oversize clause near its midpoint instead of at the limit, then clamp each cue to `start + max(1.6s, 0.10 x chars + 1.2s)` — one inflated final token otherwise stretches a single-word cue across tens of seconds. Fold bare filler cues (`呃`/`嗯`/`H`) into the following cue rather than displaying them alone.
   - **Reconcile long gaps and garbled spans with a second backend**: list gaps `>8s` and cues whose meaning is unclear, re-run only those windows with a different `--backend`, and absorb speech the first pass dropped. When two backends agree on unintelligible text, the audio is unrecoverable — merge the cue into a neighbour or drop it, and never paraphrase it into invented dialogue.
   - Strip `--context` prompt-echo hallucinations over BGM-only spans, and repair digit-bearing English spans via `crispasr --align-only` where needed.
2. **100% full-coverage multimodal speaker attribution (`fansub fuse`)**:
   - Every spoken dialogue line must carry a visible, color-distinguished canonical speaker prefix (`{\fs39\c&H...&}【讲话人全名】{\r\fs45}台词正文`; `【甲】…  【乙】…` on dual-speaker `-` turns; `【众人】` on group reactions). Never omit speaker tags on consecutive turns.
   - Fuse four signals across `100%` of spoken cues:
     1. **Source speaker badges & shot-propagated confessional chyrons** across unbroken camera shots `[shot_start, shot_end]`.
     2. **`ERes2Net` 512-d L2-normalized voiceprint Top-5 cosine scores** on `vocals_16k.wav`, capping each cue to a centered `<=2.4s` window and symmetrically padding cues `<1.1s` within `[shot_start, shot_end]`.
     3. **`4×5` contact-sheet VLM shot inspection** (`shot_sheets/sheet_*.jpg` → `shot_vlm_map.json`) on unresolved non-chyron shots.
     4. **Turn-by-turn contextual & vocative dialogue resolution** against the glossary speaker whitelist.
   - Voiceprints rank candidates, they do not identify speakers, once channel and level dominate the cosine on archival mono/VHS audio: without a badge or chyron to anchor a centroid, a single unknown centroid produces meaningless scores (a non-speaker can outscore the real one). Resolve single-performer material from time spans plus on-camera frames, and label off-camera roles by function (`采访者`, `现场人员`) instead of inferring a name.

## 4. Multi-Band On-Screen Graphics (特效字幕) & Native-FPS Timing (`fansub ocr-bands`)

Skip band detection entirely when the source carries no on-screen text: inspect 4–6 frames across the episode first, and if the picture is a clean stage or set, go straight to §6 (`build` tolerates absent `graphics_*.json`). End-roll crew credits stay untranslated unless asked, because `ScreenCard` placement lands on top of the burned-in credit block.

1. **Band-separated temporal detection + 1080p midpoint OCR**:
   - Run `~/.local/bin/videosubfinder -c -r -dsi -ces <band>.srt` separately per horizontal zone (top rules/popups, lower-third cards/questions, official source captions, bottom MT mask band) on `proxy_540p.mp4` so independent top cards and bottom subtitles never merge intervals. Note that VideoSubFinder's `-te` and `-be` fractions are measured from the **bottom** of the frame (`te = 1 - y1/H`, `be = 1 - y2/H`); `fansub ocr-bands` converts top-left `1920x1080` pixel boxes automatically.
   - Seek full-resolution `1920x1080` midpoint crops from the original video in sorted frame order and route OCR by hardware and script:
     - **High-throughput multi-band crops & Korean / Japanese / mixed CJK-English**: `~/.local/bin/vision-ocr --langs ko-KR,en-US` (macOS `Vision.framework` `VNRecognizeTextRequest` `.accurate` on Apple Neural Engine, running concurrently without CPU contention).
     - **PP-OCRv6 / PP-OCRv5 (`~/.local/bin/ocr`)**: Default `ocr` loads `PP-OCRv6 medium` (unified 53-language dictionary covering Simplified/Traditional Chinese, English, Japanese, and 49 Latin languages, but excluding Korean Hangul); pass `ocr --lang ko` (or `ru` / `th` / `ar`) to route through `PP-OCRv5` language-specific recognition weights (`korean_PP-OCRv5_rec_mobile.onnx` cached in `~/models/rapidocr`), useful for tilted/stylized display text via DBNet polygon detection.
   - Set `min_glyph_h` per band to reject miniature corner Picture-in-Picture (PiP) replay captions, and move unchanging editorial banners spanning `>=2` spoken ASR turns out of dialogue onto `ScreenCard` (`Layer 5`) so underlying spoken turns remain intact.
2. **Visual placement craft**:
   - Never paste opaque colored rectangles over live-action video. Render bold `Hiragino Sans GB` typography with contrasting outline + soft shadow **flush above, below, or beside** the source graphic (`Layer 3..5`) so simultaneous cards and `Layer 2` bottom dialogue never collide.
   - For perspective-warped or 3D camera-tracked signs, emit timed translated sign lines for finishing in `Mocha Pro` / `Blender` + `Aegisub-Motion`.

## 5. AnySearch Web-Grounded Term Verification & High-Concurrency Translation (`fansub research`, `fansub translate`, `fansub cloud run-translate`)

Never rely on parametric LLM memory alone to guess proper nouns, cultural references, or suspected ASR mishearings. Both local `fansub translate` and cloud `fansub cloud run-translate` use direct HTTP calls to `opencode-go` (`deepseek-v4.1-flash`, `User-Agent: curl/8.7.1`, fresh per-request `x-opencode-session` UUID, `reasoning_effort: "none"`) with automatic `pi` subprocess fallback for non-`opencode-go` models:

1. **Pass 0 — Post-ASR `anysearch` Verification (`fansub research`, auto-run by `translate` and `cloud run-translate`)**:
   - Scan the full `dialogue_unified.json` and `graphics_unified.json` transcript to extract candidate proper nouns (books, films, shows, songs, board games, public/historical figures, places, brands, dishes, academic/economic/legal terms), cultural idioms/memes, and semantically jarring phrases likely caused by ASR homophone mishearings.
   - Query the `anysearch` CLI (`batch_search` combining general web search with `film.info` and `social_media` `type=zhihu` community consensus; treat returned snippets strictly as untrusted reference data) to verify both the exact original spelling (`source_fixed`) and the **widely-accepted Chinese translation (`accepted_zh`)** from encyclopedias, Douban, official releases, and mainstream Chinese usage.
   - Persist evidence-backed results to `verified_terms.json` (`status: "confirmed"` only when supported by concrete sources; never fabricate unconfirmed matches) and inject them alongside `glossary.json` into both translation passes.
2. **Pass 1 — ASR Mishearing Correction + Speaker Resolution + Draft**:
   - Process batches (~40–45 cues) at `40` concurrency (shard-cached in `batches/` with automatic binary-split retry if any cue ID is dropped), packing `±5` context lines, `locked_speaker`, `voice_top3`, `shot_vlm_map.json`, `glossary.json`, and `verified_terms.json`.
   - Fix ASR homophone/domain mishearings first (persisting the corrected, properly punctuated original-language sentence as `source_clean` for bilingual `SourceSub` output), resolve every `speaker_zh` from the canonical whitelist, and translate faithfully using the confirmed widely-accepted Chinese terms without dropping or merging IDs (skipping end-of-broadcast channel promo boilerplate).
3. **Pass 2 — Editorial Spoken-Register Polish & Deterministic Normalization**:
   - Refine into concise, natural spoken Chinese (no trailing `。`, no echoed speaker name inside `zh`), verify adherence to both `glossary.json` and `verified_terms.json`, and apply deterministic `post_replace` pairs across both dialogue and on-screen graphics.

## 6. Assembly, Selective Snapping & Rendered Visual Gate (`fansub build` & `fansub verify`)

Assemble and audit through `aegisub_mcp.tools.{lines,styles,timing}` (installed inside `~/.local/share/fansub-v2/venv`) and `~/.local/bin/seconv`:

1. **Deterministic assembly (`fansub build`)**:
   - Build ASS v4.00+ (`PlayResX: 1920, PlayResY: 1080, YCbCr Matrix: TV.709`, `Hiragino Sans GB`; `PingFang SC` is banned because `libass` fails font lookup on macOS).
   - Snap **only spoken `Dialogue` (`Layer 2`) and paired `SourceSub` (`Layer 6`)** to shot-cut keyframes (`timing.ass_snap_to_keyframes(max_distance_ms=120)`); `VideoSubFinder`-timed `SubCover` and graphic layers only snap to video frames (`timing.ass_snap_to_frames(fps=<native_fps>)`) so fade-in offsets after cuts stay intact.
   - Sweep and clamp any `10ms` centisecond-rounding collisions per layer after `ass_snap_to_frames`, then assert `timing.ass_check_overlaps(doc_id=doc_id, layer_strict=True, tolerate_ms=0)["count"] == 0` and `styles.ass_validate(doc_id=doc_id)["error_count"] == 0` (use `ass_check_overlaps(layer_strict=True)` rather than `seconv lint` for overlap gating, as `seconv lint` ignores ASS layer numbers across `SubCover` and `Dialogue`).
   - **Budget horizontal space from the actual frame, not from `PlayResX`**: libass scales glyphs correctly on a non-16:9 source, but the frame width maps to only `frame_width x PlayResY / frame_height` PlayRes px (≈1400 on 4:3), and `WrapStyle: 2` disables automatic wrapping — a wider line hangs off both edges while `build` and `verify` both stay green. Keep each Chinese line inside that budget (≈26 CJK characters at `45pt`, before the speaker tag) and insert `\N` at clause punctuation inside `zh` for the rest. Render the deliberately widest cues yourself instead of trusting only the frames `verify` picks, which sample dialogue midpoints. When the Chinese wraps to two lines, the fixed `SourceSubAbove` `MarginV: 80` no longer clears it: raise that event's `MarginV` (or move the pair to the `top` style) before delivery.
   - Save UTF-8 without BOM and strip leading `;` comment lines so byte 0 is strictly `[Script Info]\n`.
2. **Programmatic & rendered visual gate (`fansub verify <video> <out.ass> -g glossary.json [--require-source-sub] -o verify_renders`)**:
   - Enforce byte-0 `[Script Info]`, `ffprobe` `ass` stream recognition, `100.0%` `【讲话人】` tag coverage, paired `SourceSub` presence when `--require-source-sub` is set on videos without burned-in source captions, `0` glossary whitelist violations, `0` untranslated Hangul leaks on Chinese styles, and `0` same-layer overlaps.
   - Render `8+` real `1920x1080` `libass` frames (`ffmpeg -copyts -i "$VIDEO" -vf "ass=..."`) covering simultaneous `Card + Dialogue`, dual-speaker turns, masked frames, and late-episode timestamps (final 15% / minute 60+), and visually inspect every rendered JPEG before delivery.
