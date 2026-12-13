# fansub-agent

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어**

방송급 `.ass` 자막 제작을 위한 **완전한 Agent 워크플로우 + 결정론적 프로덕션 파이프라인**입니다.

단순한 Whisper 래퍼 스크립트와 달리 `fansub-agent`는 두 계층을 하나의 저장소로 함께 제공합니다.

1. **Agent 워크플로우(`skills/fansub-ass/SKILL.md`)**: Claude Code, Codex, Antigravity, Cursor 등 AI 에이전트가 실제 영상 프레임을 확인하고, 모드(`raw` / `cover` / `supplement`)를 선택하며, 1차 출처 기반 고유명사 검증, CLI 실행, 렌더링 프레임 검수 및 정리까지 수행할 수 있도록 안내합니다.
2. **결정론적 실행 엔진(`src/fansub_cli/`)**: 로컬 NVIDIA CUDA GPU, Google Colab GPU, Apple Silicon Mac, CPU 환경을 자동 감지하고 단계별 원자적 체크포인트와 복구를 지원하는 이식형 Python CLI(`fansub`)입니다.

## 저장소 구조

```text
fansub-agent/
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent 워크플로우 및 품질 게이트 표준
├── src/
│   └── fansub_cli/
│       ├── cli.py                # 통합 CLI 진입점(`fansub`)
│       ├── runner.py             # `doctor` 및 원커맨드 `run`
│       ├── config.py             # 이식형 설정 및 하드웨어 프로파일 판별
│       ├── config.example.json   # 설정 템플릿
│       ├── colab_mcp.py          # 공식 Colab MCP 및 프록시 재시도 클라이언트
│       ├── cloud.py              # 복구 가능한 GPU 오디오 + CPU 번역 오케스트레이터
│       ├── cloud_worker.py       # 백그라운드 CUDA RoFormer + CrispASR 워커
│       ├── cloud_translate_worker.py # 백그라운드 AnySearch + 고병렬 번역 워커
│       ├── prep.py               # PTS 동기 오디오, 컷 지점, 보컬 분리, 프록시 생성
│       ├── asr.py                # 로컬 CrispASR 래퍼 및 단어 경계 재분할
│       ├── ocr_bands.py          # 대역별 VideoSubFinder + OCR
│       ├── fuse.py               # 화자 귀속 융합
│       ├── research.py           # 고유명사 및 통용 번역어 웹 검증
│       ├── llm_client.py         # 범용 OpenAI 호환 HTTP 클라이언트
│       ├── translate.py          # 2패스 샤드 캐시 번역
│       ├── build.py              # 동일 레이어 중첩 0 ASS v4.00+ 조립
│       ├── verify.py             # 하드 게이트 검증 + libass 프레임 렌더링
│       └── vendor/
│           └── anysearch_cli.py  # 내장 독립 웹 검색 클라이언트
├── swift/
│   └── vision_ocr.swift          # 선택형 macOS Apple Vision OCR 소스
├── pyproject.toml
├── LICENSE
└── README.ko.md
```

## 아키텍처: 2레인 분리 클라우드 실행

`fansub cloud pipeline` 실행 시 무거운 작업은 모두 원격에서 처리됩니다.

- **GPU 오디오 레인(`H100` / `A100` / `L4` / `G4` / `T4`)**
  - `source_audio.mka`로 무변환 스트림 복사(Opus, AAC, Vorbis, FLAC, MP3 지원)하여 로컬 재인코딩을 없앱니다.
  - 멱등 4 MB 청크 업로드와 프록시 TLS 재시도 백오프를 지원합니다.
  - 영구 GCS 캐시(`gs://<your-gcs-bucket>/<prefix>/`)를 NVMe에 한 번 내려받아 여러 에피소드에서 재사용하고, `episode_key.txt`로 에피소드별 상태를 격리합니다.
  - SSE 끊김과 분리해 `vocals_mel_band_roformer.ckpt`, CUDA 13 `crispasr`(`qwen3-1.7b-f16`), `firered-vad`, `wav2vec2-aligner`를 실행하고 `vocals.done` / `asr.done` 체크포인트로 자동 복구합니다.
- **CPU / API 번역 레인(`VARIANT_CPU`)**
  - 내장 `vendor/anysearch_cli.py`로 고유명사와 통용 번역어를 검증합니다.
  - OpenAI 호환 엔드포인트에 40 동시성 2패스 번역을 실행합니다(`reasoning_effort: "none"`, 요청별 세션 헤더).
  - 샤드 체크포인트(`verified_terms.json`, `batches/p[12]_*.json`)를 점진적으로 회수하고 종료 시 `.auth.json` 삭제 및 런타임 해제를 자동 수행합니다.
- **결과물 출력 및 로컬 자동 정리**
  - 원문 자막이 내장되지 않은 영상에는 교정된 원문 자막(`SourceSubAbove` / `SourceSubTop`, `Layer 6`)을 자동 보완하고, 이미 내장된 영상에는 중복 생성하지 않습니다(`--source-sub auto|above|top|none`).
  - 원본 영상과 같은 폴더에 `.ass`를 저장·검증(화자 태그 100%, 동일 레이어 중첩 0, 중국어 스타일 한글 잔류 0, `libass` 렌더링 프레임 검수)합니다.
  - 검증 통과 후 로컬 임시 작업 디렉터리와 빈 `_sub_work` 폴더를 자동 삭제합니다(중간 산출물이 필요하면 `--keep-workdir` 지정).

## 빠른 시작

### 1. 설치 및 설정

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
pip install -e .
fansub config init
fansub doctor
```

`~/.config/fansub/config.json`(권한 `0600`)에 본인의 엔드포인트와 키를 입력합니다.

- `llm.base_url`, `llm.api_key`, `llm.model`
- 선택: `search.api_key`
- 선택(Colab 모드): `colab.project`, `colab.gcs_bucket`, `colab.gcs_prefix`, `colab.region`

환경 변수 재정의도 지원합니다: `FANSUB_PROFILE`, `FANSUB_LLM_BASE_URL`, `FANSUB_LLM_API_KEY`, `FANSUB_LLM_MODEL`, `ANYSEARCH_API_KEY`, `FANSUB_GCS_BUCKET`, `GOOGLE_CLOUD_PROJECT`.

### 2. 선택: macOS Vision OCR 빌드

```bash
mkdir -p bin
swiftc -O swift/vision_ocr.swift -o bin/vision-ocr
```

### 3. 하드웨어 프로파일

`profile` 기본값은 `auto`입니다.

- `gpu`: 로컬 NVIDIA CUDA GPU(`vocals_mel_band_roformer.ckpt` + `qwen3-1.7b-f16`).
- `colab`: `gcloud`와 `colab.gcs_bucket` 설정 시 Google Colab GPU로 오프로드.
- `mac` / `cpu`: 로컬 폴백(`htdemucs.yaml` + `qwen3-1.7b-q8_0`). 웹 검증과 고병렬 번역 엔진은 동일하게 공유합니다.

### 4. 실행

단일 영상(자동 프로파일):

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

다중 에피소드 클라우드 배치(동일 GPU 재사용, 검증 후 임시 폴더 자동 삭제):

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

런타임 상태 확인 및 일괄 정리:

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. Agent 스킬로 사용

`skills/fansub-ass/`를 에이전트 스킬 디렉터리(예: `~/.agents/skills/fansub-ass/`, `~/.claude/skills/fansub-ass/`)에 복사하거나 심볼릭 링크하면 전체 제작 표준을 자동으로 따릅니다.

## 라이선스

MIT — [LICENSE](LICENSE)를 참고하세요.
