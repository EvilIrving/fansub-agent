# fansub-agent

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어**

방송급 `.ass` 자막 제작을 위한 Agent 워크플로우와 제로 CGO 정적 Go CLI 도구입니다.

1. **Agent 워크플로우(`skills/fansub-ass/SKILL.md`)**. Claude Code, Codex, Antigravity, Cursor 등 AI 에이전트가 실제 프레임을 확인하고 모드(`raw`, `cover`, `supplement`)를 결정하며, 1차 출처 기반 고유명사 검증, CLI 실행, 렌더링 검수, 임시 파일 정리를 일괄 수행합니다.
2. **단일 정적 Go 바이너리(`cmd/fansub`, `internal/`)**. 로컬 실행 시 Python 런타임이 필요 없습니다. 로컬 NVIDIA CUDA, Google Colab GPU, Apple Silicon Mac, CPU 프로필을 자동 선택하며 `go:embed`로 Colab 원격 워커를 내장하고 웹 검증, 동시 번역, ASS v4.00+ 조립, `libass` 검증을 순수 Go로 실행합니다.

## 저장소 구조

```text
fansub-agent/
├── cmd/
│   └── fansub/
│       └── main.go               # CLI 진입점(`fansub`)
├── internal/
│   ├── ass/                      # 순수 Go ASS 파싱, 조립, 중첩 해소, 검증, 5x7 배지 렌더러
│   ├── colab/
│   │   ├── cloud.go              # 복구 가능한 GPU 오디오 + CPU 번역 오케스트레이션
│   │   ├── gcs.go                # GCS 캐시 동기화 클라이언트
│   │   ├── mcp.go                # 공식 Colab MCP 및 프록시 재시도 클라이언트
│   │   └── workers/              # 바이너리에 내장된 원격 Colab 워커
│   ├── config/                   # 설정 로더, 시크릿 마스킹, 하드웨어 프로필 판별
│   ├── domain/                   # 공유 타입 모델과 결정론적 텍스트 정규화
│   ├── llm/                      # OpenAI 호환 HTTP 클라이언트 및 AnySearch HTTP 클라이언트
│   ├── media/                    # ffprobe, PTS 동기 오디오, CrispASR, 대역별 OCR, 4x5 시트
│   ├── pipeline/                 # 웹 용어 검증 및 2패스 샤드 캐시 번역
│   └── runner/                   # `doctor` 및 원커맨드 `run`
├── skills/
│   └── fansub-ass/
│       └── SKILL.md              # Agent 워크플로우 및 품질 표준
├── swift/
│   └── vision_ocr.swift          # 선택형 macOS Apple Vision OCR 소스
├── go.mod
├── go.sum
├── LICENSE
└── README.ko.md
```

## 아키텍처

`fansub cloud pipeline` 실행 시 무거운 연산은 로컬 컴퓨터가 아닌 원격 2개 레인에서 처리됩니다.

- **GPU 오디오 레인(`H100`, `A100`, `L4`, `G4`, `T4`)**
  - `source_audio.mka`로 무변환 스트림 복사(Opus, AAC, Vorbis, FLAC, MP3 지원)해 로컬 재인코딩을 없앱니다.
  - 멱등 4 MB 청크 업로드와 프록시 TLS 재시도 백오프를 지원합니다.
  - 영구 GCS 캐시를 한 번 NVMe로 내려받아 에피소드 간 재사용하고 `episode_key.txt`로 상태를 격리합니다.
  - `vocals_mel_band_roformer.ckpt`와 CUDA 13 `crispasr`(`qwen3-1.7b-f16`)를 백그라운드 실행하고 `vocals.done` / `asr.done` 체크포인트로 자동 복구합니다.
- **CPU / API 번역 레인(`VARIANT_CPU`)**
  - 원격에서 AnySearch 검증과 40 동시성 2패스 번역(`reasoning_effort: "none"`, 요청별 세션 헤더)을 실행하며 누락 시 자동 이분 재시도합니다.
  - 폴링 중 `verified_terms.json`과 `batches/p[12]_*.json`을 로컬로 점진 회수하고 종료 시 `.auth.json` 삭제 및 런타임 해제를 수행합니다.
- **결과물 출력 및 자동 정리**
  - 원문 자막이 내장되지 않은 영상에는 교정된 원문 자막(`SourceSubAbove`, `SourceSubTop`, `Layer 6`)을 보완하고 이미 내장된 경우 중복 생성하지 않습니다(`--source-sub auto|above|top|none`).
  - 원본 영상 옆에 `.ass`를 출력·검증(화자 태그 100%, 동일 레이어 중첩 0, 한글 잔류 0, `libass` 렌더링 프레임 검수)합니다.
  - 검증 통과 후 로컬 임시 작업 디렉터리와 빈 `_sub_work` 폴더를 자동 삭제합니다(유지가 필요하면 `--keep-workdir` 지정).

## 빠른 시작

### 1. 빌드 및 초기 설정

Go 1.26 이상과 외부 미디어 도구(`ffmpeg`, `ffprobe`, 필요 시 `crispasr`, `videosubfinder`, `vision-ocr`, `ocr`, `seconv`, `gcloud`)가 필요합니다.

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
CGO_ENABLED=0 go build -ldflags="-s -w" -o ~/.local/bin/fansub ./cmd/fansub
fansub config init
fansub doctor
```

`~/.config/fansub/config.json`(권한 `0600`)에 엔드포인트와 키를 입력합니다.

- `llm.base_url`, `llm.api_key`, `llm.model`
- 선택: `search.api_key`
- 선택(Colab 모드): `colab.project`, `colab.gcs_bucket`, `colab.gcs_prefix`, `colab.region`

환경 변수 재정의도 지원합니다: `FANSUB_PROFILE`, `FANSUB_LLM_BASE_URL`, `FANSUB_LLM_API_KEY`, `FANSUB_LLM_MODEL`, `ANYSEARCH_API_KEY`, `FANSUB_GCS_BUCKET`, `FANSUB_COLAB_PROJECT`.

### 2. 선택: macOS Vision OCR 빌드

```bash
mkdir -p ~/.local/bin
swiftc -O swift/vision_ocr.swift -o ~/.local/bin/vision-ocr
```

### 3. 하드웨어 프로필

`profile` 기본값은 `auto`입니다.

- `gpu`는 로컬 NVIDIA CUDA GPU(`vocals_mel_band_roformer.ckpt` 및 `qwen3-1.7b-f16`)를 사용합니다.
- `colab`은 `gcloud`와 `colab.gcs_bucket` 설정 시 Google Colab으로 오프로드합니다.
- `mac`과 `cpu`는 로컬 `htdemucs.yaml` 및 `qwen3-1.7b-q8_0`으로 폴백하며 동일한 Go 웹 검증 및 병렬 번역 엔진을 사용합니다.

### 4. 실행

단일 영상 실행입니다.

```bash
fansub run "/path/to/video.mp4" -l en --mode raw
```

다중 에피소드 클라우드 배치입니다(동일 GPU 재사용 후 임시 작업 폴더 자동 삭제).

```bash
fansub cloud pipeline \
  -w "/path/to/_sub_work/ep01" \
  -w "/path/to/_sub_work/ep02" \
  -g "/path/to/glossary.json" \
  --gpu H100 --lang en --mode raw --workers 40
```

런타임 확인 및 일괄 종료입니다.

```bash
fansub cloud status
fansub cloud stop --all
```

### 5. Agent 스킬 설치

`skills/fansub-ass/`를 `~/.agents/skills/fansub-ass/` 또는 `~/.claude/skills/fansub-ass/`에 복사하거나 심볼릭 링크하세요.

## 라이선스

MIT. [LICENSE](LICENSE)를 참고하세요.
