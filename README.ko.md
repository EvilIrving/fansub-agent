# fansub-agent

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | 한국어

방송급 `.ass` 자막 제작을 위한 **Agent Skill**(`skills/fansub-ass/SKILL.md`)과 **타입 기반 Python 3.12 패키지**(`fansub`, `uv` + `uv.lock` 관리)로 구성된 오픈소스 프로젝트입니다. 로컬 NVIDIA CUDA, Apple Silicon Mac, CPU, Docker 및 Google Colab GPU/CPU 오프로드를 지원합니다.

## 아키텍처

- `domain/`: Pydantic v2 스키마, 타입 예외, 원자적 파일 쓰기, 순서 보장 `post_replace`.
- `config/`: 계층 설정(`Default < fansub-cloud.json < config.json < 환경 변수`) 및 하드웨어 프로파일 자동 판별.
- `engines/`: `ffmpeg` PTS 동기화, `crispasr`, 멀티밴드 OCR, 음향 화자 분리(`pyannote`) 및 `ERes2Net` 성문 랭킹(`sherpa-onnx`), OpenAI 호환 LLM, AnySearch 클라이언트.
- `ass/`: 순수 Python ASS v4.00+ 엔진, `SourceSub`(`auto|above|top|none`) 자동 배치 및 하단 카드 회피, `libass` 렌더링 검증.
- `pipeline/` & `colab/`: 40 동시성 2패스 번역(이진 분할 재시도 포함) 및 Google Colab MCP / Runtime Proxy 기반 재개 가능 파이프라인.

## 빠른 시작

Python 3.11–3.13, `uv`, `ffmpeg`/`ffprobe`가 필요합니다.

```bash
git clone https://github.com/EvilIrving/fansub-agent.git
cd fansub-agent
uv tool install --editable .
fansub config init
fansub doctor
```

로컬 AI 기능은 선택 그룹으로 설치할 수 있습니다: `uv sync --extra voiceprint`, `--extra audio`, `--extra diarize`, `--extra ocr`.

## 개발 검증

```bash
uv sync
uv run ruff check src tests
uv run pyright
uv run pytest -v
```

## 라이선스

MIT ([LICENSE](LICENSE)).
