"""Layered configuration loading, credential resolution, hardware probing, and profile selection."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fansub_agent.domain.errors import ConfigError
from fansub_agent.domain.io import atomic_write_json
from fansub_agent.domain.models import ProfileName

VALID_PROFILES: tuple[ProfileName, ...] = ("auto", "gpu", "colab", "mac", "cpu")


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    base_url: str = "https://opencode.ai/zen/go/v1/chat/completions"
    api_key: str = ""
    model: str = "deepseek-v4.1-flash"
    temperature: float = 0.2
    reasoning_effort: str = "none"
    workers: int = 40
    batch_size: int = 45
    timeout_sec: int = 120
    user_agent: str = "curl/8.7.1"
    per_request_session_header: bool = True
    session_header_name: str = "x-opencode-session"


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    api_key: str = ""
    base_url: str = "https://api.anysearch.com"
    max_results: int = 3


class AudioProfile(BaseModel):
    vocal_model: str
    asr_backend: str
    asr_quant: str
    gpu_backend: str
    diarizer: str = "auto"


class AudioConfig(BaseModel):
    gpu_profile: AudioProfile = Field(
        default_factory=lambda: AudioProfile(
            vocal_model="vocals_mel_band_roformer.ckpt",
            asr_backend="qwen3-1.7b",
            asr_quant="f16",
            gpu_backend="cuda",
            diarizer="pyannote",
        )
    )
    local_profile: AudioProfile = Field(
        default_factory=lambda: AudioProfile(
            vocal_model="htdemucs.yaml",
            asr_backend="qwen3-1.7b",
            asr_quant="q8_0",
            gpu_backend="auto",
            diarizer="sherpa-onnx",
        )
    )


class ColabConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    project: str = ""
    gcs_bucket: str = ""
    gcs_prefix: str = "fansub-cloud-cache"
    region: str = "us-central1"
    gpu: str = "H100"
    max_restarts: int = 3
    hf_token: str = ""


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    profile: str = "auto"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    colab: ColabConfig = Field(default_factory=ColabConfig)


class HardwareReport(BaseModel):
    os: str
    arch: str
    is_apple_silicon: bool
    cuda_gpu: str
    has_cuda: bool
    has_ffmpeg: bool
    has_ffprobe: bool
    has_crispasr: bool
    has_audio_separator: bool
    has_videosubfinder: bool
    has_vision_ocr: bool
    has_ocr: bool
    has_seconv: bool
    has_gcloud: bool
    has_colab: bool
    has_sherpa_onnx: bool
    has_pyannote: bool
    has_rapidocr: bool


class ProfileResolution(BaseModel):
    requested: ProfileName
    resolved_profile: ProfileName
    is_degraded: bool
    use_colab: bool
    use_local_cuda: bool
    audio_strategy: AudioProfile
    hardware: HardwareReport


def home_dir() -> Path:
    return Path.home()


def config_path() -> Path:
    return home_dir() / ".config" / "fansub" / "config.json"


def legacy_cloud_config_path() -> Path:
    return home_dir() / ".config" / "fansub-cloud.json"


def auth_json_path() -> Path:
    return home_dir() / ".pi" / "agent" / "auth.json"


def normalize_bucket(bucket: str) -> str:
    b = (bucket or "").strip()
    if b.startswith("gs://"):
        b = b[5:]
    return b.strip("/")


def parse_profile(value: str) -> ProfileName:
    norm = (value or "").strip().lower()
    if not norm:
        return "auto"
    if norm in VALID_PROFILES:
        return norm  # type: ignore[return-value]
    raise ConfigError(f"invalid profile {value!r} (expected auto|gpu|colab|mac|cpu)")


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    out = dict(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None and not (isinstance(v, str) and v == "" and out.get(k)):
            out[k] = v
    return out


def load_config() -> AppConfig:
    merged: dict[str, Any] = AppConfig().model_dump(mode="json")

    legacy_file = legacy_cloud_config_path()
    if legacy_file.is_file():
        try:
            leg = json.loads(legacy_file.read_text(encoding="utf-8"))
            if isinstance(leg, dict):
                colab_patch: dict[str, Any] = {}
                for k in ("project", "gcs_bucket", "gcs_prefix", "region", "gpu", "max_restarts"):
                    if leg.get(k):
                        colab_patch[k] = leg[k]
                if colab_patch:
                    merged = _deep_merge(merged, {"colab": colab_patch})
        except (OSError, json.JSONDecodeError):
            pass

    cfg_file = config_path()
    if cfg_file.is_file():
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = _deep_merge(merged, raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"invalid config file {cfg_file}: {exc}") from exc

    cfg = AppConfig.model_validate(merged)

    if env_prof := os.environ.get("FANSUB_PROFILE", "").strip():
        cfg.profile = env_prof
    if env_url := os.environ.get("FANSUB_LLM_BASE_URL", "").strip():
        cfg.llm.base_url = env_url
    if env_key := (
        os.environ.get("FANSUB_LLM_API_KEY", "").strip()
        or os.environ.get("OPENCODE_API_KEY", "").strip()
    ):
        cfg.llm.api_key = env_key
    if env_model := os.environ.get("FANSUB_LLM_MODEL", "").strip():
        cfg.llm.model = env_model
    if env_search := os.environ.get("ANYSEARCH_API_KEY", "").strip():
        cfg.search.api_key = env_search
    if env_search_url := os.environ.get("ANYSEARCH_API_BASE_URL", "").strip():
        cfg.search.base_url = env_search_url
    if env_bucket := os.environ.get("FANSUB_GCS_BUCKET", "").strip():
        cfg.colab.gcs_bucket = env_bucket
    if env_hf := (
        os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGINGFACE_TOKEN", "").strip()
    ):
        cfg.colab.hf_token = env_hf

    # Explicit FANSUB_COLAB_PROJECT always wins; GOOGLE_CLOUD_PROJECT is fallback only
    # so ambient Cloud SDK projects do not hijack the pinned Colab project in config.json.
    if env_proj := os.environ.get("FANSUB_COLAB_PROJECT", "").strip():
        cfg.colab.project = env_proj
    elif not cfg.colab.project and (gcp_proj := os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()):
        cfg.colab.project = gcp_proj

    cfg.colab.gcs_bucket = normalize_bucket(cfg.colab.gcs_bucket)
    return cfg


def init_config(force: bool = False) -> Path:
    path = config_path()
    if path.exists() and not force:
        return path
    atomic_write_json(path, AppConfig(), mode=0o600)
    return path


def redact_config(cfg: AppConfig) -> AppConfig:
    copy = cfg.model_copy(deep=True)
    if copy.llm.api_key:
        copy.llm.api_key = "***"
    if copy.search.api_key:
        copy.search.api_key = "***"
    if copy.colab.hf_token:
        copy.colab.hf_token = "***"
    return copy


def resolve_hf_token(cfg: AppConfig) -> str:
    return (
        cfg.colab.hf_token.strip()
        or os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGINGFACE_TOKEN", "").strip()
    )


def resolve_llm_api_key(cfg: AppConfig) -> str:
    if cfg.llm.api_key.strip():
        return cfg.llm.api_key.strip()
    auth_file = auth_json_path()
    if auth_file.is_file():
        try:
            doc = json.loads(auth_file.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                entry = doc.get("opencode-go")
                if isinstance(entry, dict):
                    key = str(entry.get("key") or entry.get("api_key") or "").strip()
                    if key:
                        return key
        except (OSError, json.JSONDecodeError):
            pass
    return ""


def resolve_search_config(cfg: AppConfig) -> tuple[str, str]:
    key = cfg.search.api_key.strip()
    url = cfg.search.base_url.strip() or "https://api.anysearch.com"
    env_file = home_dir() / ".agents" / "skills" / "anysearch" / ".env"
    if (not key or not cfg.search.base_url) and env_file.is_file():
        try:
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k == "ANYSEARCH_API_KEY" and not key:
                    key = v
                elif k == "ANYSEARCH_API_BASE_URL" and v:
                    url = v
        except OSError:
            pass
    return key, url.rstrip("/")


def resolve_bin(name: str, *extra_candidates: str | Path) -> str:
    found = shutil.which(name)
    if found:
        return found
    local_bin = home_dir() / ".local" / "bin" / name
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    for cand in extra_candidates:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return ""


def _probe_cuda_gpu() -> str:
    nvsmi = resolve_bin("nvidia-smi")
    if not nvsmi:
        return ""
    try:
        res = subprocess.run(
            [nvsmi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if res.returncode != 0:
        return ""
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def _has_module(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


def detect_hardware() -> HardwareReport:
    sys_os = platform.system()
    arch = platform.machine()
    cuda_gpu = _probe_cuda_gpu()
    h = home_dir()
    return HardwareReport(
        os=sys_os,
        arch=arch,
        is_apple_silicon=(sys_os == "Darwin" and arch in ("arm64", "aarch64")),
        cuda_gpu=cuda_gpu,
        has_cuda=bool(cuda_gpu),
        has_ffmpeg=bool(resolve_bin("ffmpeg")),
        has_ffprobe=bool(resolve_bin("ffprobe")),
        has_crispasr=bool(resolve_bin("crispasr")),
        has_audio_separator=bool(
            resolve_bin("audio-separator", h / ".local" / "share" / "fansub-v2" / "venv" / "bin" / "audio-separator")
            or _has_module("audio_separator")
        ),
        has_videosubfinder=bool(resolve_bin("videosubfinder")),
        has_vision_ocr=bool(resolve_bin("vision-ocr")),
        has_ocr=bool(resolve_bin("ocr")),
        has_seconv=bool(resolve_bin("seconv")),
        has_gcloud=bool(resolve_bin("gcloud")),
        has_colab=bool(resolve_bin("colab")),
        has_sherpa_onnx=_has_module("sherpa_onnx"),
        has_pyannote=_has_module("pyannote.audio"),
        has_rapidocr=_has_module("rapidocr_onnxruntime"),
    )


def resolve_profile(requested: str, cfg: AppConfig) -> ProfileResolution:
    req = parse_profile(requested) if requested.strip() else parse_profile(cfg.profile)

    hw = detect_hardware()
    resolved: ProfileName = req
    if req == "auto":
        if hw.has_cuda:
            resolved = "gpu"
        elif normalize_bucket(cfg.colab.gcs_bucket) and hw.has_gcloud:
            resolved = "colab"
        elif hw.is_apple_silicon:
            resolved = "mac"
        else:
            resolved = "cpu"

    audio = cfg.audio.gpu_profile if resolved in ("gpu", "colab") else cfg.audio.local_profile
    return ProfileResolution(
        requested=req,
        resolved_profile=resolved,
        is_degraded=resolved in ("mac", "cpu"),
        use_colab=(resolved == "colab"),
        use_local_cuda=(resolved == "gpu"),
        audio_strategy=audio,
        hardware=hw,
    )
