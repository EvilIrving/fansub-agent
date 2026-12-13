from __future__ import annotations

import copy
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

CONFIG_DIR = Path(os.path.expanduser("~/.config/fansub"))
CONFIG_PATH = CONFIG_DIR / "config.json"
LEGACY_CLOUD_CONFIG_PATH = Path(os.path.expanduser("~/.config/fansub-cloud.json"))
AUTH_PI_PATH = Path(os.path.expanduser("~/.pi/agent/auth.json"))
VENDOR_ANYSEARCH_PY = Path(__file__).with_name("vendor") / "anysearch_cli.py"

DEFAULT_CONFIG: dict = {
    "profile": "auto",  # auto | gpu | colab | mac | cpu
    "llm": {
        "base_url": "https://opencode.ai/zen/go/v1/chat/completions",
        "api_key": "",
        "model": "deepseek-v4.1-flash",
        "temperature": 0.2,
        "reasoning_effort": "none",
        "workers": 40,
        "batch_size": 45,
        "timeout_sec": 120,
        "user_agent": "curl/8.7.1",
        "per_request_session_header": True,
        "session_header_name": "x-opencode-session",
    },
    "search": {
        "enabled": True,
        "api_key": "",
        "max_results": 3,
    },
    "audio": {
        "gpu_profile": {
            "vocal_model": "vocals_mel_band_roformer.ckpt",
            "asr_backend": "qwen3-1.7b",
            "asr_quant": "f16",
            "gpu_backend": "cuda",
        },
        "local_profile": {
            "vocal_model": "htdemucs.yaml",
            "asr_backend": "qwen3-1.7b",
            "asr_quant": "q8_0",
            "gpu_backend": "auto",
        },
    },
    "colab": {
        "project": "",
        "gcs_bucket": "",
        "gcs_prefix": "fansub-cloud-cache",
        "region": "us-central1",
        "gpu": "H100",
        "max_restarts": 3,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict:
    """Load unified fansub config with env-var and legacy cloud config overlays."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if LEGACY_CLOUD_CONFIG_PATH.exists():
        try:
            legacy = json.loads(LEGACY_CLOUD_CONFIG_PATH.read_text(encoding="utf-8"))
            for k in ("project", "gcs_bucket", "gcs_prefix", "region", "gpu"):
                if legacy.get(k):
                    cfg["colab"][k] = legacy[k]
        except Exception:
            pass

    if CONFIG_PATH.exists():
        try:
            user_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(user_cfg, dict):
                cfg = _deep_merge(cfg, user_cfg)
        except Exception:
            pass

    # Environment variable overrides (highest priority for portable CI/server deployments)
    env_profile = os.environ.get("FANSUB_PROFILE", "").strip()
    if env_profile:
        cfg["profile"] = env_profile
    env_base_url = os.environ.get("FANSUB_LLM_BASE_URL", "").strip()
    if env_base_url:
        cfg["llm"]["base_url"] = env_base_url
    env_api_key = os.environ.get("FANSUB_LLM_API_KEY", "").strip() or os.environ.get("OPENCODE_API_KEY", "").strip()
    if env_api_key:
        cfg["llm"]["api_key"] = env_api_key
    env_model = os.environ.get("FANSUB_LLM_MODEL", "").strip()
    if env_model:
        cfg["llm"]["model"] = env_model
    env_search_key = os.environ.get("ANYSEARCH_API_KEY", "").strip()
    if env_search_key:
        cfg["search"]["api_key"] = env_search_key
    env_bucket = os.environ.get("FANSUB_GCS_BUCKET", "").strip()
    if env_bucket:
        cfg["colab"]["gcs_bucket"] = env_bucket.replace("gs://", "").strip("/")

    return cfg


def resolve_llm_api_key(cfg: dict | None = None) -> str:
    c = cfg or load_config()
    key = str(c.get("llm", {}).get("api_key") or "").strip()
    if key:
        return key
    if AUTH_PI_PATH.exists():
        try:
            data = json.loads(AUTH_PI_PATH.read_text(encoding="utf-8"))
            entry = data.get("opencode-go") or {}
            k = str(entry.get("key") or "").strip()
            if k:
                return k
        except Exception:
            pass
    return ""


def init_config(force: bool = False) -> Path:
    """Write a starter ~/.config/fansub/config.json with mode 0600."""
    if CONFIG_PATH.exists() and not force:
        return CONFIG_PATH
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(CONFIG_PATH, 0o600)
    return CONFIG_PATH


def redact_config(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    if out.get("llm", {}).get("api_key"):
        out["llm"]["api_key"] = "***"
    if out.get("search", {}).get("api_key"):
        out["search"]["api_key"] = "***"
    return out


def detect_hardware() -> dict:
    system = platform.system()
    machine = platform.machine()
    cuda_gpu = ""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cuda_gpu = out.splitlines()[0].strip()
        except Exception:
            pass

    return {
        "os": system,
        "arch": machine,
        "is_apple_silicon": system == "Darwin" and machine == "arm64",
        "cuda_gpu": cuda_gpu,
        "has_cuda": bool(cuda_gpu),
        "has_ffmpeg": bool(shutil.which("ffmpeg")),
        "has_crispasr": bool(shutil.which("crispasr") or Path("~/.local/bin/crispasr").expanduser().exists()),
        "has_audio_separator": bool(shutil.which("audio-separator")),
        "has_gcloud": bool(shutil.which("gcloud") or Path("~/.local/bin/gcloud").expanduser().exists()),
        "has_colab": bool(shutil.which("colab") or Path("~/.local/bin/colab").expanduser().exists()),
        "has_bundled_anysearch": VENDOR_ANYSEARCH_PY.exists(),
    }


def resolve_profile(requested: str | None = None, cfg: dict | None = None) -> dict:
    """Resolve execution profile into concrete audio/compute settings for this machine."""
    c = cfg or load_config()
    hw = detect_hardware()
    prof = (requested or c.get("profile") or "auto").strip().lower()

    if prof == "auto":
        if hw["has_cuda"]:
            prof = "gpu"
        elif c.get("colab", {}).get("gcs_bucket") and hw["has_gcloud"]:
            prof = "colab"
        elif hw["is_apple_silicon"]:
            prof = "mac"
        else:
            prof = "cpu"

    audio_cfg = c["audio"]["gpu_profile"] if prof in ("gpu", "colab") else c["audio"]["local_profile"]
    return {
        "profile": prof,
        "is_degraded": prof in ("mac", "cpu"),
        "use_colab": prof == "colab",
        "use_local_cuda": prof == "gpu",
        "audio": copy.deepcopy(audio_cfg),
        "llm_workers": int(c["llm"]["workers"]),
        "hardware": hw,
    }
