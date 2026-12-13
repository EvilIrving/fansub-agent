"""Tests for layered configuration, credential fallback, and profile resolution."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from fansub_agent.config.settings import (
    AppConfig,
    init_config,
    load_config,
    parse_profile,
    redact_config,
    resolve_llm_api_key,
    resolve_profile,
)
from fansub_agent.domain.errors import ConfigError


def test_config_precedence_and_gcp_project_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in (
        "FANSUB_PROFILE",
        "FANSUB_LLM_BASE_URL",
        "FANSUB_LLM_API_KEY",
        "OPENCODE_API_KEY",
        "FANSUB_LLM_MODEL",
        "ANYSEARCH_API_KEY",
        "FANSUB_GCS_BUCKET",
        "FANSUB_COLAB_PROJECT",
        "GOOGLE_CLOUD_PROJECT",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg_dir = tmp_path / ".config" / "fansub"
    cfg_dir.mkdir(parents=True)
    (tmp_path / ".config" / "fansub-cloud.json").write_text(
        json.dumps({"project": "legacy-proj", "gcs_bucket": "gs://legacy-bucket/", "gpu": "A100"}),
        encoding="utf-8",
    )
    (cfg_dir / "config.json").write_text(
        json.dumps({"llm": {"model": "custom-model", "api_key": "json-secret"}, "colab": {"gcs_bucket": "json-bucket"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "ambient-other-proj")

    cfg = load_config()
    assert cfg.colab.project == "legacy-proj"
    assert cfg.colab.gcs_bucket == "json-bucket"
    assert cfg.llm.model == "custom-model"
    assert cfg.llm.workers == 40
    assert redact_config(cfg).llm.api_key == "***"

    monkeypatch.setenv("FANSUB_COLAB_PROJECT", "explicit-colab-proj")
    cfg2 = load_config()
    assert cfg2.colab.project == "explicit-colab-proj"


def test_init_permissions_and_auth_json_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("FANSUB_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)

    p = init_config(force=False)
    assert stat.S_IMODE(p.stat().st_mode) == 0o600

    auth = tmp_path / ".pi" / "agent" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text(json.dumps({"opencode-go": {"key": "pi-secret"}}), encoding="utf-8")

    cfg = load_config()
    assert resolve_llm_api_key(cfg) == "pi-secret"


def test_profile_validation() -> None:
    assert parse_profile("MAC") == "mac"
    with pytest.raises(ConfigError):
        parse_profile("bogus")
    res = resolve_profile("mac", AppConfig())
    assert res.resolved_profile == "mac"
    assert res.is_degraded is True
