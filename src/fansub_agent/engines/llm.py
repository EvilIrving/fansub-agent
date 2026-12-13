"""OpenAI-compatible HTTP LLM client with retry backoff and pi CLI fallback."""

from __future__ import annotations

import subprocess
import time
from typing import Any

import httpx

from fansub_agent.config.settings import AppConfig, resolve_bin, resolve_llm_api_key
from fansub_agent.domain.errors import ExternalToolError
from fansub_agent.domain.io import new_uuid4

_RETRIABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def normalize_model(model: str) -> str:
    m = (model or "").strip()
    if "/" in m:
        return m.split("/", 1)[1].strip()
    return m


class OpenAICompatibleClient:
    def __init__(
        self,
        cfg: AppConfig,
        *,
        client: httpx.Client | None = None,
        retry_base_sec: float = 1.5,
    ) -> None:
        self._cfg = cfg
        self._client = client
        self._retry_base_sec = retry_base_sec

    def complete(self, prompt: str, *, model: str = "", max_retries: int = 4) -> str:
        eff_model = normalize_model(model or self._cfg.llm.model)
        api_key = resolve_llm_api_key(self._cfg)
        base_url = self._cfg.llm.base_url.strip()
        is_local = base_url.startswith("http://localhost") or base_url.startswith("http://127.0.0.1")

        if not api_key and not is_local:
            return self._call_pi_cli(prompt, eff_model)

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": self._cfg.llm.user_agent or "curl/8.7.1",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": eff_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._cfg.llm.temperature,
        }
        if self._cfg.llm.reasoning_effort:
            payload["reasoning_effort"] = self._cfg.llm.reasoning_effort

        last_err: Exception | None = None
        owns_client = self._client is None
        http_client = self._client or httpx.Client(timeout=float(self._cfg.llm.timeout_sec))
        try:
            for attempt in range(max(1, max_retries)):
                req_headers = dict(headers)
                if self._cfg.llm.per_request_session_header and self._cfg.llm.session_header_name:
                    req_headers[self._cfg.llm.session_header_name] = new_uuid4()
                try:
                    resp = http_client.post(base_url, headers=req_headers, json=payload)
                    if resp.status_code in _RETRIABLE_STATUS:
                        last_err = ExternalToolError(
                            f"LLM HTTP {resp.status_code}: {resp.text[:240]}"
                        )
                    elif resp.status_code >= 400:
                        raise ExternalToolError(
                            f"LLM HTTP {resp.status_code}: {resp.text[:240]}"
                        )
                    else:
                        data = resp.json()
                        choices = data.get("choices") or []
                        if not choices:
                            raise ExternalToolError(f"LLM returned empty choices: {resp.text[:200]}")
                        return str(choices[0]["message"]["content"])
                except httpx.HTTPError as exc:
                    last_err = ExternalToolError(f"LLM transport error: {exc}")
                if attempt + 1 < max_retries:
                    time.sleep(self._retry_base_sec * (attempt + 1))
        finally:
            if owns_client:
                http_client.close()
        raise last_err or ExternalToolError("LLM call failed")

    def _call_pi_cli(self, prompt: str, model: str) -> str:
        pi_bin = resolve_bin("pi")
        if not pi_bin:
            raise ExternalToolError(
                "no LLM API key configured and `pi` CLI not found on PATH"
            )
        res = subprocess.run(
            [pi_bin, "-p", "--no-session", "--no-tools", "--model", model, prompt],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise ExternalToolError(f"pi CLI failed: {res.stderr.strip()}")
        return res.stdout
