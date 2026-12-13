from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid

from .config import load_config, resolve_llm_api_key


def _resolve_opencode_key() -> str | None:
    """Backward-compatible helper returning the configured direct LLM API key."""
    key = resolve_llm_api_key()
    return key or None


def _normalize_model(model: str | None, default_model: str) -> tuple[str, str]:
    m = (model or "").strip()
    if not m:
        return "configured", default_model
    if "/" in m:
        provider, name = m.split("/", 1)
        return provider.strip().lower(), name.strip()
    return "configured", m


def call_openai_compatible(
    prompt: str,
    base_url: str,
    api_key: str,
    model: str,
    timeout: int = 120,
    temperature: float = 0.2,
    reasoning_effort: str = "none",
    user_agent: str = "curl/8.7.1",
    per_request_session_header: bool = True,
    session_header_name: str = "x-opencode-session",
    max_retries: int = 4,
) -> str:
    """Portable OpenAI-compatible HTTP client supporting opencode-go, DeepSeek, OpenRouter, vLLM, and Ollama."""
    payload_dict: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if reasoning_effort:
        payload_dict["reasoning_effort"] = reasoning_effort
    payload = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")

    last_err: str | None = None
    for attempt in range(max_retries):
        headers = {
            "Content-Type": "application/json",
            "User-Agent": user_agent or "curl/8.7.1",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if per_request_session_header and session_header_name:
            headers[session_header_name] = str(uuid.uuid4())
        req = urllib.request.Request(base_url, data=payload, method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str(body["choices"][0]["message"]["content"]).strip()
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="ignore")[:240]
            last_err = f"HTTP {exc.code}: {raw}"
            if exc.code in (408, 429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(last_err) from exc
        except Exception as exc:
            last_err = repr(exc)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM direct call failed after {max_retries} attempts: {last_err}")


def call_pi_subprocess(prompt: str, model: str, timeout: int = 240) -> str:
    pi_bin = os.path.expanduser("~/Library/pnpm/pi")
    if not os.path.exists(pi_bin):
        pi_bin = "pi"
    res = subprocess.run(
        [pi_bin, "-p", "--no-session", "--no-tools", "--model", model, prompt],
        cwd="/tmp",
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return res.stdout.strip()


def call_llm(
    prompt: str,
    model: str | None = None,
    timeout: int | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Call the configured OpenAI-compatible endpoint directly; fall back to pi only when no direct key is set."""
    cfg = load_config()
    lcfg = cfg["llm"]
    api_key = resolve_llm_api_key(cfg)
    base_url = str(lcfg["base_url"]).strip()
    _, model_name = _normalize_model(model, str(lcfg["model"]))

    is_local_endpoint = base_url.startswith("http://localhost") or base_url.startswith("http://127.0.0.1")
    if api_key or is_local_endpoint:
        return call_openai_compatible(
            prompt=prompt,
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            timeout=int(timeout if timeout is not None else lcfg["timeout_sec"]),
            temperature=float(temperature if temperature is not None else lcfg["temperature"]),
            reasoning_effort=str(reasoning_effort if reasoning_effort is not None else lcfg["reasoning_effort"]),
            user_agent=str(lcfg.get("user_agent") or "curl/8.7.1"),
            per_request_session_header=bool(lcfg.get("per_request_session_header", True)),
            session_header_name=str(lcfg.get("session_header_name") or "x-opencode-session"),
        )
    return call_pi_subprocess(prompt, model=model or str(lcfg["model"]), timeout=max(int(timeout or 240), 180))
