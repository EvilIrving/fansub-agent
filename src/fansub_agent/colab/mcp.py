"""Google Colab MCP JSON-RPC/SSE client, Runtime Proxy HTTP client, and RuntimeLease."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from fansub_agent.config.settings import resolve_bin
from fansub_agent.domain.errors import ExternalToolError, RuntimeLostError
from fansub_agent.domain.io import atomic_write_json, new_uuid4

MCP_URL = "https://colaboratory.googleapis.com/mcp"

_RETRIABLE_MARKERS = (
    "NOT_FOUND",
    "404",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "connection reset",
    "broken pipe",
    "EOF",
    "runtime lost",
    "session",
)


def is_runtime_lost(err: Exception | str | None) -> bool:
    if err is None:
        return False
    if isinstance(err, RuntimeLostError):
        return True
    msg = str(err)
    return any(marker.lower() in msg.lower() for marker in _RETRIABLE_MARKERS)


class TokenCache:
    def __init__(self, ttl_sec: float = 1800.0, initial_token: str = "") -> None:
        self._lock = threading.Lock()
        self._tok = initial_token
        self._exp = time.monotonic() + ttl_sec if initial_token else 0.0
        self._ttl = ttl_sec

    def get(self, *, force_refresh: bool = False) -> str:
        with self._lock:
            if not force_refresh and self._tok and time.monotonic() < self._exp:
                return self._tok
            gcloud = resolve_bin("gcloud")
            if not gcloud:
                raise ExternalToolError("gcloud CLI not found on PATH")
            env = dict(os.environ)
            if not env.get("CLOUDSDK_PYTHON") and Path("/opt/homebrew/bin/python3").is_file():
                env["CLOUDSDK_PYTHON"] = "/opt/homebrew/bin/python3"
            res = subprocess.run(
                [gcloud, "auth", "application-default", "print-access-token"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if res.returncode != 0:
                raise ExternalToolError(f"gcloud ADC failed: {res.stderr.strip()}")
            tok = res.stdout.strip()
            if not tok:
                raise ExternalToolError("empty ADC access token from gcloud")
            self._tok = tok
            self._exp = time.monotonic() + self._ttl
            return tok


default_tokens = TokenCache()


@dataclass
class MCPResult:
    is_error: bool
    content: Any
    structured_content: dict[str, Any]


@dataclass
class MCPClient:
    project: str
    endpoint: str = MCP_URL
    tokens: TokenCache = field(default_factory=lambda: default_tokens)
    client: httpx.Client | None = None
    retry_base_sec: float = 2.0

    def call(self, tool_name: str, arguments: dict[str, Any], *, retries: int = 3) -> MCPResult:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        owns = self.client is None
        http_client = self.client or httpx.Client(timeout=200.0)
        last_err: Exception | None = None
        try:
            for attempt in range(max(1, retries)):
                tok = self.tokens.get(force_refresh=(attempt > 0))
                headers = {
                    "Authorization": f"Bearer {tok}",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                }
                if self.project:
                    headers["x-goog-user-project"] = self.project
                try:
                    resp = http_client.post(self.endpoint, headers=headers, json=payload)
                    if resp.status_code in (401, 403) or resp.status_code >= 500 or resp.status_code == 429:
                        last_err = ExternalToolError(f"MCP HTTP {resp.status_code}: {resp.text[:240]}")
                    elif resp.status_code >= 400:
                        raise ExternalToolError(f"MCP HTTP {resp.status_code}: {resp.text[:240]}")
                    else:
                        return self._parse_response(resp)
                except httpx.HTTPError as exc:
                    last_err = ExternalToolError(f"MCP transport error: {exc}")
                if attempt + 1 < retries:
                    time.sleep(self.retry_base_sec * (attempt + 1))
        finally:
            if owns:
                http_client.close()
        raise last_err or ExternalToolError(f"MCP tool {tool_name} failed")

    def _parse_response(self, resp: httpx.Response) -> MCPResult:
        raw_text = resp.text.strip()
        if "text/event-stream" in resp.headers.get("content-type", "") or raw_text.startswith("data:"):
            data_lines = [
                ln[5:].strip()
                for ln in raw_text.splitlines()
                if ln.startswith("data:") and ln[5:].strip()
            ]
            if not data_lines:
                raise ExternalToolError("empty SSE response from Colab MCP")
            body = json.loads(data_lines[-1])
        else:
            body = resp.json()

        if "error" in body:
            err_obj = body["error"]
            msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
            raise RuntimeLostError(f"MCP error: {msg}") if is_runtime_lost(str(msg)) else ExternalToolError(f"MCP error: {msg}")

        res = body.get("result") or {}
        return MCPResult(
            is_error=bool(res.get("isError", False)),
            content=res.get("content"),
            structured_content=res.get("structuredContent") or {},
        )

    def list_runtimes(self) -> list[dict[str, Any]]:
        res = self.call("list_runtimes", {})
        if res.is_error:
            raise ExternalToolError(f"list_runtimes error: {res.content}")
        runtimes = res.structured_content.get("runtimes")
        return list(runtimes) if isinstance(runtimes, list) else []

    def create_runtime(
        self,
        variant: str = "VARIANT_GPU",
        accelerator: str = "H100",
        shape: str = "SHAPE_STANDARD",
    ) -> dict[str, Any]:
        acc = accelerator if (variant == "VARIANT_GPU" and accelerator) else "NONE"
        res = self.call(
            "create_runtime",
            {
                "requestId": new_uuid4(),
                "runtime": {
                    "runtimeSpec": {
                        "variant": variant,
                        "accelerator": acc,
                        "shape": shape,
                    }
                },
            },
        )
        if res.is_error:
            raise ExternalToolError(f"create_runtime error: {res.content}")
        if not res.structured_content.get("name"):
            raise ExternalToolError(f"create_runtime unexpected payload: {res.structured_content}")
        return res.structured_content

    def get_runtime(self, name: str) -> dict[str, Any]:
        res = self.call("get_runtime", {"name": name})
        ci = res.structured_content.get("connectionInfo") or {}
        if not ci.get("url"):
            raise RuntimeLostError(f"runtime {name} missing connectionInfo")
        return res.structured_content

    def delete_runtime(self, name: str, *, allow_missing: bool = True) -> None:
        self.call("delete_runtime", {"name": name, "allowMissing": allow_missing}, retries=2)

    def create_session(self, runtime_name: str) -> str:
        res = self.call("create_session", {"parent": runtime_name})
        name = str(res.structured_content.get("name") or "")
        if not name:
            raise RuntimeLostError(f"create_session missing name: {res.structured_content}")
        return name

    def execute_code(self, session_name: str, code: str) -> str:
        res = self.call("execute_code", {"session": session_name, "code": code})
        if res.is_error:
            msg = str(res.content)
            raise RuntimeLostError(msg) if is_runtime_lost(msg) else ExternalToolError(msg)
        sc = res.structured_content
        if sc.get("executionError"):
            raise ExternalToolError(f"remote execution error: {sc['executionError']}")
        stdout = str(sc.get("stdout") or "")
        stderr = str(sc.get("stderr") or "")
        return (stdout + ("\n" + stderr if stderr else "")).strip()


def _proxy_request(
    method: str,
    target: str,
    token: str,
    *,
    json_body: dict[str, Any] | None = None,
    ok_codes: set[int] | None = None,
    retries: int = 4,
    retry_base_sec: float = 1.5,
    client: httpx.Client | None = None,
) -> tuple[bytes, int]:
    owns = client is None
    http_client = client or httpx.Client(timeout=120.0)
    headers = {"X-Colab-Runtime-Proxy-Token": token}
    last_err: Exception | None = None
    try:
        for attempt in range(max(1, retries)):
            try:
                resp = http_client.request(method, target, headers=headers, json=json_body)
                if ok_codes and resp.status_code in ok_codes:
                    return resp.content, resp.status_code
                if resp.status_code == 404:
                    return resp.content, 404
                if resp.status_code < 400:
                    return resp.content, resp.status_code
                last_err = ExternalToolError(f"proxy HTTP {resp.status_code}: {resp.text[:240]}")
                if resp.status_code != 429 and resp.status_code < 500:
                    raise last_err
            except httpx.HTTPError as exc:
                last_err = ExternalToolError(f"proxy transport error: {exc}")
            if attempt + 1 < retries:
                time.sleep(retry_base_sec * (attempt + 1))
    finally:
        if owns:
            http_client.close()
    raise last_err or ExternalToolError(f"proxy request failed: {target}")


def proxy_mkdir(
    url: str,
    token: str,
    remote_rel: str,
    *,
    client: httpx.Client | None = None,
    retry_base_sec: float = 1.5,
) -> None:
    target = f"{url.rstrip('/')}/api/contents/{remote_rel.lstrip('/')}"
    _proxy_request(
        "PUT",
        target,
        token,
        json_body={"type": "directory"},
        ok_codes={200, 201, 409},
        retries=5,
        retry_base_sec=retry_base_sec,
        client=client,
    )


def proxy_put_bytes(
    url: str,
    token: str,
    remote_rel: str,
    data: bytes,
    *,
    text_mode: bool = False,
    client: httpx.Client | None = None,
    retry_base_sec: float = 2.0,
) -> None:
    fmt = "text" if text_mode else "base64"
    content = data.decode("utf-8") if text_mode else base64.b64encode(data).decode("ascii")
    target = f"{url.rstrip('/')}/api/contents/{remote_rel.lstrip('/')}"
    _proxy_request(
        "PUT",
        target,
        token,
        json_body={"type": "file", "format": fmt, "content": content},
        retries=4,
        retry_base_sec=retry_base_sec,
        client=client,
    )


def proxy_get_bytes(
    url: str,
    token: str,
    remote_rel: str,
    *,
    client: httpx.Client | None = None,
    retry_base_sec: float = 2.0,
) -> tuple[bytes, bool]:
    target = f"{url.rstrip('/')}/api/contents/{remote_rel.lstrip('/')}?content=1"
    raw, code = _proxy_request(
        "GET", target, token, retries=4, retry_base_sec=retry_base_sec, client=client
    )
    if code == 404:
        return b"", False
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("format") == "base64":
        return base64.b64decode(doc.get("content") or ""), True
    return str(doc.get("content") or "").encode("utf-8"), True


def proxy_stat_size(
    url: str,
    token: str,
    remote_rel: str,
    *,
    client: httpx.Client | None = None,
    retry_base_sec: float = 1.5,
) -> tuple[int, bool]:
    target = f"{url.rstrip('/')}/api/contents/{remote_rel.lstrip('/')}?content=0"
    raw, code = _proxy_request(
        "GET", target, token, retries=5, retry_base_sec=retry_base_sec, client=client
    )
    if code == 404:
        return 0, False
    try:
        meta = json.loads(raw.decode("utf-8"))
        return int(meta["size"]) if meta.get("size") is not None else -1, True
    except (ValueError, KeyError, TypeError):
        return -1, True


def proxy_download_file(
    url: str,
    token: str,
    remote_rel: str,
    local_path: Path,
    *,
    retries: int = 4,
    retry_base_sec: float = 2.0,
    client: httpx.Client | None = None,
) -> None:
    target = f"{url.rstrip('/')}/files/{remote_rel.lstrip('/')}"
    owns = client is None
    http_client = client or httpx.Client(timeout=300.0)
    last_err: Exception | None = None
    try:
        for attempt in range(max(1, retries)):
            try:
                with http_client.stream(
                    "GET", target, headers={"X-Colab-Runtime-Proxy-Token": token}
                ) as resp:
                    if resp.status_code == 404:
                        raise RuntimeLostError(f"file 404 on {remote_rel}")
                    if resp.status_code >= 400:
                        err = ExternalToolError(f"download {remote_rel}: HTTP {resp.status_code}")
                        if resp.status_code != 429 and resp.status_code < 500:
                            raise err
                        last_err = err
                    else:
                        local_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = local_path.with_name(f"{local_path.name}.tmp")
                        with tmp.open("wb") as fh:
                            for chunk in resp.iter_bytes():
                                fh.write(chunk)
                        os.replace(tmp, local_path)
                        return
            except RuntimeLostError:
                raise
            except (httpx.HTTPError, OSError) as exc:
                last_err = ExternalToolError(f"download {remote_rel} failed: {exc}")
            if attempt + 1 < retries:
                time.sleep(retry_base_sec * (attempt + 1))
    finally:
        if owns:
            http_client.close()
    raise last_err or ExternalToolError(f"download {remote_rel} failed")


@dataclass
class RuntimeLease:
    mcp: MCPClient
    state_path: Path | None = None
    variant: str = "VARIANT_GPU"
    accelerator: str = "H100"
    explicit_runtime: str = ""
    log_fn: Callable[[str], None] | None = None
    runtime_name: str = ""
    session_name: str = ""
    proxy_url: str = ""
    proxy_token: str = ""
    restarts: int = 0

    def _log(self, msg: str) -> None:
        if self.log_fn:
            self.log_fn(msg)

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        atomic_write_json(
            self.state_path,
            {
                "runtime_name": self.runtime_name,
                "session_name": self.session_name,
                "variant": self.variant,
                "accelerator": self.accelerator,
                "restarts": self.restarts,
                "updated_at": time.time(),
            },
        )

    def _try_attach(self, rt_name: str) -> bool:
        if not rt_name:
            return False
        try:
            rt = self.mcp.get_runtime(rt_name)
            sess = self.mcp.create_session(rt_name)
        except Exception:
            return False
        ci = rt.get("connectionInfo") or {}
        self.runtime_name = rt_name
        self.session_name = sess
        self.proxy_url = str(ci.get("url") or "").rstrip("/")
        self.proxy_token = str(ci.get("token") or "")
        self._log(f"Attached runtime={self.runtime_name} session={self.session_name}")
        self._save_state()
        return True

    def _allocate_fresh(self) -> None:
        self._log(f"Allocating fresh Colab runtime ({self.variant} / {self.accelerator})...")
        rt = self.mcp.create_runtime(self.variant, self.accelerator, "SHAPE_STANDARD")
        self.runtime_name = str(rt["name"])
        ci = rt.get("connectionInfo") or {}
        if not ci.get("url"):
            ci = (self.mcp.get_runtime(self.runtime_name).get("connectionInfo")) or {}
        self.session_name = self.mcp.create_session(self.runtime_name)
        self.proxy_url = str(ci.get("url") or "").rstrip("/")
        self.proxy_token = str(ci.get("token") or "")
        self._log(f"Allocated runtime={self.runtime_name} session={self.session_name}")
        self._save_state()

    def acquire(self) -> None:
        if self.explicit_runtime and self._try_attach(self.explicit_runtime):
            return
        if self.state_path and self.state_path.is_file():
            try:
                st = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.restarts = int(st.get("restarts") or 0)
                if st.get("runtime_name") and self._try_attach(str(st["runtime_name"])):
                    return
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        self._allocate_fresh()

    def refresh_conn(self) -> tuple[str, str]:
        rt = self.mcp.get_runtime(self.runtime_name)
        ci = rt.get("connectionInfo") or {}
        self.proxy_url = str(ci.get("url") or "").rstrip("/")
        self.proxy_token = str(ci.get("token") or "")
        return self.proxy_url, self.proxy_token

    def exec(self, code: str) -> str:
        try:
            return self.mcp.execute_code(self.session_name, code)
        except Exception as exc:
            if is_runtime_lost(exc):
                try:
                    self.session_name = self.mcp.create_session(self.runtime_name)
                    self._save_state()
                    return self.mcp.execute_code(self.session_name, code)
                except Exception:
                    pass
            raise

    def recover(self, max_restarts: int) -> None:
        if self.restarts >= max_restarts:
            raise RuntimeLostError(f"exceeded max_restarts={max_restarts}")
        if self.runtime_name:
            with contextlib.suppress(Exception):
                self.mcp.delete_runtime(self.runtime_name, allow_missing=True)
        self.restarts += 1
        self.runtime_name = ""
        self.session_name = ""
        self._allocate_fresh()

    def release(self, keep: bool) -> None:
        if keep or not self.runtime_name:
            return
        with contextlib.suppress(Exception):
            self.mcp.delete_runtime(self.runtime_name, allow_missing=True)
        if self.state_path:
            self.state_path.unlink(missing_ok=True)
        self.runtime_name = ""

    def upload_chunked(self, local_path: Path, remote_rel: str, chunk_mb: int = 4) -> None:
        data = local_path.read_bytes()
        size = len(data)
        check = self.exec(
            f"import os\np = '/{remote_rel}'\n"
            f"print('EXISTS_OK' if (os.path.exists(p) and os.path.getsize(p) == {size}) else 'NEED')"
        )
        if "EXISTS_OK" in check:
            return

        chunk_bytes = chunk_mb * 1024 * 1024
        if size <= chunk_bytes:
            url, tok = self.refresh_conn()
            proxy_put_bytes(url, tok, remote_rel, data, text_mode=False)
            return

        for idx, off in enumerate(range(0, size, chunk_bytes)):
            buf = data[off : min(size, off + chunk_bytes)]
            r_part = f"{remote_rel}.part_{idx:04d}"
            for attempt in range(5):
                url, tok = self.refresh_conn()
                sz, exists = proxy_stat_size(url, tok, r_part)
                if exists and sz == len(buf):
                    break
                try:
                    proxy_put_bytes(url, tok, r_part, buf, text_mode=False)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2.5)

        merge_out = self.exec(
            f"import glob, os\n"
            f"parts = sorted(glob.glob('/{remote_rel}.part_*'))\n"
            f"with open('/{remote_rel}', 'wb') as out:\n"
            f"    for p in parts:\n"
            f"        with open(p, 'rb') as fh: out.write(fh.read())\n"
            f"        os.remove(p)\n"
            f"got = os.path.getsize('/{remote_rel}')\n"
            f"assert got == {size}, f'size mismatch: {{got}} != {size}'\n"
            f"print('MERGE_OK', got)"
        )
        if "MERGE_OK" not in merge_out:
            raise ExternalToolError(f"chunked merge failed on {remote_rel}: {merge_out}")
