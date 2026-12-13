from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
GCLOUD_BIN = os.path.expanduser("~/.local/bin/gcloud")
STATE_FILENAME = ".cloud_runtime.json"

_RETRIABLE_MARKERS = (
    "NOT_FOUND",
    "404",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "Connection reset",
    "RemoteDisconnected",
    "URLError",
    "BrokenPipeError",
    "expired",
    "terminated",
    "deleted",
)


class RuntimeLostError(RuntimeError):
    """Raised when the remote Colab runtime/session is gone or unreachable."""


def is_runtime_lost(exc: BaseException) -> bool:
    if isinstance(exc, RuntimeLostError):
        return True
    msg = str(exc)
    return any(m in msg for m in _RETRIABLE_MARKERS)


class TokenCache:
    """Caches gcloud ADC bearer tokens to avoid spawning gcloud on every MCP RPC."""

    def __init__(self, ttl_sec: int = 1800) -> None:
        self._token = ""
        self._expires_at = 0.0
        self._ttl_sec = ttl_sec

    def get(self, force_refresh: bool = False) -> str:
        now = time.time()
        if (not force_refresh) and self._token and now < self._expires_at:
            return self._token
        env = os.environ.copy()
        env.setdefault("CLOUDSDK_PYTHON", "/opt/homebrew/bin/python3")
        res = subprocess.run(
            [GCLOUD_BIN, "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        tok = res.stdout.strip()
        if not tok:
            raise RuntimeError("Empty access token returned by gcloud ADC")
        self._token = tok
        self._expires_at = now + self._ttl_sec
        return tok


_TOKEN_CACHE = TokenCache()


def get_adc_token(force_refresh: bool = False) -> str:
    return _TOKEN_CACHE.get(force_refresh=force_refresh)


def mcp_call(
    tool_name: str,
    arguments: dict,
    project: str = DEFAULT_PROJECT,
    timeout: int = 180,
    retries: int = 3,
) -> dict:
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    )
    last_err = ""
    for attempt in range(retries):
        tok = get_adc_token(force_refresh=(attempt > 0))
        res = subprocess.run(
            [
                "curl",
                "-sS",
                "--max-time",
                str(timeout),
                MCP_URL,
                "-H",
                f"Authorization: Bearer {tok}",
                "-H",
                f"x-goog-user-project: {project}",
                "-H",
                "content-type: application/json",
                "-H",
                "accept: application/json, text/event-stream",
                "-d",
                payload,
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 15,
        )
        if res.returncode == 0 and res.stdout.strip():
            last_json = None
            for line in res.stdout.splitlines():
                line = line.strip()
                if line.startswith("data:"):
                    last_json = json.loads(line[5:].strip())
                elif line.startswith("{"):
                    last_json = json.loads(line)
            if last_json:
                if "error" in last_json:
                    err_txt = str(last_json["error"])
                    if any(k in err_txt for k in ("NOT_FOUND", "404")):
                        raise RuntimeLostError(f"MCP {tool_name}: {err_txt}")
                    last_err = f"MCP error for {tool_name}: {err_txt}"
                else:
                    return last_json["result"]
        else:
            last_err = f"curl exit {res.returncode}: {res.stderr[:240]}"
        if attempt + 1 < retries:
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"MCP call {tool_name} failed after {retries} retries: {last_err}")


def list_runtimes(project: str = DEFAULT_PROJECT) -> list[dict]:
    res = mcp_call("list_runtimes", {}, project=project, timeout=60)
    sc = res.get("structuredContent", {})
    return sc.get("runtimes", []) or []


def create_runtime(
    variant: str = "VARIANT_GPU",
    accelerator: str = "H100",
    shape: str = "SHAPE_STANDARD",
    project: str = DEFAULT_PROJECT,
) -> dict:
    spec = {
        "variant": variant,
        "accelerator": accelerator if (variant == "VARIANT_GPU" and accelerator) else "NONE",
        "shape": shape,
    }
    args: dict = {
        "requestId": str(uuid.uuid4()),
        "runtime": {"runtimeSpec": spec},
    }
    res = mcp_call("create_runtime", args, project=project, timeout=180)
    if res.get("isError"):
        raise RuntimeError(f"create_runtime error: {res.get('content')}")
    sc = res.get("structuredContent", {})
    if not sc.get("name"):
        raise RuntimeError(f"create_runtime returned unexpected payload: {str(res)[:400]}")
    return sc


def get_runtime(runtime_name: str, project: str = DEFAULT_PROJECT) -> dict:
    res = mcp_call("get_runtime", {"name": runtime_name}, project=project, timeout=60)
    sc = res.get("structuredContent", {})
    if not sc.get("connectionInfo"):
        raise RuntimeLostError(f"Runtime {runtime_name} missing connectionInfo")
    return sc


def delete_runtime(runtime_name: str, project: str = DEFAULT_PROJECT, allow_missing: bool = True) -> None:
    mcp_call(
        "delete_runtime",
        {"name": runtime_name, "allowMissing": allow_missing},
        project=project,
        timeout=60,
        retries=2,
    )


def create_session(runtime_name: str, project: str = DEFAULT_PROJECT) -> str:
    # Official Colab MCP contract requires "parent" (NOT "runtime").
    res = mcp_call("create_session", {"parent": runtime_name}, project=project, timeout=90)
    sc = res.get("structuredContent", {})
    name = sc.get("name")
    if not name:
        raise RuntimeLostError(f"create_session returned no name for {runtime_name}: {str(sc)[:300]}")
    return str(name)


def mcp_exec(session_name: str, code: str, project: str = DEFAULT_PROJECT, timeout: int = 180) -> str:
    res = mcp_call("execute_code", {"session": session_name, "code": code}, project=project, timeout=timeout)
    sc = res.get("structuredContent", {})
    err = sc.get("executionError")
    out = (sc.get("stdout") or "") + (sc.get("stderr") or "")
    if err:
        raise RuntimeError(f"Colab exec error: {err}\n{out[-1200:]}")
    return out


def proxy_mkdir(url: str, token: str, remote_rel: str, retries: int = 5) -> None:
    payload = json.dumps({"type": "directory"}).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{url}/api/contents/{remote_rel.lstrip('/')}",
            data=payload,
            method="PUT",
            headers={
                "X-Colab-Runtime-Proxy-Token": token,
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as exc:
            if exc.code in (200, 201, 409):
                return
            if exc.code == 404:
                raise RuntimeLostError(f"proxy_mkdir 404 on {remote_rel}") from exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    if last_exc:
        raise last_exc


def proxy_put_bytes(url: str, token: str, remote_rel: str, data: bytes, fmt: str = "base64", retries: int = 4) -> None:
    body = json.dumps(
        {
            "type": "file",
            "format": fmt,
            "content": base64.b64encode(data).decode("ascii") if fmt == "base64" else data.decode("utf-8"),
        }
    ).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{url}/api/contents/{remote_rel.lstrip('/')}",
            data=body,
            method="PUT",
            headers={
                "X-Colab-Runtime-Proxy-Token": token,
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeLostError(f"proxy_put 404 on {remote_rel}") from exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                last_exc = exc
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    if last_exc:
        raise last_exc


def proxy_get_bytes(url: str, token: str, remote_rel: str, timeout: int = 120, retries: int = 4) -> bytes | None:
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{url}/api/contents/{remote_rel.lstrip('/')}?content=1",
            headers={"X-Colab-Runtime-Proxy-Token": token},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("format") == "base64":
                return base64.b64decode(data["content"])
            return str(data["content"]).encode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                last_exc = exc
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    if last_exc:
        raise last_exc
    return None


def proxy_stat_size(url: str, token: str, remote_rel: str, retries: int = 5) -> int | None:
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            f"{url}/api/contents/{remote_rel.lstrip('/')}?content=0",
            headers={"X-Colab-Runtime-Proxy-Token": token},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
                if "size" in meta and meta["size"] is not None:
                    return int(meta["size"])
                return -1
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    if last_exc:
        raise last_exc
    return None


def proxy_download_file(url: str, token: str, remote_rel: str, local_path: Path, timeout: int = 300) -> None:
    req = urllib.request.Request(
        f"{url}/files/{remote_rel.lstrip('/')}",
        headers={"X-Colab-Runtime-Proxy-Token": token},
    )
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    os.replace(tmp_path, local_path)


class RuntimeLease:
    """Manages a persistent, recoverable Colab runtime + session lease.

    If a Colab GPU/CPU runtime is reclaimed or stopped mid-job, calling
    `ensure_alive()` or `recover()` allocates a replacement runtime cleanly
    and records it to `state_path` so interrupted runs can resume or clean up.
    """

    def __init__(
        self,
        state_path: Path,
        variant: str = "VARIANT_GPU",
        accelerator: str = "H100",
        project: str = DEFAULT_PROJECT,
        explicit_runtime: str | None = None,
        log_fn=None,
    ) -> None:
        self.state_path = state_path
        self.variant = variant
        self.accelerator = accelerator
        self.project = project
        self.explicit_runtime = explicit_runtime
        self.log = log_fn or (lambda msg: print(f"[colab] {msg}", flush=True))

        self.runtime_name: str = ""
        self.session_name: str = ""
        self.url: str = ""
        self.token: str = ""
        self.restarts: int = 0
        self.created_by_us: bool = False

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "runtime_name": self.runtime_name,
            "session_name": self.session_name,
            "variant": self.variant,
            "accelerator": self.accelerator,
            "restarts": self.restarts,
            "updated_at": time.time(),
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _clear_state(self) -> None:
        try:
            if self.state_path.exists():
                self.state_path.unlink()
        except OSError:
            pass

    def _try_attach(self, runtime_name: str) -> bool:
        try:
            rt = get_runtime(runtime_name, project=self.project)
            ci = rt["connectionInfo"]
            self.runtime_name = runtime_name
            self.url = ci["url"].rstrip("/")
            self.token = ci["token"]
            self.session_name = create_session(runtime_name, project=self.project)
            self._save_state()
            self.log(f"Attached runtime={self.runtime_name} session={self.session_name}")
            return True
        except Exception as exc:
            self.log(f"Cannot attach {runtime_name}: {exc}")
            return False

    def acquire(self) -> None:
        if self.explicit_runtime and self._try_attach(self.explicit_runtime):
            return
        if self.state_path.exists():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                saved_rt = saved.get("runtime_name", "")
                if saved_rt and self._try_attach(saved_rt):
                    self.restarts = int(saved.get("restarts", 0))
                    return
            except Exception:
                pass
        self._allocate_fresh()

    def _allocate_fresh(self) -> None:
        label = self.accelerator if self.variant == "VARIANT_GPU" else "CPU"
        self.log(f"Allocating fresh Colab runtime ({self.variant} / {label})...")
        rt = create_runtime(variant=self.variant, accelerator=self.accelerator, project=self.project)
        self.runtime_name = rt["name"]
        self.created_by_us = True
        ci = rt.get("connectionInfo")
        if not ci:
            rt = get_runtime(self.runtime_name, project=self.project)
            ci = rt["connectionInfo"]
        self.url = ci["url"].rstrip("/")
        self.token = ci["token"]
        self.session_name = create_session(self.runtime_name, project=self.project)
        self._save_state()
        self.log(f"Allocated runtime={self.runtime_name} session={self.session_name}")

    def refresh_conn(self) -> tuple[str, str]:
        rt = get_runtime(self.runtime_name, project=self.project)
        ci = rt["connectionInfo"]
        self.url = ci["url"].rstrip("/")
        self.token = ci["token"]
        return self.url, self.token

    def recover(self, max_restarts: int = 3) -> None:
        if self.restarts >= max_restarts:
            raise RuntimeError(f"Exceeded max runtime restarts ({max_restarts})")
        self.restarts += 1
        old_rt = self.runtime_name
        self.log(f"Runtime {old_rt} lost/unreachable; starting recovery #{self.restarts}/{max_restarts}...")
        if old_rt:
            try:
                delete_runtime(old_rt, project=self.project, allow_missing=True)
            except Exception:
                pass
        self.explicit_runtime = None
        self.runtime_name = ""
        self.session_name = ""
        self._allocate_fresh()

    def exec(self, code: str, timeout: int = 180) -> str:
        return mcp_exec(self.session_name, code, project=self.project, timeout=timeout)

    def upload_chunked(self, local_path: Path, remote_rel: str, chunk_mb: int = 4) -> None:
        size = local_path.stat().st_size
        chunk_bytes = chunk_mb * 1024 * 1024

        # Fast-path check: exact-size file already present on runtime
        existing = self.exec(
            f"from pathlib import Path; p = Path('/{remote_rel.lstrip('/')}'); print('OK' if p.exists() and p.stat().st_size == {size} else 'NEED')",
            timeout=30,
        )
        if "OK" in existing:
            self.log(f"Remote already has {remote_rel} ({size / 1e6:.1f} MB)")
            return

        if size <= chunk_bytes:
            raw = local_path.read_bytes()
            for attempt in range(4):
                try:
                    proxy_put_bytes(self.url, self.token, remote_rel, raw)
                    return
                except Exception as exc:
                    if attempt == 3:
                        raise
                    self.log(f"Retry upload {remote_rel} ({attempt + 1}/3): {exc}")
                    time.sleep(2.5)
                    self.refresh_conn()
            return

        remote_prefix = f"{remote_rel.lstrip('/')}.part_"
        with open(local_path, "rb") as fh:
            idx = 0
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                r_part = f"{remote_prefix}{idx:04d}"
                # Skip already-uploaded exact-size part so interrupted uploads resume cleanly
                r_size = proxy_stat_size(self.url, self.token, r_part)
                if r_size == len(buf):
                    idx += 1
                    continue
                for attempt in range(5):
                    try:
                        proxy_put_bytes(self.url, self.token, r_part, buf)
                        break
                    except Exception as exc:
                        if attempt == 4:
                            raise
                        self.log(f"Retry part {idx:04d} of {remote_rel} ({attempt + 1}/4): {exc}")
                        time.sleep(2.5)
                        self.refresh_conn()
                idx += 1

        merge_code = f"""
import glob, os
parts = sorted(glob.glob("/{remote_prefix}*"))
with open("/{remote_rel.lstrip('/')}", "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            out.write(f.read())
        os.remove(p)
got = os.path.getsize("/{remote_rel.lstrip('/')}")
assert got == {size}, f"Size mismatch: {{got}} != {size}"
print("MERGE_OK", got)
"""
        self.exec(merge_code, timeout=120)

    def release(self, keep: bool = False) -> None:
        if keep:
            self.log(f"Keeping runtime alive: {self.runtime_name}")
            self._save_state()
            return
        if self.runtime_name:
            try:
                delete_runtime(self.runtime_name, project=self.project, allow_missing=True)
                self.log(f"Deleted runtime: {self.runtime_name}")
            except Exception as exc:
                self.log(f"Warning deleting runtime {self.runtime_name}: {exc}")
        self._clear_state()
