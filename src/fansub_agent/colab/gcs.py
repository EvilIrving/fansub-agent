"""Google Cloud Storage JSON API helpers for persistent Colab model caching."""

from __future__ import annotations

import urllib.parse
from pathlib import Path

import httpx

from fansub_agent.colab.mcp import default_tokens
from fansub_agent.domain.errors import ExternalToolError


def gcs_head_size(bucket: str, obj_name: str, *, client: httpx.Client | None = None) -> tuple[int, bool]:
    tok = default_tokens.get()
    q = urllib.parse.quote(obj_name, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{q}"
    owns = client is None
    http_client = client or httpx.Client(timeout=30.0)
    try:
        resp = http_client.get(url, headers={"Authorization": f"Bearer {tok}"})
        if resp.status_code == 404:
            return 0, False
        if resp.status_code >= 400:
            raise ExternalToolError(f"GCS head {obj_name}: HTTP {resp.status_code}")
        return int(resp.json().get("size") or 0), True
    finally:
        if owns:
            http_client.close()


def gcs_upload_file(
    bucket: str,
    obj_name: str,
    local_path: Path,
    *,
    client: httpx.Client | None = None,
) -> None:
    tok = default_tokens.get()
    q = urllib.parse.quote(obj_name, safe="")
    url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?uploadType=media&name={q}"
    owns = client is None
    http_client = client or httpx.Client(timeout=600.0)
    try:
        with local_path.open("rb") as fh:
            resp = http_client.post(
                url,
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/octet-stream"},
                content=fh,
            )
        if resp.status_code >= 400:
            raise ExternalToolError(f"GCS upload {obj_name}: HTTP {resp.status_code} {resp.text[:200]}")
    finally:
        if owns:
            http_client.close()
