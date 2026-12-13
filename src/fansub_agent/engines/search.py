"""Concurrent AnySearch HTTP client for post-ASR term verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from fansub_agent.config.settings import AppConfig, resolve_search_config


def _format_markdown(results: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in results:
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("snippet") or item.get("content") or "").strip()[:300]
        if title or snippet:
            lines.append(f"- {title} ({url}): {snippet}")
    return "\n".join(lines)


class AnySearchClient:
    def __init__(
        self,
        cfg: AppConfig,
        *,
        client: httpx.Client | None = None,
        concurrency: int = 5,
    ) -> None:
        self._cfg = cfg
        self._client = client
        self._concurrency = max(1, concurrency)

    def search_single(self, query: str, *, max_results: int = 3) -> str:
        key, base_url = resolve_search_config(self._cfg)
        headers = {
            "Content-Type": "application/json",
            "X-Anysearch-Client": "fansub-agent/2.0",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"

        owns_client = self._client is None
        http_client = self._client or httpx.Client(timeout=25.0)
        try:
            resp = http_client.post(
                f"{base_url}/v1/search",
                headers=headers,
                json={"query": query, "max_results": max_results},
            )
            if resp.status_code >= 400:
                return ""
            data = resp.json()
            items = data.get("results") or data.get("data") or []
            if not isinstance(items, list):
                return ""
            return _format_markdown(items[:max_results])
        except (httpx.HTTPError, ValueError):
            return ""
        finally:
            if owns_client:
                http_client.close()

    def search_batch(self, queries: list[str], *, max_results: int = 3) -> str:
        clean_queries = [q.strip() for q in queries if q.strip()]
        if not clean_queries:
            return ""
        chunks: list[str] = []
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            futs = [(q, pool.submit(self.search_single, q, max_results=max_results)) for q in clean_queries]
            for q, fut in futs:
                md = fut.result()
                if md:
                    chunks.append(f"### Query: {q}\n{md}")
        return "\n\n".join(chunks)
