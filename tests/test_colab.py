"""Tests for Colab MCP retries, GPU fallback, trailing-episode cleanup, and worker modules."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path
from typing import Any

import httpx
import pytest

from fansub_agent.colab.backend import (
    WORKERS_DIR,
    acquire_with_gpu_fallback,
    run_pipeline,
    status,
)
from fansub_agent.colab.mcp import MCPClient, RuntimeLease, TokenCache, proxy_download_file
from fansub_agent.colab.workers import translate_worker
from fansub_agent.config.settings import AppConfig
from fansub_agent.domain.errors import ExternalToolError, RuntimeLostError
from fansub_agent.domain.io import atomic_write_json, atomic_write_text
from fansub_agent.domain.models import CastMember, Glossary, Meta


def test_proxy_download_file_retries_and_404_fast_fail(tmp_path: Path) -> None:
    ok_calls = 0
    miss_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal ok_calls, miss_calls
        if req.url.path.endswith("/ok.flac"):
            ok_calls += 1
            if ok_calls < 3:
                return httpx.Response(503, text="busy")
            return httpx.Response(200, content=b"flac-bytes")
        miss_calls += 1
        return httpx.Response(404, text="not found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dst = tmp_path / "sub" / "ok.flac"
    proxy_download_file("https://proxy.example", "tok", "content/ok.flac", dst, retry_base_sec=0.001, client=client)
    assert ok_calls == 3
    assert dst.read_bytes() == b"flac-bytes"

    with pytest.raises(RuntimeLostError):
        proxy_download_file("https://proxy.example", "tok", "content/missing.flac", tmp_path / "m.flac", retry_base_sec=0.001, client=client)
    assert miss_calls == 1


def test_status_propagates_mcp_error() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401, text="denied")))

    def factory(project: str) -> MCPClient:
        return MCPClient(project=project, endpoint="https://mcp.example", tokens=TokenCache(initial_token="t"), client=client, retry_base_sec=0.001)

    with pytest.raises(ExternalToolError):
        status(AppConfig(), mcp_factory=factory)


def test_acquire_with_gpu_fallback() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        name = body["params"]["name"]
        args = body["params"]["arguments"]
        if name == "create_runtime":
            acc = args["runtime"]["runtimeSpec"]["accelerator"]
            seen.append(acc)
            if acc in ("H100", "A100"):
                return httpx.Response(
                    200,
                    json={"result": {"isError": True, "content": [{"text": f"Precondition check failed for {acc}"}]}},
                )
            return httpx.Response(
                200,
                json={
                    "result": {
                        "structuredContent": {
                            "name": f"runtimes/{acc.lower()}-1",
                            "connectionInfo": {"url": "https://proxy.example", "token": "tok"},
                        }
                    }
                },
            )
        return httpx.Response(200, json={"result": {"structuredContent": {"name": "sessions/s-1"}}})

    mcp = MCPClient(
        project="p",
        endpoint="https://mcp.example",
        tokens=TokenCache(initial_token="t"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_base_sec=0.001,
    )
    lease = RuntimeLease(mcp=mcp, variant="VARIANT_GPU", accelerator="H100")
    chosen = acquire_with_gpu_fallback(lease, "H100")
    assert chosen == "L4"
    assert lease.runtime_name == "runtimes/l4-1"
    assert seen == ["H100", "A100", "L4"]


def test_run_pipeline_deletes_kept_runtime_when_trailing_episode_skipped(tmp_path: Path) -> None:
    deleted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["params"]["name"] == "delete_runtime":
            deleted.append(body["params"]["arguments"]["name"])
        return httpx.Response(200, json={"result": {"structuredContent": {}}})

    mcp_client = httpx.Client(transport=httpx.MockTransport(handler))

    def factory(project: str) -> MCPClient:
        return MCPClient(project=project, endpoint="https://mcp.example", tokens=TokenCache(initial_token="t"), client=mcp_client, retry_base_sec=0.001)

    ep0, ep1 = tmp_path / "ep0", tmp_path / "ep1"
    gp = tmp_path / "glossary.json"
    atomic_write_json(gp, Glossary(title="T", lang="en", cast=[CastMember(zh="甲")]))
    for wd in (ep0, ep1):
        wd.mkdir()
        atomic_write_json(wd / "meta.json", Meta(path=str(wd / "v.mp4"), fps=25.0))
        atomic_write_json(wd / "dialogue_unified.json", [])

    # Scenario A: ep1 already has cloud.done upfront -> ep0 must receive keep=False.
    atomic_write_text(ep1 / "cloud.done", "{}")
    atomic_write_text(ep1 / "asr_cues.json", "[]")
    atomic_write_text(ep1 / "vocals_16k.wav", "x")

    keep_flags: list[bool] = []

    def fake_audio_a(cfg: AppConfig, wd: Path, **kwargs: Any) -> dict[str, Any]:
        keep_flags.append(bool(kwargs["keep"]))
        return {"workdir": str(wd), "runtime": "runtimes/ep0-rt"}

    class StopAfterAudio(Exception):
        pass

    def stop_translate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise StopAfterAudio()

    with pytest.raises(StopAfterAudio):
        run_pipeline(
            AppConfig(),
            [ep0, ep1],
            gp,
            mcp_factory=factory,
            audio_step=fake_audio_a,
            translate_step=stop_translate,
        )
    assert keep_flags == [False, False]

    # Scenario B: ep1 looks pending upfront (ep0 gets keep=True) then dynamically returns skipped=True.
    (ep1 / "cloud.done").unlink()
    deleted.clear()
    seen_before_translate: list[str] = []

    def fake_audio_b(cfg: AppConfig, wd: Path, **kwargs: Any) -> dict[str, Any]:
        if wd == ep0:
            return {"workdir": str(wd), "runtime": "runtimes/leaked-test"}
        return {"workdir": str(wd), "skipped": True}

    def check_translate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_before_translate.extend(deleted)
        raise StopAfterAudio()

    with pytest.raises(StopAfterAudio):
        run_pipeline(
            AppConfig(),
            [ep0, ep1],
            gp,
            mcp_factory=factory,
            audio_step=fake_audio_b,
            translate_step=check_translate,
        )
    assert seen_before_translate == ["runtimes/leaked-test"]


def test_worker_modules_compile_and_post_replace() -> None:
    py_compile.compile(str(WORKERS_DIR / "audio_worker.py"), doraise=True)
    py_compile.compile(str(WORKERS_DIR / "translate_worker.py"), doraise=True)
    assert translate_worker.apply_post_replace("hello foo。", {"post_replace": {"foo": "bar"}}) == "hello bar"
    assert translate_worker.apply_post_replace("plain。", {"post_replace": None}) == "plain"
