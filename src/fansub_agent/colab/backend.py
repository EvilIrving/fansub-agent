"""Google Colab resumable audio, diarization, translation, and multi-episode pipeline backend."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fansub_agent.ass.builder import run_build
from fansub_agent.ass.verifier import run_verify
from fansub_agent.colab.gcs import gcs_head_size, gcs_upload_file
from fansub_agent.colab.mcp import (
    MCPClient,
    RuntimeLease,
    default_tokens,
    is_runtime_lost,
    proxy_download_file,
    proxy_get_bytes,
    proxy_mkdir,
    proxy_put_bytes,
)
from fansub_agent.config.settings import (
    AppConfig,
    config_path,
    home_dir,
    normalize_bucket,
    resolve_bin,
    resolve_hf_token,
    resolve_llm_api_key,
    resolve_search_config,
)
from fansub_agent.domain.errors import ConfigError, ExternalToolError
from fansub_agent.domain.io import atomic_write_bytes, atomic_write_json, load_glossary
from fansub_agent.domain.models import DialogueUnifiedCue, Meta
from fansub_agent.engines.media import build_hotword_context, parse_asr_outputs
from fansub_agent.engines.speaker import run_fuse

GPU_TIERS: tuple[str, ...] = ("H100", "A100", "L4", "G4", "T4")
WORKERS_DIR = Path(__file__).resolve().parent / "workers"


def _cloud_log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [fansub-cloud] {msg}", file=sys.stderr, flush=True)


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1e6, 1)


def gpu_fallback_order(start: str) -> list[str]:
    norm = (start or "").strip().upper()
    if not norm:
        return list(GPU_TIERS)
    if norm in GPU_TIERS:
        return list(GPU_TIERS[GPU_TIERS.index(norm) :])
    return [norm]


def is_gpu_fallback_err(err: Exception) -> bool:
    msg = str(err).lower()
    return any(
        k in msg
        for k in ("precondition", "resource_exhausted", "quota", "accelerator", "unavailable")
    )


def acquire_with_gpu_fallback(lease: RuntimeLease, start_gpu: str) -> str:
    if lease.explicit_runtime:
        lease.acquire()
        return start_gpu
    order = gpu_fallback_order(start_gpu)
    last_err: Exception | None = None
    for idx, acc in enumerate(order):
        lease.accelerator = acc
        if idx > 0 and last_err is not None:
            _cloud_log(f"GPU {order[idx - 1]} unavailable ({last_err}), falling back to {acc}")
        try:
            lease.acquire()
            return acc
        except Exception as exc:
            last_err = exc
            if not is_gpu_fallback_err(exc):
                raise
    raise last_err or ExternalToolError("failed to acquire any Colab GPU")


def needs_audio(workdir: Path, *, skip_vocals: bool = False, force: bool = False) -> bool:
    if force:
        return True
    if not (workdir / "cloud.done").is_file() or not (workdir / "asr_cues.json").is_file():
        return True
    return bool(not skip_vocals and not (workdir / "vocals_16k.wav").is_file())


def status(
    cfg: AppConfig,
    *,
    mcp_factory: Callable[[str], MCPClient] = MCPClient,
) -> dict[str, Any]:
    mcp = mcp_factory(cfg.colab.project)
    runtimes = mcp.list_runtimes()
    usage = ""
    colab_bin = resolve_bin("colab")
    if colab_bin:
        try:
            res = subprocess.run(
                [colab_bin, "usage"],
                input="",
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                usage = res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    h = home_dir()
    out: dict[str, Any] = {
        "config_path": str(config_path()),
        "colab": cfg.colab.model_dump(mode="json"),
        "local_models_mb": {
            "crispasr": _dir_size_mb(h / ".cache" / "crispasr"),
            "uvr-models": _dir_size_mb(h / ".local" / "share" / "fansub-tools" / "uvr-models"),
            "sherpa-onnx": _dir_size_mb(h / "models" / "sherpa-onnx"),
        },
        "active_runtimes": runtimes,
    }
    if usage:
        out["colab_usage"] = usage
    return out


def sync_models(
    cfg: AppConfig,
    *,
    bucket: str = "",
    prefix: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    b = normalize_bucket(bucket or cfg.colab.gcs_bucket)
    if not b:
        raise ConfigError("missing GCS bucket (set colab.gcs_bucket or FANSUB_GCS_BUCKET)")
    pref = (prefix or cfg.colab.gcs_prefix or "fansub-cloud-cache").strip("/")
    h = home_dir()
    sources = [
        ("crispasr", h / ".cache" / "crispasr"),
        ("uvr-models", h / ".local" / "share" / "fansub-tools" / "uvr-models"),
        ("sherpa-onnx", h / "models" / "sherpa-onnx"),
    ]
    uploaded: list[str] = []
    skipped: list[str] = []
    for sub, src_dir in sources:
        if not src_dir.is_dir():
            continue
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_dir).as_posix()
            obj = f"{pref}/{sub}/{rel}"
            sz, exists = gcs_head_size(b, obj)
            if exists and sz == p.stat().st_size:
                skipped.append(obj)
                continue
            if not dry_run:
                gcs_upload_file(b, obj, p)
            uploaded.append(obj)
    return {"bucket": b, "prefix": pref, "uploaded": uploaded, "skipped": skipped, "dry_run": dry_run}


def _warm_audio_runtime(lease: RuntimeLease, bucket: str, prefix: str) -> None:
    url, tok = lease.refresh_conn()
    proxy_mkdir(url, tok, "content/fansub_job")
    if bucket:
        try:
            adc = default_tokens.get()
            proxy_put_bytes(url, tok, "content/fansub_job/.gcs_token", adc.encode("utf-8"), text_mode=True)
        except Exception:
            pass
    setup_code = f"""
import os, subprocess
from pathlib import Path
d = Path('/content/fansub_job')
done = d / 'setup.done'
if done.exists(): done.unlink()
script = '''import json, os, shutil, subprocess, tarfile, urllib.parse, urllib.request
from pathlib import Path
JOB = Path('/content/fansub_job')
CACHE = Path('/content/fansub-cache')
BIN_DIR = CACHE / 'bin'
for s in ('uvr-models', 'crispasr', 'sherpa-onnx', 'bin'):
    (CACHE / s).mkdir(parents=True, exist_ok=True)
gcs_bucket, gcs_prefix = {bucket!r}, {prefix!r}
tok_file = JOB / '.gcs_token'
tok = tok_file.read_text().strip() if tok_file.exists() else ''
if gcs_bucket and tok:
    params = urllib.parse.urlencode({{'prefix': gcs_prefix.strip('/') + '/'}})
    req = urllib.request.Request(f'https://storage.googleapis.com/storage/v1/b/{{gcs_bucket}}/o?{{params}}', headers={{'Authorization': f'Bearer {{tok}}'}})
    with urllib.request.urlopen(req, timeout=60) as resp:
        items = json.loads(resp.read().decode('utf-8')).get('items', [])
    for it in items:
        name = it['name']
        if name.endswith('/'): continue
        rel = name[len(gcs_prefix.strip('/')):].lstrip('/')
        dest = CACHE / rel
        sz = int(it.get('size', -1))
        if dest.exists() and dest.stat().st_size == sz:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.parse.quote(name, safe='')
        dreq = urllib.request.Request(f'https://storage.googleapis.com/storage/v1/b/{{gcs_bucket}}/o/{{q}}?alt=media', headers={{'Authorization': f'Bearer {{tok}}'}})
        with urllib.request.urlopen(dreq, timeout=300) as resp, open(dest, 'wb') as fh:
            shutil.copyfileobj(resp, fh)
archive = CACHE / 'bin' / 'crispasr-linux-x86_64-cuda13.tar.gz'
if archive.exists() and not list(BIN_DIR.rglob('crispasr')):
    with tarfile.open(archive, 'r:gz') as tf:
        tf.extractall(BIN_DIR)
for c in BIN_DIR.rglob('crispasr'):
    if c.is_file(): os.chmod(c, 0o755)
if not shutil.which('audio-separator'):
    if shutil.which('uv'):
        subprocess.run(['uv', 'pip', 'install', '--system', '-q', 'audio-separator[gpu]', 'sherpa-onnx', 'pyannote.audio'], check=True)
    else:
        subprocess.run(['pip', 'install', '-q', 'audio-separator[gpu]', 'sherpa-onnx', 'pyannote.audio'], check=True)
Path('/content/fansub_job/setup.done').write_text('OK')
print('SETUP_COMPLETE', flush=True)
'''
(d / 'setup_worker.py').write_text(script)
p = subprocess.Popen(['python3', '-u', str(d / 'setup_worker.py')], stdout=open(d / 'setup.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
print('SETUP_PID', p.pid, flush=True)
"""
    lease.exec(setup_code)
    _cloud_log("Warming persistent GCS cache -> NVMe (detached)...")
    while True:
        time.sleep(12)
        st = lease.exec(
            "from pathlib import Path\nimport subprocess\n"
            "d = Path('/content/fansub_job')\n"
            "done = (d / 'setup.done').read_text() if (d / 'setup.done').exists() else ''\n"
            "alive = subprocess.run(['pgrep', '-f', 'setup_worker.py'], capture_output=True, text=True).stdout.strip()\n"
            "tail = (d / 'setup.log').read_text(errors='replace').splitlines()[-2:] if (d / 'setup.log').exists() else []\n"
            "state = 'DONE' if done else ('RUN' if alive else 'DEAD')\n"
            "print('SETUP', state, '|', ' ; '.join(tail))"
        )
        _cloud_log(st.strip())
        if "SETUP DONE" in st:
            return
        if "SETUP DEAD" in st:
            raise ExternalToolError(f"Colab setup worker died without setup.done: {st.strip()}")


def run_audio(
    cfg: AppConfig,
    workdir: str | Path,
    *,
    gpu: str = "",
    lang: str = "en",
    backend: str = "qwen3-1.7b",
    quant: str = "f16",
    vocal_model: str = "vocals_mel_band_roformer.ckpt",
    beam_size: int = 0,
    use_vocal_stem: bool = False,
    glossary_path: str | Path = "",
    max_len: int = 44,
    bucket: str = "",
    skip_vocals: bool = False,
    skip_asr: bool = False,
    keep: bool = False,
    session: str = "",
    max_restarts: int = 0,
    force: bool = False,
    mcp_factory: Callable[[str], MCPClient] = MCPClient,
) -> dict[str, Any]:
    eff_gpu = (gpu or cfg.colab.gpu or "H100").upper()
    eff_restarts = max_restarts if max_restarts > 0 else max(1, cfg.colab.max_restarts)
    wd = Path(workdir).resolve()
    done_flag = wd / "cloud.done"

    if not needs_audio(wd, skip_vocals=skip_vocals, force=force):
        _cloud_log(f"Skipping {wd.name} (cloud.done checkpoint already complete)")
        done_obj = json.loads(done_flag.read_text(encoding="utf-8"))
        return {"workdir": str(wd), "skipped": True, "cloud_done": done_obj}

    src_video = ""
    meta_path = wd / "meta.json"
    if meta_path.is_file():
        src_video = Meta.model_validate_json(meta_path.read_text(encoding="utf-8")).path

    wav16 = wd / "audio_16k_pts.wav"
    wav44 = wd / "audio_44k_pts.wav"
    if (not src_video or not Path(src_video).is_file()) and (not skip_asr and not wav16.is_file()):
        raise FileNotFoundError(f"missing source video in meta.json and missing {wav16}")

    context = ""
    if glossary_path and Path(glossary_path).is_file():
        context = build_hotword_context(load_glossary(Path(glossary_path)), lang)

    gcs_bucket = normalize_bucket(bucket or cfg.colab.gcs_bucket)
    gcs_prefix = (cfg.colab.gcs_prefix or "fansub-cloud-cache").strip("/")

    ffmpeg = resolve_bin("ffmpeg")
    if not ffmpeg:
        raise ExternalToolError("ffmpeg binary not found in PATH")

    stage = wd / ".cloud_stage"
    stage.mkdir(parents=True, exist_ok=True)
    src_audio = stage / "source_audio.mka"
    if (
        src_video
        and Path(src_video).is_file()
        and (not src_audio.is_file() or src_audio.stat().st_size == 0)
    ):
            res = subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", src_video, "-vn", "-c:a", "copy", str(src_audio)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise ExternalToolError(f"ffmpeg extract .mka failed: {res.stderr.strip()}")

    job_cfg = {
        "lang": lang,
        "backend": backend,
        "quant": quant,
        "vocal_model": vocal_model,
        "beam_size": beam_size,
        "use_vocal_stem": use_vocal_stem,
        "max_len": max_len,
        "context": context,
        "skip_vocals": skip_vocals,
        "skip_asr": skip_asr,
        "gcs_bucket": gcs_bucket,
        "gcs_prefix": gcs_prefix,
        "hf_token": resolve_hf_token(cfg),
    }
    job_cfg_bytes = json.dumps(job_cfg, indent=2).encode("utf-8")
    worker_bytes = (WORKERS_DIR / "audio_worker.py").read_bytes()

    src_size = src_audio.stat().st_size if src_audio.is_file() else 0
    ep_key = f"{wd.name}:{src_size}"

    lease = RuntimeLease(
        mcp=mcp_factory(cfg.colab.project),
        state_path=wd / ".cloud_runtime.json",
        variant="VARIANT_GPU",
        accelerator=eff_gpu,
        explicit_runtime=session if session.startswith("runtimes/") else "",
        log_fn=_cloud_log,
    )
    t0 = time.monotonic()
    try:
        eff_gpu = acquire_with_gpu_fallback(lease, eff_gpu)
        while True:
            try:
                _warm_audio_runtime(lease, gcs_bucket, gcs_prefix)
                lease.exec(
                    "from pathlib import Path\n"
                    "d = Path('/content/fansub_job')\n"
                    "id_file = d / 'episode_key.txt'\n"
                    "prev = id_file.read_text().strip() if id_file.exists() else ''\n"
                    f"if prev != {ep_key!r}:\n"
                    "    for p in d.iterdir():\n"
                    "        if p.name in ('setup.done', 'setup.log', 'setup_worker.py', '.gcs_token'): continue\n"
                    "        if p.is_file(): p.unlink()\n"
                    f"    id_file.write_text({ep_key!r})\n"
                )
                url, tok = lease.refresh_conn()
                proxy_put_bytes(url, tok, "content/fansub_job/job_config.json", job_cfg_bytes, text_mode=True)
                proxy_put_bytes(url, tok, "content/fansub_job/audio_worker.py", worker_bytes, text_mode=True)
                if src_audio.is_file():
                    lease.upload_chunked(src_audio, "content/fansub_job/source_audio.mka", 4)
                else:
                    if not skip_asr and wav16.is_file():
                        fl = stage / "audio_16k.flac"
                        res = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(wav16), "-ac", "1", "-ar", "16000", str(fl)], capture_output=True, text=True, check=False)
                        if res.returncode != 0:
                            raise ExternalToolError(f"encode audio_16k.flac failed: {res.stderr.strip()}")
                        lease.upload_chunked(fl, "content/fansub_job/audio_16k.flac", 4)
                    if not skip_vocals and wav44.is_file():
                        fl = stage / "audio_44k.flac"
                        res = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(wav44), "-ac", "2", "-ar", "44100", str(fl)], capture_output=True, text=True, check=False)
                        if res.returncode != 0:
                            raise ExternalToolError(f"encode audio_44k.flac failed: {res.stderr.strip()}")
                        lease.upload_chunked(fl, "content/fansub_job/audio_44k.flac", 4)

                launch = lease.exec(
                    "import subprocess\nfrom pathlib import Path\n"
                    "d = Path('/content/fansub_job')\n"
                    "for f in ('worker.done', 'summary.json'):\n"
                    "    p = d / f\n    if p.exists(): p.unlink()\n"
                    "p = subprocess.Popen(['python3', '-u', str(d / 'audio_worker.py')], stdout=open(d / 'worker.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                    "print('LAUNCHED_PID', p.pid)"
                )
                _cloud_log(launch)

                summary: dict[str, Any] = {}
                while True:
                    time.sleep(20)
                    poll = lease.exec(
                        "from pathlib import Path\nimport subprocess\n"
                        "d = Path('/content/fansub_job')\n"
                        "done = (d / 'summary.json').read_text() if (d / 'summary.json').exists() else ''\n"
                        "alive = subprocess.run(['pgrep', '-f', 'audio_worker.py'], capture_output=True, text=True).stdout.strip()\n"
                        "tail = (d / 'worker.log').read_text(errors='replace').splitlines()[-2:] if (d / 'worker.log').exists() else []\n"
                        "gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()\n"
                        "print('STATE', 'DONE' if done else ('RUN' if alive else 'DEAD'), gpu, ' | '.join(tail))\n"
                        "if done: print('SUMMARY_JSON:' + done)"
                    )
                    sum_raw = ""
                    state_line = ""
                    if "SUMMARY_JSON:" in poll:
                        sum_raw = poll.split("SUMMARY_JSON:", 1)[1].strip()
                    for ln in poll.splitlines():
                        if ln.startswith("STATE "):
                            state_line = ln
                    if state_line:
                        _cloud_log(f"{wd.name} | {state_line}")
                    if sum_raw:
                        summary = json.loads(sum_raw)
                        break
                    if "STATE DEAD" in state_line:
                        raise ExternalToolError(f"Colab audio worker died without summary.json: {poll}")

                url, tok = lease.refresh_conn()
                if not skip_vocals:
                    voc_flac = stage / "vocals_16k.flac"
                    proxy_download_file(url, tok, "content/fansub_job/vocals_16k.flac", voc_flac)
                    voc_tmp = wd / "vocals_16k.tmp.wav"
                    res = subprocess.run(
                        [ffmpeg, "-y", "-v", "error", "-i", str(voc_flac), "-ac", "1", "-ar", "16000", str(voc_tmp)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if res.returncode != 0:
                        raise ExternalToolError(f"decode vocals_16k.wav failed: {res.stderr.strip()}")
                    os.replace(voc_tmp, wd / "vocals_16k.wav")

                if not skip_asr:
                    srt_b, ok_s = proxy_get_bytes(url, tok, "content/fansub_job/asr_raw.srt")
                    json_b, ok_j = proxy_get_bytes(url, tok, "content/fansub_job/asr_raw.json")
                    if not ok_s or not ok_j:
                        raise ExternalToolError("missing asr_raw.srt or asr_raw.json on runtime")
                    atomic_write_bytes(wd / "asr_raw.srt", srt_b)
                    atomic_write_bytes(wd / "asr_raw.json", json_b)
                    cues = parse_asr_outputs(wd / "asr_raw.srt", wd / "asr_raw.json", context)
                    atomic_write_json(wd / "asr_cues.json", [c.model_dump() for c in cues])

                for opt_name in ("speaker_segments.json", "voice_embeddings.json"):
                    ob, ok_o = proxy_get_bytes(url, tok, f"content/fansub_job/{opt_name}")
                    if ok_o and ob:
                        atomic_write_bytes(wd / opt_name, ob)

                atomic_write_json(
                    done_flag,
                    {
                        "runtime": lease.runtime_name,
                        "gpu": eff_gpu,
                        "lang": lang,
                        "restarts": lease.restarts,
                        "elapsed": int(time.monotonic() - t0),
                        "summary": summary,
                        "updated_at": int(time.time()),
                    },
                )
                shutil.rmtree(stage, ignore_errors=True)
                return {
                    "workdir": str(wd),
                    "runtime": lease.runtime_name,
                    "kept": keep,
                    "restarts": lease.restarts,
                    "elapsed_s": int(time.monotonic() - t0),
                    "summary": summary,
                }
            except Exception as exc:
                if is_runtime_lost(exc) and lease.restarts < eff_restarts:
                    _cloud_log(f"Recoverable runtime error: {exc}")
                    lease.recover(eff_restarts)
                    continue
                raise
    finally:
        lease.release(keep)


def run_cloud_translate(
    cfg: AppConfig,
    workdirs: list[str | Path],
    glossary_path: str | Path,
    *,
    model: str = "",
    workers: int = 0,
    batch_size: int = 0,
    skip_web_verify: bool = False,
    variant: str = "VARIANT_CPU",
    gpu: str = "H100",
    session: str = "",
    keep: bool = False,
    max_restarts: int = 0,
    force: bool = False,
    mcp_factory: Callable[[str], MCPClient] = MCPClient,
) -> dict[str, Any]:
    eff_model = model or cfg.llm.model
    eff_workers = workers if workers > 0 else max(1, cfg.llm.workers)
    eff_batch = batch_size if batch_size > 0 else max(1, cfg.llm.batch_size)
    eff_restarts = max_restarts if max_restarts > 0 else max(1, cfg.colab.max_restarts)

    wds = [Path(w).resolve() for w in workdirs]
    pending = [wd for wd in wds if force or not (wd / "dialogue_final_zh.json").is_file()]
    if not pending:
        return {"skipped": True, "episodes": [wd.name for wd in wds]}

    api_key = resolve_llm_api_key(cfg)
    if not api_key:
        raise ConfigError("missing LLM API key (configure ~/.config/fansub/config.json or FANSUB_LLM_API_KEY)")
    search_key, search_url = resolve_search_config(cfg)
    glossary_bytes = Path(glossary_path).read_bytes()

    # Validate dialogue_unified.json locally before allocating any Colab runtime.
    tag_to_wd: dict[str, Path] = {}
    dialogue_by_tag: dict[str, bytes] = {}
    tags: list[str] = []
    for idx, wd in enumerate(pending):
        du_path = wd / "dialogue_unified.json"
        du_bytes = du_path.read_bytes()
        for row in json.loads(du_bytes.decode("utf-8")):
            DialogueUnifiedCue.model_validate(row)
        tag = f"ep{idx:02d}_{wd.name}"
        tag_to_wd[tag] = wd
        dialogue_by_tag[tag] = du_bytes
        tags.append(tag)

    worker_bytes = (WORKERS_DIR / "translate_worker.py").read_bytes()
    lease = RuntimeLease(
        mcp=mcp_factory(cfg.colab.project),
        state_path=pending[0] / ".cloud_tr_runtime.json",
        variant=variant,
        accelerator=gpu.upper() if variant == "VARIANT_GPU" else "",
        explicit_runtime=session if session.startswith("runtimes/") else "",
        log_fn=_cloud_log,
    )
    t0 = time.monotonic()
    pulled_shards: set[str] = set()
    try:
        if variant == "VARIANT_GPU":
            acquire_with_gpu_fallback(lease, gpu)
        else:
            lease.acquire()

        while True:
            try:
                url, tok = lease.refresh_conn()
                proxy_mkdir(url, tok, "content/fansub_tr")
                auth_bytes = json.dumps(
                    {"key": api_key, "search_api_key": search_key, "search_base_url": search_url}
                ).encode("utf-8")
                proxy_put_bytes(url, tok, "content/fansub_tr/.auth.json", auth_bytes, text_mode=True)
                proxy_put_bytes(url, tok, "content/fansub_tr/glossary.json", glossary_bytes, text_mode=True)
                proxy_put_bytes(url, tok, "content/fansub_tr/worker.py", worker_bytes, text_mode=True)

                for tag in tags:
                    wd = tag_to_wd[tag]
                    proxy_mkdir(url, tok, f"content/fansub_tr/{tag}")
                    proxy_mkdir(url, tok, f"content/fansub_tr/{tag}/batches")
                    proxy_put_bytes(url, tok, f"content/fansub_tr/{tag}/dialogue_unified.json", dialogue_by_tag[tag], text_mode=True)
                    for extra in ("graphics_unified.json", "verified_terms.json", "shot_vlm_map.json"):
                        ep_file = wd / extra
                        if ep_file.is_file():
                            proxy_put_bytes(url, tok, f"content/fansub_tr/{tag}/{extra}", ep_file.read_bytes(), text_mode=True)
                    for bf in sorted((wd / "batches").glob("p[12]_*.json")):
                        proxy_put_bytes(url, tok, f"content/fansub_tr/{tag}/batches/{bf.name}", bf.read_bytes(), text_mode=True)

                job_bytes = json.dumps(
                    {
                        "episodes": tags,
                        "model": eff_model,
                        "workers": eff_workers,
                        "batch_size": eff_batch,
                        "skip_web_verify": skip_web_verify,
                        "llm": cfg.llm.model_dump(mode="json", exclude={"api_key"}),
                    }
                ).encode("utf-8")
                proxy_put_bytes(url, tok, "content/fansub_tr/job.json", job_bytes, text_mode=True)

                launch = lease.exec(
                    "import os, subprocess\n"
                    "for f in ('/content/fansub_tr/all.done', '/content/fansub_tr/status.json'):\n"
                    "    if os.path.exists(f): os.remove(f)\n"
                    "os.chmod('/content/fansub_tr/.auth.json', 0o600)\n"
                    "p = subprocess.Popen(['python3', '-u', '/content/fansub_tr/worker.py'], stdout=open('/content/fansub_tr/worker.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                    "print('LAUNCHED_PID', p.pid)"
                )
                _cloud_log(f"Cloud translate launched ({len(tags)} ep, workers={eff_workers}): {launch}")

                status_obj: dict[str, Any] = {}
                while True:
                    time.sleep(15)
                    u, t = lease.refresh_conn()
                    raw_st, ok_st = proxy_get_bytes(u, t, "content/fansub_tr/status.json")
                    if ok_st and raw_st:
                        st = json.loads(raw_st.decode("utf-8"))
                        _cloud_log(
                            f"TR | stage={st.get('stage')} p1={st.get('done_p1_shards')}/{st.get('total_p1_shards')} "
                            f"p2={st.get('done_p2_shards')}/{st.get('total_p2_shards')}"
                        )
                        for rel in st.get("completed_shards") or []:
                            if not isinstance(rel, str) or rel in pulled_shards or "/" not in rel:
                                continue
                            tag, sub_rel = rel.split("/", 1)
                            wd_dst = tag_to_wd.get(tag)
                            if wd_dst is None:
                                continue
                            b, ok_b = proxy_get_bytes(u, t, f"content/fansub_tr/{rel}")
                            if ok_b:
                                atomic_write_bytes(wd_dst / sub_rel, b)
                                pulled_shards.add(rel)

                    done_raw, ok_done = proxy_get_bytes(u, t, "content/fansub_tr/all.done")
                    if ok_done:
                        status_obj = json.loads(done_raw.decode("utf-8")) if done_raw else {}
                        break
                    alive = lease.exec(
                        "import subprocess\n"
                        "print(subprocess.run(['pgrep','-f','fansub_tr/worker.py'], capture_output=True, text=True).stdout.strip() or 'DEAD')"
                    )
                    if alive.strip() == "DEAD":
                        done_raw, ok_done = proxy_get_bytes(u, t, "content/fansub_tr/all.done")
                        if ok_done:
                            status_obj = json.loads(done_raw.decode("utf-8")) if done_raw else {}
                            break
                        wlog, _ = proxy_get_bytes(u, t, "content/fansub_tr/worker.log")
                        raise ExternalToolError(f"cloud translate worker died: {wlog.decode('utf-8', errors='replace')}")

                url, tok = lease.refresh_conn()
                for tag in tags:
                    wd = tag_to_wd[tag]
                    for fname in ("verified_terms.json", "dialogue_final_zh.json", "graphics_final_zh.json"):
                        b, ok = proxy_get_bytes(url, tok, f"content/fansub_tr/{tag}/{fname}")
                        if ok:
                            if fname == "graphics_final_zh.json" and (wd / fname).is_file():
                                continue
                            atomic_write_bytes(wd / fname, b)

                return {
                    "runtime": lease.runtime_name,
                    "episodes": tags,
                    "restarts": lease.restarts,
                    "elapsed_s": int(time.monotonic() - t0),
                    "status": status_obj,
                    "shards_out": len(pulled_shards),
                }
            except Exception as exc:
                if is_runtime_lost(exc) and lease.restarts < eff_restarts:
                    _cloud_log(f"Translate runtime lost ({exc}), restarting from shard checkpoints...")
                    lease.recover(eff_restarts)
                    continue
                raise
    finally:
        lease.release(keep)


def run_pipeline(
    cfg: AppConfig,
    workdirs: list[str | Path],
    glossary_path: str | Path,
    *,
    gpu: str = "",
    lang: str = "en",
    model: str = "",
    workers: int = 0,
    batch_size: int = 0,
    mode: str = "raw",
    out_ass: str = "",
    skip_web_verify: bool = False,
    max_restarts: int = 0,
    keep_workdir: bool = False,
    mcp_factory: Callable[[str], MCPClient] = MCPClient,
    audio_step: Callable[..., dict[str, Any]] = run_audio,
    translate_step: Callable[..., dict[str, Any]] = run_cloud_translate,
) -> dict[str, Any]:
    wds = [Path(w).resolve() for w in workdirs]
    if out_ass and len(wds) > 1:
        raise ConfigError(f"--out is only valid for a single workdir, got {len(wds)}")

    last_audio_idx = -1
    for idx, wd in enumerate(wds):
        if needs_audio(wd, skip_vocals=False, force=False):
            last_audio_idx = idx

    audio_results: dict[str, Any] = {}
    active_rt = ""
    try:
        for idx, wd in enumerate(wds):
            keep_rt = idx < last_audio_idx
            try:
                res = audio_step(
                    cfg,
                    wd,
                    gpu=gpu or cfg.colab.gpu,
                    lang=lang,
                    glossary_path=glossary_path,
                    session=active_rt,
                    keep=keep_rt,
                    max_restarts=max_restarts,
                    mcp_factory=mcp_factory,
                )
            except Exception:
                st_file = wd / ".cloud_runtime.json"
                if st_file.is_file():
                    try:
                        st = json.loads(st_file.read_text(encoding="utf-8"))
                        if st.get("runtime_name"):
                            active_rt = str(st["runtime_name"])
                    except (OSError, json.JSONDecodeError):
                        pass
                raise
            audio_results[wd.name] = res
            skipped = bool(res.get("skipped"))
            if keep_rt:
                if res.get("runtime"):
                    active_rt = str(res["runtime"])
            elif not skipped:
                # run_audio's finally only releases active_rt when it did not short-circuit on cloud.done.
                active_rt = ""

        if active_rt:
            mcp_factory(cfg.colab.project).delete_runtime(active_rt, allow_missing=True)
            active_rt = ""
    finally:
        if active_rt:
            with contextlib.suppress(Exception):
                mcp_factory(cfg.colab.project).delete_runtime(active_rt, allow_missing=True)

    for wd in wds:
        if not (wd / "dialogue_unified.json").is_file():
            run_fuse(wd, glossary_path, skip_sheets=True)

    tr_res = translate_step(
        cfg,
        wds,
        glossary_path,
        model=model,
        workers=workers,
        batch_size=batch_size,
        skip_web_verify=skip_web_verify,
        variant="VARIANT_CPU",
        max_restarts=max_restarts,
        mcp_factory=mcp_factory,
    )

    built: dict[str, Any] = {}
    parents: set[Path] = set()
    for wd in wds:
        parents.add(wd.parent)
        meta = Meta.model_validate_json((wd / "meta.json").read_text(encoding="utf-8"))
        vpath = Path(meta.path)
        target_ass = Path(out_ass).resolve() if out_ass else vpath.with_suffix(".ass")
        if not target_ass.is_file():
            run_build(wd, glossary_path, target_ass, mode=mode, source_sub="auto", title=vpath.stem)
        rep = run_verify(vpath, target_ass, glossary_path, outdir=wd / "verify_renders", samples=4)
        built[wd.name] = {"ass": str(target_ass), "passed": rep.passed, "overlaps": rep.same_layer_overlaps}
        if not keep_workdir and rep.passed:
            shutil.rmtree(wd, ignore_errors=True)

    if not keep_workdir:
        for parent in parents:
            if parent.name == "_sub_work" and parent.is_dir():
                remaining = [p.name for p in parent.iterdir() if p.name != "glossary.json"]
                if not remaining:
                    shutil.rmtree(parent, ignore_errors=True)

    return {"audio": audio_results, "translate": tr_res, "built": built}


def stop(
    cfg: AppConfig,
    *,
    session: str = "",
    stop_all: bool = False,
    mcp_factory: Callable[[str], MCPClient] = MCPClient,
) -> dict[str, Any]:
    mcp = mcp_factory(cfg.colab.project)
    deleted: list[str] = []
    if stop_all:
        for rt in mcp.list_runtimes():
            name = str(rt.get("name") or "")
            if name:
                mcp.delete_runtime(name, allow_missing=True)
                deleted.append(name)
        return {"deleted": deleted}
    if not session:
        raise ConfigError("pass --session runtimes/... or --all")
    mcp.delete_runtime(session, allow_missing=True)
    return {"deleted": [session]}
