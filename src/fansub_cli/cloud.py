from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .asr import build_hotword_context, parse_asr_outputs
from .colab_mcp import (
    DEFAULT_PROJECT,
    STATE_FILENAME,
    RuntimeLease,
    delete_runtime,
    get_adc_token,
    is_runtime_lost,
    list_runtimes,
    proxy_download_file,
    proxy_get_bytes,
    proxy_mkdir,
    proxy_put_bytes,
)
from .config import VENDOR_ANYSEARCH_PY, load_config, resolve_llm_api_key

COLAB_BIN = os.path.expanduser("~/.local/bin/colab")
CLOUD_CONFIG_PATH = Path(os.path.expanduser("~/.config/fansub-cloud.json"))
DEFAULT_PREFIX = "fansub-cloud-cache"
WORKER_PATH = Path(__file__).with_name("cloud_worker.py")
TRANSLATE_WORKER_PATH = Path(__file__).with_name("cloud_translate_worker.py")
ANYSEARCH_PY = VENDOR_ANYSEARCH_PY if VENDOR_ANYSEARCH_PY.exists() else (Path.home() / ".agents" / "skills" / "anysearch" / "scripts" / "anysearch_cli.py")

LOCAL_MODEL_DIRS = {
    "crispasr": Path(os.path.expanduser("~/.cache/crispasr")),
    "uvr-models": Path(os.path.expanduser("~/.local/share/fansub-tools/uvr-models")),
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [fansub-cloud] {msg}", flush=True)


def _colab_cmd(*args: str) -> list[str]:
    return [COLAB_BIN, "--auth=adc", *args]


def load_cloud_config() -> dict:
    if CLOUD_CONFIG_PATH.exists():
        return json.loads(CLOUD_CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def save_cloud_config(cfg: dict) -> None:
    CLOUD_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLOUD_CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(CLOUD_CONFIG_PATH, 0o600)


def _gcs_head_size(bucket: str, obj_name: str, token: str) -> int | None:
    quoted = urllib.parse.quote(obj_name, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quoted}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            return int(meta.get("size", -1))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _gcs_upload_file(bucket: str, obj_name: str, local_path: Path, token: str) -> None:
    params = urllib.parse.urlencode({"uploadType": "media", "name": obj_name})
    url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{params}"
    size = local_path.stat().st_size
    with open(local_path, "rb") as fh:
        req = urllib.request.Request(
            url,
            data=fh,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(size),
            },
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            resp.read()


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def cloud_status() -> dict:
    usage = subprocess.run(_colab_cmd("usage"), capture_output=True, text=True)
    cfg = load_cloud_config()
    project = cfg.get("project") or DEFAULT_PROJECT
    try:
        runtimes = list_runtimes(project=project)
    except Exception as exc:
        runtimes = [{"error": str(exc)}]
    return {
        "config_path": str(CLOUD_CONFIG_PATH),
        "config": cfg,
        "local_models_mb": {
            key: round(sum(f.stat().st_size for f in d.iterdir() if f.is_file()) / 1e6, 1)
            if d.exists()
            else 0.0
            for key, d in LOCAL_MODEL_DIRS.items()
        },
        "active_runtimes": runtimes,
        "colab_usage": usage.stdout.strip() or usage.stderr.strip(),
    }


def cloud_sync_models(
    bucket: str | None = None,
    prefix: str = DEFAULT_PREFIX,
    dry_run: bool = False,
    save_default: bool = True,
) -> dict:
    cfg = load_cloud_config()
    target_bucket = (bucket or cfg.get("gcs_bucket") or "").replace("gs://", "").strip("/")
    if not target_bucket:
        raise ValueError("No GCS bucket provided. Pass --bucket <name> or configure ~/.config/fansub-cloud.json.")

    files_to_sync: list[tuple[str, Path]] = []
    for sub, local_dir in LOCAL_MODEL_DIRS.items():
        if not local_dir.exists():
            continue
        for f in sorted(local_dir.iterdir()):
            if f.is_file() and not f.name.endswith(".src"):
                obj_name = f"{prefix.strip('/')}/{sub}/{f.name}"
                files_to_sync.append((obj_name, f))

    uploaded: list[dict] = []
    skipped: list[str] = []
    if not dry_run:
        token = get_adc_token(force_refresh=True)
        for obj_name, local_path in files_to_sync:
            local_size = local_path.stat().st_size
            remote_size = _gcs_head_size(target_bucket, obj_name, token)
            if remote_size == local_size:
                skipped.append(obj_name)
                continue
            _gcs_upload_file(target_bucket, obj_name, local_path, token)
            uploaded.append({"object": obj_name, "mb": round(local_size / 1e6, 1)})
        if save_default:
            cfg["gcs_bucket"] = target_bucket
            cfg["gcs_prefix"] = prefix.strip("/")
            save_cloud_config(cfg)
    else:
        for obj_name, local_path in files_to_sync:
            uploaded.append({"object": obj_name, "mb": round(local_path.stat().st_size / 1e6, 1), "dry_run": True})

    return {
        "bucket": f"gs://{target_bucket}/{prefix.strip('/')}",
        "uploaded": uploaded,
        "skipped": skipped,
        "total_files": len(files_to_sync),
    }


def cloud_stop(session: str | None = None, stop_all: bool = False) -> dict:
    cfg = load_cloud_config()
    project = cfg.get("project") or DEFAULT_PROJECT
    deleted: list[str] = []
    errors: list[str] = []
    if stop_all:
        for rt in list_runtimes(project=project):
            name = rt.get("name")
            if not name:
                continue
            try:
                delete_runtime(name, project=project, allow_missing=True)
                deleted.append(name)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        return {"deleted": deleted, "errors": errors}
    if session and session.startswith("runtimes/"):
        delete_runtime(session, project=project, allow_missing=True)
        return {"deleted": [session], "errors": []}
    cmd = _colab_cmd("stop")
    if session:
        cmd.extend(["-s", session])
    res = subprocess.run(cmd, capture_output=True, text=True)
    return {"returncode": res.returncode, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()}


def _warm_audio_runtime(lease: RuntimeLease, gcs_bucket: str, gcs_prefix: str) -> None:
    """Warm GCS model cache + CUDA 13 crispASR + audio-separator[gpu] (idempotent)."""
    url, tok = lease.refresh_conn()
    proxy_mkdir(url, tok, "content/fansub_job")
    if gcs_bucket:
        adc_tok = get_adc_token(force_refresh=True)
        proxy_put_bytes(url, tok, "content/fansub_job/.gcs_token", adc_tok.encode("utf-8"))

    # Reuse the verified GCS warm logic inside Colab detached from SSE drops
    setup_code = f"""
import subprocess
from pathlib import Path

d = Path("/content/fansub_job")
d.mkdir(parents=True, exist_ok=True)
done = d / "setup.done"
if done.exists(): done.unlink()

script = '''
import json, os, shutil, subprocess, tarfile, urllib.parse, urllib.request
from pathlib import Path

CACHE = Path("/content/fansub-cache")
UVR = CACHE / "uvr-models"
CRISPASR_MODELS = CACHE / "crispasr"
BIN_DIR = CACHE / "bin_cuda13"
for dd in (UVR, CRISPASR_MODELS, BIN_DIR):
    dd.mkdir(parents=True, exist_ok=True)

tok_path = Path("/content/fansub_job/.gcs_token")
if tok_path.exists() and "{gcs_bucket}":
    tok = tok_path.read_text().strip()
    tok_path.unlink()
    params = urllib.parse.urlencode({{"prefix": "{gcs_prefix}/"}})
    req = urllib.request.Request(
        f"https://storage.googleapis.com/storage/v1/b/{gcs_bucket}/o?{{params}}",
        headers={{"Authorization": f"Bearer {{tok}}"}},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        items = json.loads(r.read().decode()).get("items", [])
    for it in items:
        name = it["name"]
        if name.endswith("/"): continue
        rel = name[len("{gcs_prefix}/"):]
        dest = CACHE / rel
        sz = int(it.get("size", -1))
        if dest.exists() and dest.stat().st_size == sz:
            print(f"CACHED: {{rel}}", flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.parse.quote(name, safe="")
        dreq = urllib.request.Request(
            f"https://storage.googleapis.com/storage/v1/b/{gcs_bucket}/o/{{q}}?alt=media",
            headers={{"Authorization": f"Bearer {{tok}}"}},
        )
        with urllib.request.urlopen(dreq, timeout=300) as resp, open(dest, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        print(f"GCS->NVMe: {{rel}} ({{dest.stat().st_size / 1e6:.1f}} MB)", flush=True)

archive = CACHE / "bin/crispasr-linux-x86_64-cuda13.tar.gz"
if archive.exists() and not list(BIN_DIR.rglob("crispasr")):
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(BIN_DIR)
for c in BIN_DIR.rglob("crispasr"):
    if c.is_file():
        os.chmod(c, 0o755)

if not shutil.which("audio-separator"):
    if shutil.which("uv"):
        subprocess.run(["uv", "pip", "install", "--system", "-q", "audio-separator[gpu]"], check=True)
    else:
        subprocess.run(["pip", "install", "-q", "audio-separator[gpu]"], check=True)
Path("/content/fansub_job/setup.done").write_text("OK")
print("SETUP_COMPLETE", flush=True)
'''
(d / "setup_worker.py").write_text(script)
p = subprocess.Popen(["python3", "-u", str(d / "setup_worker.py")], stdout=open(d / "setup.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
print("SETUP_PID", p.pid, flush=True)
"""
    lease.exec(setup_code, timeout=60)
    _log("Warming persistent GCS cache -> NVMe (detached)...")
    while True:
        time.sleep(12)
        st = lease.exec(
            """
from pathlib import Path
d = Path("/content/fansub_job")
done = (d / "setup.done").read_text() if (d / "setup.done").exists() else ""
tail = (d / "setup.log").read_text(errors="replace").splitlines()[-2:] if (d / "setup.log").exists() else []
print("SETUP", "DONE" if done else "RUN", "|", " ; ".join(tail))
""",
            timeout=60,
        )
        _log(st.strip())
        if "SETUP DONE" in st:
            break


def run_cloud_audio(
    workdir: str,
    gpu: str = "H100",
    lang: str = "en",
    backend: str = "qwen3-1.7b",
    quant: str = "f16",
    vocal_model: str = "vocals_mel_band_roformer.ckpt",
    beam_size: int = 0,
    use_vocal_stem: bool = False,
    glossary_path: str | None = None,
    max_len: int = 44,
    bucket: str | None = None,
    skip_vocals: bool = False,
    skip_asr: bool = False,
    keep: bool = False,
    session: str | None = None,
    max_restarts: int = 3,
    force: bool = False,
) -> dict:
    """Run RoFormer vocal separation + CUDA 13 CrispASR on Colab GPU with automatic restart recovery."""
    wd = Path(workdir).expanduser().resolve()
    done_flag = wd / "cloud.done"
    if (not force) and done_flag.exists() and (wd / "asr_cues.json").exists():
        if skip_vocals or (wd / "vocals_16k.wav").exists():
            _log(f"Skipping {wd.name} (cloud.done checkpoint already complete)")
            return {"workdir": str(wd), "skipped": True, "cloud_done": json.loads(done_flag.read_text(encoding="utf-8"))}

    meta_path = wd / "meta.json"
    src_video = json.loads(meta_path.read_text(encoding="utf-8")).get("path") if meta_path.exists() else None
    wav16 = wd / "audio_16k_pts.wav"
    wav44 = wd / "audio_44k_pts.wav"
    if (not src_video or not os.path.exists(src_video)) and (not skip_asr and not wav16.exists()):
        raise FileNotFoundError(f"Missing source video in {meta_path} and missing {wav16}")

    glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8")) if glossary_path and os.path.exists(glossary_path) else {}
    ctx = build_hotword_context(glossary, lang=lang)

    cfg = load_cloud_config()
    project = cfg.get("project") or DEFAULT_PROJECT
    gcs_bucket = (bucket or cfg.get("gcs_bucket") or "").replace("gs://", "").strip("/")
    gcs_prefix = (cfg.get("gcs_prefix") or DEFAULT_PREFIX).strip("/")

    stage = wd / ".cloud_stage"
    stage.mkdir(parents=True, exist_ok=True)
    # Matroska audio (.mka) stream-copies any codec (AAC, Opus, Vorbis, FLAC, MP3) without re-encoding.
    src_audio = stage / "source_audio.mka"
    if src_video and os.path.exists(src_video) and (not src_audio.exists() or src_audio.stat().st_size == 0):
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src_video), "-vn", "-c:a", "copy", str(src_audio)],
            check=True,
        )

    job_cfg = {
        "lang": lang,
        "backend": backend,
        "quant": quant,
        "vocal_model": vocal_model,
        "beam_size": beam_size,
        "use_vocal_stem": use_vocal_stem,
        "max_len": max_len,
        "context": ctx,
        "skip_vocals": skip_vocals,
        "skip_asr": skip_asr,
        "gcs_bucket": gcs_bucket,
        "gcs_prefix": gcs_prefix,
    }
    job_cfg_path = stage / "job_config.json"
    job_cfg_path.write_text(json.dumps(job_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    explicit_rt = session if (session and session.startswith("runtimes/")) else None
    lease = RuntimeLease(
        state_path=wd / STATE_FILENAME,
        variant="VARIANT_GPU",
        accelerator=gpu,
        project=project,
        explicit_runtime=explicit_rt,
        log_fn=_log,
    )

    t0 = time.time()
    try:
        lease.acquire()
        while True:
            try:
                _warm_audio_runtime(lease, gcs_bucket, gcs_prefix)
                # Clear per-episode outputs when reusing a warm runtime for a different episode,
                # while keeping checkpoints intact across restarts of the same episode.
                ep_key = f"{wd.name}:{src_audio.stat().st_size if src_audio.exists() else 0}"
                lease.exec(
                    f"""
from pathlib import Path
d = Path('/content/fansub_job')
id_file = d / 'episode_key.txt'
prev = id_file.read_text().strip() if id_file.exists() else ''
if prev != {ep_key!r}:
    for p in d.iterdir():
        if p.name in ('setup.done', 'setup.log', 'setup_worker.py'):
            continue
        if p.is_file():
            p.unlink()
    id_file.write_text({ep_key!r})
    print('RESET_JOB_DIR', {ep_key!r})
else:
    print('RESUME_JOB_DIR', {ep_key!r})
""",
                    timeout=60,
                )
                url, tok = lease.refresh_conn()
                proxy_put_bytes(url, tok, "content/fansub_job/job_config.json", job_cfg_path.read_bytes(), fmt="text")
                proxy_put_bytes(url, tok, "content/fansub_job/cloud_worker.py", WORKER_PATH.read_bytes(), fmt="text")
                if src_audio.exists():
                    lease.upload_chunked(src_audio, "content/fansub_job/source_audio.mka", chunk_mb=4)
                else:
                    if not skip_asr and wav16.exists():
                        flac16 = stage / "audio_16k.flac"
                        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav16), "-ac", "1", "-ar", "16000", str(flac16)], check=True)
                        lease.upload_chunked(flac16, "content/fansub_job/audio_16k.flac", chunk_mb=4)
                    if not skip_vocals and wav44.exists():
                        flac44 = stage / "audio_44k.flac"
                        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav44), "-ac", "2", "-ar", "44100", str(flac44)], check=True)
                        lease.upload_chunked(flac44, "content/fansub_job/audio_44k.flac", chunk_mb=4)

                # Launch detached worker so SSE disconnects never kill GPU progress
                launch = lease.exec(
                    """
import os, subprocess
from pathlib import Path
d = Path('/content/fansub_job')
for f in ('worker.done', 'summary.json'):
    p = d / f
    if p.exists(): p.unlink()
p = subprocess.Popen(
    ['python3', '-u', str(d / 'cloud_worker.py')],
    stdout=open(d / 'worker.log', 'w'),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print('LAUNCHED_PID', p.pid)
""",
                    timeout=60,
                )
                _log(launch.strip())

                summary: dict = {}
                while True:
                    time.sleep(20)
                    poll = lease.exec(
                        """
from pathlib import Path
import os, subprocess
d = Path('/content/fansub_job')
s = (d / 'summary.json').read_text() if (d / 'summary.json').exists() else ''
alive = subprocess.getoutput('pgrep -f cloud_worker.py').strip()
tail = ''
if (d / 'worker.log').exists():
    tail = ' | '.join((d / 'worker.log').read_text(errors='replace').splitlines()[-2:])
gpu = subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader').strip()
print('STATE', 'DONE' if s else ('RUN' if alive else 'DEAD'), gpu, tail)
if s: print('SUMMARY_JSON=' + s.replace('\\n', ' '))
""",
                        timeout=60,
                    )
                    first_line = poll.splitlines()[0] if poll else ""
                    _log(f"{wd.name} | {first_line}")
                    if "STATE DONE" in first_line:
                        for ln in poll.splitlines():
                            if ln.startswith("SUMMARY_JSON="):
                                summary = json.loads(ln.split("=", 1)[1])
                        break
                    if "STATE DEAD" in first_line:
                        raise RuntimeError(f"Remote cloud_worker exited unexpectedly:\n{poll[-800:]}")

                url, tok = lease.refresh_conn()
                result: dict = {
                    "runtime": lease.runtime_name,
                    "gpu": gpu,
                    "restarts": lease.restarts,
                    "kept": keep,
                    "remote": summary,
                }
                if not skip_vocals:
                    dl_voc = stage / "vocals_16k.flac"
                    proxy_download_file(url, tok, "content/fansub_job/vocals_16k.flac", dl_voc)
                    out_voc = wd / "vocals_16k.wav"
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(dl_voc), "-ac", "1", "-ar", "16000", str(out_voc)], check=True)
                    result["vocals_wav"] = str(out_voc)

                if not skip_asr:
                    srt_file = wd / "asr_raw.srt"
                    json_file = wd / "asr_raw.json"
                    proxy_download_file(url, tok, "content/fansub_job/asr_raw.srt", srt_file)
                    proxy_download_file(url, tok, "content/fansub_job/asr_raw.json", json_file)
                    cues = parse_asr_outputs(srt_file, json_file, ctx=ctx)
                    _atomic_write_json(wd / "asr_cues.json", cues)
                    result["asr_cues"] = len(cues)

                _atomic_write_json(done_flag, {"wall_sec": round(time.time() - t0, 1), "restarts": lease.restarts, **result})
                shutil.rmtree(stage, ignore_errors=True)
                return result
            except Exception as exc:
                if is_runtime_lost(exc) and lease.restarts < max_restarts:
                    lease.recover(max_restarts=max_restarts)
                    continue
                raise
    finally:
        lease.release(keep=keep)


def _sync_pull_translate_checkpoints(
    url: str,
    tok: str,
    tag_to_wd: dict[str, Path],
    completed_shards: list[str],
    pulled: set[str],
) -> None:
    """Incrementally pull verified_terms.json and finished shard JSONs back to local disk."""
    for tag, wd in tag_to_wd.items():
        vt_local = wd / "verified_terms.json"
        if not vt_local.exists():
            raw = proxy_get_bytes(url, tok, f"content/fansub_tr/{tag}/verified_terms.json", timeout=60)
            if raw:
                _atomic_write_bytes(vt_local, raw)
    for rel in completed_shards:
        if rel in pulled:
            continue
        tag, sub_rel = rel.split("/", 1)
        wd = tag_to_wd.get(tag)
        if not wd:
            continue
        raw = proxy_get_bytes(url, tok, f"content/fansub_tr/{rel}", timeout=60)
        if raw:
            _atomic_write_bytes(wd / sub_rel, raw)
            pulled.add(rel)


def run_cloud_translate(
    workdirs: list[str],
    glossary_path: str,
    model: str = "opencode-go/deepseek-v4.1-flash",
    workers: int = 40,
    batch_size: int = 45,
    skip_web_verify: bool = False,
    variant: str = "VARIANT_CPU",
    gpu: str = "H100",
    session: str | None = None,
    keep: bool = False,
    max_restarts: int = 3,
    force: bool = False,
) -> dict:
    """Run AnySearch term verification + concurrent 2-pass translation on Colab with shard checkpoint recovery."""
    wds = [Path(w).expanduser().resolve() for w in workdirs]
    pending = [wd for wd in wds if force or not (wd / "dialogue_final_zh.json").exists()]
    if not pending:
        _log("All workdirs already have dialogue_final_zh.json; nothing to translate.")
        return {"skipped": True, "episodes": [w.name for w in wds]}

    unified_cfg = load_config()
    api_key = resolve_llm_api_key(unified_cfg)
    if not api_key:
        raise RuntimeError("Missing LLM API key (configure ~/.config/fansub/config.json or FANSUB_LLM_API_KEY / OPENCODE_API_KEY)")

    search_api_key = str(unified_cfg.get("search", {}).get("api_key") or "").strip()
    lcfg = unified_cfg.get("llm", {})
    cfg = load_cloud_config()
    project = cfg.get("project") or unified_cfg.get("colab", {}).get("project") or DEFAULT_PROJECT
    glossary_bytes = Path(glossary_path).read_bytes()
    tag_to_wd = {f"ep{idx:02d}_{wd.name}": wd for idx, wd in enumerate(pending)}

    explicit_rt = session if (session and session.startswith("runtimes/")) else None
    lease = RuntimeLease(
        state_path=pending[0] / ".cloud_tr_runtime.json",
        variant=variant,
        accelerator=gpu if variant == "VARIANT_GPU" else "",
        project=project,
        explicit_runtime=explicit_rt,
        log_fn=_log,
    )

    t0 = time.time()
    pulled_shards: set[str] = set()
    try:
        lease.acquire()
        while True:
            try:
                url, tok = lease.refresh_conn()
                proxy_mkdir(url, tok, "content/fansub_tr")
                proxy_put_bytes(
                    url,
                    tok,
                    "content/fansub_tr/.auth.json",
                    json.dumps({"key": api_key, "search_api_key": search_api_key}).encode("utf-8"),
                )
                proxy_put_bytes(url, tok, "content/fansub_tr/glossary.json", glossary_bytes)
                proxy_put_bytes(url, tok, "content/fansub_tr/worker.py", TRANSLATE_WORKER_PATH.read_bytes())
                if ANYSEARCH_PY.exists() and not skip_web_verify:
                    proxy_put_bytes(url, tok, "content/fansub_tr/anysearch_cli.py", ANYSEARCH_PY.read_bytes())

                # Upload inputs + any already-completed local checkpoints so restarts skip finished work
                for tag, wd in tag_to_wd.items():
                    proxy_mkdir(url, tok, f"content/fansub_tr/{tag}")
                    proxy_mkdir(url, tok, f"content/fansub_tr/{tag}/batches")
                    proxy_put_bytes(url, tok, f"content/fansub_tr/{tag}/dialogue_unified.json", (wd / "dialogue_unified.json").read_bytes())
                    vt_local = wd / "verified_terms.json"
                    if vt_local.exists():
                        proxy_put_bytes(url, tok, f"content/fansub_tr/{tag}/verified_terms.json", vt_local.read_bytes())
                    bdir = wd / "batches"
                    if bdir.exists():
                        for bf in sorted(bdir.glob("p[12]_*.json")):
                            proxy_put_bytes(url, tok, f"content/fansub_tr/{tag}/batches/{bf.name}", bf.read_bytes())

                job_spec = {
                    "episodes": list(tag_to_wd.keys()),
                    "model": model,
                    "workers": workers,
                    "batch_size": batch_size,
                    "skip_web_verify": skip_web_verify,
                    "llm": {
                        "base_url": lcfg.get("base_url"),
                        "temperature": lcfg.get("temperature", 0.2),
                        "reasoning_effort": lcfg.get("reasoning_effort", "none"),
                        "user_agent": lcfg.get("user_agent", "curl/8.7.1"),
                        "per_request_session_header": lcfg.get("per_request_session_header", True),
                        "session_header_name": lcfg.get("session_header_name", "x-opencode-session"),
                    },
                }
                proxy_put_bytes(url, tok, "content/fansub_tr/job.json", json.dumps(job_spec, ensure_ascii=False).encode("utf-8"))

                launch = lease.exec(
                    """
import os, subprocess
for f in ('/content/fansub_tr/all.done', '/content/fansub_tr/status.json'):
    if os.path.exists(f): os.remove(f)
os.chmod('/content/fansub_tr/.auth.json', 0o600)
p = subprocess.Popen(
    ['python3', '-u', '/content/fansub_tr/worker.py'],
    stdout=open('/content/fansub_tr/worker.log', 'w'),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print('LAUNCHED_PID', p.pid)
""",
                    timeout=60,
                )
                _log(f"Cloud translate launched ({len(tag_to_wd)} ep, workers={workers}): {launch.strip()}")

                while True:
                    time.sleep(15)
                    url, tok = lease.refresh_conn()
                    st_raw = proxy_get_bytes(url, tok, "content/fansub_tr/status.json")
                    done_raw = proxy_get_bytes(url, tok, "content/fansub_tr/all.done")
                    if st_raw:
                        st = json.loads(st_raw.decode("utf-8"))
                        _log(
                            f"TR | stage={st.get('stage')} "
                            f"p1={st.get('done_p1_shards', 0)}/{st.get('total_p1_shards', 0)} "
                            f"p2={st.get('done_p2_shards', 0)}/{st.get('total_p2_shards', 0)}"
                        )
                        _sync_pull_translate_checkpoints(url, tok, tag_to_wd, st.get("completed_shards", []), pulled_shards)
                    if done_raw:
                        done_state = json.loads(done_raw.decode("utf-8"))
                        _log(f"Cloud translate complete in {done_state.get('total_sec')}s")
                        break
                    chk = lease.exec(
                        "import os; print(os.popen('pgrep -f fansub_tr/worker.py || echo DEAD').read().strip())\n"
                        "print(open('/content/fansub_tr/worker.log').read()[-600:] if os.path.exists('/content/fansub_tr/worker.log') else '')",
                        timeout=60,
                    )
                    if "DEAD" in chk and not proxy_get_bytes(url, tok, "content/fansub_tr/all.done"):
                        raise RuntimeError(f"Cloud translate worker exited unexpectedly:\n{chk}")

                downloaded = {}
                for tag, wd in tag_to_wd.items():
                    vt = proxy_get_bytes(url, tok, f"content/fansub_tr/{tag}/verified_terms.json")
                    df = proxy_get_bytes(url, tok, f"content/fansub_tr/{tag}/dialogue_final_zh.json")
                    gf = proxy_get_bytes(url, tok, f"content/fansub_tr/{tag}/graphics_final_zh.json")
                    if not df:
                        raise RuntimeError(f"Missing dialogue_final_zh.json for {wd.name}")
                    if vt:
                        _atomic_write_bytes(wd / "verified_terms.json", vt)
                    _atomic_write_bytes(wd / "dialogue_final_zh.json", df)
                    if gf and not (wd / "graphics_final_zh.json").exists():
                        _atomic_write_bytes(wd / "graphics_final_zh.json", gf)
                    downloaded[wd.name] = len(json.loads(df.decode("utf-8")))

                return {
                    "runtime": lease.runtime_name,
                    "restarts": lease.restarts,
                    "wall_sec": round(time.time() - t0, 1),
                    "episodes": downloaded,
                }
            except Exception as exc:
                if is_runtime_lost(exc) and lease.restarts < max_restarts:
                    lease.recover(max_restarts=max_restarts)
                    continue
                raise
    finally:
        lease.release(keep=keep)


def run_cloud_pipeline(
    workdirs: list[str],
    glossary_path: str,
    gpu: str = "H100",
    lang: str = "en",
    model: str = "opencode-go/deepseek-v4.1-flash",
    workers: int = 40,
    batch_size: int = 45,
    mode: str = "raw",
    skip_web_verify: bool = False,
    max_restarts: int = 3,
    keep_workdir: bool = False,
) -> dict:
    """End-to-end resumable pipeline: GPU audio -> fast fuse -> cloud translate -> build -> verify."""
    from .build import run_build
    from .fuse import run_fuse
    from .verify import run_verify

    wds = [Path(w).expanduser().resolve() for w in workdirs]
    audio_results = {}
    active_rt: str | None = None
    try:
        for idx, wd in enumerate(wds):
            keep_rt = idx < len(wds) - 1
            res = run_cloud_audio(
                str(wd),
                gpu=gpu,
                lang=lang,
                glossary_path=glossary_path,
                session=active_rt,
                keep=keep_rt,
                max_restarts=max_restarts,
            )
            audio_results[wd.name] = res
            if keep_rt and res.get("runtime"):
                active_rt = str(res["runtime"])
    finally:
        if active_rt and len(wds) > 1 and not all(w.name in audio_results for w in wds):
            try:
                delete_runtime(active_rt, project=(load_cloud_config().get("project") or DEFAULT_PROJECT), allow_missing=True)
            except Exception:
                pass

    os.environ["FANSUB_SKIP_SHEETS"] = "1"
    for wd in wds:
        if not (wd / "dialogue_unified.json").exists():
            run_fuse(str(wd), glossary_path)

    tr_res = run_cloud_translate(
        [str(w) for w in wds],
        glossary_path=glossary_path,
        model=model,
        workers=workers,
        batch_size=batch_size,
        skip_web_verify=skip_web_verify,
        variant="VARIANT_CPU",
        max_restarts=max_restarts,
    )

    built = {}
    for wd in wds:
        meta = json.loads((wd / "meta.json").read_text(encoding="utf-8"))
        vid = Path(meta["path"])
        out_ass = vid.with_suffix(".ass")
        if not out_ass.exists():
            run_build(str(wd), glossary_path, str(out_ass), mode=mode, title=vid.stem)
        rep = run_verify(str(vid), str(out_ass), glossary_path=glossary_path, outdir=str(wd / "verify_renders"), samples=4)
        built[wd.name] = {"ass": str(out_ass), "passed": rep["passed"], "overlaps": rep.get("overlaps", 0)}
        if (not keep_workdir) and rep["passed"]:
            shutil.rmtree(wd, ignore_errors=True)

    # Clean up empty parent _sub_work dir when every episode workdir was removed
    if not keep_workdir:
        for parent in {w.parent for w in wds}:
            if parent.name == "_sub_work" and parent.exists():
                non_meta = [p for p in parent.iterdir() if p.name != "glossary.json"]
                if not non_meta:
                    shutil.rmtree(parent, ignore_errors=True)

    return {"audio": audio_results, "translate": tr_res, "built": built}
