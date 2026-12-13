from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path


def parse_srt_cues(srt_path: Path) -> list[dict]:
    if not srt_path.exists():
        return []
    raw = srt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    cues = []
    for block in re.split(r"\r?\n\s*\r?\n", raw):
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
        if ts_idx < 0:
            continue
        m = re.match(
            r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
            lines[ts_idx],
        )
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        st = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
        en = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
        txt = " ".join(lines[ts_idx + 1 :]).strip()
        if en > st and txt:
            cues.append({"id": len(cues), "start": round(st, 3), "end": round(en, 3), "text": txt})
    return cues


def build_hotword_context(glossary: dict, lang: str | None = None) -> str:
    words: list[str] = []
    # Avoid injecting Chinese target translations into English ASR hotword prompts (prevents CJK echo over BGM)
    keys = ("source", "en") if lang == "en" else ("source", "ko", "en", "zh")
    for c in glossary.get("cast", []):
        for key in keys:
            val = (c.get(key) or "").strip()
            if val and val not in words:
                words.append(val)
        for alias in c.get("aliases", []):
            a = str(alias).strip()
            if a and a not in words:
                words.append(a)
    for term in glossary.get("terms", []):
        if isinstance(term, dict):
            s = (term.get("source") or term.get("ko") or term.get("en") or "").strip()
            if s and s not in words:
                words.append(s)
        elif isinstance(term, str) and term.strip() not in words:
            words.append(term.strip())
    return ", ".join(words[:120])


def _is_prompt_echo_cue(txt: str, ctx_norm: str, ctx_terms: set[str]) -> bool:
    """Detect full or line-wrapped fragments of a verbatim --context hotword echo over BGM."""
    if not ctx_norm:
        return False
    norm = re.sub(r"\s+", " ", txt.strip().lower()).strip(" ,.;:!?")
    if not norm:
        return True
    # Substring match catches line-wrapped fragments like "George, Mr." or "Carlin, HBO, Home Box Office, seven dirty"
    if len(norm) >= 8 and norm in ctx_norm:
        return True
    parts = [re.sub(r"\s+", " ", p.strip().lower()).strip(" .") for p in txt.split(",") if p.strip()]
    if len(parts) >= 2 and all(any(p == t or (len(p) >= 4 and p in t) for t in ctx_terms) for p in parts):
        return True
    # Mixed comma-separated CJK+Latin echo residue (e.g. "乔治·卡林")
    if any(ch in txt for ch in ("·",)) and "," in txt and all(p in ctx_norm for p in parts if len(p) >= 2):
        return True
    return False


def parse_asr_outputs(srt_file: Path, json_file: Path, ctx: str = "") -> list[dict]:
    """Parse fine-grained `.srt` cue boundaries + `.json` nested word tokens, dropping prompt-echo BGM lines."""
    cues = parse_srt_cues(srt_file)

    all_tokens = []
    if json_file.exists():
        jdata = json.loads(json_file.read_text(encoding="utf-8"))
        for seg in jdata.get("transcription", []):
            for tok in seg.get("tokens", []):
                off = tok.get("offsets", {})
                f_ms = off.get("from", -1)
                t_ms = off.get("to", -1)
                if f_ms is not None and f_ms >= 0 and t_ms >= f_ms:
                    all_tokens.append(
                        {
                            "text": tok.get("text", ""),
                            "start": round(f_ms / 1000.0, 3),
                            "end": round(t_ms / 1000.0, 3),
                        }
                    )

    ctx_norm = re.sub(r"\s+", " ", ctx.strip().lower())
    ctx_terms = {re.sub(r"\s+", " ", w.strip().lower()).strip(" .") for w in ctx.split(",") if w.strip()}
    filtered: list[dict] = []
    for c in cues:
        txt = c["text"].strip()
        if _is_prompt_echo_cue(txt, ctx_norm, ctx_terms):
            continue
        if all_tokens:
            c_toks = [t for t in all_tokens if t["end"] > c["start"] + 0.02 and t["start"] < c["end"] - 0.02]
            if c_toks:
                c["word_count"] = len(c_toks)
        c["id"] = len(filtered)
        filtered.append(c)
    return filtered


def run_asr(
    workdir: str,
    glossary_path: str | None = None,
    lang: str = "ko",
    backend: str = "qwen3-1.7b",
    max_len: int = 44,
    threads: int = 8,
    force: bool = False,
) -> list[dict]:
    wd = Path(workdir).expanduser().resolve()
    wav16 = wd / "audio_16k_pts.wav"
    if not wav16.exists():
        raise FileNotFoundError(f"Missing {wav16}; run `fansub prep` first.")

    out_cues_path = wd / "asr_cues.json"
    if out_cues_path.exists() and not force:
        return json.loads(out_cues_path.read_text(encoding="utf-8"))

    glossary = {}
    if glossary_path and os.path.exists(glossary_path):
        glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8"))
    ctx = build_hotword_context(glossary, lang=lang)

    prefix = wd / "asr_raw"
    srt_file = wd / "asr_raw.srt"
    json_file = wd / "asr_raw.json"
    crispasr_bin = os.path.expanduser("~/.local/bin/crispasr")

    if force or not srt_file.exists():
        aligner = "wav2vec2-aligner" if lang == "en" else "auto"
        cmd = [
            crispasr_bin,
            "--backend",
            backend,
            "-m",
            "auto:q8_0",
            "--auto-download",
            "-f",
            str(wav16),
            "-l",
            lang,
            "-t",
            str(threads),
            "--vad",
            "-vm",
            "firered",
            "-vt",
            "0.35",
            "-vp",
            "180",
            "-vsd",
            "200",
            "-am",
            aligner,
            "--force-aligner",
            "-sp",
            "-ml",
            str(max_len),
            "-ojf",
            "-osrt",
            "-of",
            str(prefix),
        ]
        if ctx:
            cmd.extend(["--context", ctx])
        subprocess.run(cmd, check=True)

    # Always parse fine-grained `.srt` cues rather than `.json`'s coarse 20-30s VAD chunks
    filtered = parse_asr_outputs(srt_file, json_file, ctx=ctx)

    out_cues_path.write_text(json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8")
    return filtered
