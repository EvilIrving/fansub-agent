"""Engines package exports."""

from fansub_agent.engines.llm import OpenAICompatibleClient, normalize_model
from fansub_agent.engines.media import (
    build_hotword_context,
    is_prompt_echo_cue,
    parse_asr_outputs,
    parse_srt_cues,
    probe_media,
    run_asr,
    run_prep,
)
from fansub_agent.engines.ocr import load_bands_config, run_ocr_bands, top_left_box_to_vsf_fractions
from fansub_agent.engines.protocols import (
    ASREngine,
    AudioPrepEngine,
    DiarizerEngine,
    LLMEngine,
    OCREngine,
    SearchEngine,
)
from fansub_agent.engines.search import AnySearchClient
from fansub_agent.engines.speaker import (
    cosine_similarity,
    extract_local_cue_embeddings,
    l2_normalize,
    rank_voiceprints,
    run_diarize,
    run_fuse,
    split_cues_by_speaker_turns,
)

__all__ = [
    "ASREngine",
    "AnySearchClient",
    "AudioPrepEngine",
    "DiarizerEngine",
    "LLMEngine",
    "OCREngine",
    "OpenAICompatibleClient",
    "SearchEngine",
    "build_hotword_context",
    "cosine_similarity",
    "extract_local_cue_embeddings",
    "is_prompt_echo_cue",
    "l2_normalize",
    "load_bands_config",
    "normalize_model",
    "parse_asr_outputs",
    "parse_srt_cues",
    "probe_media",
    "rank_voiceprints",
    "run_asr",
    "run_diarize",
    "run_fuse",
    "run_ocr_bands",
    "run_prep",
    "split_cues_by_speaker_turns",
    "top_left_box_to_vsf_fractions",
]
