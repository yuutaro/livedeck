"""Built-in interchangeable ASR backend adapters."""

from __future__ import annotations

import os
from pathlib import Path

from . import ASRConfig, ASRSpec, register_asr_backend
from ..paths import models_dir


def _find_local_model_dir(name: str) -> Path | None:
    repo = Path(__file__).resolve().parents[3]
    for root in (models_dir(), repo / '.dev' / 'models', repo / 'models'):
        candidate = root / name
        if candidate.is_dir():
            return candidate.resolve()
    return None


def _build_kotoba(cfg: ASRConfig):
    from ..stt_worker import load_kotoba

    model_dir = cfg.model_dir
    if model_dir is None:
        model_dir = _find_local_model_dir('kotoba-whisper-v2.0')
    if model_dir is None:
        raise ValueError('kotoba backend requires model_dir.')
    return load_kotoba(model_dir.resolve(), device=cfg.device, initial_prompt=cfg.initial_prompt)


def _build_faster_whisper(cfg: ASRConfig):
    from ..stt_worker import load_faster_whisper

    model_id = cfg.model
    if not model_id:
        if cfg.model_dir is not None and cfg.model_dir.is_dir():
            model_id = str(cfg.model_dir.resolve())
        else:
            local_default = _find_local_model_dir('kotoba-whisper-v2.0-faster')
            model_id = str(local_default) if local_default is not None else 'kotoba-tech/kotoba-whisper-v2.0-faster'
    return load_faster_whisper(
        model_id,
        device=cfg.device,
        compute_type=cfg.compute_type,
        language=cfg.language,
        initial_prompt=cfg.initial_prompt,
    )


def _resolve_qwen3_model_id(cfg: ASRConfig) -> str:
    raw = cfg.model.strip()
    if raw:
        candidate = Path(raw)
        if candidate.is_dir():
            return str(candidate.resolve())
        local_by_name = _find_local_model_dir(raw)
        if local_by_name is not None:
            return str(local_by_name)
        tail = raw.rsplit('/', 1)[-1]
        if tail.lower() in {'0.6b', '1.7b'}:
            tail = f'Qwen3-ASR-{tail.upper()}'
            raw = f'Qwen/{tail}'
        local_by_tail = _find_local_model_dir(tail)
        if local_by_tail is not None:
            return str(local_by_tail)
        return raw
    if cfg.model_dir is not None and cfg.model_dir.is_dir() and 'qwen' in cfg.model_dir.name.lower():
        return str(cfg.model_dir.resolve())
    local_default = _find_local_model_dir('Qwen3-ASR-1.7B')
    return str(local_default) if local_default is not None else 'Qwen/Qwen3-ASR-1.7B'


def _build_qwen3_asr(cfg: ASRConfig):
    from ..stt_worker import load_qwen3_asr

    model_id = _resolve_qwen3_model_id(cfg)
    return load_qwen3_asr(
        model_id,
        device=cfg.device,
        language=cfg.language,
        initial_prompt=cfg.initial_prompt,
    )


def _build_openai_api(cfg: ASRConfig):
    from ..stt_worker import load_openai_api

    if not cfg.base_url:
        raise ValueError('openai_api backend requires base_url.')
    model_id = cfg.model or 'whisper-1'
    key = cfg.api_key or os.getenv('LIVEDECK_STT_API_KEY', '')
    return load_openai_api(
        cfg.base_url,
        model_id,
        api_key=key,
        language=cfg.language,
        initial_prompt=cfg.initial_prompt,
        timeout_s=cfg.timeout_s,
    )


register_asr_backend(
    ASRSpec(
        id='kotoba',
        label='Kotoba-Whisper v2.0 (Transformers)',
        description='Local HuggingFace Transformers Kotoba-Whisper v2.0 (CUDA/CPU, Japanese-only).',
        requires_network=False,
        supports_cpu=True,
        default_segmenter='soft_pause_6s_cap18_relax_v1',
        max_chunk_sec=30,
        supported_languages=('ja',),
    ),
    _build_kotoba,
)

register_asr_backend(
    ASRSpec(
        id='faster_whisper',
        label='faster-whisper (CTranslate2 INT8/FP16)',
        description='Fast local CTranslate2 quantized inference; practical even on CPU INT8 (default: kotoba-whisper-v2.0-faster).',
        requires_network=False,
        supports_cpu=True,
        default_segmenter='soft_pause_6s_cap18_relax_v1',
        max_chunk_sec=30,
    ),
    _build_faster_whisper,
)

register_asr_backend(
    ASRSpec(
        id='qwen3_asr',
        label='Qwen3-ASR (Transformers 0.6B / 1.7B)',
        description='Local Qwen3-ASR (default: Qwen3-ASR-1.7B) with unlimited glossary context injection.',
        requires_network=False,
        supports_cpu=True,
        default_segmenter='vad_region_v1',
        max_chunk_sec=None,
    ),
    _build_qwen3_asr,
)

register_asr_backend(
    ASRSpec(
        id='openai_api',
        label='OpenAI-compatible External STT Server',
        description='Delegates transcription to an external /v1/audio/transcriptions endpoint (GPU server, Whisper API, etc.).',
        requires_network=True,
        supports_cpu=True,
        default_segmenter='soft_pause_6s_cap18_relax_v1',
        max_chunk_sec=30,
    ),
    _build_openai_api,
)
