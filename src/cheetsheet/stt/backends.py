"""Built-in interchangeable ASR backend adapters."""

from __future__ import annotations

import os
from pathlib import Path

from . import ASRConfig, ASRSpec, register_asr_backend


def _build_kotoba(cfg: ASRConfig):
    from ..stt_worker import load_kotoba

    if cfg.model_dir is None:
        raise ValueError('kotoba バックエンドには model_dir が必要です。')
    return load_kotoba(cfg.model_dir.resolve(), device=cfg.device, initial_prompt=cfg.initial_prompt)


def _build_faster_whisper(cfg: ASRConfig):
    from ..stt_worker import load_faster_whisper

    model_id = cfg.model
    if not model_id:
        if cfg.model_dir is not None and cfg.model_dir.is_dir():
            model_id = str(cfg.model_dir.resolve())
        else:
            local_default = Path(__file__).resolve().parents[3] / 'models' / 'kotoba-whisper-v2.0-faster'
            model_id = str(local_default) if local_default.is_dir() else 'kotoba-tech/kotoba-whisper-v2.0-faster'
    return load_faster_whisper(
        model_id,
        device=cfg.device,
        compute_type=cfg.compute_type,
        initial_prompt=cfg.initial_prompt,
    )


def _build_openai_api(cfg: ASRConfig):
    from ..stt_worker import load_openai_api

    if not cfg.base_url:
        raise ValueError('openai_api バックエンドには base_url が必要です。')
    model_id = cfg.model or 'whisper-1'
    key = cfg.api_key or os.getenv('OPENAI_API_KEY', '')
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
        description='ローカル HuggingFace Transformers 版 Kotoba-Whisper v2.0（CUDA / CPU 両対応）。',
        requires_network=False,
        supports_cpu=True,
    ),
    _build_kotoba,
)

register_asr_backend(
    ASRSpec(
        id='faster_whisper',
        label='faster-whisper (CTranslate2 INT8/FP16)',
        description='CTranslate2 量子化による高速ローカル推論。CPU INT8 でも実用的に動作（既定: kotoba-whisper-v2.0-faster）。',
        requires_network=False,
        supports_cpu=True,
    ),
    _build_faster_whisper,
)

register_asr_backend(
    ASRSpec(
        id='openai_api',
        label='OpenAI互換 外部 STT サーバー',
        description='外部 /v1/audio/transcriptions エンドポイント（大学 GPU サーバ・Whisper API 等）へ委譲。',
        requires_network=True,
        supports_cpu=True,
    ),
    _build_openai_api,
)
