"""Pluggable, interchangeable, and parallel-runnable STT 2-layer registries (Segmenter x ASR Backend)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..stt_engine import AUTO_PAUSE_FRAMES, Event, SAMPLE_RATE

DEFAULT_SEGMENTER = 'soft_pause_6s_cap18_relax_v1'
DEFAULT_ASR_BACKEND = 'qwen3_asr'


@dataclass(frozen=True, slots=True)
class SegmenterSpec:
    id: str
    label: str
    description: str


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    silence_frames: int = 8800
    interviewer_silence_frames: int = AUTO_PAUSE_FRAMES
    interim_frames: int = 19200
    cap_frames: int = 12 * SAMPLE_RATE
    rms_threshold: int = 140
    vad: Callable[[str, bytes], bool] | None = None
    # Optional strategy-specific parameters
    soft_cap_frames: int = 10 * SAMPLE_RATE
    soft_pause_frames: int = 4480  # ~280 ms breath/clause pause
    overlap_frames: int = 9600     # 600 ms seam overlap


@runtime_checkable
class STTSegmenter(Protocol):
    def audio(self, speaker: str, start: int, pcm: bytes) -> None: ...
    def flush(self, cutoff: int, request_id: int) -> None: ...
    def handle(self, command: Event) -> None: ...


SegmenterFactory = Callable[[Callable[[bytes], str], Callable[[Event], None], SegmenterConfig], STTSegmenter]
_SEGMENTER_REGISTRY: dict[str, tuple[SegmenterSpec, SegmenterFactory]] = {}


def register_segmenter(spec: SegmenterSpec, factory: SegmenterFactory, *, replace: bool = False) -> None:
    if not spec.id.strip():
        raise ValueError('セグメンタ ID は空にできません。')
    if spec.id in _SEGMENTER_REGISTRY and not replace:
        raise ValueError(f'セグメンタ ID が重複しています: {spec.id}')
    _SEGMENTER_REGISTRY[spec.id] = (spec, factory)


def unregister_segmenter(segmenter_id: str) -> None:
    _SEGMENTER_REGISTRY.pop(segmenter_id, None)


def list_segmenters() -> tuple[SegmenterSpec, ...]:
    return tuple(spec for spec, _ in _SEGMENTER_REGISTRY.values())


def get_segmenter_spec(segmenter_id: str) -> SegmenterSpec:
    if segmenter_id not in _SEGMENTER_REGISTRY:
        available = ', '.join(_SEGMENTER_REGISTRY) or '(none)'
        raise ValueError(f'不明な STT セグメンタです: {segmenter_id}（利用可能: {available}）')
    return _SEGMENTER_REGISTRY[segmenter_id][0]


def build_segmenter(
    segmenter_id: str,
    decode: Callable[[bytes], str],
    emit: Callable[[Event], None],
    config: SegmenterConfig | None = None,
) -> STTSegmenter:
    entry = _SEGMENTER_REGISTRY.get(segmenter_id)
    if entry is None:
        available = ', '.join(_SEGMENTER_REGISTRY) or '(none)'
        raise ValueError(f'不明な STT セグメンタです: {segmenter_id}（利用可能: {available}）')
    _, factory = entry
    return factory(decode, emit, config or SegmenterConfig())


@dataclass(frozen=True, slots=True)
class ASRSpec:
    id: str
    label: str
    description: str
    requires_network: bool = False
    supports_cpu: bool = True


@dataclass(frozen=True, slots=True)
class ASRConfig:
    device: str = 'auto'
    model_dir: Path | None = None
    model: str = ''
    base_url: str = ''
    api_key: str = ''
    compute_type: str = ''
    initial_prompt: str = ''
    language: str = 'ja'
    timeout_s: float = 30.0
    extra: dict[str, Any] | None = None


ASRFactory = Callable[[ASRConfig], Callable[[bytes], str]]
_ASR_REGISTRY: dict[str, tuple[ASRSpec, ASRFactory]] = {}


def register_asr_backend(spec: ASRSpec, factory: ASRFactory, *, replace: bool = False) -> None:
    if not spec.id.strip():
        raise ValueError('ASR バックエンド ID は空にできません。')
    if spec.id in _ASR_REGISTRY and not replace:
        raise ValueError(f'ASR バックエンド ID が重複しています: {spec.id}')
    _ASR_REGISTRY[spec.id] = (spec, factory)


def unregister_asr_backend(backend_id: str) -> None:
    _ASR_REGISTRY.pop(backend_id, None)


def list_asr_backends() -> tuple[ASRSpec, ...]:
    return tuple(spec for spec, _ in _ASR_REGISTRY.values())


def get_asr_spec(backend_id: str) -> ASRSpec:
    if backend_id not in _ASR_REGISTRY:
        available = ', '.join(_ASR_REGISTRY) or '(none)'
        raise ValueError(f'不明な ASR バックエンドです: {backend_id}（利用可能: {available}）')
    return _ASR_REGISTRY[backend_id][0]


def build_asr_decoder(backend_id: str, config: ASRConfig) -> Callable[[bytes], str]:
    entry = _ASR_REGISTRY.get(backend_id)
    if entry is None:
        available = ', '.join(_ASR_REGISTRY) or '(none)'
        raise ValueError(f'不明な ASR バックエンドです: {backend_id}（利用可能: {available}）')
    _, factory = entry
    return factory(config)


# Register built-in segmenters and ASR backends on import.
from . import segmenters as _segmenters  # noqa: E402, F401
from . import backends as _backends  # noqa: E402, F401
