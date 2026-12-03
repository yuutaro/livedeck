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
    supported_backends: tuple[str, ...] = ()
    max_segment_sec: int | None = None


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
    def flush(self, cutoff: int, request_id: int, speakers: tuple[str, ...] | None = None) -> None: ...
    def handle(self, command: Event) -> None: ...


SegmenterFactory = Callable[[Callable[[bytes], str], Callable[[Event], None], SegmenterConfig], STTSegmenter]
_SEGMENTER_REGISTRY: dict[str, tuple[SegmenterSpec, SegmenterFactory]] = {}


def register_segmenter(spec: SegmenterSpec, factory: SegmenterFactory, *, replace: bool = False) -> None:
    if not spec.id.strip():
        raise ValueError('Segmenter ID must not be empty.')
    if spec.id in _SEGMENTER_REGISTRY and not replace:
        raise ValueError(f'Duplicate segmenter ID: {spec.id}')
    _SEGMENTER_REGISTRY[spec.id] = (spec, factory)


def unregister_segmenter(segmenter_id: str) -> None:
    _SEGMENTER_REGISTRY.pop(segmenter_id, None)


def list_segmenters() -> tuple[SegmenterSpec, ...]:
    return tuple(spec for spec, _ in _SEGMENTER_REGISTRY.values())


def get_segmenter_spec(segmenter_id: str) -> SegmenterSpec:
    if segmenter_id not in _SEGMENTER_REGISTRY:
        available = ', '.join(_SEGMENTER_REGISTRY) or '(none)'
        raise ValueError(f'Unknown STT segmenter: {segmenter_id} (available: {available})')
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
        raise ValueError(f'Unknown STT segmenter: {segmenter_id} (available: {available})')
    _, factory = entry
    return factory(decode, emit, config or SegmenterConfig())


@dataclass(frozen=True, slots=True)
class ASRSpec:
    id: str
    label: str
    description: str
    requires_network: bool = False
    supports_cpu: bool = True
    default_segmenter: str = DEFAULT_SEGMENTER
    max_chunk_sec: int | None = None
    supported_languages: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ASRConfig:
    device: str = 'auto'
    model_dir: Path | None = None
    model: str = ''
    base_url: str = ''
    api_key: str = ''
    compute_type: str = ''
    initial_prompt: str = ''
    language: str = 'auto'
    timeout_s: float = 30.0
    extra: dict[str, Any] | None = None


ASRFactory = Callable[[ASRConfig], Callable[[bytes], str]]
_ASR_REGISTRY: dict[str, tuple[ASRSpec, ASRFactory]] = {}


def register_asr_backend(spec: ASRSpec, factory: ASRFactory, *, replace: bool = False) -> None:
    if not spec.id.strip():
        raise ValueError('ASR backend ID must not be empty.')
    if spec.id in _ASR_REGISTRY and not replace:
        raise ValueError(f'Duplicate ASR backend ID: {spec.id}')
    _ASR_REGISTRY[spec.id] = (spec, factory)


def unregister_asr_backend(backend_id: str) -> None:
    _ASR_REGISTRY.pop(backend_id, None)


def list_asr_backends() -> tuple[ASRSpec, ...]:
    return tuple(spec for spec, _ in _ASR_REGISTRY.values())


def get_asr_spec(backend_id: str) -> ASRSpec:
    if backend_id not in _ASR_REGISTRY:
        available = ', '.join(_ASR_REGISTRY) or '(none)'
        raise ValueError(f'Unknown ASR backend: {backend_id} (available: {available})')
    return _ASR_REGISTRY[backend_id][0]


def build_asr_decoder(backend_id: str, config: ASRConfig) -> Callable[[bytes], str]:
    entry = _ASR_REGISTRY.get(backend_id)
    if entry is None:
        available = ', '.join(_ASR_REGISTRY) or '(none)'
        raise ValueError(f'Unknown ASR backend: {backend_id} (available: {available})')
    _, factory = entry
    return factory(config)


def default_segmenter_for(backend_id: str) -> str:
    """Return the recommended default segmenter ID for the given ASR backend."""
    entry = _ASR_REGISTRY.get(backend_id)
    if entry is None:
        return DEFAULT_SEGMENTER
    spec = entry[0]
    if spec.default_segmenter and spec.default_segmenter in _SEGMENTER_REGISTRY:
        return spec.default_segmenter
    return DEFAULT_SEGMENTER


def is_segmenter_compatible(backend_id: str, segmenter_id: str) -> bool:
    """Return True when `segmenter_id` is compatible with `backend_id`."""
    seg_entry = _SEGMENTER_REGISTRY.get(segmenter_id)
    if seg_entry is None:
        return False
    seg_spec = seg_entry[0]
    if seg_spec.supported_backends and backend_id not in seg_spec.supported_backends:
        return False
    asr_entry = _ASR_REGISTRY.get(backend_id)
    if asr_entry is not None:
        asr_spec = asr_entry[0]
        if (
            asr_spec.max_chunk_sec is not None
            and seg_spec.max_segment_sec is not None
            and seg_spec.max_segment_sec > asr_spec.max_chunk_sec
        ):
            return False
    return True


def list_segmenters_for(backend_id: str, *, include_incompatible: bool = False) -> tuple[SegmenterSpec, ...]:
    """Return segmenters ordered with the backend's default first, optionally filtered by compatibility."""
    default_id = default_segmenter_for(backend_id)
    specs = [
        spec for spec in list_segmenters()
        if include_incompatible or is_segmenter_compatible(backend_id, spec.id)
    ]
    specs.sort(key=lambda s: (0 if s.id == default_id else 1 if is_segmenter_compatible(backend_id, s.id) else 2))
    return tuple(specs)


def resolve_segmenter_id(backend_id: str, segmenter_id: str | None) -> str:
    """Resolve 'auto' or empty segmenter_id to the backend's default segmenter."""
    cleaned = (segmenter_id or '').strip()
    if not cleaned or cleaned == 'auto':
        return default_segmenter_for(backend_id)
    return cleaned


# Register built-in segmenters and ASR backends on import.
from . import segmenters as _segmenters  # noqa: E402, F401
from . import backends as _backends  # noqa: E402, F401
