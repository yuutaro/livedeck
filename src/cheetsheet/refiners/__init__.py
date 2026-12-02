"""Pluggable Stage 1.5 transcript refiners (Layer 1 Raw STTChunk -> Layer 2 SpeechUnit)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import inspect
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..core import Speaker
from ..llm import LLMConfig

if TYPE_CHECKING:
    from ..dialogue import DialogueState, RefinementResult

DEFAULT_REFINER = 'llm_refiner_v1'


@dataclass(frozen=True, slots=True)
class RefinerSpec:
    id: str
    label: str
    description: str
    requires_llm: bool = False
    timeout_s: float = 8.0


@runtime_checkable
class TranscriptRefiner(Protocol):
    spec: RefinerSpec

    async def refine(
        self,
        state: DialogueState,
        speaker: Speaker,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> RefinementResult: ...


RefinerFactory = Callable[[LLMConfig | None], TranscriptRefiner]
_REFINER_REGISTRY: dict[str, tuple[RefinerSpec, RefinerFactory]] = {}


def register_refiner(
    spec: RefinerSpec,
    factory: RefinerFactory,
    *,
    replace: bool = False,
) -> None:
    if not spec.id.strip():
        raise ValueError('Refiner ID must not be empty.')
    if spec.id in _REFINER_REGISTRY and not replace:
        raise ValueError(f'Duplicate refiner ID: {spec.id}')
    _REFINER_REGISTRY[spec.id] = (spec, factory)


def unregister_refiner(refiner_id: str) -> None:
    _REFINER_REGISTRY.pop(refiner_id, None)


def list_refiners() -> tuple[RefinerSpec, ...]:
    return tuple(spec for spec, _ in _REFINER_REGISTRY.values())


def get_refiner_spec(refiner_id: str) -> RefinerSpec:
    if refiner_id not in _REFINER_REGISTRY:
        available = ', '.join(_REFINER_REGISTRY) or '(none)'
        raise ValueError(f'Unknown refiner: {refiner_id} (available: {available})')
    return _REFINER_REGISTRY[refiner_id][0]


def build_refiner(
    refiner_id: str = DEFAULT_REFINER,
    config: LLMConfig | None = None,
) -> TranscriptRefiner:
    spec, factory = _REFINER_REGISTRY.get(refiner_id, (None, None))
    if spec is None or factory is None:
        raise ValueError(f'Unknown refiner: {refiner_id}')
    if spec.requires_llm and config is None:
        raise ValueError(f'Refiner {refiner_id} requires an LLM config.')
    return factory(config)


async def invoke_refiner(
    refiner: TranscriptRefiner,
    state: DialogueState,
    speaker: Speaker,
    *,
    glossary: Sequence[str] = (),
    products: Sequence[tuple[str, str]] = (),
    target_unit_ids: tuple[str, ...] = (),
) -> RefinementResult:
    """Invoke `refiner.refine`, forwarding optional kwargs only when accepted."""
    sig = inspect.signature(refiner.refine)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kwargs: dict[str, object] = {}
    if has_var_kw or 'glossary' in sig.parameters:
        kwargs['glossary'] = glossary
    if has_var_kw or 'products' in sig.parameters:
        kwargs['products'] = products
    if has_var_kw or 'target_unit_ids' in sig.parameters:
        kwargs['target_unit_ids'] = target_unit_ids
    return await refiner.refine(state, speaker, **kwargs)


def refine_sync_if_local(
    refiner: TranscriptRefiner | None,
    state: DialogueState,
    speaker: Speaker,
    *,
    glossary: Sequence[str] = (),
    target_unit_ids: tuple[str, ...] = (),
) -> RefinementResult | None:
    """Fast 0ms synchronous path for non-LLM refiners (`requires_llm is False`)."""
    if refiner is None or refiner.spec.requires_llm:
        return None
    fn = getattr(refiner, 'refine_sync', None)
    if callable(fn):
        return fn(state, speaker, glossary=glossary, target_unit_ids=target_unit_ids)
    return None


# Register built-in Stage 1.5 refiners on import.
from . import passthrough as _passthrough  # noqa: E402, F401
from . import merge_bubbles_v1 as _merge_bubbles_v1  # noqa: E402, F401
from . import llm_refiner_v1 as _llm_refiner_v1  # noqa: E402, F401
