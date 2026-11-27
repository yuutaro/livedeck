"""Pluggable, interchangeable, and parallel-runnable mid-stage dialogue analyzers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..core import InterviewSettings
from ..llm import LLMConfig
from ..taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry

if TYPE_CHECKING:
    from ..dialogue import DialogueState, TurnAnalysis

DEFAULT_ANALYZER = 'llm_product_fidelity_v1'


@dataclass(frozen=True, slots=True)
class AnalyzerSpec:
    id: str
    label: str
    description: str
    requires_llm: bool = True
    timeout_s: float = 12.0


@runtime_checkable
class DialogueAnalyzer(Protocol):
    spec: AnalyzerSpec

    async def analyze(
        self,
        state: DialogueState,
        settings: InterviewSettings,
        *,
        catalog: Sequence[str] = (),
        glossary: Sequence[str] = (),
    ) -> TurnAnalysis: ...


AnalyzerFactory = Callable[[LLMConfig | None, TagRegistry], DialogueAnalyzer]
_ANALYZER_REGISTRY: dict[str, tuple[AnalyzerSpec, AnalyzerFactory]] = {}


def register_analyzer(
    spec: AnalyzerSpec,
    factory: AnalyzerFactory,
    *,
    replace: bool = False,
) -> None:
    if not spec.id.strip():
        raise ValueError('中段アナライザ ID は空にできません。')
    if spec.id in _ANALYZER_REGISTRY and not replace:
        raise ValueError(f'中段アナライザ ID が重複しています: {spec.id}')
    _ANALYZER_REGISTRY[spec.id] = (spec, factory)


def unregister_analyzer(analyzer_id: str) -> None:
    _ANALYZER_REGISTRY.pop(analyzer_id, None)


def list_analyzers() -> tuple[AnalyzerSpec, ...]:
    return tuple(spec for spec, _ in _ANALYZER_REGISTRY.values())


def get_analyzer_spec(analyzer_id: str) -> AnalyzerSpec:
    if analyzer_id not in _ANALYZER_REGISTRY:
        available = ', '.join(_ANALYZER_REGISTRY) or '(none)'
        raise ValueError(f'不明な中段アナライザです: {analyzer_id}（利用可能: {available}）')
    return _ANALYZER_REGISTRY[analyzer_id][0]


def build_analyzer(
    analyzer_id: str = DEFAULT_ANALYZER,
    config: LLMConfig | None = None,
    *,
    tags: TagRegistry | None = None,
) -> DialogueAnalyzer:
    spec, factory = _ANALYZER_REGISTRY.get(analyzer_id, (None, None))
    if spec is None or factory is None:
        raise ValueError(f'不明な中段アナライザです: {analyzer_id}')
    if spec.requires_llm and config is None:
        raise ValueError(f'中段アナライザ {analyzer_id} には LLM 設定が必要です。')
    return factory(config, tags or DEFAULT_TAG_REGISTRY)


async def run_analyzers_parallel(
    analyzer_ids: Sequence[str],
    state: DialogueState,
    settings: InterviewSettings,
    config: LLMConfig | None = None,
    *,
    catalog: Sequence[str] = (),
    glossary: Sequence[str] = (),
    tags: TagRegistry | None = None,
) -> dict[str, TurnAnalysis]:
    """Run multiple interchangeable analyzers concurrently against independent clones of `state`."""
    unique_ids = tuple(dict.fromkeys(analyzer_ids))

    async def _one(aid: str) -> tuple[str, TurnAnalysis]:
        analyzer = build_analyzer(aid, config, tags=tags)
        return aid, await invoke_analyzer(analyzer, state.clone(), settings, catalog=catalog, glossary=glossary)

    pairs = await asyncio.gather(*(_one(aid) for aid in unique_ids))
    return dict(pairs)


async def invoke_analyzer(
    analyzer: DialogueAnalyzer,
    state: DialogueState,
    settings: InterviewSettings,
    *,
    catalog: Sequence[str] = (),
    glossary: Sequence[str] = (),
    products: Sequence[tuple[str, str]] = (),
) -> TurnAnalysis:
    """Invoke `analyzer.analyze`, passing `glossary` only if accepted (backward compatible with custom fakes)."""
    import inspect

    if isinstance(analyzer, _llm_product_fidelity_v1.ProductFidelityAnalyzer):
        return await analyzer.analyze(state, settings, catalog=catalog, glossary=glossary, products=products)
    sig = inspect.signature(analyzer.analyze)
    if 'glossary' in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return await analyzer.analyze(state, settings, catalog=catalog, glossary=glossary)
    return await analyzer.analyze(state, settings, catalog=catalog)


# Register built-in mid-stage analyzers on import.
from . import llm_stateful_v1 as _llm_stateful_v1  # noqa: E402, F401
from . import heuristic_offline as _heuristic_offline  # noqa: E402, F401
from . import llm_explicit_request_v1 as _llm_explicit_request_v1  # noqa: E402, F401
from . import llm_question_fidelity_v1 as _llm_question_fidelity_v1  # noqa: E402, F401
from . import llm_product_fidelity_v1 as _llm_product_fidelity_v1  # noqa: E402, F401
