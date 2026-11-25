"""Pluggable intent classifier protocol and named registry."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..core import Cutoff, InterviewSettings
from ..intent import Intent, IntentPart
from ..llm import LLMConfig

DEFAULT_CLASSIFIER = 'baseline'


@dataclass(frozen=True, slots=True)
class ClassifierSpec:
    id: str
    label: str
    description: str
    requires_llm: bool = True
    timeout_s: float = 5.0


@runtime_checkable
class IntentClassifier(Protocol):
    spec: ClassifierSpec

    async def classify(self, cutoff: Cutoff, settings: InterviewSettings) -> Sequence[IntentPart]: ...


ClassifierFactory = Callable[[LLMConfig | None], IntentClassifier]
_REGISTRY: dict[str, tuple[ClassifierSpec, ClassifierFactory]] = {}


def full_span_parts(question: str, intents: Sequence[Intent]) -> tuple[IntentPart, ...]:
    """Helper for label-only classifiers that do not extract character spans."""
    end = len(question)
    unique = tuple(dict.fromkeys(intents))
    return tuple(IntentPart(item, 0, end) for item in unique)


def register_classifier(spec: ClassifierSpec, factory: ClassifierFactory, *, replace: bool = False) -> None:
    if not spec.id.strip():
        raise ValueError('判定器 ID は空にできません。')
    if spec.id in _REGISTRY and not replace:
        raise ValueError(f'判定器 ID が重複しています: {spec.id}')
    _REGISTRY[spec.id] = (spec, factory)


def unregister_classifier(name: str) -> None:
    _REGISTRY.pop(name, None)


def list_classifiers() -> tuple[ClassifierSpec, ...]:
    return tuple(spec for spec, _ in _REGISTRY.values())


def get_classifier_spec(name: str) -> ClassifierSpec:
    if name not in _REGISTRY:
        available = ', '.join(_REGISTRY) or '(none)'
        raise ValueError(f'未知の判定器です: {name}（利用可能: {available}）')
    return _REGISTRY[name][0]


def build_classifier(name: str = DEFAULT_CLASSIFIER, llm_config: LLMConfig | None = None) -> IntentClassifier:
    spec, factory = _REGISTRY[name] if name in _REGISTRY else (get_classifier_spec(name), None)
    if spec.requires_llm and llm_config is None:
        raise ValueError(f'判定器 {name} には LLM 設定が必要です。')
    return factory(llm_config)


# Register built-in classifiers on import.
from . import baseline as _baseline  # noqa: E402, F401
from . import llm_v2 as _llm_v2  # noqa: E402, F401
