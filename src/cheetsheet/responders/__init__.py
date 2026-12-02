"""Pluggable answer-generation strategies (responders) with shared routing and streaming parsers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

DEFAULT_RESPONDER = 'strategy_card'


@dataclass(frozen=True, slots=True)
class ResponderSpec:
    id: str
    label: str
    description: str
    format_id: str


@runtime_checkable
class Responder(Protocol):
    spec: ResponderSpec

    def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str: ...

    def parse(self, text: str) -> dict | None: ...


_REGISTRY: dict[str, Responder] = {}


def register_responder(responder: Responder, *, replace: bool = False) -> None:
    rid = responder.spec.id
    if not rid.strip():
        raise ValueError('Responder ID must not be empty.')
    if rid in _REGISTRY and not replace:
        raise ValueError(f'Duplicate responder ID: {rid}')
    _REGISTRY[rid] = responder


def unregister_responder(name: str) -> None:
    _REGISTRY.pop(name, None)


def list_responders() -> tuple[ResponderSpec, ...]:
    return tuple(item.spec for item in _REGISTRY.values())


def get_responder_spec(name: str) -> ResponderSpec:
    return get_responder(name).spec


def get_responder(name: str = DEFAULT_RESPONDER) -> Responder:
    if name not in _REGISTRY:
        available = ', '.join(_REGISTRY) or '(none)'
        raise ValueError(f'Unknown responder: {name} (available: {available})')
    return _REGISTRY[name]


# Register built-in responders on import.
from . import choice_cards as _choice_cards  # noqa: E402, F401
from . import cue_card as _cue_card  # noqa: E402, F401
from . import knowledge_card as _knowledge_card  # noqa: E402, F401
from . import strategy_card as _strategy_card  # noqa: E402, F401
