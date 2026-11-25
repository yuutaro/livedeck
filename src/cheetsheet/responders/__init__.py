"""Pluggable answer-generation strategies (responders) with shared routing and streaming parsers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

DEFAULT_RESPONDER = 'cue_card'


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
        raise ValueError('回答戦略 ID は空にできません。')
    if rid in _REGISTRY and not replace:
        raise ValueError(f'回答戦略 ID が重複しています: {rid}')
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
        raise ValueError(f'未知の回答戦略です: {name}（利用可能: {available}）')
    return _REGISTRY[name]


# Register built-in responders on import.
# Non-cue_card responders are disabled per docs/answer-ux-design.md; implementation files are kept.
# from . import plain as _plain  # noqa: E402, F401
from . import cue_card as _cue_card  # noqa: E402, F401
# from . import keyword_flow as _keyword_flow  # noqa: E402, F401
