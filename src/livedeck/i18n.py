"""Lightweight YAML-backed i18n, prompt loader, and cue seed loader for LiveDeck."""

from __future__ import annotations

from functools import lru_cache
import locale
import os
from pathlib import Path
from typing import Any

import yaml

LOCALES_DIR = Path(__file__).resolve().parent / 'locales'
DEFAULT_FALLBACK_LANGUAGE = 'en'
UI_LANGUAGE_CHOICES: tuple[str, ...] = ('auto', 'ja', 'en')
STT_LANGUAGE_CHOICES: tuple[str, ...] = ('auto', 'ja', 'en')

_LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    'en': 'English',
    'ja': 'Japanese',
    'zh': 'Chinese',
    'ko': 'Korean',
    'fr': 'French',
    'de': 'German',
    'es': 'Spanish',
    'pt': 'Portuguese',
}

_current_language: str = 'ja'


def normalize_language_code(raw: str | None) -> str:
    """Normalize a locale string such as 'ja_JP.UTF-8' or 'en-US' to its primary subtag."""
    if not raw:
        return ''
    cleaned = raw.strip().split('.', 1)[0].split('@', 1)[0]
    cleaned = cleaned.replace('_', '-').lower()
    if not cleaned or cleaned in ('c', 'posix', 'auto'):
        return ''
    return cleaned.split('-', 1)[0]


def detect_system_language() -> str:
    """Detect system UI language from environment / OS locale ('ja' or 'en')."""
    for env_key in ('LIVEDECK_UI_LANGUAGE', 'LC_ALL', 'LC_MESSAGES', 'LANG'):
        code = normalize_language_code(os.getenv(env_key))
        if code:
            return code if available_catalog_path(code) is not None else DEFAULT_FALLBACK_LANGUAGE
    try:
        loc, _ = locale.getlocale()
        code = normalize_language_code(loc)
        if code:
            return code if available_catalog_path(code) is not None else DEFAULT_FALLBACK_LANGUAGE
    except Exception:
        pass
    return DEFAULT_FALLBACK_LANGUAGE


def resolve_language(setting: str | None) -> str:
    """Resolve 'auto' / empty / explicit language setting into a concrete language code."""
    if not setting or setting.strip().lower() == 'auto':
        return detect_system_language()
    code = normalize_language_code(setting)
    return code or DEFAULT_FALLBACK_LANGUAGE


def set_language(setting: str | None) -> str:
    """Set the active process-wide UI/prompt language and return the resolved code."""
    global _current_language
    _current_language = resolve_language(setting)
    return _current_language


def get_language() -> str:
    """Return the currently active resolved language code (e.g. 'ja', 'en')."""
    return _current_language


def available_catalog_path(lang: str) -> Path | None:
    code = normalize_language_code(lang)
    if not code:
        return None
    path = LOCALES_DIR / f'{code}.yaml'
    return path if path.is_file() else None


def list_available_languages() -> tuple[str, ...]:
    if not LOCALES_DIR.is_dir():
        return ()
    return tuple(sorted(p.stem for p in LOCALES_DIR.glob('*.yaml') if p.is_file()))


def _flatten_yaml(obj: Any, prefix: str = '') -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(obj, dict):
        return out
    for k, v in obj.items():
        key = f'{prefix}.{k}' if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_yaml(v, key))
        elif v is not None:
            out[key] = str(v)
    return out


@lru_cache(maxsize=16)
def load_catalog(lang: str) -> dict[str, str]:
    """Load and flatten `locales/<lang>.yaml` into dot-separated keys."""
    path = available_catalog_path(lang)
    if path is None:
        return {}
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    return _flatten_yaml(raw or {})


def tr(key: str, *, lang: str | None = None, **kwargs: Any) -> str:
    """Translate a catalog key for `lang` (or active language), falling back to en -> ja -> key."""
    resolved = resolve_language(lang) if lang is not None else _current_language
    template: str | None = None
    for candidate in (resolved, DEFAULT_FALLBACK_LANGUAGE, 'ja'):
        cat = load_catalog(candidate)
        if key in cat:
            template = cat[key]
            break
    if template is None:
        template = key
    if not kwargs:
        return template
    try:
        return template.format(**kwargs)
    except Exception:
        return template


@lru_cache(maxsize=64)
def _read_locale_text(rel_path: str) -> str | None:
    path = LOCALES_DIR / rel_path
    if not path.is_file():
        return None
    return path.read_text(encoding='utf-8')


def load_prompt(name: str, *, lang: str | None = None) -> str:
    """Load a language-specific prompt from `locales/<lang>/prompts/<name>.md`.

    If no dedicated prompt exists for `lang`, falls back to `locales/en/prompts/<name>.md`
    and appends an explicit instruction to respond in the requested language.
    """
    resolved = resolve_language(lang) if lang is not None else _current_language
    direct = _read_locale_text(f'{resolved}/prompts/{name}.md')
    if direct is not None:
        return direct.strip()

    en_prompt = _read_locale_text(f'{DEFAULT_FALLBACK_LANGUAGE}/prompts/{name}.md')
    if en_prompt is None:
        ja_prompt = _read_locale_text(f'ja/prompts/{name}.md')
        if ja_prompt is None:
            raise FileNotFoundError(f'Prompt template not found: {name}')
        en_prompt = ja_prompt

    base = en_prompt.strip()
    if resolved == DEFAULT_FALLBACK_LANGUAGE:
        return base
    lang_name = _LANGUAGE_DISPLAY_NAMES.get(resolved, resolved)
    return (
        f'{base}\n\n'
        f'IMPORTANT: Write all natural-language text values in your output in {lang_name} '
        f'(ISO language code: {resolved}). Keep JSON keys and system tag IDs in English.'
    )


def load_cue_seed(cue_id: str, *, lang: str | None = None) -> str | None:
    """Load a default cue markdown seed from `locales/<lang>/cues/<cue_id>.md` (fallback: en)."""
    resolved = resolve_language(lang) if lang is not None else _current_language
    for candidate in (resolved, DEFAULT_FALLBACK_LANGUAGE, 'ja'):
        text = _read_locale_text(f'{candidate}/cues/{cue_id}.md')
        if text is not None:
            return text
    return None
