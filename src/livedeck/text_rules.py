"""Centralized language-specific deterministic text rules (LanguageTextProfile registry).

Unifies backchannel detection, sentence splitting/boundaries, question-cue detection,
lead-filler stripping, spoken-point truncation, and fragment joining across
`dialogue`, `transcript_layout`, `llm`, `generation`, `search`, `refiners`, and `analyzers`.

Language routing is script/text-aware by default (`lang=None`) so mixed-language interviews
or setups where UI language differs from interview audio language work seamlessly, while
allowing explicit `lang` overrides and clean registration of additional languages.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal


_CJK_RE = re.compile(r'[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af。、！？]')
_TAG_RE = re.compile(r'<[^<>]*>')

# Shared sentence splitters (protecting decimals like `1.5` from splitting on `.`).
_SENTENCE_SPLIT_DROP_RE = re.compile(r'[。！？!?]+|\n+|(?<!\d)\.(?!\d)(?=\s|$)')
_SENTENCE_SPLIT_KEEP_RE = re.compile(r'(?<=[。！？!?])\s*|\n+|(?<!\d)(?<=\.)(?!\d)\s+')
_SENTENCE_BOUNDARY_RE = re.compile(r'[。！？!?]|(?<!\d)\.(?!\d)(?=\s|$)|[^\s]\n')


@dataclass(frozen=True, slots=True)
class LanguageTextProfile:
    """Deterministic text processing rules for a single language."""

    lang: str
    backchannel_re: re.Pattern[str]
    lead_filler_re: re.Pattern[str]
    sentence_end_re: re.Pattern[str]
    sentence_split_re: re.Pattern[str]
    sentence_split_keep_re: re.Pattern[str]
    question_end_re: re.Pattern[str]
    incomplete_clause_re: re.Pattern[str] | None = None
    local_spoken_point_max_chars: int = 84
    llm_spoken_point_max_chars: int = 96
    join_with_space: bool = True


_JA_BACKCHANNEL_LEAD = r'(?:ああ|あー|あ)'
_JA_BACKCHANNEL_TOKEN = (
    r'(?:はい|はいはい|ええ|うんうん|なるほど|なるほどですね|そうですね|そうなんですね|'
    r'承知しました|分かりました|わかりました|'
    r'ありがとうございます|ありがとうございました|よろしくお願いいたします|よろしくお願いします)'
)

JA_TEXT_PROFILE = LanguageTextProfile(
    lang='ja',
    backchannel_re=re.compile(
        rf'^(?:{_JA_BACKCHANNEL_LEAD}[、,\s]*)?(?:{_JA_BACKCHANNEL_TOKEN}(?:[、,\s]*{_JA_BACKCHANNEL_TOKEN})*)[。！!？?\s]*$'
    ),
    lead_filler_re=re.compile(
        r'^(?:(?:はい|ええ|あ|あー|えーと|ええと|あの|まあ|そうですね|ありがとうございます|よろしくお願いいたします)[、,\s]+)+'
    ),
    sentence_end_re=re.compile(r'[。！？!?][」』）\s]*$'),
    sentence_split_re=_SENTENCE_SPLIT_DROP_RE,
    sentence_split_keep_re=_SENTENCE_SPLIT_KEEP_RE,
    question_end_re=re.compile(
        r'(?:[？?]|(?:ですか|ますか|でしょうか|ませんか|ください|教えて|聞かせて|お聞き|伺え|知りたい|どうですか|ありますか|いかがですか|お願いします)[。！!\s]*)$'
    ),
    incomplete_clause_re=re.compile(
        r'(?:[、,]|(?:ですけど|ますけど|なんですけど|んだけど|ですが|ますが|なので|ので|から|けど|けれど|のに|たり|して|いて|って|て|で|に|を|は|が|と|も|の))[。！？!?\s]*$'
    ),
    local_spoken_point_max_chars=42,
    llm_spoken_point_max_chars=36,
    join_with_space=False,
)

_EN_BACKCHANNEL_LEAD = r'(?:oh|ah|uh|mm|well)'
_EN_BACKCHANNEL_TOKEN = (
    r'(?:uh[\-\s]?huh|mm[\-\s]?hmm|mhm|yeah|yep|yes|of course|right|sure|okay|ok|'
    r'got it|i see|makes sense|that makes sense|totally|great|nice|'
    r'thank you|thanks|sounds good|sounds great)'
)

EN_TEXT_PROFILE = LanguageTextProfile(
    lang='en',
    backchannel_re=re.compile(
        rf'^(?:{_EN_BACKCHANNEL_LEAD}[,.\s]+)?(?:{_EN_BACKCHANNEL_TOKEN}(?:[,.\s]+{_EN_BACKCHANNEL_TOKEN})*)[.,!?\s]*$',
        re.IGNORECASE,
    ),
    lead_filler_re=re.compile(
        r'^(?:(?:sure|well|um|uh|yes|yeah|actually|honestly|oh|so|right)[,\s]+)+',
        re.IGNORECASE,
    ),
    sentence_end_re=re.compile(r'(?:[！？!?]|(?<!\d)\.(?!\d))[”"\s]*$'),
    sentence_split_re=_SENTENCE_SPLIT_DROP_RE,
    sentence_split_keep_re=_SENTENCE_SPLIT_KEEP_RE,
    question_end_re=re.compile(
        r'(?:[？?]|^(?:could you|can you|would you|tell me|walk me through|describe|explain)\b)',
        re.IGNORECASE,
    ),
    incomplete_clause_re=re.compile(
        r'(?:,|\b(?:and|but|or|so|because|while|when|if|that|which|about|for|to|with|in|on|of))\s*$',
        re.IGNORECASE,
    ),
    local_spoken_point_max_chars=84,
    llm_spoken_point_max_chars=96,
    join_with_space=True,
)


_PROFILES: dict[str, LanguageTextProfile] = {}


def register_text_profile(profile: LanguageTextProfile) -> None:
    """Register or override a deterministic text profile for `profile.lang`."""
    code = profile.lang.strip().lower()
    if not code:
        raise ValueError('LanguageTextProfile.lang must be non-empty.')
    _PROFILES[code] = profile


def list_text_profiles() -> tuple[str, ...]:
    """Return registered language codes in deterministic order."""
    return tuple(sorted(_PROFILES))


def detect_text_language(text: str) -> str:
    """0ms script-based language detection for deterministic text rules."""
    if _CJK_RE.search(text):
        return 'ja'
    return 'en'


def get_text_profile(lang: str | None = None, *, text: str = '') -> LanguageTextProfile:
    """Resolve the active LanguageTextProfile from an explicit `lang` or input `text`."""
    code = (lang or '').strip().lower()
    if not code or code == 'auto':
        code = detect_text_language(text)
    if code in _PROFILES:
        return _PROFILES[code]
    return _PROFILES['en']


register_text_profile(JA_TEXT_PROFILE)
register_text_profile(EN_TEXT_PROFILE)


def is_backchannel(
    text: str,
    *,
    lang: str | None = None,
    max_chars: int = 28,
    strip_tags: bool = False,
) -> bool:
    """Return True only for short, content-free backchannels."""
    cleaned = _TAG_RE.sub('', text) if strip_tags else text
    stripped = cleaned.strip()
    if not stripped or len(stripped) > max_chars:
        return False
    if lang is not None and lang != 'auto':
        return bool(get_text_profile(lang).backchannel_re.fullmatch(stripped))
    return any(profile.backchannel_re.fullmatch(stripped) for profile in _PROFILES.values())


def has_sentence_end(text: str, *, lang: str | None = None, strip_tags: bool = False) -> bool:
    """Return True when `text` ends with terminal sentence punctuation."""
    cleaned = (_TAG_RE.sub('', text) if strip_tags else text).strip()
    if not cleaned:
        return False
    if lang is not None and lang != 'auto':
        return bool(get_text_profile(lang).sentence_end_re.search(cleaned))
    return any(profile.sentence_end_re.search(cleaned) for profile in _PROFILES.values())


def contains_sentence_boundary(text: str) -> bool:
    """Return True when `text` contains at least one sentence boundary (used for TTFS timing)."""
    return bool(_SENTENCE_BOUNDARY_RE.search(text))


def split_sentences(
    text: str,
    *,
    lang: str | None = None,
    keep_punctuation: bool = False,
) -> list[str]:
    """Split `text` into non-empty sentences without breaking decimal numbers."""
    stripped = text.strip()
    if not stripped:
        return []
    profile = get_text_profile(lang, text=stripped)
    splitter = profile.sentence_split_keep_re if keep_punctuation else profile.sentence_split_re
    return [part.strip() for part in splitter.split(stripped) if part.strip()]


def has_question_cue(text: str, *, lang: str | None = None) -> bool:
    """Return True when `text` ends with or signals a question/request."""
    stripped = text.strip()
    if not stripped:
        return False
    if lang is not None and lang != 'auto':
        return bool(get_text_profile(lang).question_end_re.search(stripped))
    return any(profile.question_end_re.search(stripped) for profile in _PROFILES.values())


def is_incomplete_clause(text: str, *, lang: str | None = None) -> bool:
    """Return True when `text` ends mid-clause (particle, conjunction, comma)."""
    stripped = text.strip()
    if not stripped:
        return False
    profile = get_text_profile(lang, text=stripped)
    if profile.incomplete_clause_re is None:
        return False
    return bool(profile.incomplete_clause_re.search(stripped))


def strip_lead_fillers(text: str, *, lang: str | None = None) -> str:
    """Remove leading conversational fillers (JA/EN) before extracting a spoken point."""
    stripped = text.strip()
    if not stripped:
        return ''
    if lang is not None and lang != 'auto':
        return get_text_profile(lang).lead_filler_re.sub('', stripped).strip('、, ')
    cur = stripped
    for _ in range(3):
        updated = cur
        for profile in _PROFILES.values():
            updated = profile.lead_filler_re.sub('', updated).strip('、, ')
        if updated == cur:
            break
        cur = updated
    return cur


def truncate_spoken_point(
    text: str,
    *,
    source: Literal['local', 'llm'] = 'local',
    lang: str | None = None,
) -> str:
    """Shorten a spoken point using the language profile's character budget."""
    cleaned = text.strip()
    if not cleaned:
        return ''
    profile = get_text_profile(lang, text=cleaned)
    limit = profile.llm_spoken_point_max_chars if source == 'llm' else profile.local_spoken_point_max_chars
    if len(cleaned) <= limit:
        return cleaned
    if source == 'llm':
        cut = cleaned[:limit]
        if profile.join_with_space and ' ' in cut:
            word_cut = cut.rsplit(' ', 1)[0]
            if len(word_cut) >= limit // 2:
                cut = word_cut
        return cut.rstrip('、, ')
    cut = cleaned[: limit - 1]
    if profile.join_with_space and ' ' in cut:
        word_cut = cut.rsplit(' ', 1)[0]
        if len(word_cut) >= limit // 2:
            cut = word_cut
    return cut.rstrip('、, ') + '…'


def join_fragments(
    left: str,
    right: str,
    *,
    strip_incomplete_period: bool = False,
) -> str:
    """Join two consecutive speech fragments with script-appropriate spacing."""
    a = left.strip()
    b = right.strip()
    if not a:
        return b
    if not b:
        return a
    if strip_incomplete_period and a.endswith('。') and is_incomplete_clause(a, lang='ja'):
        a = a[:-1] + '、'
    needs_space = (
        a[-1].isascii()
        and not a[-1].isspace()
        and b[0].isascii()
        and b[0] not in '.,!?;:)'
    )
    return f'{a} {b}' if needs_space else f'{a}{b}'
