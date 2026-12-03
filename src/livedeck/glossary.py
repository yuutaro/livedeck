"""Rule-based workspace glossary extraction and deterministic prompt/hint formatting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
import re
from typing import Any, Literal
import unicodedata

GlossaryCategory = Literal['company', 'person', 'organization', 'product', 'place', 'term', 'other']

CATEGORY_PRIORITY: tuple[GlossaryCategory, ...] = (
    'company',
    'person',
    'organization',
    'product',
    'place',
    'term',
    'other',
)
_CAT_RANK = {cat: idx for idx, cat in enumerate(CATEGORY_PRIORITY)}

# Pattern 1: "水野 遥（みずの はるか）" or "澄み茶（すみちゃ）"
_READING_RE = re.compile(
    r'([\u4e00-\u9fff々\u30a1-\u30fc]{1,8}(?:\s[\u4e00-\u9fff々]{1,6})?)'
    r'[（(]([\u3041-\u3096ー\s]{2,20})[）)]'
)

# Pattern 2: Brand / product titles inside double corner brackets 『...』
_DOUBLE_QUOTE_RE = re.compile(r'『([^』\n]{2,24})』')

# Pattern 3: Company / organization / place names with clear suffixes (exclude middle-dot \u30fb)
_COMPANY_RE = re.compile(
    r'([\u4e00-\u9fff々\u30a1-\u30fa\u30fcA-Za-z0-9]{2,14}'
    r'(?:株式会社|有限会社|合同会社|ビバレッジ|ベンディングサービス|ホールディングス|コーポレーション))'
)
_ORG_RE = re.compile(
    r'([\u4e00-\u9fff々\u30a1-\u30fa\u30fc]{2,12}'
    r'(?:国立大学|県立大学|市立大学|大学|学部|支社|営業所|駅前店))'
)
_PLACE_RE = re.compile(
    r'([\u4e00-\u9fff々]{2,6}(?:県|市|区))'
)

# Pattern 4: Domain acronyms / katakana-alnum compound terms (PB, NB, POP, POS, クロスMD, ZINE, etc.)
_ACRONYM_RE = re.compile(
    r'(?<![A-Za-z0-9])'
    r'(?:[\u30a1-\u30fa\u30fc]{2,8}[A-Z]{2,5}|[A-Z]{2,8}(?:[0-9]{0,2})?)'
    r'(?![A-Za-z0-9])'
)

# Common generic tokens that should not pollute STT initial_prompt or glossary
_STOP_TERMS = frozenset({
    'OK', 'NG', 'ID', 'URL', 'HTTP', 'HTTPS', 'JSON', 'HTML', 'CSS', 'PDF', 'TXT',
    'A4', 'A5', 'B1', 'B2', 'B3', 'B4', 'QR', 'PC', 'HP', 'UI', 'UX', 'AI', 'IT',
    'LINE', 'SNS', 'CSV', 'API', 'WAV', 'PCM', 'STT', 'TTS', 'LLM', 'LiveDeck',
    '全国', '国内', '県内', '地域', '市内', '本社', '支社', '営業所', '大学', '学部',
    '国立大学', '県立大学', '市立大学', '年制大学', '経営学部', '中央区', '自社区', '対象区',
})

_STRIP_LEAD_RE = re.compile(r'^(?:の|に|を|は|が|と|で|へ|や|から|まで|より|及び|および|または)+')


def _norm_key(text: str) -> str:
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()


def _clean_term(raw: str) -> str:
    text = unicodedata.normalize('NFKC', raw).strip()
    text = re.sub(r'\s+', ' ', text)
    # Remove embedded parenthetical reading if present inside 『澄み茶（すみちゃ）』
    text = re.sub(r'[（(][\u3041-\u3096ー\s]+[）)]', '', text).strip()
    text = _STRIP_LEAD_RE.sub('', text).strip()
    return text


def _is_valid_term(term: str) -> bool:
    if not term or len(term) < 2 or len(term) > 28:
        return False
    if term.upper() in _STOP_TERMS or term in _STOP_TERMS:
        return False
    if term.isdigit():
        return False
    # Reject full sentences or clause fragments
    if any(ch in term for ch in '。、！？?!\n'):
        return False
    return True


def extract_glossary_candidates(
    texts: Iterable[str],
    *,
    max_items: int = 40,
) -> list[dict[str, str]]:
    """Deterministically extract domain proper nouns and acronyms from workspace texts."""
    counts: Counter[str] = Counter()
    best_entry: dict[str, dict[str, str]] = {}

    def record(raw_term: str, category: GlossaryCategory, reading: str = '') -> None:
        term = _clean_term(raw_term)
        if not _is_valid_term(term):
            return
        # Compact Japanese person names like "水野 遥" -> "水野遥" when kanji-only
        if ' ' in term and all('\u4e00' <= c <= '\u9fff' or c == ' ' for c in term):
            term = term.replace(' ', '')
        key = _norm_key(term)
        counts[key] += 1
        clean_reading = re.sub(r'\s+', '', unicodedata.normalize('NFKC', reading)).strip()
        existing = best_entry.get(key)
        if existing is None:
            best_entry[key] = {'term': term, 'reading': clean_reading, 'category': category}
        else:
            if not existing['reading'] and clean_reading:
                existing['reading'] = clean_reading
            if _CAT_RANK[category] < _CAT_RANK[existing['category']]:
                existing['category'] = category

    for blob in texts:
        if not blob:
            continue
        for m in _READING_RE.finditer(blob):
            raw_t, raw_r = m.group(1), m.group(2)
            cat: GlossaryCategory = 'person' if ' ' in raw_t.strip() else 'term'
            record(raw_t, cat, raw_r)
        for m in _DOUBLE_QUOTE_RE.finditer(blob):
            inner = m.group(1)
            r_match = _READING_RE.search(inner)
            reading = r_match.group(2) if r_match else ''
            record(inner, 'product', reading)
        for m in _COMPANY_RE.finditer(blob):
            record(m.group(1), 'company')
        for m in _ORG_RE.finditer(blob):
            t = m.group(1)
            cat = 'organization' if not t.endswith('駅前店') else 'place'
            record(t, cat)
        for m in _PLACE_RE.finditer(blob):
            t = m.group(1)
            if len(t) >= 3:
                record(t, 'place')
        for m in _ACRONYM_RE.finditer(blob):
            record(m.group(0), 'term')

    ranked = sorted(
        best_entry.items(),
        key=lambda kv: (_CAT_RANK[kv[1]['category']], -counts[kv[0]], len(kv[1]['term']), kv[1]['term']),
    )
    return [entry for _, entry in ranked[:max_items]]


def _unpack_entry(item: Any) -> tuple[str, str, str]:
    if isinstance(item, str):
        return item.strip(), '', 'term'
    if isinstance(item, dict):
        return (
            str(item.get('term', '')).strip(),
            str(item.get('reading', '')).strip(),
            str(item.get('category', 'term')).strip() or 'term',
        )
    return (
        str(getattr(item, 'term', '')).strip(),
        str(getattr(item, 'reading', '')).strip(),
        str(getattr(item, 'category', 'term')).strip() or 'term',
    )


def deduplicate_glossary(entries: Sequence[Any]) -> list[tuple[str, str, str]]:
    """Order and deduplicate glossary entries by category priority while preserving input order within category."""
    unpacked = [_unpack_entry(e) for e in entries]
    unpacked = [(t, r, c if c in _CAT_RANK else 'other') for t, r, c in unpacked if t]
    unpacked.sort(key=lambda row: _CAT_RANK.get(row[2], len(CATEGORY_PRIORITY)))
    seen: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for term, reading, category in unpacked:
        key = _norm_key(term)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append((term, reading, category))
    return out


def build_stt_initial_prompt(
    entries: Sequence[Any],
    *,
    max_terms: int = 32,
    max_chars: int = 220,
) -> str:
    """Build a concise Whisper/Kotoba-Whisper initial_prompt string from glossary entries."""
    ordered = deduplicate_glossary(entries)
    if not ordered:
        return ''
    chosen: list[str] = []
    total = 0
    for term, _, _ in ordered:
        if len(chosen) >= max_terms:
            break
        sep = 1 if chosen else 0
        if total + sep + len(term) > max_chars:
            continue
        chosen.append(term)
        total += sep + len(term)
    return '、'.join(chosen)


def format_glossary_hints(
    entries: Sequence[Any],
    *,
    max_items: int = 32,
) -> tuple[str, ...]:
    """Format compact proper-noun hints for the mid-stage dialogue analyzer."""
    ordered = deduplicate_glossary(entries)[:max_items]
    hints: list[str] = []
    for term, reading, _ in ordered:
        hints.append(f'{term}（{reading}）' if reading else term)
    return tuple(hints)
