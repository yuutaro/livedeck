"""Small in-memory lexical index for UTF-8 reference documents."""

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from .core import Cutoff, Source
from .glossary import (
    build_stt_initial_prompt,
    deduplicate_glossary,
    extract_glossary_candidates,
    format_glossary_hints,
)


_KINDS = frozenset(
    'profile self_intro experience research es motivation company job reverse_question values constraints knowledge'.split()
)
_TARGET_KINDS = frozenset(('company', 'job', 'motivation'))
_HEAD = re.compile(r'^(#{1,6})\s+(.+?)\s*$')
_SUFFIXES = {".md", ".txt"}
_TOKEN_RE = re.compile(
    r"[a-z0-9]+"
    r"|[\u30a1-\u30fc]+"
    r"|[\u4e00-\u9fff々]+"
    r"|[\u3041-\u3096]+"
)
_SENT_SPLIT = re.compile(r"(?<=[。！？?!\n])\s*")
_QUESTION_CUE = re.compile(
    r"[？?]|(?:ですか|ますか|でしょうか|ませんか|ください|教えて|聞かせて|お聞き|伺え|知りたい)[。！!\s]*$"
)


def _tokenize(text: str) -> dict[str, float]:
    """Extract script-aware terms: content words (alnum/katakana/kanji) at 1.0, hiragana bigrams at 0.2."""
    weights: dict[str, float] = {}
    for match in _TOKEN_RE.finditer(unicodedata.normalize("NFKC", text).casefold()):
        tok = match.group(0)
        ch = tok[0]
        if tok.isascii() or ("\u30a1" <= ch <= "\u30fc"):
            weights[tok] = 1.0
        elif "\u4e00" <= ch <= "\u9fff" or ch == "々":
            weights[tok] = 1.0
            if len(tok) > 2:
                for i in range(len(tok) - 1):
                    weights[tok[i:i + 2]] = 1.0
        elif len(tok) >= 2:
            for i in range(len(tok) - 1):
                weights.setdefault(tok[i:i + 2], 0.2)
    return weights


def _content_terms(text: str) -> set[str]:
    return {term for term, weight in _tokenize(text).items() if weight >= 0.5}


def _query_weights(question: str, history: tuple, use_history: bool) -> dict[str, float]:
    sents = [s.strip() for s in _SENT_SPLIT.split(question.strip()) if s.strip()] or [question]
    weights: dict[str, float] = {}
    n = len(sents)
    has_q_sent = any(_QUESTION_CUE.search(s) for s in sents)
    for idx, sent in enumerate(sents):
        if n == 1:
            pos_w = 1.0
        else:
            base = 0.25 + 0.75 * (idx / (n - 1))
            pos_w = base * 0.45 if (has_q_sent and not _QUESTION_CUE.search(sent)) else base
        for term, tw in _tokenize(sent).items():
            # Avoid squaring document-side hiragana down-weighting.
            w = pos_w * (1.0 if tw >= 0.5 else 0.5)
            if w > weights.get(term, 0.0):
                weights[term] = w

    if not use_history or not history:
        return weights

    # Avoid counting the current question twice when it is already the last entry in cutoff.history.
    prior = history[:-1] if history and history[-1].text == question else history
    if not prior:
        return weights

    # Scale history contribution by topic continuity and question brevity:
    # short/elliptical follow-ups rely on prior turns, while self-contained topic shifts damp them.
    q_sents = [s for s in sents if _QUESTION_CUE.search(s)] or [sents[-1]]
    q_content = set().union(*( _content_terms(s) for s in q_sents ))
    last_content = _content_terms(prior[-1].text)
    overlap_ratio = len(q_content & last_content) / max(1, len(q_content))
    short_boost = max(0.0, (5 - len(q_content)) / 5.0)
    hist_scale = min(0.55, 0.05 + 0.35 * overlap_ratio + 0.45 * short_boost)

    for age, turn in enumerate(reversed(prior[-3:])):
        t_terms = _tokenize(turn.text)
        # Length-normalize prior turns so verbose answers cannot overwhelm a new question.
        turn_len_norm = 1.0 / (1.0 + len(t_terms) / 40.0)
        decay = hist_scale * (0.6 ** age) * turn_len_norm
        for term, tw in t_terms.items():
            w = decay * (1.0 if tw >= 0.5 else 0.5)
            if w > weights.get(term, 0.0):
                weights[term] = w
    return weights


def _chunks(text: str, max_chars: int = 600) -> Iterator[tuple[int, int, str]]:
    current: list[str] = []
    first_line, last_line, size = 0, 0, 0
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if current and (not line or line.startswith("#") or size + len(line) + 1 > max_chars):
            yield first_line, last_line, "\n".join(current)
            current = []
            size = 0
        if not line:
            continue
        while len(line) > max_chars:
            yield number, number, line[:max_chars]
            line = line[max_chars:]
        if not current:
            first_line = number
        current.append(line)
        last_line = number
        size += len(line) + 1
    if current:
        yield first_line, last_line, "\n".join(current)


def _document_parts(path, text):
    del path
    for start, end, body in _chunks(text):
        yield start, end, body, '', 'experience', ''


class DocumentIndex:
    def __init__(self, sources: Iterable[Source] = (), *, glossary: Iterable = (), fixed_cues=None) -> None:
        self._entries = tuple(
            (
                source,
                _tokenize(' '.join((Path(source.path).stem, source.title, source.summary, source.text))),
                frozenset(_tokenize(source.title)),
            )
            for source in sources
        )
        self._glossary = tuple(glossary)
        self._fixed_cues: dict[str, Source] = dict(fixed_cues or {})
        counts = Counter(term for _, terms, _ in self._entries for term in terms)
        self._idf = {term: 1 + math.log1p((len(self._entries) - n) / n)
                     for term, n in counts.items()}

    def fixed_cue_for(self, intent_id: str) -> Source | None:
        return self._fixed_cues.get(intent_id)

    @property
    def sources(self) -> tuple[Source, ...]:
        return tuple(source for source, _, _ in self._entries)

    def _effective_glossary(self) -> tuple:
        if self._glossary:
            return self._glossary
        if not self._entries:
            return ()
        return tuple(extract_glossary_candidates(source.text for source, _, _ in self._entries))

    def glossary_terms(self, *, max_items: int = 40) -> tuple[str, ...]:
        """Return deduplicated domain proper nouns / terms for STT evaluation & hints."""
        ordered = deduplicate_glossary(self._effective_glossary())[:max_items]
        return tuple(term for term, _, _ in ordered)

    def product_readings(self) -> tuple[tuple[str, str], ...]:
        return tuple((term, reading) for term, reading, category in deduplicate_glossary(self._effective_glossary())
                     if category == 'product')

    def glossary_hints(self, *, max_items: int = 32) -> tuple[str, ...]:
        """Return compact term (reading) hints for mid-stage analyzer ASR repair."""
        return format_glossary_hints(self._effective_glossary(), max_items=max_items)

    def stt_initial_prompt(self, *, max_terms: int = 32, max_chars: int = 220) -> str:
        """Return a deterministic Whisper/Kotoba-Whisper initial_prompt string."""
        return build_stt_initial_prompt(self._effective_glossary(), max_terms=max_terms, max_chars=max_chars)

    def catalog(self, *, max_items: int = 48) -> tuple[str, ...]:
        """Lightweight title catalog for mid-stage topic naming and ASR proper-noun repair."""
        items: list[str] = []
        seen: set[str] = set()
        for source, _, _ in self._entries:
            title = (source.title or (source.headings[-1] if source.headings else '')).strip()
            if not title or title in seen:
                continue
            seen.add(title)
            items.append(f'[{source.kind}] {title}')
            if len(items) >= max_items:
                break
        return tuple(items)

    @classmethod
    def load(cls, paths: Iterable[Path]) -> "DocumentIndex":
        files = set()
        for path in paths:
            if path.is_dir():
                files.update(item.resolve() for item in path.rglob("*")
                             if item.is_file() and not item.is_symlink()
                             and item.suffix.lower() in _SUFFIXES)
            elif path.is_file() and path.suffix.lower() in _SUFFIXES:
                files.add(path.resolve())
            else:
                raise ValueError(f"Reference document not found or unsupported format: {path}")
        sources = []
        ids = set()
        for path in sorted(files):
            for start, end, text, key, kind, target in _document_parts(path, path.read_text(encoding='utf-8-sig')):
                if key and key in ids:
                    raise ValueError(f'Duplicate document ID: {key}')
                if key:
                    ids.add(key)
                sources.append(Source(f'S{len(sources) + 1}', str(path), start, end, text,
                                      key or f'{path}#{start}', kind, target))
        return cls(sources)

    @staticmethod
    def _in_scope(source, target_id):
        return ((not source.target_id and source.kind not in _TARGET_KINDS)
                or (bool(target_id) and source.target_id == target_id))

    def for_route(self, cutoff, fixed, searchable, target_id):
        injected, ranked = self.route_sources(cutoff, fixed, searchable, target_id)
        return injected + ranked

    def route_sources(self, cutoff, fixed, searchable, target_id):
        selected = tuple(source for source in self.sources
                         if source.kind in fixed and source.mode != 'searchable' and self._in_scope(source, target_id))
        if not searchable:
            return selected, ()
        exclude_ids = {s.document_id or s.id for s in selected}
        # Only restrict to `mode != 'fixed'` for kinds already injected via `fixed`;
        # kinds listed solely in `searchable` (e.g. logistics -> constraints) can match fixed records by relevance.
        searchable_only_kinds = set(fixed) & set(searchable)
        ranked = self.search(
            cutoff, 3, kinds=searchable, target_id=target_id,
            use_history='knowledge' not in searchable,
            searchable_only=bool(searchable_only_kinds) and set(searchable) <= searchable_only_kinds,
            exclude_ids=exclude_ids,
            min_relative_score=0.30,
        )
        return selected, ranked

    def search(self, cutoff: Cutoff, limit: int = 4, *, kinds=None, target_id='',
               use_history=True, searchable_only=False, exclude_ids: set[str] | None = None,
               min_relative_score: float = 0.0) -> tuple[Source, ...]:
        if limit <= 0:
            return ()
        weights = _query_weights(cutoff.question, cutoff.history, use_history=use_history)
        if not weights:
            return ()
        scored = []
        for source, terms, title_terms in self._entries:
            key = source.document_id or source.id
            if (not self._in_scope(source, target_id) or (kinds is not None and source.kind not in kinds)
                    or (searchable_only and source.mode == 'fixed')
                    or (exclude_ids and key in exclude_ids)):
                continue
            score = sum(
                weights[term] * terms[term] * self._idf[term] * (1.25 if term in title_terms else 1.0)
                for term in sorted(terms.keys() & weights.keys())
            )
            if score > 0:
                scored.append((score / (1 + len(terms) / 200), source))
        scored.sort(key=lambda pair: -pair[0])
        threshold = (scored[0][0] * min_relative_score) if (scored and min_relative_score > 0.0) else 0.0
        found = {}
        for score, source in scored:
            if found and score < threshold:
                break
            found.setdefault(source.document_id or source.id, source)
            if len(found) == limit:
                break
        return tuple(found.values())
