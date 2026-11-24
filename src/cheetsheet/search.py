"""Small in-memory lexical index for UTF-8 reference documents."""

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from .core import Cutoff, Source


_KINDS = frozenset('profile self_intro experience research es motivation company job values constraints knowledge'.split())
_TARGET_KINDS = frozenset(('company', 'job', 'motivation'))
_HEAD = re.compile(r'^(#{1,6})\s+(.+?)\s*$')
_SUFFIXES = {".md", ".txt"}
_RUNS = re.compile(r"[a-z0-9]+|[\u3041-\u30ff\u3400-\u9fff々]+")


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for run in _RUNS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if run.isascii() or len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[i:i + 2] for i in range(len(run) - 1))
    return terms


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
    manifest = path.with_name(path.name + '.sources.json')
    if not manifest.is_file():
        for start, end, body in _chunks(text):
            yield start, end, body, '', 'experience', ''
        return
    records = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError(f'資料マニフェストには配列が必要です: {manifest}')
    lines = text.splitlines()
    headings = [(i, len(m[1]), m[2]) for i, line in enumerate(lines) if (m := _HEAD.fullmatch(line))]
    ranges = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f'資料マニフェストの項目が不正です: {manifest}')
        kind, key, target = row.get('kind'), row.get('id'), row.get('target_id', '')
        matches = [(i, depth) for i, depth, title in headings if title == row.get('heading')]
        if (not isinstance(key, str) or not key.strip() or not isinstance(kind, str)
                or kind not in _KINDS or len(matches) != 1 or not isinstance(target, str)
                or (kind in _TARGET_KINDS and not target.strip())):
            raise ValueError(f'資料の ID・種別・見出し・応募先を確認してください: {manifest}')
        start, level = matches[0]
        end = next((i for i, depth, _ in headings if i > start and depth <= level), len(lines))
        if any(start < b and a < end for a, b in ranges):
            raise ValueError(f'資料マニフェストの見出し範囲が重複しています: {manifest}')
        ranges.append((start, end))
        yield start + 1, end, '\n'.join(lines[start:end]).strip(), key, kind, target.strip()


class DocumentIndex:
    def __init__(self, sources: Iterable[Source] = ()) -> None:
        self._entries = tuple((source, _terms(' '.join((Path(source.path).stem, source.title, source.summary, source.text))))
                              for source in sources)
        counts = Counter(term for _, terms in self._entries for term in terms)
        self._idf = {term: 1 + math.log1p((len(self._entries) - n) / n)
                     for term, n in counts.items()}

    @property
    def sources(self) -> tuple[Source, ...]:
        return tuple(source for source, _ in self._entries)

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
                raise ValueError(f"参照資料が見つからないか、対象外の形式です: {path}")
        sources = []
        ids = set()
        for path in sorted(files):
            for start, end, text, key, kind, target in _document_parts(path, path.read_text(encoding='utf-8-sig')):
                if key and key in ids:
                    raise ValueError(f'資料IDが重複しています: {key}')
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
        return selected, self.search(cutoff, 3, kinds=searchable, target_id=target_id,
                                      use_history='knowledge' not in searchable, searchable_only=True)

    def search(self, cutoff: Cutoff, limit: int = 4, *, kinds=None, target_id='',
               use_history=True, searchable_only=False) -> tuple[Source, ...]:
        if limit <= 0:
            return ()
        query = _terms(cutoff.question)
        if not query:
            return ()
        # Score recent actual utterances less than the question, older turns less still.
        weights = {term: 1.0 for term in query}
        for age, turn in enumerate(reversed(cutoff.history[-6:] if use_history else ())):
            for term in _terms(turn.text):
                weights.setdefault(term, 0.65 * 0.82 ** age)
        scored = []
        for source, terms in self._entries:
            if (not self._in_scope(source, target_id) or (kinds is not None and source.kind not in kinds)
                    or (searchable_only and source.mode == 'fixed')):
                continue
            score = sum(weights[term] * self._idf[term]
                        for term in sorted(terms & weights.keys()))
            if score > 0:
                scored.append((score / (1 + len(terms) / 250), source))
        scored.sort(key=lambda pair: -pair[0])
        found = {}
        for _, source in scored:
            found.setdefault(source.document_id or source.id, source)
            if len(found) == limit:
                break
        return tuple(found.values())
