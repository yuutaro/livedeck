"""Small in-memory lexical index for UTF-8 reference documents."""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from .core import Cutoff, Source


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


class DocumentIndex:
    def __init__(self, sources: Iterable[Source] = ()) -> None:
        self._entries = tuple((source, _terms(Path(source.path).stem + " " + source.text))
                              for source in sources)
        counts = Counter(term for _, terms in self._entries for term in terms)
        self._idf = {term: 1 + math.log1p((len(self._entries) - n) / n)
                     for term, n in counts.items()}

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
        for path in sorted(files):
            for start, end, text in _chunks(path.read_text(encoding="utf-8-sig")):
                sources.append(Source(f"S{len(sources) + 1}", str(path), start, end, text))
        return cls(sources)

    def search(self, cutoff: Cutoff, limit: int = 4) -> tuple[Source, ...]:
        if limit <= 0:
            return ()
        query = _terms(cutoff.question)
        if not query:
            return ()
        # Score recent actual utterances less than the question, older turns less still.
        weights = {term: 1.0 for term in query}
        for age, turn in enumerate(reversed(cutoff.history[-6:])):
            for term in _terms(turn.text):
                weights.setdefault(term, 0.65 * 0.82 ** age)
        scored = []
        for source, terms in self._entries:
            score = sum(weights[term] * self._idf[term]
                        for term in sorted(terms & weights.keys()))
            if score > 0:
                scored.append((score / (1 + len(terms) / 250), source))
        scored.sort(key=lambda pair: -pair[0])
        return tuple(source for _, source in scored[:limit])
