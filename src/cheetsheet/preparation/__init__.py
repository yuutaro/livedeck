"""Replaceable document-to-record preparation backends."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol

from pydantic import Field

from ..glossary import extract_glossary_candidates
from ..workspace import GlossaryEntry, Kind, Original, Record, Records, Strict, TARGET_KINDS, WorkspaceConfig


class Span(Strict):
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)
    kind: Kind
    title: str = Field(min_length=1)
    summary: str
    cautions: list[str] = Field(default_factory=list)
    mode: Literal['fixed', 'searchable'] | None = None


class PreparedFile(Strict):
    path: str
    spans: list[Span]
    # Explicitly account for metadata or boilerplate not useful as evidence.
    ignored_lines: list[int]


class Batch(Strict):
    files: list[PreparedFile]
    glossary: list[GlossaryEntry] = Field(default_factory=list)


class Backend(Protocol):
    async def propose(self, originals: Mapping[str, Original], config: WorkspaceConfig, *,
                      pending: Sequence[str], feedback: Mapping[str, str]) -> dict: ...


# Core kinds injected as fixed by default; company/job/motivation default to searchable
# (only 1-2 backbone records should explicitly set mode='fixed').
_FIXED = {'profile', 'self_intro', 'values', 'constraints', 'reverse_question'}


def _clean_cautions(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        text = str(raw).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _materialize(row, doc, config):
    records = []
    covered = set()
    ignored = set(row.ignored_lines)
    if any(not 1 <= n <= len(doc.lines) for n in ignored):
        raise ValueError('Retry: ignored_lines contains line numbers out of range.')
    for span in row.spans:
        text = doc.excerpt(span.first_line, span.last_line)
        lines = set(range(span.first_line, span.last_line + 1))
        if not text.strip() or not span.title.strip() or lines & (covered | ignored):
            raise ValueError('Retry: empty span, overlap with ignored_lines, or overlapping line ranges.')
        covered.update(lines)
        target = config.target_id if span.kind in TARGET_KINDS else ''
        if span.kind in TARGET_KINDS and not target.strip():
            raise ValueError('target_id is required to prepare company/job/motivation records.')
        mode = span.mode or ('fixed' if span.kind in _FIXED else 'searchable')
        seed = f'{doc.path}:{span.first_line}:{span.last_line}'.encode()
        record = Record(id='r-' + hashlib.sha256(seed).hexdigest()[:20],
                        kind=span.kind, title=span.title, summary=span.summary,
                        cautions=_clean_cautions(span.cautions),
                        mode=mode, target_id=target,
                        path=doc.path, first_line=span.first_line, last_line=span.last_line,
                        headings=doc.headings(span.first_line), text=text)
        records.append(record)
    missing = [i for i, line in enumerate(doc.lines, 1) if line.strip() and i not in covered | ignored]
    if missing:
        raise ValueError(f'Retry: uncovered non-empty lines: {missing[:20]}')
    return records


async def prepare(originals, config, backend: Backend, *, protected=(), attempts=3):
    """Retain valid file results; on retry request only files still invalid."""
    kept = tuple(protected)
    for r in kept:
        doc = originals.get(r.path)
        if doc is None:
            raise ValueError(f'Protected record does not match originals or config: {r.id}')
        try:
            excerpt = doc.excerpt(r.first_line, r.last_line)
        except ValueError as exc:
            raise ValueError(f'Protected record does not match originals or config: {r.id}') from exc
        if (excerpt != r.text or doc.headings(r.first_line) != r.headings
                or (r.kind in TARGET_KINDS and r.target_id != config.target_id)):
            raise ValueError(f'Protected record does not match originals or config: {r.id}')
    kept_paths = {r.path for r in kept}
    pending = [path for path in originals if path not in kept_paths]
    output, feedback = {}, {}
    proposed_glossary: list[GlossaryEntry] = []
    for _ in range(attempts):
        if not pending:
            break
        payload = await backend.propose(originals, config, pending=tuple(pending), feedback=feedback)
        items = payload.get('files') if isinstance(payload, dict) else None
        if isinstance(payload, dict) and isinstance(payload.get('glossary'), list):
            parsed_glossary: list[GlossaryEntry] = []
            for entry in payload['glossary']:
                try:
                    parsed_glossary.append(GlossaryEntry.model_validate(entry))
                except ValueError:
                    continue
            if parsed_glossary:
                proposed_glossary = parsed_glossary
        if not isinstance(items, list):
            feedback = {path: 'Return a `files` array.' for path in pending}
            continue
        feedback = {}
        for path in pending:
            candidates = [row for row in items if isinstance(row, dict) and row.get('path') == path]
            if len(candidates) != 1:
                feedback[path] = 'Return exactly one entry for this file.'
                continue
            try:
                output[path] = _materialize(PreparedFile.model_validate(candidates[0]), originals[path], config)
            except ValueError as exc:
                # Pydantic messages can include input; report only failed field locations.
                if hasattr(exc, 'errors'):
                    feedback[path] = 'Invalid field types: ' + ', '.join('.'.join(map(str, e['loc'])) for e in exc.errors())
                else:
                    feedback[path] = str(exc)
        pending = list(feedback)
    if pending:
        raise ValueError('Document preparation failed: ' + ' / '.join(f'{p}: {feedback.get(p, "unprocessed")}' for p in pending))
    records = [r for path in originals for r in output.get(path, ())]
    records.extend(kept)
    if not proposed_glossary:
        texts = [config.name, config.situation] + ['\n'.join(d.lines) for d in originals.values()]
        proposed_glossary = [GlossaryEntry(**row) for row in extract_glossary_candidates(texts)]
    return Records(records=sorted(records, key=lambda r: (r.path, r.first_line, r.id)),
                   glossary=proposed_glossary)


async def prepare_workspace(ws, backend: Backend):
    config, originals = ws.config(), ws.originals()
    previous = ws.record_path.read_bytes() if ws.record_path.exists() else None
    records = Records.model_validate_json(previous) if previous is not None else None
    protected_paths = {r.path for r in records.records if r.locked and r.path} if records else set()
    protected = [r for r in records.records if r.path in protected_paths] if records else []
    prepared = await prepare(originals, config, backend, protected=protected)
    ws.publish(prepared, originals, config, previous)
    return prepared
