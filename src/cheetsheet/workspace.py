"""Versioned workspace storage, independent of the preparation backend and GUI."""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .core import InterviewSettings, Source
from .fixed_cues import CUES_DIRNAME, load_fixed_cues
from .glossary import GlossaryCategory, build_stt_initial_prompt, extract_glossary_candidates
from .paths import workspaces_dir
from .search import DocumentIndex
from .taxonomy import TagRegistry, default_tag_registry

TAGS_FILENAME = 'tags.json'
GLOSSARY_FILENAME = 'glossary.json'

Kind = Literal['profile', 'self_intro', 'experience', 'research', 'es', 'motivation',
               'company', 'job', 'reverse_question', 'values', 'constraints', 'knowledge']
TARGET_KINDS = {'motivation', 'company', 'job'}
ID = r'^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$'
HEAD = re.compile(r'^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$')


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class WorkspaceConfig(Strict):
    version: Literal[1] = 1
    name: str = Field(min_length=1)
    target_id: str = ''
    situation: str = ''
    answer_policy: str = ''
    sample_id: str = ''

    def settings(self):
        return InterviewSettings(self.situation, self.answer_policy, self.target_id)


class GlossaryEntry(Strict):
    term: str = Field(min_length=1)
    reading: str = ''
    category: GlossaryCategory = 'term'
    aliases: list[str] = Field(default_factory=list)


class GlossaryFile(Strict):
    version: Literal[1] = 1
    entries: list[GlossaryEntry] = Field(default_factory=list)


class Record(Strict):
    id: str = Field(pattern=ID)
    kind: Kind
    target_id: str = ''
    title: str = Field(min_length=1)
    summary: str = ''
    cautions: list[str] = Field(default_factory=list)
    mode: Literal['fixed', 'searchable']
    path: str = ''
    first_line: int = Field(default=1, ge=1)
    last_line: int = Field(default=1, ge=1)
    headings: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    locked: bool = False


class Records(Strict):
    version: Literal[1] = 1
    records: list[Record]
    glossary: list[GlossaryEntry] = Field(default_factory=list)

    def effective_glossary(self) -> tuple[GlossaryEntry, ...]:
        if self.glossary:
            return tuple(self.glossary)
        candidates = extract_glossary_candidates(r.text for r in self.records)
        return tuple(GlossaryEntry(**row) for row in candidates)

    def stt_initial_prompt(self, *, max_terms: int = 32, max_chars: int = 220) -> str:
        return build_stt_initial_prompt(self.effective_glossary(), max_terms=max_terms, max_chars=max_chars)

    def index(self, target_id, *, fixed_cues=None, glossary=None):
        ids = set()
        for r in self.records:
            if r.id in ids or r.last_line < r.first_line or not r.text.strip():
                raise ValueError(f'Invalid record: {r.id}')
            if r.kind in TARGET_KINDS and (not target_id or r.target_id != target_id):
                raise ValueError(
                    f'Invalid record: {r.id} '
                    f'(company-specific target_id={r.target_id!r} does not match workspace target_id={target_id!r})'
                )
            if r.kind not in TARGET_KINDS and r.target_id:
                raise ValueError(
                    f'Invalid record: {r.id} '
                    f'(shared record must not set target_id={r.target_id!r})'
                )
            ids.add(r.id)
        effective = tuple(glossary) if glossary is not None else self.effective_glossary()
        return DocumentIndex(
            (
                Source(
                    f'S{i}', r.path, r.first_line, r.last_line, r.text,
                    r.id, r.kind, r.target_id, tuple(r.headings), r.title, r.summary, r.mode,
                    tuple(r.cautions),
                )
                for i, r in enumerate(self.records, 1)
            ),
            glossary=effective,
            fixed_cues=fixed_cues,
        )


@dataclass(frozen=True, slots=True)
class Original:
    path: str
    sha256: str
    lines: tuple[str, ...]

    def excerpt(self, first, last):
        if not 1 <= first <= last <= len(self.lines):
            raise ValueError(f'Invalid original line range: {self.path}:{first}-{last}')
        return '\n'.join(self.lines[first - 1:last])

    def headings(self, first):
        stack = []
        for line in self.lines[:first]:
            m = HEAD.fullmatch(line)
            if m:
                level = len(m[1])
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, m[2]))
        return [title for _, title in stack]


LinkKind = Literal['manual', 'synced', 'shifted', 'diverged', 'missing_doc']


@dataclass(frozen=True, slots=True)
class RecordLinkStatus:
    kind: LinkKind
    matched_first_line: int | None = None
    matched_last_line: int | None = None

    @property
    def has_warning(self) -> bool:
        return self.kind in ('shifted', 'diverged', 'missing_doc')

    @property
    def short_label(self) -> str:
        return {
            'manual': 'Manual',
            'synced': 'Synced',
            'shifted': 'Shifted',
            'diverged': 'Diverged',
            'missing_doc': 'Missing doc',
        }[self.kind]


def evaluate_record_link(record: Record, originals: Mapping[str, Original]) -> RecordLinkStatus:
    """Compare a linked Record against current `documents/` originals without relying on hashes."""
    if not record.path:
        return RecordLinkStatus('manual')
    doc = originals.get(record.path)
    if doc is None:
        return RecordLinkStatus('missing_doc')
    try:
        if doc.excerpt(record.first_line, record.last_line) == record.text:
            return RecordLinkStatus('synced', record.first_line, record.last_line)
    except ValueError:
        pass
    rec_lines = tuple(record.text.splitlines())
    n = len(rec_lines)
    if n > 0 and n <= len(doc.lines):
        for idx in range(len(doc.lines) - n + 1):
            if doc.lines[idx:idx + n] == rec_lines:
                return RecordLinkStatus('shifted', idx + 1, idx + n)
    return RecordLinkStatus('diverged')


def workspace_root():
    return workspaces_dir()


_INVALID_DIR_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def slugify_workspace_dirname(name: str) -> str:
    """Convert a workspace display name into a clean, cross-platform folder name."""
    cleaned = _INVALID_DIR_CHARS.sub('-', (name or '').strip())
    cleaned = re.sub(r'[\s-]+', '-', cleaned).strip(' .-_')
    if not cleaned or cleaned in {'.', '..'}:
        return f'ws-{uuid4().hex[:8]}'
    return cleaned[:64]


def discover_workspaces(
    extra_paths: Iterable[str | Path] = (),
    *,
    base_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    """Return deduplicated `(resolved_root, display_name)` for recent/known + default-root workspaces."""
    found: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    def _try_add(candidate: Path) -> None:
        try:
            root = candidate.expanduser().resolve()
        except OSError:
            return
        if root in seen or not root.is_dir() or root.is_symlink():
            return
        cfg_path = root / 'workspace.json'
        if not cfg_path.is_file() or cfg_path.is_symlink():
            return
        try:
            cfg = WorkspaceConfig.model_validate_json(cfg_path.read_text(encoding='utf-8'))
            name = cfg.name.strip() or root.name
        except (ValueError, OSError):
            name = root.name
        seen.add(root)
        found.append((root, name))

    for raw in extra_paths:
        if raw:
            _try_add(Path(raw))

    default_dir = workspace_root() if base_dir is None else base_dir
    if default_dir.is_dir() and not default_dir.is_symlink():
        try:
            children = sorted(default_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            children = []
        for child in children:
            _try_add(child)

    return found


def atomic_json(path, model):
    tmp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(model.model_dump_json(indent=2) + '\n')
            f.flush()
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read_originals(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError('Check documents/ directory.')
    result = {}
    for path in sorted(directory.rglob('*')):
        if path.suffix.lower() not in {'.md', '.txt'} or path.is_symlink() or not path.is_file():
            continue
        raw = path.read_bytes()
        name = path.relative_to(directory).as_posix()
        result[name] = Original(name, hashlib.sha256(raw).hexdigest(), tuple(raw.decode('utf-8-sig').splitlines()))
    return result


class Workspace:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.config_path = self.root / 'workspace.json'
        self.tags_path = self.root / TAGS_FILENAME
        self.glossary_path = self.root / GLOSSARY_FILENAME
        self.documents = self.root / 'documents'
        self.cues_dir = self.root / CUES_DIRNAME
        self.records_dir = self.root / 'records'
        self.record_path = self.records_dir / 'index.json'

    def glossary(self, records: Records | None = None) -> tuple[GlossaryEntry, ...]:
        """Load standalone `<workspace>/glossary.json`, falling back to `records/index.json` or auto-extraction."""
        if self.glossary_path.is_symlink():
            raise ValueError('glossary.json must not be a symlink.')
        if self.glossary_path.is_file():
            return tuple(GlossaryFile.model_validate_json(self.glossary_path.read_text(encoding='utf-8')).entries)
        rec_obj = records
        if rec_obj is None and self.record_path.is_file():
            try:
                rec_obj = self.records()
            except (ValueError, OSError):
                rec_obj = None
        if rec_obj is not None:
            return rec_obj.effective_glossary()
        try:
            originals = self.originals()
            candidates = extract_glossary_candidates('\n'.join(d.lines) for d in originals.values())
            return tuple(GlossaryEntry(**row) for row in candidates)
        except (ValueError, OSError):
            return ()

    def save_glossary(self, entries) -> None:
        """Atomically persist glossary entries to `<workspace>/glossary.json`."""
        if self.glossary_path.is_symlink():
            raise ValueError('glossary.json must not be a symlink.')
        atomic_json(self.glossary_path, GlossaryFile(entries=list(entries)))

    def reset_glossary(self) -> tuple[GlossaryEntry, ...]:
        """Remove `<workspace>/glossary.json` override and return fallback glossary."""
        if self.glossary_path.is_file() and not self.glossary_path.is_symlink():
            self.glossary_path.unlink()
        return self.glossary()

    def stt_initial_prompt(self, *, max_terms: int = 32, max_chars: int = 220) -> str:
        return build_stt_initial_prompt(self.glossary(), max_terms=max_terms, max_chars=max_chars)

    def save_config(self, config: WorkspaceConfig) -> None:
        """Atomically persist WorkspaceConfig to `<workspace>/workspace.json`."""
        if self.config_path.is_symlink():
            raise ValueError('workspace.json must not be a symlink.')
        atomic_json(self.config_path, config)

    def save_records(self, records: Records) -> None:
        """Atomically persist Records to `<workspace>/records/index.json`."""
        if self.records_dir.is_symlink():
            raise ValueError('records/ must not be a symlink.')
        self.records_dir.mkdir(exist_ok=True)
        atomic_json(self.record_path, records)

    def tags(self) -> TagRegistry:
        """Load workspace-scoped TagRegistry from `<workspace>/tags.json`, or default if absent."""
        if self.tags_path.is_symlink():
            raise ValueError('tags.json must not be a symlink.')
        if not self.tags_path.is_file():
            return default_tag_registry()
        raw = json.loads(self.tags_path.read_text(encoding='utf-8'))
        return TagRegistry.from_dict(raw)

    def save_tags(self, registry: TagRegistry) -> None:
        """Atomically persist TagRegistry to `<workspace>/tags.json`."""
        if self.tags_path.is_symlink():
            raise ValueError('tags.json must not be a symlink.')
        payload = json.dumps(registry.to_dict(), ensure_ascii=False, indent=2) + '\n'
        tmp = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.root, delete=False) as f:
                tmp = Path(f.name)
                f.write(payload)
                f.flush()
            os.replace(tmp, self.tags_path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def reset_tags(self) -> TagRegistry:
        """Remove workspace `<workspace>/tags.json` override and return default TagRegistry."""
        if self.tags_path.is_file() and not self.tags_path.is_symlink():
            self.tags_path.unlink()
        return default_tag_registry()

    def fixed_cues(self):
        return load_fixed_cues(self.root, self.tags())

    @classmethod
    def create(cls, root, config):
        from .fixed_cues import seed_default_cues

        ws = cls(root)
        ws.root.mkdir(parents=True, exist_ok=False)
        ws.documents.mkdir()
        ws.records_dir.mkdir()
        seed_default_cues(ws.root)
        atomic_json(ws.config_path, config)
        return ws

    @classmethod
    def clone(cls, source: 'Workspace', root, config: WorkspaceConfig) -> 'Workspace':
        """Create a new workspace by cloning shared documents, records, cues, tags, and glossary.

        Excludes `sessions/` and company-specific records (`TARGET_KINDS`: company / job / motivation)
        so the cloned workspace validates cleanly for a new target company without leaking prior company data.
        """
        from .fixed_cues import seed_default_cues

        effective_config = config
        if not config.answer_policy:
            try:
                src_cfg = source.config()
                if src_cfg.answer_policy:
                    effective_config = config.model_copy(update={'answer_policy': src_cfg.answer_policy})
            except (ValueError, OSError):
                pass

        ws = cls.create(root, effective_config)
        if source.documents.is_dir() and not source.documents.is_symlink():
            shutil.copytree(source.documents, ws.documents, dirs_exist_ok=True, symlinks=False)
        if source.record_path.is_file() and not source.record_path.is_symlink():
            try:
                src_records = source.records()
                shared_records = [r for r in src_records.records if r.kind not in TARGET_KINDS]
                ws.save_records(Records(records=shared_records, glossary=list(src_records.glossary)))
            except (ValueError, OSError):
                shutil.copytree(source.records_dir, ws.records_dir, dirs_exist_ok=True, symlinks=False)
        if source.cues_dir.is_dir() and not source.cues_dir.is_symlink():
            shutil.copytree(source.cues_dir, ws.cues_dir, dirs_exist_ok=True, symlinks=False)
        for fname in (TAGS_FILENAME, GLOSSARY_FILENAME):
            src_file = source.root / fname
            if src_file.is_file() and not src_file.is_symlink():
                shutil.copy2(src_file, ws.root / fname)
        seed_default_cues(ws.root)
        atomic_json(ws.config_path, effective_config)
        return ws

    def config(self):
        return WorkspaceConfig.model_validate_json(self.config_path.read_text(encoding='utf-8'))

    def originals(self):
        return read_originals(self.documents)

    def records(self):
        return Records.model_validate_json(self.record_path.read_text(encoding='utf-8'))

    def originals_in_sync(self, records: Records, originals=None) -> bool:
        """Return True when all linked records still match `documents/` line excerpts."""
        try:
            originals = self.originals() if originals is None else originals
        except (ValueError, OSError):
            return False
        for r in records.records:
            if not r.path:
                continue
            if r.path not in originals:
                return False
            doc = originals[r.path]
            try:
                if r.text != doc.excerpt(r.first_line, r.last_line) or r.headings != doc.headings(r.first_line):
                    return False
            except ValueError:
                return False
        return True

    def validate(self, records, originals=None, config=None, *, strict_originals: bool = False):
        config = self.config() if config is None else config
        if strict_originals:
            originals = self.originals() if originals is None else originals
            for r in records.records:
                if not r.path:
                    continue
                if r.path not in originals:
                    raise ValueError(f'Original document not found: {r.path} ({r.id})')
                doc = originals[r.path]
                try:
                    excerpt = doc.excerpt(r.first_line, r.last_line)
                except ValueError as exc:
                    raise ValueError(f'Original document changed; citation no longer matches: {r.id}') from exc
                if r.text != excerpt or r.headings != doc.headings(r.first_line):
                    raise ValueError(f'Original document changed; citation no longer matches: {r.id}')
        return records.index(
            config.target_id,
            fixed_cues=self.fixed_cues(),
            glossary=self.glossary(records),
        )

    def load_index(self, config=None):
        if not self.record_path.is_file():
            raise ValueError('Workspace records have not been prepared yet.')
        return self.validate(self.records(), config=config)

    def publish(self, records, originals, config, previous):
        if (self.config() != config or self.originals() != originals
                or (self.record_path.read_bytes() if self.record_path.exists() else None) != previous):
            raise ValueError('Documents, settings, or records changed during preparation. Please retry.')
        self.validate(records, originals, config, strict_originals=True)
        if not self.records_dir.is_dir() or self.records_dir.is_symlink():
            raise ValueError('Check records/ directory.')
        atomic_json(self.record_path, records)
