"""Versioned workspace storage, independent of the preparation backend and GUI."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .core import InterviewSettings, Source
from .fixed_cues import CUES_DIRNAME, load_fixed_cues
from .glossary import GlossaryCategory, build_stt_initial_prompt, extract_glossary_candidates
from .search import DocumentIndex
from .taxonomy import TagRegistry, default_tag_registry

TAGS_FILENAME = 'tags.json'

Kind = Literal['profile', 'self_intro', 'experience', 'research', 'es', 'motivation',
               'company', 'job', 'values', 'constraints', 'knowledge']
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

    def settings(self):
        return InterviewSettings(self.situation, self.answer_policy, self.target_id)


class GlossaryEntry(Strict):
    term: str = Field(min_length=1)
    reading: str = ''
    category: GlossaryCategory = 'term'


class Record(Strict):
    id: str = Field(pattern=ID)
    kind: Kind
    target_id: str = ''
    title: str = Field(min_length=1)
    summary: str = ''
    cautions: list[str] = Field(default_factory=list)
    mode: Literal['fixed', 'searchable']
    path: str
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)
    headings: list[str] = Field(default_factory=list)
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    text: str = Field(min_length=1)
    locked: bool = False
    generated_hash: str = ''

    def editable_hash(self):
        values = self.model_dump(exclude={'generated_hash', 'locked'})
        return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Records(Strict):
    version: Literal[1] = 1
    documents: dict[str, str]
    records: list[Record]
    glossary: list[GlossaryEntry] = Field(default_factory=list)

    def effective_glossary(self) -> tuple[GlossaryEntry, ...]:
        if self.glossary:
            return tuple(self.glossary)
        candidates = extract_glossary_candidates(r.text for r in self.records)
        return tuple(GlossaryEntry(**row) for row in candidates)

    def stt_initial_prompt(self, *, max_terms: int = 32, max_chars: int = 220) -> str:
        return build_stt_initial_prompt(self.effective_glossary(), max_terms=max_terms, max_chars=max_chars)

    def index(self, target_id, *, fixed_cues=None):
        ids = set()
        for r in self.records:
            if (r.id in ids or r.last_line < r.first_line or not r.text.strip()
                    or self.documents.get(r.path) != r.sha256
                    or (r.kind in TARGET_KINDS and (not target_id or r.target_id != target_id))
                    or (r.kind not in TARGET_KINDS and r.target_id)):
                raise ValueError(f'資料レコードを確認してください: {r.id}')
            ids.add(r.id)
        return DocumentIndex(
            (
                Source(
                    f'S{i}', r.path, r.first_line, r.last_line, r.text,
                    r.id, r.kind, r.target_id, tuple(r.headings), r.title, r.summary, r.mode,
                    tuple(r.cautions),
                )
                for i, r in enumerate(self.records, 1)
            ),
            glossary=self.effective_glossary(),
            fixed_cues=fixed_cues,
        )


@dataclass(frozen=True, slots=True)
class Original:
    path: str
    sha256: str
    lines: tuple[str, ...]

    def excerpt(self, first, last):
        if not 1 <= first <= last <= len(self.lines):
            raise ValueError(f'原本の行範囲が不正です: {self.path}:{first}–{last}')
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


def workspace_root():
    base = Path(os.getenv('XDG_DATA_HOME', '') or Path.home() / '.local/share')
    return (base if base.is_absolute() else Path.home() / '.local/share') / 'LDC' / 'workspaces'


def atomic_json(path, model):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(model.model_dump_json(indent=2) + '\n')
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def read_originals(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError('documents/ を確認してください。')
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
        self.documents = self.root / 'documents'
        self.cues_dir = self.root / CUES_DIRNAME
        self.records_dir = self.root / 'records'
        self.record_path = self.records_dir / 'index.json'

    def tags(self) -> TagRegistry:
        """Load workspace-scoped TagRegistry from `<workspace>/tags.json`, or default if absent."""
        if self.tags_path.is_symlink():
            raise ValueError('tags.json にシンボリックリンクは使用できません。')
        if not self.tags_path.is_file():
            return default_tag_registry()
        raw = json.loads(self.tags_path.read_text(encoding='utf-8'))
        return TagRegistry.from_dict(raw)

    def save_tags(self, registry: TagRegistry) -> None:
        """Atomically persist TagRegistry to `<workspace>/tags.json`."""
        if self.tags_path.is_symlink():
            raise ValueError('tags.json にシンボリックリンクは使用できません。')
        payload = json.dumps(registry.to_dict(), ensure_ascii=False, indent=2) + '\n'
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.root, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(payload)
                f.flush()
                os.replace(tmp, self.tags_path)
            finally:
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
        ws = cls(root)
        ws.root.mkdir(parents=True, exist_ok=False)
        ws.documents.mkdir()
        ws.records_dir.mkdir()
        atomic_json(ws.config_path, config)
        return ws

    def config(self):
        return WorkspaceConfig.model_validate_json(self.config_path.read_text(encoding='utf-8'))

    def originals(self):
        return read_originals(self.documents)

    def records(self):
        return Records.model_validate_json(self.record_path.read_text(encoding='utf-8'))

    def validate(self, records, originals=None, config=None):
        originals = self.originals() if originals is None else originals
        config = self.config() if config is None else config
        if records.documents != {k: d.sha256 for k, d in originals.items()}:
            raise ValueError('原本が変更されました。資料を再準備してください。')
        index = records.index(config.target_id, fixed_cues=self.fixed_cues())
        for r in records.records:
            doc = originals[r.path]
            if r.text != doc.excerpt(r.first_line, r.last_line) or r.headings != doc.headings(r.first_line):
                raise ValueError(f'引用が原本と一致しません: {r.id}')
        return index

    def load_index(self, config=None):
        if not self.record_path.is_file():
            raise ValueError('先にワークスペースの資料を準備してください。')
        return self.validate(self.records(), config=config)

    def publish(self, records, originals, config, previous):
        if (self.config() != config or self.originals() != originals
                or (self.record_path.read_bytes() if self.record_path.exists() else None) != previous):
            raise ValueError('準備中に資料・設定・レコードが変更されました。もう一度準備してください。')
        self.validate(records, originals, config)
        if not self.records_dir.is_dir() or self.records_dir.is_symlink():
            raise ValueError('records/ を確認してください。')
        atomic_json(self.record_path, records)
