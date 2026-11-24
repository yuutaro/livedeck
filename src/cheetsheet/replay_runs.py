"""Persistent text replay results, separate from the input conversation and gold labels."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

from pydantic import Field

from . import intent, llm
from .core import Source
from .workspace import Strict, atomic_json

_ID = re.compile(r'[0-9]{8}T[0-9]{12}Z-[0-9a-f]{8}')


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def prompt_version():
    # Bump automatically when the classifier, prompts or routing implementation changes.
    return sha256(b'\0'.join(Path(module.__file__).read_bytes() for module in (intent, llm))).hexdigest()


class RunInfo(Strict):
    version: Literal[1] = 1
    session_id: str
    started_at: datetime
    model: str
    qwen_thinking_disabled: bool
    prompt_sha256: str
    workspace_sha256: str
    records_sha256: str
    conversation_sha256: str
    turn_ids: list[str]


class RunResult(Strict):
    turn_id: str = Field(pattern=r'^t[0-9]{4,}$')
    predicted_intents: tuple[intent.Intent, ...] = ()
    answer: str = ''
    cited_record_ids: list[str] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    status: Literal['completed', 'no_action', 'failed']
    completion_ms: int | None = Field(default=None, ge=0)
    error: str = ''

    def sources(self):
        sources = tuple(Source(**{**row, 'headings': tuple(row.get('headings', ()))}) for row in self.citations)
        if [s.document_id for s in sources] != self.cited_record_ids:
            raise ValueError('出典とレコード ID が一致しません。')
        return sources

    @classmethod
    def from_proposal(cls, turn_id, proposal, timing, error):
        sources = proposal.citations if proposal else ()
        answer = proposal.text if proposal else ''
        return cls(turn_id=turn_id, predicted_intents=tuple(intent.Intent(i) for i in (proposal.intents if proposal else ())),
                   answer=answer, cited_record_ids=[s.document_id for s in sources],
                   citations=[asdict(s) for s in sources], status='failed' if error else 'completed' if answer else 'no_action',
                   completion_ms=timing.completion_ms if timing else None, error=error)


def conversation_version(conversation):
    return digest([turn.model_dump(mode='json') for turn in conversation.turns])


class ReplaySelection(Strict):
    version: Literal[1] = 1
    conversation_sha256: str
    saved_at: datetime
    attempts: dict[str, str]  # turn_id -> generation run ID


class ReplayRunStore:
    def __init__(self, workspace, conversation):
        self.session_id = conversation.id
        self.session = workspace.root / 'sessions' / conversation.id
        self.root = self.session / 'runs'
        self.replays = self.session / 'replays'
        self.version = conversation_version(conversation)
        self.valid_turns = {turn.id for turn in conversation.turns if turn.speaker == 'i'}

    def _check_root(self):
        if any(p.is_symlink() for p in (self.session.parent, self.session, self.root)):
            raise ValueError('セッションまたは実行結果にシンボリックリンクは使用できません。')

    def list_ids(self):
        self._check_root()
        if not self.root.exists():
            return ()
        return tuple(sorted((p.name for p in self.root.iterdir() if _ID.fullmatch(p.name)
                             and p.is_dir() and not p.is_symlink() and (p / 'run.json').is_file()), reverse=True))

    def create(self, config, llm_config, records, turn_ids):
        self._check_root()
        now = datetime.now(timezone.utc)
        info = RunInfo(session_id=self.session_id, started_at=now, model=llm_config.model,
                       qwen_thinking_disabled=llm_config.disable_qwen_thinking, prompt_sha256=prompt_version(),
                       workspace_sha256=digest(config.model_dump(mode='json')),
                       records_sha256=digest(records.model_dump(mode='json')), conversation_sha256=self.version,
                       turn_ids=list(turn_ids))
        if not set(info.turn_ids) <= self.valid_turns:
            raise ValueError('実行対象の発言 ID が不正です。')
        self.root.mkdir(exist_ok=True)
        run_id = f'{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}'
        directory = self.root / run_id
        directory.mkdir(mode=0o700, exist_ok=False)
        atomic_json(directory / 'run.json', info)
        return run_id

    def _paths(self, run_id):
        self._check_root()
        if not _ID.fullmatch(run_id):
            raise ValueError('実行 ID が不正です。')
        directory = self.root / run_id
        meta, output = directory / 'run.json', directory / 'results.jsonl'
        if any(p.is_symlink() for p in (directory, meta, output)):
            raise ValueError('実行結果にシンボリックリンクは使用できません。')
        return meta, output

    def info(self, run_id):
        path, _ = self._paths(run_id)
        info = RunInfo.model_validate_json(path.read_bytes())
        if info.session_id != self.session_id or info.conversation_sha256 != self.version:
            raise ValueError('保存時と会話が異なるため、この実行結果は表示できません。')
        return info

    def load(self, run_id):
        info = self.info(run_id)
        _, path = self._paths(run_id)
        results = {}
        if path.is_file():
            for line in path.read_text(encoding='utf-8').splitlines():
                row = RunResult.model_validate_json(line)
                if row.turn_id not in info.turn_ids or row.turn_id not in self.valid_turns or row.turn_id in results:
                    raise ValueError('実行結果の発言 ID が不正です。')
                row.sources()
                results[row.turn_id] = row
        return info, results

    def _selection_path(self, replay_id=None):
        self._check_root()
        if replay_id is not None and not _ID.fullmatch(replay_id):
            raise ValueError('リプレイ ID が不正です。')
        path = self.replays / ('working.json' if replay_id is None else f'{replay_id}.json')
        if self.replays.is_symlink() or path.is_symlink():
            raise ValueError('リプレイにシンボリックリンクは使用できません。')
        return path

    def list_replays(self):
        self._selection_path()
        if not self.replays.exists():
            return ()
        return tuple(sorted((p.stem for p in self.replays.glob('*.json')
                             if _ID.fullmatch(p.stem) and p.is_file() and not p.is_symlink()), reverse=True))

    def selection(self, replay_id=None):
        path = self._selection_path(replay_id)
        if replay_id is None and not path.exists():
            return None
        selection = ReplaySelection.model_validate_json(path.read_bytes())
        if (selection.conversation_sha256 != self.version or
                not selection.attempts.keys() <= self.valid_turns or
                not all(_ID.fullmatch(run_id) for run_id in selection.attempts.values())):
            raise ValueError('保存時と会話が異なるか、実行 ID が不正です。')
        return selection

    def resolve(self, attempts):
        runs = {}
        results = {}
        for turn_id, run_id in attempts.items():
            if run_id not in runs:
                runs[run_id] = self.load(run_id)[1]
            if turn_id not in runs[run_id]:
                raise ValueError('リプレイが参照する生成結果がありません。')
            results[turn_id] = runs[run_id][turn_id]
        return results

    def save_selection(self, attempts, *, snapshot=False):
        self.resolve(attempts)
        now = datetime.now(timezone.utc)
        replay_id = f'{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}' if snapshot else None
        path = self._selection_path(replay_id)
        if snapshot and path.exists():
            raise FileExistsError(path)
        self.replays.mkdir(exist_ok=True, mode=0o700)
        atomic_json(path, ReplaySelection(conversation_sha256=self.version, saved_at=now, attempts=attempts))
        return replay_id

    def save(self, run_id, row):
        info, results = self.load(run_id)
        if row.turn_id not in info.turn_ids or row.turn_id in results:
            raise ValueError('この発言は保存済み、または実行対象外です。')
        _, path = self._paths(run_id)
        results[row.turn_id] = row
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                for result in results.values():
                    stream.write(result.model_dump_json() + '\n')
                stream.flush()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
