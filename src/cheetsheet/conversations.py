"""Shared storage for saved practice and evaluation conversations; no live recording."""

import re
import secrets
import string
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from .workspace import Strict, atomic_json

_SESSION_ID = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}-[a-z0-9]{5}(?:-[a-z0-9]+)*')
_ALPHABET = string.ascii_lowercase + string.digits


class SessionInfo(Strict):
    version: Literal[1] = 1
    name: str = Field(min_length=1)
    kind: Literal['practice', 'interview', 'example'] = 'practice'
    started_at: datetime
    variant: Literal['clean', 'live', 'live_stt'] = 'clean'
    base_session_id: str | None = None

    @model_validator(mode='after')
    def require_timezone(self) -> Self:
        if self.started_at.utcoffset() is None or not self.name.strip():
            raise ValueError('セッションには表示名とタイムゾーン付きの日時が必要です。')
        if self.base_session_id is not None and not _SESSION_ID.fullmatch(self.base_session_id):
            raise ValueError('派生元のセッション ID が不正です。')
        return self


class Turn(Strict):
    id: str = Field(pattern=r'^t[0-9]{4,}$')
    speaker: Literal['i', 'u']
    text: str = Field(min_length=1)
    start_ns: int | None = Field(default=None, ge=0)
    end_ns: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def check_turn(self) -> Self:
        if (not self.text.strip() or (self.start_ns is None) != (self.end_ns is None)
                or (self.start_ns is not None and self.start_ns > self.end_ns)):
            raise ValueError('発言の本文または開始・終了時刻が不正です。')
        return self


def _validate_turns(turns):
    turns = tuple(turns)
    if not turns:
        raise ValueError('会話に発言がありません。')
    ids = [int(t.id[1:]) for t in turns]
    if ids[0] < 1 or any(b <= a for a, b in zip(ids, ids[1:])):
        raise ValueError('発言 ID は t0001 以降の昇順で、重複なしにしてください。')
    return turns


def read_turns(path: Path) -> tuple[Turn, ...]:
    turns = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if line.strip():
            try:
                turns.append(Turn.model_validate_json(line))
            except ValueError:
                raise ValueError(f'会話の {number} 行目が不正です。') from None
    return _validate_turns(turns)


def _prefix(when):
    return when.astimezone(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')


def _suffix():
    return ''.join(secrets.choice(_ALPHABET) for _ in range(5))


@dataclass(frozen=True, slots=True)
class SavedConversation:
    id: str
    info: SessionInfo
    turns: tuple[Turn, ...]


class ConversationStore:
    def __init__(self, workspace_root: Path):
        self.root = workspace_root / 'sessions'

    def list_ids(self):
        if self.root.is_symlink():
            raise ValueError('sessions/ は通常のフォルダーにしてください。')
        if not self.root.exists():
            return ()
        return tuple(sorted((p.name for p in self.root.iterdir()
                             if _SESSION_ID.fullmatch(p.name) and p.is_dir() and not p.is_symlink()),
                            reverse=True))

    def load(self, session_id: str) -> SavedConversation:
        if not _SESSION_ID.fullmatch(session_id) or self.root.is_symlink():
            raise ValueError('セッション ID が不正です。')
        path = self.root / session_id
        info_path, turns_path = path / 'session.json', path / 'conversation.jsonl'
        if any(p.is_symlink() for p in (path, info_path, turns_path)):
            raise ValueError('セッションにシンボリックリンクは使用できません。')
        info = SessionInfo.model_validate_json(info_path.read_bytes())
        if not session_id.startswith(f'{_prefix(info.started_at)}-'):
            raise ValueError('セッション ID と実施日時が一致しません。')
        return SavedConversation(session_id, info, read_turns(turns_path))

    def create(self, info: SessionInfo, turns) -> SavedConversation:
        turns = _validate_turns(turns)
        self.root.mkdir(exist_ok=True)
        if self.root.is_symlink():
            raise ValueError('sessions/ は通常のフォルダーにしてください。')
        for _ in range(20):
            session_id = f'{_prefix(info.started_at)}-{_suffix()}'
            path = self.root / session_id
            try:
                path.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            info_path, turns_path = path / 'session.json', path / 'conversation.jsonl'
            try:
                turns_path.write_text(''.join(t.model_dump_json(exclude_none=True) + '\n' for t in turns),
                                      encoding='utf-8')
                atomic_json(info_path, info)
            except OSError:
                info_path.unlink(missing_ok=True)
                turns_path.unlink(missing_ok=True)
                path.rmdir()
                raise
            return SavedConversation(session_id, info, turns)
        raise FileExistsError('重複しないセッション ID を発行できませんでした。')
