"""One history file per conversation; only actual turns belong in conversation.jsonl."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from . import analyzers, core, dialogue, generation, intent, llm, responders, search
from .analyzers import DEFAULT_ANALYZER
from .responders import DEFAULT_RESPONDER
from .workspace import Strict, atomic_json


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class Conditions(Strict):
    model: str
    classifier: str = DEFAULT_ANALYZER
    responder: str = 'plain'  # Legacy attempts predate responder tracking and used plain text.
    temperature: float | None = Field(default=None, ge=0, le=2)
    qwen_thinking_disabled: bool
    logic_sha256: str
    workspace_sha256: str
    records_sha256: str

    @classmethod
    def capture(cls, config, llm_config, records, *, classifier: str = DEFAULT_ANALYZER,
                responder: str = DEFAULT_RESPONDER):
        analyzer_files = sorted(Path(analyzers.__file__).parent.glob('*.py'))
        responder_files = sorted(Path(responders.__file__).parent.glob('*.py'))
        blobs = [Path(module.__file__).read_bytes() for module in (core, dialogue, generation, intent, llm, search)]
        blobs.extend(p.read_bytes() for p in analyzer_files)
        blobs.extend(p.read_bytes() for p in responder_files)
        logic = b'\0'.join(blobs)
        return cls(model=llm_config.model, classifier=classifier, responder=responder,
                   temperature=llm_config.temperature,
                   qwen_thinking_disabled=llm_config.disable_qwen_thinking,
                   logic_sha256=sha256(logic).hexdigest(), workspace_sha256=digest(config.model_dump(mode='json')),
                   records_sha256=digest(records.model_dump(mode='json')))


class Attempt(Strict):
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r'^[0-9a-f]{32}$')
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    batch_id: str | None = Field(default=None, pattern=r'^[0-9a-f]{32}$')
    conditions: Conditions
    predicted_intents: tuple[intent.Intent, ...] = ()
    answer: str = ''
    format_id: str = ''
    ranked_record_ids: tuple[str, ...] | None = None  # None for attempts predating retrieval tracking.
    cited_record_ids: list[str] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    status: Literal['completed', 'no_action', 'failed']
    completion_ms: int | None = Field(default=None, ge=0)
    error: str = ''

    def sources(self):
        sources = tuple(
            core.Source(**{
                **s,
                'headings': tuple(s.get('headings', ())),
                'cautions': tuple(s.get('cautions', ())),
            })
            for s in self.citations
        )
        if [s.document_id for s in sources] != self.cited_record_ids:
            raise ValueError('出典とレコード ID が一致しません。')
        return sources

    @classmethod
    def from_proposal(cls, conditions, batch_id, proposal, timing, error):
        sources = proposal.citations if proposal else ()
        answer = proposal.text if proposal else ''
        fmt = proposal.format_id if proposal and proposal.format_id else ''
        return cls(conditions=conditions, batch_id=batch_id,
                   predicted_intents=tuple(intent.Intent(i) for i in (proposal.intents if proposal else ())),
                   answer=answer, format_id=fmt,
                   ranked_record_ids=proposal.ranked_record_ids if proposal else None,
                   cited_record_ids=[s.document_id for s in sources],
                   citations=[asdict(s) for s in sources], status='failed' if error else 'completed' if answer else 'no_action',
                   completion_ms=timing.completion_ms if timing else None, error=error)


class AttemptHistory(Strict):
    version: Literal[1] = 1
    conversation_sha256: str
    attempts: dict[str, list[Attempt]] = Field(default_factory=dict)


class AttemptStore:
    def __init__(self, workspace, conversation):
        self.path = workspace.root / 'sessions' / conversation.id / 'attempts.json'
        self.version = digest([turn.model_dump(mode='json') for turn in conversation.turns])
        self.valid_turns = {turn.id for turn in conversation.turns if turn.speaker == 'i'}

    def load(self):
        if any(p.is_symlink() for p in (self.path, self.path.parent, self.path.parent.parent)):
            raise ValueError('試行履歴にシンボリックリンクは使用できません。')
        try:
            history = AttemptHistory.model_validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return {}
        if history.conversation_sha256 != self.version:
            raise ValueError('保存時と会話が異なるため、試行履歴は表示できません。')
        if not history.attempts.keys() <= self.valid_turns:
            raise ValueError('試行履歴の発言 ID が不正です。')
        seen = set()
        for rows in history.attempts.values():
            for row in rows:
                if row.id in seen:
                    raise ValueError('試行 ID が重複しています。')
                seen.add(row.id)
                row.sources()
        return history.attempts

    def append(self, turn_id, row):
        if turn_id not in self.valid_turns:
            raise ValueError('実行対象の発言 ID が不正です。')
        history = self.load()
        if any(row.id == other.id for rows in history.values() for other in rows):
            raise ValueError('試行 ID が重複しています。')
        row.sources()
        history.setdefault(turn_id, []).append(row)
        atomic_json(self.path, AttemptHistory(conversation_sha256=self.version, attempts=history))
        return history
