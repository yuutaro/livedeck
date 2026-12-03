"""Text replay inputs shared by developer tools; never pass gold or future turns to the model."""

import json
from typing import Literal

from .core import Cutoff, Speaker, Utterance
from .taxonomy import TagId
from .workspace import Strict


class Checkpoint(Strict):
    session_id: str
    turn_id: str
    intents: list[TagId]
    relevant_record_ids: list[str] | None = None  # [] means no ranked evidence expected.


class Checkpoints(Strict):
    version: Literal[1] = 1
    checkpoints: list[Checkpoint]


def checkpoints_for(workspace, conversation):
    valid = {turn.id for turn in conversation.turns if turn.speaker == 'i'}
    path = workspace.root / 'checkpoints.json'
    if path.is_file():
        result = {}
        for point in Checkpoints.model_validate_json(path.read_bytes()).checkpoints:
            if point.session_id != conversation.id:
                continue
            if point.turn_id not in valid or point.turn_id in result or not point.intents:
                raise ValueError('Invalid checkpoint turn ID or kind.')
            result[point.turn_id] = point
        if result:
            return result

    # Fallback: load trigger turns from dialogue_checkpoints.json when targeting this session.
    dc_path = workspace.root / 'dialogue_checkpoints.json'
    if not dc_path.is_file():
        return {}
    doc = json.loads(dc_path.read_text(encoding='utf-8'))
    if not isinstance(doc, dict) or str(doc.get('session_id') or '').strip() != conversation.id:
        return {}
    result = {}
    for row in doc.get('checkpoints') or ():
        if not isinstance(row, dict):
            continue
        if str(row.get('expected_action') or '').strip() not in ('continue', 'shift'):
            continue
        turn_id = str(row.get('turn_id') or '').strip()
        raw_intents = row.get('expected_intents') or ()
        if not turn_id or turn_id not in valid or turn_id in result or not raw_intents:
            continue
        intents = [str(i) for i in raw_intents]
        rel = row.get('relevant_record_ids')
        result[turn_id] = Checkpoint(
            session_id=conversation.id,
            turn_id=turn_id,
            intents=intents,
            relevant_record_ids=list(rel) if isinstance(rel, list) else None,
        )
    return result


def gold_labels(workspace, conversation):
    return {key: tuple(str(i) for i in point.intents)
            for key, point in checkpoints_for(workspace, conversation).items()}


def replay_turns(conversation):
    # Use file order as the cutoff clock. Recorded turns can overlap in actual time.
    return tuple(Utterance(Speaker(turn.speaker), i - 1, i, turn.text)
                 for i, turn in enumerate(conversation.turns, 1))


def cutoff_at(turns, position):
    if not 1 <= position <= len(turns) or turns[position - 1].speaker != Speaker.INTERVIEWER:
        raise ValueError('Select an interviewer turn.')
    question = turns[position - 1]
    return Cutoff(question.end_ns, turns[:position], question.text)
