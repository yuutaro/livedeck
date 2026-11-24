"""Text replay inputs shared by developer tools; never pass gold or future turns to the model."""

from typing import Literal

from .core import Cutoff, Speaker, Utterance
from .intent import Intent
from .workspace import Strict


class Checkpoint(Strict):
    session_id: str
    turn_id: str
    intents: list[Intent]
    relevant_record_ids: list[str] | None = None  # [] means no ranked evidence expected.


class Checkpoints(Strict):
    version: Literal[1] = 1
    checkpoints: list[Checkpoint]


def checkpoints_for(workspace, conversation):
    path = workspace.root / 'checkpoints.json'
    if not path.is_file():
        return {}
    valid = {turn.id for turn in conversation.turns if turn.speaker == 'i'}
    result = {}
    for point in Checkpoints.model_validate_json(path.read_bytes()).checkpoints:
        if point.session_id != conversation.id:
            continue
        if point.turn_id not in valid or point.turn_id in result or not point.intents:
            raise ValueError('チェックポイントの発言 ID または種別を確認してください。')
        result[point.turn_id] = point
    return result


def gold_labels(workspace, conversation):
    return {key: tuple(i.value for i in point.intents)
            for key, point in checkpoints_for(workspace, conversation).items()}


def replay_turns(conversation):
    # Use file order as the cutoff clock. Recorded turns can overlap in actual time.
    return tuple(Utterance(Speaker(turn.speaker), i - 1, i, turn.text)
                 for i, turn in enumerate(conversation.turns, 1))


def cutoff_at(turns, position):
    if not 1 <= position <= len(turns) or turns[position - 1].speaker != Speaker.INTERVIEWER:
        raise ValueError('面接官の発言を選んでください。')
    question = turns[position - 1]
    return Cutoff(question.end_ns, turns[:position], question.text)
