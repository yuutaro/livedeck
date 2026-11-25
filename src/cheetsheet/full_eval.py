"""Full-interview evaluation shared by the replay GUI and CLI."""

from datetime import datetime, timezone
from statistics import mean
from time import monotonic_ns
from typing import Literal
from uuid import uuid4

from pydantic import Field

from .attempts import Attempt, AttemptStore, Conditions
from .classifiers import DEFAULT_CLASSIFIER
from .core import Interview
from .generation import generate_answer, routed_model
from .replay import Checkpoint, checkpoints_for, cutoff_at, replay_turns
from .workspace import Strict, atomic_json

K = 3


class TurnScore(Strict):
    gold: Checkpoint
    attempt_id: str | None
    predicted_intents: tuple[str, ...] = ()
    ranked: tuple[str, ...] | None = None
    cited: tuple[str, ...] = ()
    intent_correct: bool | None = None
    recall: float | None = None
    precision: float | None = None
    unexpected_retrieval: bool | None = None
    error: str = ''


class Evaluation(Strict):
    version: Literal[1] = 1
    k: Literal[3] = K
    id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    conditions: Conditions
    record_titles: dict[str, str]
    turns: dict[str, TurnScore]

    def summary(self):
        def average(key):
            values = [getattr(row, key) for row in self.turns.values() if getattr(row, key) is not None]
            return (mean(values) if values else None), len(values)

        intent, n_intent = average('intent_correct')
        recall, n_retrieval = average('recall')
        precision, _ = average('precision')
        negatives = [row.unexpected_retrieval for row in self.turns.values() if row.unexpected_retrieval is not None]
        return dict(intent_accuracy=intent, intent_count=n_intent, recall_at_3=recall, precision_at_3=precision,
                    retrieval_count=n_retrieval, unexpected_retrieval=sum(negatives), no_retrieval_count=len(negatives),
                    failed=sum(bool(row.error) for row in self.turns.values()), total=len(self.turns))


class EvaluationHistory(Strict):
    version: Literal[1] = 1
    conversation_sha256: str
    evaluations: list[Evaluation]


class EvaluationStore:
    def __init__(self, attempts):
        self.path = attempts.path.with_name('evaluations.json')
        self.version = attempts.version

    def load(self):
        if any(p.is_symlink() for p in (self.path, self.path.parent, self.path.parent.parent)):
            raise ValueError('評価履歴にシンボリックリンクは使用できません。')
        try:
            history = EvaluationHistory.model_validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return []
        if history.conversation_sha256 != self.version:
            raise ValueError('評価時と会話が異なります。')
        return history.evaluations

    def append(self, evaluation):
        history = self.load()
        atomic_json(self.path, EvaluationHistory(conversation_sha256=self.version, evaluations=[*history, evaluation]))
        return [*history, evaluation]


class EvaluationBatch:
    def __init__(self, workspace, conversation, records, conditions):
        self.id = uuid4().hex
        self.conditions = conditions
        self.points = checkpoints_for(workspace, conversation)
        if not self.points:
            raise ValueError('この会話に評価用のチェックポイントがありません。')
        self.record_titles = {record.id: record.title for record in records.records}
        for point in self.points.values():
            if point.relevant_record_ids is not None and not set(point.relevant_record_ids) <= self.record_titles.keys():
                raise ValueError(f'{point.turn_id}: 正解レコード ID が索引にありません。')

    def score(self, history):
        turns = {}
        for turn_id, gold in self.points.items():
            row = next((a for a in reversed(history.get(turn_id, ())) if a.batch_id == self.id), None)
            if row is None:
                turns[turn_id] = TurnScore(gold=gold, attempt_id=None, intent_correct=False, error='試行なし')
                continue
            predicted = tuple(i.value for i in row.predicted_intents)
            correct = set(predicted) == {i.value for i in gold.intents}
            ranked = None if row.ranked_record_ids is None else tuple(dict.fromkeys(row.ranked_record_ids))[:K]
            expected = set(gold.relevant_record_ids or ())
            recall = precision = unexpected = None
            if gold.relevant_record_ids is not None:
                if expected:
                    hits = len(expected.intersection(ranked or ()))
                    recall, precision = hits / len(expected), hits / K
                else:
                    unexpected = bool(ranked) if ranked is not None else None
            turns[turn_id] = TurnScore(gold=gold, attempt_id=row.id, predicted_intents=predicted,
                                       ranked=ranked, cited=tuple(row.cited_record_ids), intent_correct=correct,
                                       recall=recall, precision=precision, unexpected_retrieval=unexpected,
                                       error=(row.error or '生成失敗') if row.status == 'failed' else '')
        used = {record_id for row in turns.values() for record_id in
                (*(row.gold.relevant_record_ids or ()), *(row.ranked or ()), *row.cited)}
        titles = {record_id: self.record_titles[record_id] for record_id in used if record_id in self.record_titles}
        return Evaluation(id=self.id, conditions=self.conditions, record_titles=titles, turns=turns)


async def run_full_evaluation(workspace, conversation, llm_config, model_factory=routed_model,
                              *, classifier_name: str = DEFAULT_CLASSIFIER):
    """Generate and persist a full-interview run without Qt or audio."""
    config = workspace.config()
    records = workspace.records()
    search = workspace.validate(records, config=config)
    conditions = Conditions.capture(config, llm_config, records, classifier=classifier_name)
    batch = EvaluationBatch(workspace, conversation, records, conditions)
    store = AttemptStore(workspace, conversation)
    evaluations = EvaluationStore(store)
    evaluations.load()
    history = store.load()
    model = (routed_model(llm_config, classifier_name=classifier_name)
             if model_factory is routed_model else model_factory(llm_config))
    turns = replay_turns(conversation)
    for position, turn in enumerate(conversation.turns, 1):
        if turn.id not in batch.points:
            continue
        proposal = None

        def update(value):
            nonlocal proposal
            proposal = value

        now = monotonic_ns()
        timing, error = await generate_answer(Interview(), cutoff_at(turns, position), config.settings(),
                                              search, model, now, now, update)
        history = store.append(turn.id, Attempt.from_proposal(conditions, batch.id, proposal, timing, error))
    result = batch.score(history)
    evaluations.append(result)
    return result
