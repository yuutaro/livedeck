import asyncio
from pathlib import Path
from shutil import copytree

from cheetsheet.attempts import AttemptStore
from cheetsheet.conversations import ConversationStore
from cheetsheet.core import AnswerDelta
from cheetsheet.full_eval import EvaluationStore, run_full_evaluation
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.llm import LLMConfig
from cheetsheet.workspace import Workspace


def test_headless_batch_scores_ranked_not_cited_or_fixed(tmp_path):
    example = Path(__file__).resolve().parents[2] / 'examples/workspaces/aoba-demo'
    ws = Workspace(copytree(example, tmp_path / 'demo', ignore=lambda _, names:
                            {'attempts.json', 'evaluations.json'} & set(names)))
    conversation = ConversationStore(ws.root).load('2026-01-15_01-00-00-intro')
    seen = []

    async def classify(question, history):
        seen.append(tuple(turn.text for turn in history))
        intent = Intent.INTRO if len(history) == 1 else Intent.EXPERIENCE
        return [IntentPart(intent, 0, len(question))]

    class Model:
        async def stream(self, request):
            assert request.evidence  # The introduction also gets fixed profile evidence.
            yield AnswerDelta('回答案。')  # No citation even when ranking found the right record.

    def run():
        return asyncio.run(run_full_evaluation(ws, conversation, LLMConfig('http://localhost:8000/v1', 'test'),
                                                lambda _: IntentPlanner(classify, lambda _: Model())))

    first = run()
    assert [len(h) for h in seen] == [1, 3, 5]
    assert seen[1] == tuple(t.text for t in conversation.turns[:3])
    assert first.summary() == {'intent_accuracy': 1, 'intent_count': 3, 'recall_at_3': 1,
                               'precision_at_3': 1 / 3, 'retrieval_count': 2, 'unexpected_retrieval': 0,
                               'no_retrieval_count': 1, 'failed': 0, 'total': 3}
    assert first.turns['t0001'].ranked == ()
    assert first.turns['t0003'].cited == ()
    second = run()
    store = AttemptStore(ws, conversation)
    assert first.id != second.id
    assert EvaluationStore(store).load() == [first, second]
    for turn_id, attempts in store.load().items():
        assert [attempt.id for attempt in attempts] == [first.turns[turn_id].attempt_id, second.turns[turn_id].attempt_id]
