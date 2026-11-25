"""Answer generation shared by the desktop worker and offline eval runner."""

import asyncio
import re
from contextlib import aclosing
from time import monotonic_ns
from typing import NamedTuple

from .classifiers import DEFAULT_CLASSIFIER, build_classifier
from .intent import IntentPlanner
from .llm import LLMError, OpenAIAnswerModel

_SENTENCE = re.compile(r"[。！？!?]|[^\s]\n")


class Timing(NamedTuple):
    flush_ms: int
    first_sentence_ms: int | None
    completion_ms: int


def routed_model(config, *, classifier_name: str = DEFAULT_CLASSIFIER):
    classifier = build_classifier(classifier_name, config)
    return IntentPlanner(classifier, lambda prompt: OpenAIAnswerModel(config, prompt=prompt))


async def generate_answer(interview, cutoff, settings, search, model, started_ns, flush_ns, update):
    first_sentence = None
    seen = False

    def elapsed(now):
        return (now - started_ns) // 1_000_000

    try:
        async with asyncio.timeout(30), aclosing(interview.propose(cutoff, settings, search, model)) as proposals:
            async for proposal in proposals:
                seen = True
                if first_sentence is None and _SENTENCE.search(proposal.text):
                    first_sentence = elapsed(monotonic_ns())
                update(proposal)
        if not seen:
            raise LLMError('回答案が返りませんでした。')
        return Timing(elapsed(flush_ns), first_sentence, elapsed(monotonic_ns())), ''
    except TimeoutError:
        return None, '回答案の生成がタイムアウトしました。'
    except LLMError as exc:
        return None, str(exc)
    except Exception:
        return None, '回答案を生成できませんでした。設定と接続先を確認してください。'
