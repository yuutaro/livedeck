"""Baseline LLM JSON-Schema intent classifier wrapping the original implementation."""

from __future__ import annotations

from collections.abc import Sequence

from ..core import Cutoff, InterviewSettings
from ..intent import Intent, IntentPart, is_pure_greeting
from ..llm import LLMConfig, classify_intent
from . import ClassifierSpec, DEFAULT_CLASSIFIER, register_classifier

BASELINE_SPEC = ClassifierSpec(
    id=DEFAULT_CLASSIFIER,
    label='Baseline (現行 LLM)',
    description='現行の OpenAI 互換 JSON Schema 意図分類器（直近6発話＋スパン抽出）。',
    requires_llm=True,
    timeout_s=5.0,
)


class BaselineLLMClassifier:
    spec = BASELINE_SPEC

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    async def classify(self, cutoff: Cutoff, settings: InterviewSettings) -> Sequence[IntentPart]:
        del settings
        question = cutoff.question
        if is_pure_greeting(question):
            return (IntentPart(Intent.GREETING, 0, len(question)),)
        return await classify_intent(self.config, question, cutoff.history[-6:])


register_classifier(BASELINE_SPEC, lambda config: BaselineLLMClassifier(config))
