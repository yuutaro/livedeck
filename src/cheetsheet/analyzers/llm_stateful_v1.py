"""Stateful LLM mid-stage dialogue analyzer v1 (two-layer topic + intent unification)."""

from __future__ import annotations

from collections.abc import Sequence
import json

import httpcore  # noqa: F401 - avoid lazy import stall inside QThread workers
import httpx
from openai import APIError, AsyncOpenAI, DefaultAsyncHttpxClient

from ..core import InterviewSettings
from ..dialogue import DialogueState, TurnAction, TurnAnalysis, _normalize_analysis
from ..i18n import load_prompt
from ..llm import LLMConfig, LLMError
from ..taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry
from . import AnalyzerSpec, register_analyzer


def _build_llm_instructions(tags: TagRegistry, *, lang: str | None = None) -> str:
    return load_prompt('analyzer_v1', lang=lang).replace('{tag_rules}', tags.render_prompt_rules())


def _build_llm_schema(tags: TagRegistry) -> dict:
    return {
        'name': 'dialogue_turn_analysis',
        'strict': True,
        'schema': {
            'type': 'object',
            'additionalProperties': False,
            'required': ['action', 'topic_label', 'resolved_question', 'shift_start_unit_id', 'parts'],
            'properties': {
                'action': {'type': 'string', 'enum': [a.value for a in TurnAction]},
                'topic_label': {'type': 'string'},
                'resolved_question': {'type': 'string'},
                'shift_start_unit_id': {'type': 'string'},
                'parts': {
                    'type': 'array',
                    'minItems': 0,
                    'maxItems': 4,
                    'items': {
                        'type': 'object',
                        'additionalProperties': False,
                        'required': ['intent', 'question'],
                        'properties': {
                            'intent': {'type': 'string', 'enum': list(tags.tag_ids())},
                            'question': {'type': 'string'},
                        },
                    },
                },
            },
        },
    }


LLM_ANALYZER_SPEC = AnalyzerSpec(
    id='llm_stateful_v1',
    label='LLM Stateful Analyzer v1 (topic + intent)',
    description='Performs backchannel merging, wait/continue/shift classification, topic tagging, and intent classification in one structured JSON call.',
    requires_llm=True,
    timeout_s=12.0,
)


class LLMDialogueAnalyzer:
    spec = LLM_ANALYZER_SPEC

    def __init__(self, config: LLMConfig, tags: TagRegistry = DEFAULT_TAG_REGISTRY) -> None:
        self.config = config
        self.tags = tags

    def _instructions(self) -> str:
        return _build_llm_instructions(self.tags)

    async def analyze(
        self,
        state: DialogueState,
        settings: InterviewSettings,
        *,
        catalog: Sequence[str] = (),
        glossary: Sequence[str] = (),
    ) -> TurnAnalysis:
        del settings, glossary
        pending = state.pending_interviewer_units()
        if not pending:
            return TurnAnalysis(action=TurnAction.WAIT)
        latest = pending[-1]
        if latest.backchannel:
            return TurnAnalysis(action=TurnAction.WAIT)

        active = state.active_topic
        recent = [
            {'id': unit.unit_id, 'speaker': unit.speaker.value, 'text': unit.text}
            for unit in state.units[-8:]
        ]
        pending_payload = [
            {'id': unit.unit_id, 'text': unit.text}
            for unit in pending
        ]
        payload = {
            'active_topic': None if active is None else {
                'topic_id': active.topic_id,
                'label': active.label,
                'intents': list(active.intents),
                'previous_question': active.resolved_question,
            },
            'recent_dialogue': recent,
            'pending_interviewer_utterances': pending_payload,
        }
        if catalog:
            payload['topic_catalog'] = list(catalog[:48])
        try:
            raw = await self._complete(self._instructions(), payload, _build_llm_schema(self.tags))
            return _normalize_analysis(
                raw,
                pending_ids=tuple(unit.unit_id for unit in pending),
                pending_text='\n'.join(unit.text for unit in pending),
                pending_texts=tuple(unit.text for unit in pending),
                has_active_topic=active is not None,
                tags=self.tags,
                active_topic_intents=() if active is None else active.intents,
            )
        except (ValueError, TypeError, AttributeError, KeyError, IndexError):
            raise LLMError('Failed to analyze dialogue state.') from None

    async def _complete(self, instructions: str, payload: dict, schema: dict) -> dict:
        try:
            async with AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key or 'EMPTY',
                max_retries=0,
                timeout=min(self.spec.timeout_s, self.config.timeout_s),
                http_client=DefaultAsyncHttpxClient(follow_redirects=False),
            ) as client:
                result = await client.chat.completions.create(
                    model=self.config.model,
                    temperature=0,
                    max_tokens=300,
                    response_format={'type': 'json_schema', 'json_schema': schema},
                    extra_body={'chat_template_kwargs': {'enable_thinking': False}}
                    if self.config.disable_qwen_thinking else None,
                    messages=[
                        {'role': 'system', 'content': instructions},
                        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
                    ],
                )
            return json.loads(result.choices[0].message.content)
        except (APIError, httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, IndexError):
            raise LLMError('Failed to analyze dialogue state.') from None


register_analyzer(LLM_ANALYZER_SPEC, lambda config, tags: LLMDialogueAnalyzer(config, tags))
