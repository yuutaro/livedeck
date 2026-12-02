"""Streaming OpenAI-compatible adapter for the interview core."""

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpcore  # noqa: F401 - avoid lazy import stall inside QThread workers
import httpx
import openai.resources.chat  # noqa: F401 - preload lazy client.chat resources before QThread start
from openai import APIError, APIStatusError, APITimeoutError, AsyncOpenAI, DefaultAsyncHttpxClient

from .core import AnswerDelta, AnswerRequest
from .i18n import load_prompt


_MARKER = re.compile(r"\[\[(S[0-9]{1,9})\]\]")
_PARTIAL = re.compile(r"\[|\[\[|\[\[S(?:[0-9]{1,9}\]?)?")
_MAX_MARKER = len("[[S123456789]]")


@dataclass(frozen=True, slots=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout_s: float = 20.0
    disable_qwen_thinking: bool = False
    temperature: float | None = None

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.query or url.fragment or not self.model.strip() or not 0 < self.timeout_s < float("inf")):
            raise ValueError("Invalid LLM base_url, model, or timeout_s.")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("LLM temperature must be between 0 and 2.")


class LLMError(RuntimeError):
    """Safe to show in the UI; excludes provider bodies, URLs, prompts and keys."""


class _Citations:
    def __init__(self) -> None:
        self.pending = ""

    def feed(self, chunk: str) -> AnswerDelta:
        data = self.pending + chunk
        # Substitute full markers first: the closing brackets of a marker are
        # not a potential prefix of the next marker.
        ids: list[str] = []
        plain = _MARKER.sub(lambda match: ids.append(match[1]) or "", data)
        self.pending = ""
        # Find a trailing partial tag in the original chunk, not across removed tags.
        for pos in range(max(0, len(data) - _MAX_MARKER + 1), len(data)):
            suffix = data[pos:]
            if _PARTIAL.fullmatch(suffix):
                self.pending = suffix
                plain = plain[:-len(suffix)]
                break
        return AnswerDelta(plain, tuple(ids))

    def finish(self) -> str:
        return self.pending if not self.pending.startswith("[[S") else ""


def _format_evidence(source) -> dict:
    item: dict = {"id": source.id}
    if source.title:
        item["title"] = source.title
    if getattr(source, "cautions", ()):
        item["cautions"] = list(source.cautions)
    item["excerpt"] = source.text
    return item


def _payload(request: AnswerRequest) -> str:
    history = request.cutoff.history
    # On a fresh topic SHIFT with no applicant reply yet, omit redundant single-turn interviewer history
    # that merely repeats `latest_question` so the LLM focuses cleanly on the question and evidence.
    has_user_turn = any(getattr(turn, 'speaker', None) == 'u' or str(getattr(turn, 'speaker', '')) == 'u' for turn in history)
    slim_history = (
        [{"speaker": turn.speaker, "text": turn.text} for turn in history]
        if (has_user_turn or len(history) > 1)
        else []
    )
    body: dict = {}
    if request.settings.situation.strip():
        body["situation"] = request.settings.situation
    if request.settings.answer_policy.strip():
        body["answer_policy"] = request.settings.answer_policy
    if slim_history:
        body["dialogue"] = slim_history
    body["latest_question"] = request.cutoff.question
    body["evidence"] = [_format_evidence(source) for source in request.evidence]
    if request.spoken_points:
        body["spoken_points"] = list(request.spoken_points)
    return json.dumps(body, ensure_ascii=False)


_SPOKEN_POINTS_SCHEMA = {
    'name': 'spoken_points_extraction',
    'strict': True,
    'schema': {
        'type': 'object',
        'additionalProperties': False,
        'required': ['points'],
        'properties': {
            'points': {
                'type': 'array',
                'minItems': 0,
                'maxItems': 3,
                'items': {'type': 'string'},
            },
        },
    },
}


async def extract_spoken_points_llm(
    config: LLMConfig,
    utterance_text: str,
    *,
    topic_label: str = '',
    existing_points: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Background LLM extractor that distills an applicant's utterance into concise spoken points."""
    try:
        async with AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key or 'EMPTY',
            max_retries=0,
            timeout=min(8.0, config.timeout_s),
            http_client=DefaultAsyncHttpxClient(follow_redirects=False),
        ) as client:
            result = await client.chat.completions.create(
                model=config.model,
                temperature=0,
                max_tokens=160,
                response_format={'type': 'json_schema', 'json_schema': _SPOKEN_POINTS_SCHEMA},
                extra_body={'chat_template_kwargs': {'enable_thinking': False}}
                if config.disable_qwen_thinking else None,
                messages=[
                    {'role': 'system', 'content': load_prompt('spoken_points_v1')},
                    {'role': 'user', 'content': json.dumps({
                        'topic': topic_label,
                        'existing_points': list(existing_points),
                        'applicant_utterance': utterance_text,
                    }, ensure_ascii=False)},
                ],
            )
        rows = json.loads(result.choices[0].message.content).get('points') or []
        return tuple(dict.fromkeys(str(p).strip()[:36] for p in rows if str(p).strip()))[:3]
    except (APIError, httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, IndexError):
        return ()


class OpenAIAnswerModel:
    def __init__(self, config: LLMConfig, *, prompt: str | None = None) -> None:
        self.config = config
        self.prompt = prompt

    async def stream(self, request: AnswerRequest) -> AsyncIterator[AnswerDelta]:
        config = self.config
        system_prompt = self.prompt if self.prompt is not None else load_prompt('answer_default_v1')
        parser = _Citations()
        has_answer = False
        completed = False
        try:
            async with AsyncOpenAI(base_url=config.base_url, api_key=config.api_key or "EMPTY",
                                   max_retries=0, timeout=config.timeout_s,
                                   http_client=DefaultAsyncHttpxClient(follow_redirects=False)) as client:
                stream = await client.chat.completions.create(
                    model=config.model, stream=True,
                    **({'temperature': config.temperature} if config.temperature is not None else {}),
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}}
                    if config.disable_qwen_thinking else None,
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": _payload(request)}],
                )
                async with stream:
                    async for chunk in stream:
                        if not chunk.choices:
                            continue
                        choice = chunk.choices[0]
                        if choice.delta and choice.delta.content:
                            delta = parser.feed(choice.delta.content)
                            has_answer |= bool(delta.text.strip())
                            if delta.text or delta.citation_ids:
                                yield delta
                        if choice.finish_reason:
                            if choice.finish_reason != "stop":
                                raise LLMError("LLM stopped generating before completion.")
                            completed = True
                if not completed:
                    raise LLMError("LLM response stream disconnected before completion.")
                tail = parser.finish()
                if tail:
                    has_answer |= bool(tail.strip())
                    yield AnswerDelta(tail)
                if not has_answer:
                    raise LLMError("LLM returned no answer text.")
        except (APITimeoutError, httpx.TimeoutException):
            raise LLMError("LLM request timed out.") from None
        except APIStatusError as exc:
            raise LLMError(f"LLM endpoint returned HTTP {exc.status_code}.") from None
        except (APIError, httpx.HTTPError, json.JSONDecodeError):
            raise LLMError("Failed to connect to LLM or received invalid response format.") from None
