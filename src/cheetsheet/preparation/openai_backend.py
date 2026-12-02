"""Default preparation adapter: one structured request, then targeted repairs."""

import json

import httpx
from openai import APIError, AsyncOpenAI, DefaultAsyncHttpxClient

from . import Batch
from ..glossary import extract_glossary_candidates
from ..i18n import load_prompt
from ..llm import LLMConfig


class OpenAIPreparation:
    def __init__(self, config: LLMConfig):
        self.config = config

    async def propose(self, originals, config, *, pending, feedback):
        candidates = extract_glossary_candidates(
            [config.name, config.situation] + ['\n'.join(doc.lines) for doc in originals.values()]
        )
        data = {'settings': config.model_dump(), 'pending': list(pending), 'feedback': dict(feedback),
                'glossary_candidates': candidates,
                'documents': {path: [f'{i}: {line}' for i, line in enumerate(doc.lines, 1)]
                              for path, doc in originals.items()}}
        llm = self.config
        try:
            async with AsyncOpenAI(base_url=llm.base_url, api_key=llm.api_key or 'EMPTY',
                                   timeout=max(llm.timeout_s, 60), max_retries=0,
                                   http_client=DefaultAsyncHttpxClient(follow_redirects=False)) as client:
                response = await client.chat.completions.create(
                    model=llm.model, temperature=0, response_format={'type': 'json_schema', 'json_schema': {
                        'name': 'workspace_preparation', 'strict': True, 'schema': Batch.model_json_schema(),
                    }}, extra_body={'chat_template_kwargs': {'enable_thinking': False}}
                    if llm.disable_qwen_thinking else None,
                    messages=[{'role': 'system', 'content': load_prompt('preparation_v1')},
                              {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}],
                )
        except (APIError, httpx.HTTPError):
            raise ValueError('Failed to connect to the preparation API, or document size/model/settings exceeded limits.') from None
        try:
            return json.loads(response.choices[0].message.content)
        except (ValueError, TypeError, IndexError):
            return {}
