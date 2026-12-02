"""Workspace-scoped product spelling adjudication after the stateful analyzer."""

from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
import re
import unicodedata

from ..core import InterviewSettings
from ..dialogue import DialogueState, TurnAnalysis
from ..i18n import load_prompt
from ..llm import LLMError
from . import AnalyzerSpec, register_analyzer
from .llm_stateful_v1 import LLMDialogueAnalyzer


def _key(text: str) -> str:
    text = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(chr(ord(c) + 96) if 'ぁ' <= c <= 'ゖ' else c for c in text if not c.isspace())


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from janome.tokenizer import Tokenizer
    except ImportError:
        return None
    return Tokenizer()


def _tokens(text):
    tokenizer = _tokenizer()
    if tokenizer is None:
        for m in re.finditer(r'[ァ-ヺー]+|[ぁ-ゖ]+|[一-龯々]+|[a-zA-Z0-9]+|\S', text):
            yield m.start(), m.end(), _key(m[0])
        return
    cursor = 0
    for token in tokenizer.tokenize(text):
        start = text.find(token.surface, cursor)
        if start < 0:
            break
        cursor = start + len(token.surface)
        yield start, cursor, _key(token.surface if token.reading == '*' else token.reading)


@dataclass(frozen=True)
class _Option:
    start: int
    end: int
    source: str
    name: str


@lru_cache(maxsize=512)
def _product_keys(name, reading):
    forms = (name, reading)
    return frozenset(key for form in forms for key in (
        _key(form), ''.join(k for _, _, k in _tokens(form))
    ) if len(key) >= 3)


def _options(question, pending, products):
    tokens = list(_tokens(question))
    protected = [(m.start(), m.end()) for name, _ in products
                 for m in re.finditer(re.escape(name), question)]
    ranked = []
    for i, (start, _, _) in enumerate(tokens):
        reading = ''
        for _, end, token_key in tokens[i:i + 10]:
            if not token_key:
                continue
            if not token_key.isalnum():
                break
            reading += token_key
            source = question[start:end]
            if any(start < b and end > a for a, b in protected):
                break
            if not any(source in text for text in pending):
                continue
            for name, keys in products:
                score = max((_similarity(k, reading) for k in keys), default=0)
                if score >= 0.84:
                    ranked.append((score, _Option(start, end, source, name)))
    # One best span per overlapping region per target. Do not automatically apply even exact readings.
    kept = []
    for _, option in sorted(ranked, key=lambda pair: (-pair[0], -len(pair[1].source))):
        if not any(o.name == option.name and o.start < option.end and o.end > option.start for o in kept):
            kept.append(option)
    return kept[:16]


def _similarity(target, reading):
    if target == reading:
        return 1
    if min(len(target), len(reading)) < 5 or abs(len(target) - len(reading)) > 2:
        return 0
    return SequenceMatcher(None, target, reading, autojunk=False).ratio()


class ProductFidelityAnalyzer(LLMDialogueAnalyzer):
    spec = AnalyzerSpec(id='llm_product_fidelity_v1', label='LLM Stateful Analyzer (product fidelity)',
                        description='Adjudicates workspace product spelling candidates in resolved questions using conversation context.')

    async def analyze(self, state: DialogueState, settings: InterviewSettings, *, catalog=(), glossary=(), products=()) -> TurnAnalysis:
        base = await super().analyze(state, settings, catalog=catalog, glossary=glossary)
        q = base.resolved_question
        if not q or not products:
            return base
        pending = [u.text for u in state.pending_interviewer_units()]
        options = _options(q, pending, [(n, _product_keys(n, r)) for n, r in products])
        if not options:
            return base
        schema = {'name': 'product_spelling_choices', 'strict': True, 'schema': {
            'type': 'object', 'additionalProperties': False, 'required': ['choices'], 'properties': {
                'choices': {'type': 'array', 'items': {'type': 'integer', 'enum': list(range(len(options)))}}}}}
        payload = {'recent_dialogue': [{'speaker': u.speaker.value, 'text': u.text}
                                       for u in state.units[-8:]], 'resolved_question': q,
                   'candidates': [{'index': i, 'start': o.start, 'source': o.source, 'product_name': o.name}
                                  for i, o in enumerate(options)]}
        try:
            reply = await self._complete(load_prompt('product_fidelity_v1'), payload, schema)
        except LLMError:
            return base
        ids = reply.get('choices') if isinstance(reply, dict) else None
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(options) for i in ids):
            return base
        if not ids:
            return base
        boundary = len(q)
        for o in sorted((options[i] for i in ids), key=lambda o: -o.start):
            if o.end > boundary:
                return base
            q = q[:o.start] + o.name + q[o.end:]
            boundary = o.start
        return replace(base, resolved_question=q)


register_analyzer(ProductFidelityAnalyzer.spec, ProductFidelityAnalyzer)
