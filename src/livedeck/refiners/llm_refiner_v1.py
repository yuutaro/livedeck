"""LLM-based Stage 1.5 transcript refiner (merge / split / context-aware typo correction)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from time import monotonic_ns

import httpcore  # noqa: F401 - avoid lazy import stall inside QThread workers
import httpx
from openai import APIError, AsyncOpenAI, DefaultAsyncHttpxClient

from ..core import Speaker
from ..dialogue import ChunkSpan, DialogueState, RefinementResult, SpeechUnit, align_source_spans, is_backchannel
from ..i18n import load_prompt
from ..llm import LLMConfig, LLMError, chat_create_with_thinking_fallback
from . import RefinerSpec, register_refiner

_MAX_PREV_GAP_NS = 6_000_000_000  # 6.0 seconds
_MAX_TARGET_UNITS = 4

LLM_REFINER_SPEC = RefinerSpec(
    id='llm_refiner_v1',
    label='LLM Transcript Refiner (merge/split/typo fix)',
    description='Uses conversation context and workspace glossary to merge/split STT chunks and fix ASR homophone typos into clean SpeechUnits.',
    requires_llm=True,
    timeout_s=12.0,
)


def _get_instructions(*, lang: str | None = None) -> str:
    return load_prompt('refiner_v1', lang=lang)

_SCHEMA = {
    'name': 'transcript_refinement_v1',
    'strict': True,
    'schema': {
        'type': 'object',
        'additionalProperties': False,
        'required': ['units'],
        'properties': {
            'units': {
                'type': 'array',
                'minItems': 1,
                'maxItems': 6,
                'items': {
                    'type': 'object',
                    'additionalProperties': False,
                    'required': ['text', 'source_unit_ids', 'merge_with_previous'],
                    'properties': {
                        'text': {'type': 'string'},
                        'source_unit_ids': {
                            'type': 'array',
                            'minItems': 1,
                            'items': {'type': 'string'},
                        },
                        'merge_with_previous': {'type': 'boolean'},
                    },
                },
            },
        },
    },
}


def _select_targets(
    state: DialogueState,
    speaker: Speaker,
    target_unit_ids: tuple[str, ...],
) -> tuple[SpeechUnit | None, tuple[SpeechUnit, ...]]:
    """Select target SpeechUnits to refine and an optional immediately preceding same-speaker unit."""
    units = state.units
    if not units:
        return None, ()

    if target_unit_ids:
        wanted = set(target_unit_ids)
        target_indices = [
            i for i, u in enumerate(units)
            if u.unit_id in wanted and u.speaker == speaker and not u.backchannel
        ]
    else:
        target_indices = []
        for i in range(len(units) - 1, -1, -1):
            u = units[i]
            if u.speaker == speaker:
                if u.backchannel:
                    continue
                if u.refined and target_indices:
                    break
                target_indices.append(i)
                if len(target_indices) >= _MAX_TARGET_UNITS:
                    break
            elif not u.backchannel:
                break
        target_indices.reverse()

    if not target_indices:
        return None, ()

    targets = tuple(units[i] for i in target_indices)
    first_idx = target_indices[0]
    first_topic = state.topic_id_for_unit(targets[0].unit_id)

    prev_unit: SpeechUnit | None = None
    for i in range(first_idx - 1, -1, -1):
        cand = units[i]
        if cand.speaker == speaker:
            if cand.backchannel:
                break
            gap_ns = targets[0].start_ns - cand.end_ns
            cand_topic = state.topic_id_for_unit(cand.unit_id)
            if gap_ns <= _MAX_PREV_GAP_NS and (
                first_topic is None or cand_topic is None or first_topic == cand_topic
            ):
                prev_unit = cand
            break
        if not cand.backchannel:
            break

    return prev_unit, targets


def _build_units_from_llm_output(
    raw: dict,
    *,
    speaker: Speaker,
    prev_unit: SpeechUnit | None,
    targets: tuple[SpeechUnit, ...],
    refiner_id: str,
    latency_ms: int,
    raw_texts: Mapping[str, str] | None = None,
) -> RefinementResult:
    rows = raw.get('units') if isinstance(raw, dict) else None
    if not isinstance(rows, list) or not rows:
        return RefinementResult(refiner_id=refiner_id, changed=False, latency_ms=latency_ms, warning='empty_output')

    target_by_id = {u.unit_id: u for u in targets}
    target_order = {u.unit_id: i for i, u in enumerate(targets)}
    cleaned_rows: list[tuple[str, tuple[str, ...], bool]] = []
    covered: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        text = str(row.get('text') or '').strip()
        if not text:
            continue
        raw_ids = row.get('source_unit_ids') or []
        valid_ids = tuple(
            dict.fromkeys(
                uid for uid in raw_ids
                if isinstance(uid, str) and uid in target_by_id
            )
        )
        if not valid_ids:
            continue
        merge_prev = bool(row.get('merge_with_previous'))
        cleaned_rows.append((text, valid_ids, merge_prev))
        covered.update(valid_ids)

    if not cleaned_rows or not covered:
        return RefinementResult(refiner_id=refiner_id, changed=False, latency_ms=latency_ms, warning='invalid_coverage')

    # Ensure every target unit is covered; fall back safely if LLM dropped targets.
    if covered != set(target_by_id):
        return RefinementResult(refiner_id=refiner_id, changed=False, latency_ms=latency_ms, warning='partial_coverage')

    use_prev = prev_unit is not None and cleaned_rows[0][2]
    replace_ids: list[str] = [prev_unit.unit_id] if use_prev and prev_unit is not None else []
    replace_ids.extend(u.unit_id for u in targets)

    span_start = min(
        [u.start_ns for u in targets] + ([prev_unit.start_ns] if use_prev and prev_unit is not None else [])
    )
    span_end = max(u.end_ns for u in targets)

    # 1. Finalize texts and per-row source chunk lists (with truncation/merge fail-safes).
    prepared_rows: list[tuple[str, tuple[str, ...], list[SpeechUnit], bool, tuple[str, ...]]] = []
    for idx, (text, src_unit_ids, _merge_prev) in enumerate(cleaned_rows):
        ordered_src = tuple(sorted(src_unit_ids, key=lambda uid: target_order[uid]))
        src_units = [target_by_id[uid] for uid in ordered_src]
        include_prev = (idx == 0 and use_prev and prev_unit is not None)
        if include_prev and prev_unit is not None:
            # Fail-safe: if LLM set merge_with_previous=True but omitted prev_unit.text, prepend it safely.
            prev_txt = prev_unit.text.strip()
            src_total_len = sum(len(u.text.strip()) for u in src_units)
            prev_head = prev_txt[:8]
            already_has_prev = bool(prev_head and prev_head in text[: max(24, len(prev_head) * 3)])
            if prev_txt and not already_has_prev and len(text) < int((len(prev_txt) + src_total_len) * 0.72):
                sep = (
                    ' '
                    if prev_txt[-1].isascii() and text[:1].isascii() and text[:1] not in '.,!?;:)'
                    else ''
                )
                text = f'{prev_txt}{sep}{text}'
            chunk_ids = tuple(
                dict.fromkeys((*prev_unit.source_chunk_ids, *(cid for u in src_units for cid in u.source_chunk_ids)))
            )
        else:
            # Fail-safe: reject severe truncation (>35% dropped) on single-row output.
            src_total_len = sum(len(u.text.strip()) for u in src_units)
            if len(cleaned_rows) == 1 and src_total_len >= 20 and len(text) < int(src_total_len * 0.65):
                return RefinementResult(
                    refiner_id=refiner_id,
                    changed=False,
                    latency_ms=latency_ms,
                    warning='severe_truncation',
                )
            chunk_ids = tuple(dict.fromkeys(cid for u in src_units for cid in u.source_chunk_ids))
        prepared_rows.append((text, ordered_src, src_units, include_prev, chunk_ids))

    # 2. Compute exact/aligned ChunkSpan tuples over the ordered raw chunks covered by this refinement.
    source_units_all: list[SpeechUnit] = ([prev_unit] if use_prev and prev_unit is not None else []) + list(targets)
    fallback_chunk_texts: dict[str, str] = {}
    ordered_all_chunks: list[str] = []
    for u in source_units_all:
        for cid in u.source_chunk_ids:
            if cid not in fallback_chunk_texts:
                fallback_chunk_texts[cid] = u.text
                ordered_all_chunks.append(cid)
    chunk_pairs: list[tuple[str, str]] = [
        (cid, (raw_texts[cid] if raw_texts is not None and cid in raw_texts else fallback_chunk_texts.get(cid, '')))
        for cid in ordered_all_chunks
    ]
    aligned_spans = align_source_spans(chunk_pairs, [row[0] for row in prepared_rows])

    # 3. Build unallocated SpeechUnits (`unit_id=''`); DialogueState.apply_refinement allocates unique `uXXXX` IDs.
    new_units: list[SpeechUnit] = []
    total_chars = sum(len(row[0]) for row in prepared_rows) or 1
    cursor_ns = span_start
    for idx, (text, ordered_src, src_units, include_prev, fallback_chunk_ids) in enumerate(prepared_rows):
        row_spans = aligned_spans[idx] if idx < len(aligned_spans) else ()
        chunk_ids = tuple(dict.fromkeys(s.chunk_id for s in row_spans)) or fallback_chunk_ids
        if not row_spans and chunk_ids:
            row_spans = tuple(
                ChunkSpan(
                    cid,
                    0,
                    len(raw_texts[cid] if raw_texts is not None and cid in raw_texts else fallback_chunk_texts.get(cid, '')),
                )
                for cid in chunk_ids
            )

        if len(prepared_rows) == 1:
            u_start = span_start
            u_end = span_end
        elif len(ordered_src) == 1 and sum(1 for _, sids, _, _, _ in prepared_rows if ordered_src[0] in sids) == 1:
            u_start = prev_unit.start_ns if (include_prev and prev_unit is not None) else src_units[0].start_ns
            u_end = src_units[-1].end_ns
            cursor_ns = max(cursor_ns, u_end)
        else:
            # Proportional timestamp interpolation for split or re-segmented units.
            u_start = cursor_ns
            if idx == len(prepared_rows) - 1:
                u_end = max(u_start, span_end)
            else:
                share = max(1, int((span_end - span_start) * (len(text) / total_chars)))
                u_end = min(span_end, u_start + share)
            cursor_ns = u_end

        new_units.append(SpeechUnit(
            unit_id='',
            speaker=speaker,
            start_ns=u_start,
            end_ns=max(u_start, u_end),
            text=text,
            source_chunk_ids=chunk_ids,
            backchannel=is_backchannel(text),
            refined=True,
            source_spans=row_spans,
        ))

    return RefinementResult(
        replace_unit_ids=tuple(replace_ids),
        new_units=tuple(new_units),
        refiner_id=refiner_id,
        changed=True,
        latency_ms=latency_ms,
    )


class LLMTranscriptRefiner:
    """Structured-output LLM Stage 1.5 refiner with glossary hints and safe degradation."""

    spec = LLM_REFINER_SPEC

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    async def refine(
        self,
        state: DialogueState,
        speaker: Speaker,
        *,
        glossary: Sequence[str] = (),
        products: Sequence[tuple[str, str]] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> RefinementResult:
        prev_unit, targets = _select_targets(state, speaker, target_unit_ids)
        if not targets:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        recent = [
            {'id': u.unit_id, 'speaker': u.speaker.value, 'text': u.text}
            for u in state.units[-8:]
        ]
        payload: dict[str, object] = {
            'target_speaker': speaker.value,
            'recent_dialogue': recent,
            'previous_unit': None if prev_unit is None else {
                'id': prev_unit.unit_id,
                'text': prev_unit.text,
            },
            'target_units': [
                {
                    'id': u.unit_id,
                    'text': u.text,
                    **(
                        {'uncertain_spans': [{'text': s, 'p': round(p, 2)} for s, p in u.uncertain_spans]}
                        if u.uncertain_spans else {}
                    ),
                    **(
                        {'low_start_confidence': True, 'first_token_prob': round(u.first_token_prob, 2)}
                        if (u.first_token_prob is not None and u.first_token_prob < 0.55) else {}
                    ),
                }
                for u in targets
            ],
        }
        if glossary:
            payload['glossary'] = list(glossary[:32])
        if products:
            from ..analyzers.llm_product_fidelity_v1 import _options, _product_keys

            combined = '\n'.join(u.text for u in targets)
            prod_keys = [(name, _product_keys(name, reading)) for name, reading in products]
            opts = _options(combined, [u.text for u in targets], prod_keys)
            if opts:
                seen_pairs: set[tuple[str, str]] = set()
                cand_rows: list[dict[str, str]] = []
                for opt in opts:
                    pair = (opt.source, opt.name)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        cand_rows.append({'source': opt.source, 'product_name': opt.name})
                payload['product_candidates'] = cand_rows[:12]

        t0 = monotonic_ns()
        try:
            raw = await self._complete(_get_instructions(), payload, _SCHEMA)
        except LLMError:
            latency_ms = (monotonic_ns() - t0) // 1_000_000
            return RefinementResult(
                refiner_id=self.spec.id,
                changed=False,
                latency_ms=latency_ms,
                warning='llm_error',
            )
        latency_ms = (monotonic_ns() - t0) // 1_000_000
        raw_texts = {rc.turn_id: rc.utterance.text for rc in state.raw_chunks}
        return _build_units_from_llm_output(
            raw,
            speaker=speaker,
            prev_unit=prev_unit,
            targets=targets,
            refiner_id=self.spec.id,
            latency_ms=latency_ms,
            raw_texts=raw_texts,
        )

    async def _complete(self, instructions: str, payload: dict, schema: dict) -> dict:
        try:
            async with AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key or 'EMPTY',
                max_retries=0,
                timeout=min(self.spec.timeout_s, self.config.timeout_s),
                http_client=DefaultAsyncHttpxClient(follow_redirects=False),
            ) as client:
                result = await chat_create_with_thinking_fallback(
                    client,
                    self.config,
                    model=self.config.model,
                    temperature=0,
                    max_tokens=700,
                    response_format={'type': 'json_schema', 'json_schema': schema},
                    messages=[
                        {'role': 'system', 'content': instructions},
                        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
                    ],
                )
            return json.loads(result.choices[0].message.content)
        except (APIError, httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, IndexError):
            raise LLMError('Failed to refine transcript.') from None


register_refiner(LLM_REFINER_SPEC, lambda config: LLMTranscriptRefiner(config))
