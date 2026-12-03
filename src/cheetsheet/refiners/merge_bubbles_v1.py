"""0ms deterministic bubble-merging refiner (merges consecutive same-speaker fragments)."""

from __future__ import annotations

from collections.abc import Sequence
import re

from ..core import Speaker
from ..dialogue import ChunkSpan, DialogueState, RefinementResult, SpeechUnit, is_backchannel
from . import RefinerSpec, register_refiner

MERGE_BUBBLES_REFINER_SPEC = RefinerSpec(
    id='merge_bubbles_v1',
    label='Merge Bubbles (No LLM)',
    description='Deterministically merges consecutive same-speaker non-backchannel chunks into a single SpeechUnit without calling an LLM.',
    requires_llm=False,
    timeout_s=1.0,
)

_ASCII_WORD_END_RE = re.compile(r'[A-Za-z0-9]$')
_ASCII_WORD_START_RE = re.compile(r'^[A-Za-z0-9]')
_COMPLETE_PUNCT_RE = re.compile(r'[。！？!?]\s*$')
_QUESTION_END_RE = re.compile(r'(?:[？?]|(?:ですか|ますか|でしょうか|ませんか|ください)[。！!\s]*)$')
# Even when ASR inserts a trailing period, clauses ending with particles/conjunctions are mid-sentence cuts.
_INCOMPLETE_CLAUSE_RE = re.compile(
    r'(?:[、,]|(?:ですけど|ますけど|なんですけど|んだけど|ですが|ますが|なので|ので|から|けど|けれど|のに|たり|して|いて|って|て|で|に|を|は|が|と|も|の))[。！？!?\s]*$'
)
_DEFAULT_MAX_GAP_NS = 2_500_000_000  # 2.5 seconds
_LOW_START_PROB_THRESHOLD = 0.55
_LOW_START_MAX_GAP_NS = 1_800_000_000  # 1.8 seconds for low-start-confidence fragment
_DEFAULT_MAX_MERGED_CHARS = 240


def _join_japanese_fragments(left: str, right: str) -> str:
    a = left.strip()
    b = right.strip()
    if not a:
        return b
    if not b:
        return a
    # Strip artificial mid-sentence period added by ASR before joining a continuation fragment.
    if a.endswith('。') and _INCOMPLETE_CLAUSE_RE.search(a):
        a = a[:-1] + '、'
    if _ASCII_WORD_END_RE.search(a) and _ASCII_WORD_START_RE.search(b):
        return f'{a} {b}'
    return f'{a}{b}'


class MergeBubblesRefiner:
    """0ms rule-based refiner that merges adjacent same-speaker fragments within the same topic."""

    spec = MERGE_BUBBLES_REFINER_SPEC

    def __init__(
        self,
        *,
        max_gap_ns: int = _DEFAULT_MAX_GAP_NS,
        max_merged_chars: int = _DEFAULT_MAX_MERGED_CHARS,
    ) -> None:
        self.max_gap_ns = max_gap_ns
        self.max_merged_chars = max_merged_chars

    def refine_sync(
        self,
        state: DialogueState,
        speaker: Speaker,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> RefinementResult:
        del glossary
        units = state.units
        if len(units) < 2:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        if target_unit_ids:
            target_id = target_unit_ids[-1]
            target_idx = next((i for i in range(len(units) - 1, -1, -1) if units[i].unit_id == target_id), -1)
        else:
            target_idx = next((i for i in range(len(units) - 1, -1, -1) if units[i].speaker == speaker), -1)

        if target_idx <= 0:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        target = units[target_idx]
        if target.speaker != speaker or target.backchannel:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        # Find the immediately preceding substantive unit by the same speaker,
        # allowing only opposite-speaker backchannels in between.
        prev_idx = -1
        for i in range(target_idx - 1, -1, -1):
            cand = units[i]
            if cand.speaker == speaker:
                if not cand.backchannel:
                    prev_idx = i
                break
            if not cand.backchannel:
                # Substantive speech from the other speaker breaks the turn.
                break

        if prev_idx < 0:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        prev = units[prev_idx]
        gap_ns = target.start_ns - prev.end_ns
        if gap_ns > self.max_gap_ns:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        prev_stripped = prev.text.strip()
        is_complete = bool(_COMPLETE_PUNCT_RE.search(prev_stripped)) and not bool(
            _INCOMPLETE_CLAUSE_RE.search(prev_stripped)
        )
        low_start_fragment = (
            target.first_token_prob is not None
            and target.first_token_prob < _LOW_START_PROB_THRESHOLD
            and gap_ns <= _LOW_START_MAX_GAP_NS
            and not _QUESTION_END_RE.search(prev_stripped)
        )
        if is_complete and not low_start_fragment:
            # Do not blindly merge two already-complete sentences in 0ms rule mode (prevents cross-turn over-merge).
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        prev_topic = state.topic_id_for_unit(prev.unit_id)
        target_topic = state.topic_id_for_unit(target.unit_id)
        if prev_topic is not None and target_topic is not None and prev_topic != target_topic:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        merged_text = _join_japanese_fragments(prev.text, target.text)
        if len(merged_text) > self.max_merged_chars:
            return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

        merged_sources = tuple(dict.fromkeys((*prev.source_chunk_ids, *target.source_chunk_ids)))
        raw_texts = {rc.turn_id: rc.utterance.text for rc in state.raw_chunks}
        prev_spans = prev.source_spans or tuple(
            ChunkSpan(cid, 0, len(raw_texts.get(cid, prev.text))) for cid in prev.source_chunk_ids
        )
        target_spans = target.source_spans or tuple(
            ChunkSpan(cid, 0, len(raw_texts.get(cid, target.text))) for cid in target.source_chunk_ids
        )
        merged_spans = tuple(dict.fromkeys((*prev_spans, *target_spans)))
        merged = SpeechUnit(
            unit_id='',
            speaker=speaker,
            start_ns=min(prev.start_ns, target.start_ns),
            end_ns=max(prev.end_ns, target.end_ns),
            text=merged_text,
            source_chunk_ids=merged_sources,
            backchannel=is_backchannel(merged_text),
            refined=True,
            source_spans=merged_spans,
        )
        return RefinementResult(
            replace_unit_ids=(prev.unit_id, target.unit_id),
            new_units=(merged,),
            refiner_id=self.spec.id,
            changed=True,
            latency_ms=0,
        )

    async def refine(
        self,
        state: DialogueState,
        speaker: Speaker,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> RefinementResult:
        return self.refine_sync(state, speaker, glossary=glossary, target_unit_ids=target_unit_ids)


register_refiner(MERGE_BUBBLES_REFINER_SPEC, lambda _config: MergeBubblesRefiner())
