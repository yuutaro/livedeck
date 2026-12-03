"""Independent Stage 1.5 TranscriptRefiner evaluation engine.

Feeds recorded Layer 1 STT chunks (from an `STTEvalReport` JSON) through a pluggable
`TranscriptRefiner`, aligns the resulting Layer 2 `SpeechUnit` sequence against ground-truth
turns (`timeline.json` or `STTEvalReport.turns`), and scores CER, proper-noun recall,
numeric recall, fragmentation ratio, boundary F1, over-merge, fabrication warnings, and latency.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean
from time import monotonic_ns
from typing import Literal

from pydantic import Field

from .core import Speaker, Utterance
from .dialogue import DialogueState, SpeechUnit, is_backchannel
from .llm import LLMConfig
from .refiners import DEFAULT_REFINER, TranscriptRefiner, build_refiner, invoke_refiner
from .stt_eval import STTEvalReport, edit_distance, load_workspace_term_aliases, normalize_stt_text
from .workspace import Strict, Workspace

_NUMBER_UNIT_RE = re.compile(
    r'\d+(?:\.\d+)?(?:\s*(?:%|％|円|万円|億円|人|名|回|件|秒|分|時間|日|週間|か月|ヶ月|カ月|年|年半|歳|割|倍|店舗|社))'
)
_CONTENT_TOKEN_RE = re.compile(r'[ァ-ヺー]{4,}|[一-龯々]{4,}|[A-Za-z][A-Za-z0-9_-]{3,}')
_BOUNDARY_TOLERANCE_MS = 1800


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * max(0.0, min(1.0, pct))
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _is_numeric_term(term: str) -> bool:
    return bool(_NUMBER_UNIT_RE.fullmatch(term.strip()))


def _extract_target_terms(text: str, glossary_terms: Sequence[str]) -> tuple[list[str], list[str]]:
    norm = normalize_stt_text(text)
    proper_nouns: list[str] = []
    numerics: list[str] = []
    for term in glossary_terms:
        nt = normalize_stt_text(term)
        if len(nt) >= 2 and nt in norm and term not in proper_nouns:
            proper_nouns.append(term)
    for m in _NUMBER_UNIT_RE.finditer(text):
        tok = m.group(0).strip()
        if tok and tok not in numerics:
            numerics.append(tok)
    return proper_nouns, numerics


def _term_matched(term: str, norm_hyp: str, aliases: Mapping[str, Sequence[str]]) -> bool:
    nt = normalize_stt_text(term)
    if nt and nt in norm_hyp:
        return True
    for alias in aliases.get(term, ()):
        na = normalize_stt_text(alias)
        if na and na in norm_hyp:
            return True
    return False


def _detect_fabrication_warning(
    raw_texts: Sequence[str],
    refined_texts: Sequence[str],
    glossary_terms: Sequence[str],
    aliases: Mapping[str, Sequence[str]],
) -> bool:
    """Flag when a refined unit introduces a >=4-char content token absent from raw STT & glossary."""
    raw_norm = normalize_stt_text(''.join(raw_texts))
    allowed_norm_parts = [raw_norm]
    for term in glossary_terms:
        allowed_norm_parts.append(normalize_stt_text(term))
        for a in aliases.get(term, ()):
            allowed_norm_parts.append(normalize_stt_text(a))
    allowed_blob = '\n'.join(allowed_norm_parts)
    for text in refined_texts:
        for m in _CONTENT_TOKEN_RE.finditer(text):
            tok = normalize_stt_text(m.group(0))
            if len(tok) >= 4 and tok not in allowed_blob:
                return True
    return False


def _overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


class RefinerEvalUnit(Strict):
    unit_id: str
    speaker: Literal['i', 'u']
    start_ms: int
    end_ms: int
    text: str
    source_chunk_ids: list[str] = Field(default_factory=list)
    backchannel: bool = False
    refined: bool = False


class RefinerEvalRow(Strict):
    turn_id: str
    speaker: Literal['i', 'u']
    start_ms: int
    end_ms: int
    gold_text: str
    raw_chunks: list[str] = Field(default_factory=list)
    refined_units: list[str] = Field(default_factory=list)
    raw_cer: float = 0.0
    refined_cer: float = 0.0
    cer_delta: float = 0.0
    raw_chunk_count: int = 0
    refined_unit_count: int = 0
    flags: list[str] = Field(default_factory=list)


class RefinerEvalSummary(Strict):
    total_turns: int = 0
    raw_chunk_count: int = 0
    refined_unit_count: int = 0
    raw_cer: float = 0.0
    refined_cer: float = 0.0
    cer_delta: float = 0.0
    raw_proper_noun_recall: float = 1.0
    refined_proper_noun_recall: float = 1.0
    proper_noun_delta: float = 0.0
    proper_noun_total: int = 0
    raw_numeric_recall: float = 1.0
    refined_numeric_recall: float = 1.0
    numeric_total: int = 0
    raw_fragmentation: float = 1.0
    refined_fragmentation: float = 1.0
    boundary_f1: float = 0.0
    over_merge_count: int = 0
    fabrication_warning_count: int = 0
    latency_avg_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    llm_calls: int = 0


class RefinerEvalReport(Strict):
    version: int = 1
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec='seconds'))
    refiner_id: str
    refiner_label: str = ''
    model: str = ''
    workspace: str = ''
    session_id: str = ''
    source_stt_backend: str = ''
    source_stt_segmenter: str = ''
    summary: RefinerEvalSummary
    rows: list[RefinerEvalRow] = Field(default_factory=list)
    units: list[RefinerEvalUnit] = Field(default_factory=list)


def _compute_boundary_f1(
    gold_turns: Sequence[tuple[str, int, int]],
    units: Sequence[SpeechUnit],
    *,
    tolerance_ms: int = _BOUNDARY_TOLERANCE_MS,
) -> float:
    """Compute boundary F1 over (speaker, start_ms, end_ms) against gold turns."""
    non_bc_gold = list(gold_turns)
    non_bc_units = [
        (u.speaker.value, u.start_ns // 1_000_000, u.end_ns // 1_000_000)
        for u in units
        if not u.backchannel
    ]
    if not non_bc_gold or not non_bc_units:
        return 0.0
    used_units: set[int] = set()
    matched = 0
    for g_spk, g_start, g_end in non_bc_gold:
        best_idx = -1
        best_err = tolerance_ms * 2 + 1
        for i, (u_spk, u_start, u_end) in enumerate(non_bc_units):
            if i in used_units or u_spk != g_spk:
                continue
            err = abs(u_start - g_start) + abs(u_end - g_end)
            if abs(u_start - g_start) <= tolerance_ms and abs(u_end - g_end) <= tolerance_ms and err < best_err:
                best_err = err
                best_idx = i
        if best_idx >= 0:
            used_units.add(best_idx)
            matched += 1
    precision = matched / len(non_bc_units)
    recall = matched / len(non_bc_gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


async def evaluate_refiner_on_stt_report(
    stt_report: STTEvalReport,
    *,
    refiner_id: str = DEFAULT_REFINER,
    refiner: TranscriptRefiner | None = None,
    llm_config: LLMConfig | None = None,
    workspace_dir: Path | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> RefinerEvalReport:
    """Run a TranscriptRefiner sequentially over `stt_report.raw_chunks` and score against gold turns."""
    active_refiner = refiner or build_refiner(refiner_id, llm_config)
    glossary_hints: tuple[str, ...] = ()
    product_readings: tuple[tuple[str, str], ...] = ()
    glossary_terms: list[str] = []
    term_aliases: dict[str, tuple[str, ...]] = {}
    workspace_name = stt_report.workspace_name
    if workspace_dir is not None and workspace_dir.is_dir():
        ws = Workspace(workspace_dir)
        workspace_name = workspace_name or workspace_dir.name
        entries = ws.glossary()
        glossary_hints = tuple(
            f'{e.term}（{e.reading}）' if e.reading else e.term
            for e in entries
            if e.term.strip()
        )
        glossary_terms = [e.term for e in entries if e.term.strip()]
        term_aliases = load_workspace_term_aliases(workspace_dir)
        try:
            product_readings = ws.load_index().product_readings()
        except Exception:
            product_readings = ()

    state = DialogueState()
    sorted_chunks = sorted(stt_report.raw_chunks, key=lambda c: (c.start_ns, c.end_ns))
    latencies: list[float] = []
    llm_calls = 0

    for idx, chunk in enumerate(sorted_chunks, 1):
        speaker = Speaker(chunk.speaker)
        utt = Utterance(
            speaker=speaker,
            start_ns=chunk.start_ns,
            end_ns=max(chunk.start_ns, chunk.end_ns),
            text=chunk.text.strip(),
        )
        turn_id = f't{idx:04d}'
        rec = state.record(
            turn_id,
            utt,
            uncertain_spans=tuple(chunk.uncertain_spans),
            first_token_prob=chunk.first_token_prob,
        )
        unit_id = state.units[-1].unit_id
        if not rec.backchannel:
            t0 = monotonic_ns()
            result = await invoke_refiner(
                active_refiner,
                state,
                speaker,
                glossary=glossary_hints,
                products=product_readings,
                target_unit_ids=(unit_id,),
            )
            elapsed_ms = (monotonic_ns() - t0) / 1_000_000
            latencies.append(float(result.latency_ms or elapsed_ms))
            if active_refiner.spec.requires_llm:
                llm_calls += 1
            if result.changed:
                state.apply_refinement(result)
        if on_progress is not None:
            on_progress(idx, len(sorted_chunks), f'{active_refiner.spec.id}: {idx}/{len(sorted_chunks)}')

    return score_refiner_state(
        stt_report,
        state,
        refiner_id=active_refiner.spec.id,
        refiner_label=active_refiner.spec.label,
        model=(llm_config.model if (llm_config is not None and active_refiner.spec.requires_llm) else ''),
        workspace_name=workspace_name,
        glossary_terms=glossary_terms,
        term_aliases=term_aliases,
        latencies=latencies,
        llm_calls=llm_calls,
    )


def score_refiner_state(
    stt_report: STTEvalReport,
    state: DialogueState,
    *,
    refiner_id: str,
    refiner_label: str = '',
    model: str = '',
    workspace_name: str = '',
    glossary_terms: Sequence[str] = (),
    term_aliases: Mapping[str, Sequence[str]] = {},
    latencies: Sequence[float] = (),
    llm_calls: int = 0,
) -> RefinerEvalReport:
    """Score Layer 2 `state.units` vs Layer 1 `stt_report.raw_chunks` against `stt_report.turns`."""
    raw_chunks = sorted(stt_report.raw_chunks, key=lambda c: (c.start_ns, c.end_ns))
    units = list(state.units)

    # Assign each raw chunk and each SpeechUnit to the best-overlapping gold turn of the same speaker.
    gold_turns = list(stt_report.turns)
    raw_by_turn: dict[str, list[str]] = {t.turn_id: [] for t in gold_turns}
    units_by_turn: dict[str, list[SpeechUnit]] = {t.turn_id: [] for t in gold_turns}
    unit_gold_hits: dict[str, set[str]] = {u.unit_id: set() for u in units}

    for chunk in raw_chunks:
        c_start = chunk.start_ns // 1_000_000
        c_end = chunk.end_ns // 1_000_000
        best_tid = None
        best_ov = 0
        mid = (c_start + c_end) // 2
        for t in gold_turns:
            if t.speaker != chunk.speaker:
                continue
            t_start = t.start_ns // 1_000_000
            t_end = t.end_ns // 1_000_000
            ov = _overlap_ms(c_start, c_end, t_start, t_end)
            if ov > best_ov or (ov == best_ov and ov > 0 and t_start <= mid <= t_end):
                best_ov = ov
                best_tid = t.turn_id
        if best_tid is not None:
            raw_by_turn[best_tid].append(chunk.text)

    for u in units:
        u_start = u.start_ns // 1_000_000
        u_end = u.end_ns // 1_000_000
        best_tid = None
        best_ov = 0
        for t in gold_turns:
            if t.speaker != u.speaker.value:
                continue
            t_start = t.start_ns // 1_000_000
            t_end = t.end_ns // 1_000_000
            ov = _overlap_ms(u_start, u_end, t_start, t_end)
            if ov > 0:
                t_dur = max(1, t_end - t_start)
                if not is_backchannel(t.reference) and ov >= min(800, t_dur // 2):
                    unit_gold_hits[u.unit_id].add(t.turn_id)
            if ov > best_ov:
                best_ov = ov
                best_tid = t.turn_id
        if best_tid is not None:
            units_by_turn[best_tid].append(u)

    over_merged_unit_ids = {uid for uid, hits in unit_gold_hits.items() if len(hits) >= 2}

    rows: list[RefinerEvalRow] = []
    total_ref_chars = 0
    total_raw_edits = 0
    total_ref_edits = 0
    pn_total = 0
    pn_raw_hit = 0
    pn_ref_hit = 0
    num_total = 0
    num_raw_hit = 0
    num_ref_hit = 0
    fabrication_warnings = 0

    for t in gold_turns:
        gold_norm = normalize_stt_text(t.reference)
        raw_list = raw_by_turn.get(t.turn_id, [])
        u_list = units_by_turn.get(t.turn_id, [])
        ref_list = [u.text for u in u_list]

        raw_norm = normalize_stt_text(''.join(raw_list))
        ref_norm = normalize_stt_text(''.join(ref_list))
        ref_len = max(1, len(gold_norm))
        r_ed = edit_distance(gold_norm, raw_norm)
        f_ed = edit_distance(gold_norm, ref_norm)
        r_cer = r_ed / ref_len
        f_cer = f_ed / ref_len
        total_ref_chars += len(gold_norm)
        total_raw_edits += r_ed
        total_ref_edits += f_ed

        pns, nums = _extract_target_terms(t.reference, glossary_terms)
        for term in pns:
            pn_total += 1
            if _term_matched(term, raw_norm, term_aliases):
                pn_raw_hit += 1
            if _term_matched(term, ref_norm, term_aliases):
                pn_ref_hit += 1
        for num in nums:
            num_total += 1
            if _term_matched(num, raw_norm, term_aliases):
                num_raw_hit += 1
            if _term_matched(num, ref_norm, term_aliases):
                num_ref_hit += 1

        flags: list[str] = []
        if f_ed < r_ed:
            flags.append('typo_fixed')
        elif f_ed > r_ed:
            flags.append('cer_worsened')
        if len(raw_list) > 1 and 0 < len(u_list) < len(raw_list):
            flags.append('merged')
        if len(u_list) > len(raw_list) and len(raw_list) > 0:
            flags.append('split')
        if any(u.unit_id in over_merged_unit_ids for u in u_list):
            flags.append('over_merged')
        if any(u.refined for u in u_list) and _detect_fabrication_warning(raw_list, ref_list, glossary_terms, term_aliases):
            flags.append('fabrication_warning')
            fabrication_warnings += 1

        rows.append(RefinerEvalRow(
            turn_id=t.turn_id,
            speaker=t.speaker,
            start_ms=t.start_ns // 1_000_000,
            end_ms=t.end_ns // 1_000_000,
            gold_text=t.reference,
            raw_chunks=raw_list,
            refined_units=ref_list,
            raw_cer=round(r_cer, 4),
            refined_cer=round(f_cer, 4),
            cer_delta=round(f_cer - r_cer, 4),
            raw_chunk_count=len(raw_list),
            refined_unit_count=len(u_list),
            flags=flags,
        ))

    # Overall CER & term recall are computed on speaker-concatenated streams so boundary merges
    # do not double-penalize text accuracy (boundary quality is scored separately by Fragmentation / Boundary F1 / OverMerge).
    stream_ref_chars = 0
    stream_raw_edits = 0
    stream_ref_edits = 0
    pn_total = 0
    pn_raw_hit = 0
    pn_ref_hit = 0
    num_total = 0
    num_raw_hit = 0
    num_ref_hit = 0
    for spk in ('i', 'u'):
        g_text = ''.join(t.reference for t in gold_turns if t.speaker == spk)
        r_text = ''.join(c.text for c in raw_chunks if c.speaker == spk)
        u_text = ''.join(u.text for u in units if u.speaker.value == spk)
        g_norm = normalize_stt_text(g_text)
        r_norm = normalize_stt_text(r_text)
        u_norm = normalize_stt_text(u_text)
        stream_ref_chars += len(g_norm)
        stream_raw_edits += edit_distance(g_norm, r_norm)
        stream_ref_edits += edit_distance(g_norm, u_norm)
        pns, nums = _extract_target_terms(g_text, glossary_terms)
        for term in pns:
            pn_total += 1
            if _term_matched(term, r_norm, term_aliases):
                pn_raw_hit += 1
            if _term_matched(term, u_norm, term_aliases):
                pn_ref_hit += 1
        for num in nums:
            num_total += 1
            if _term_matched(num, r_norm, term_aliases):
                num_raw_hit += 1
            if _term_matched(num, u_norm, term_aliases):
                num_ref_hit += 1

    denom = max(1, stream_ref_chars)
    overall_raw_cer = stream_raw_edits / denom
    overall_ref_cer = stream_ref_edits / denom
    raw_pn_rec = (pn_raw_hit / pn_total) if pn_total else 1.0
    ref_pn_rec = (pn_ref_hit / pn_total) if pn_total else 1.0
    raw_num_rec = (num_raw_hit / num_total) if num_total else 1.0
    ref_num_rec = (num_ref_hit / num_total) if num_total else 1.0

    non_bc_gold = [
        (t.speaker, t.start_ns // 1_000_000, t.end_ns // 1_000_000)
        for t in gold_turns
        if not is_backchannel(t.reference)
    ]
    gold_count = max(1, len(gold_turns))
    boundary_f1 = _compute_boundary_f1(non_bc_gold, units)

    summary = RefinerEvalSummary(
        total_turns=len(gold_turns),
        raw_chunk_count=len(raw_chunks),
        refined_unit_count=len(units),
        raw_cer=round(overall_raw_cer, 4),
        refined_cer=round(overall_ref_cer, 4),
        cer_delta=round(overall_ref_cer - overall_raw_cer, 4),
        raw_proper_noun_recall=round(raw_pn_rec, 4),
        refined_proper_noun_recall=round(ref_pn_rec, 4),
        proper_noun_delta=round(ref_pn_rec - raw_pn_rec, 4),
        proper_noun_total=pn_total,
        raw_numeric_recall=round(raw_num_rec, 4),
        refined_numeric_recall=round(ref_num_rec, 4),
        numeric_total=num_total,
        raw_fragmentation=round(len(raw_chunks) / gold_count, 3),
        refined_fragmentation=round(len(units) / gold_count, 3),
        boundary_f1=round(boundary_f1, 4),
        over_merge_count=len(over_merged_unit_ids),
        fabrication_warning_count=fabrication_warnings,
        latency_avg_ms=round(mean(latencies), 1) if latencies else 0.0,
        latency_p50_ms=round(_percentile(latencies, 0.5), 1) if latencies else 0.0,
        latency_p95_ms=round(_percentile(latencies, 0.95), 1) if latencies else 0.0,
        llm_calls=llm_calls,
    )

    eval_units = [
        RefinerEvalUnit(
            unit_id=u.unit_id,
            speaker=u.speaker.value,
            start_ms=u.start_ns // 1_000_000,
            end_ms=u.end_ns // 1_000_000,
            text=u.text,
            source_chunk_ids=list(u.source_chunk_ids),
            backchannel=u.backchannel,
            refined=u.refined,
        )
        for u in units
    ]

    return RefinerEvalReport(
        refiner_id=refiner_id,
        refiner_label=refiner_label,
        model=model,
        workspace=workspace_name or stt_report.workspace_name,
        session_id=stt_report.session_id,
        source_stt_backend=stt_report.backend,
        source_stt_segmenter=stt_report.segmenter,
        summary=summary,
        rows=rows,
        units=eval_units,
    )


def load_stt_report(path: Path) -> STTEvalReport:
    return STTEvalReport.model_validate_json(path.read_text(encoding='utf-8'))


def save_refiner_report(report: RefinerEvalReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(mode='json'), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return path


def load_refiner_report(path: Path) -> RefinerEvalReport:
    return RefinerEvalReport.model_validate_json(path.read_text(encoding='utf-8'))
