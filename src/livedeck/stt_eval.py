"""Shared STT session evaluation engine (segmentation granularity, CER, proper-noun recall, hallucinations, latency).

Used by both headless CLI (`eval/runners/eval_stt_session.py`) and the developer GUI (`stt_eval_view.py`).
"""

from __future__ import annotations

from array import array
import base64
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import threading
from time import monotonic_ns
from typing import Literal
import unicodedata
import wave

from pydantic import Field

from .conversations import ConversationStore, SessionInfo, Turn, _SESSION_ID
from .stt import DEFAULT_ASR_BACKEND, DEFAULT_SEGMENTER, SegmenterConfig, build_segmenter
from .stt_engine import BYTES_PER_FRAME, FRAME_NS, MAX_CHUNK, SAMPLE_RATE
from .workspace import Strict

_NUMBER_UNIT_RE = re.compile(
    r'\d+(?:\.\d+)?(?:\s*(?:%|％|円|万円|億円|人|名|回|件|秒|分|時間|日|週間|か月|ヶ月|カ月|年|年半|歳|割|倍|店舗|社))'
)
_KANJI_NUMERAL_UNIT_RE = re.compile(
    r'([〇零一二三四五六七八九十百千万]+)'
    r'(?=(?:%|％|円|万円|億円|人|名|回|件|秒|分|時間|日|週間|か月|ヶ月|カ月|ケ月|箇月|年|歳|割|倍|店舗|社|つ|時))'
)
_KANJI_DIGITS = {'〇': 0, '零': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_KANJI_SMALL_UNITS = {'十': 10, '百': 100, '千': 1000}


def _kanji_numeral_to_int(text: str) -> int | None:
    if not text:
        return None
    # Pure positional kanji digits (e.g. 二〇二七 -> 2027)
    if all(ch in _KANJI_DIGITS for ch in text):
        val = 0
        for ch in text:
            val = val * 10 + _KANJI_DIGITS[ch]
        return val
    total = 0
    section = 0
    current = 0
    has_digit = False
    for ch in text:
        if ch in _KANJI_DIGITS:
            current = _KANJI_DIGITS[ch]
            has_digit = True
        elif ch in _KANJI_SMALL_UNITS:
            unit = _KANJI_SMALL_UNITS[ch]
            section += (current if has_digit else 1) * unit
            current = 0
            has_digit = False
        elif ch == '万':
            section += current if has_digit else 0
            total += (section if section > 0 else 1) * 10_000
            section = 0
            current = 0
            has_digit = False
        else:
            return None
    return total + section + (current if has_digit else 0)


def normalize_stt_text(text: str) -> str:
    """Normalize Japanese text for CER/term matching (NFKC, kanji numerals before units, lowercase, strip spaces/punct)."""
    norm = unicodedata.normalize('NFKC', text).casefold()
    norm = _KANJI_NUMERAL_UNIT_RE.sub(
        lambda m: str(v) if (v := _kanji_numeral_to_int(m.group(1))) is not None else m.group(1),
        norm,
    )
    norm = re.sub(r'[ヶカケ箇]月', 'か月', norm)
    return ''.join(ch for ch in norm if not ch.isspace() and unicodedata.category(ch)[0] != 'P')


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        nxt = [i]
        for j, right in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (left != right)))
        row = nxt
    return row[-1]


def read_wav_as_16k_pcm(path: Path) -> bytes:
    """Load a mono 16-bit PCM WAV file and resample linearly to 16 kHz if needed."""
    with wave.open(str(path), 'rb') as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if channels != 1 or width != BYTES_PER_FRAME:
        raise ValueError(f'16-bit モノラル WAV が必要です: {path} (ch={channels}, width={width})')
    if rate == SAMPLE_RATE or not raw:
        return raw
    src = array('h')
    src.frombytes(raw)
    if sys.byteorder != 'little':
        src.byteswap()
    n_src = len(src)
    n_dst = max(1, int(round(n_src * SAMPLE_RATE / rate)))
    ratio = rate / SAMPLE_RATE
    dst = array('h', [0] * n_dst)
    last_idx = n_src - 1
    for i in range(n_dst):
        pos = i * ratio
        lo = int(pos)
        if lo >= last_idx:
            dst[i] = src[last_idx]
        else:
            frac = pos - lo
            dst[i] = int(round(src[lo] * (1.0 - frac) + src[lo + 1] * frac))
    if sys.byteorder != 'little':
        dst.byteswap()
    return dst.tobytes()


def load_workspace_glossary(workspace_dir: Path | None) -> tuple[str, ...]:
    """Extract domain proper nouns/terms from workspace records glossary (with deterministic fallback)."""
    if workspace_dir is None or not workspace_dir.is_dir():
        return ()
    from .glossary import deduplicate_glossary, extract_glossary_candidates

    terms: list[str] = []
    glossary_path = workspace_dir / 'glossary.json'
    if glossary_path.is_file():
        try:
            gdoc = json.loads(glossary_path.read_text(encoding='utf-8'))
            if isinstance(gdoc, dict) and isinstance(gdoc.get('entries'), list) and gdoc['entries']:
                for term, _, _ in deduplicate_glossary(gdoc['entries']):
                    if len(term) >= 2:
                        terms.append(term)
        except (ValueError, OSError):
            pass

    rec_path = workspace_dir / 'records' / 'index.json'
    if not terms and rec_path.is_file():
        try:
            doc = json.loads(rec_path.read_text(encoding='utf-8'))
            if isinstance(doc, dict):
                raw_glossary = doc.get('glossary')
                if isinstance(raw_glossary, list) and raw_glossary:
                    for term, _, _ in deduplicate_glossary(raw_glossary):
                        if len(term) >= 2:
                            terms.append(term)
                else:
                    rec_texts = [
                        str(r.get('text', '')) for r in (doc.get('records') or [])
                        if isinstance(r, dict) and r.get('text')
                    ]
                    for entry in extract_glossary_candidates(rec_texts):
                        term = str(entry.get('term', '')).strip()
                        if len(term) >= 2:
                            terms.append(term)
        except (ValueError, OSError):
            pass

    if not terms:
        pmap_path = workspace_dir / 'tts_pronunciation.json'
        if pmap_path.is_file():
            try:
                doc = json.loads(pmap_path.read_text(encoding='utf-8'))
                replacements = doc.get('replacements') if isinstance(doc, dict) else None
                if isinstance(replacements, dict):
                    for key in replacements:
                        val = str(key).strip()
                        if len(val) >= 2:
                            terms.append(val)
            except (ValueError, OSError):
                pass
    return tuple(dict.fromkeys(terms))


def load_workspace_term_aliases(workspace_dir: Path | None) -> dict[str, tuple[str, ...]]:
    """Load accepted alias/expansion forms for glossary terms (from glossary.json aliases & ASCII tts_pronunciation)."""
    if workspace_dir is None or not workspace_dir.is_dir():
        return {}
    aliases: dict[str, list[str]] = {}

    def _add(term: str, alias: str) -> None:
        t = term.strip()
        a = alias.strip()
        if not t or not a or t == a:
            return
        bucket = aliases.setdefault(t, [])
        if a not in bucket:
            bucket.append(a)

    glossary_path = workspace_dir / 'glossary.json'
    if glossary_path.is_file():
        try:
            gdoc = json.loads(glossary_path.read_text(encoding='utf-8'))
            entries = gdoc.get('entries') if isinstance(gdoc, dict) else None
            if isinstance(entries, list):
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    term = str(entry.get('term') or '').strip()
                    raw_aliases = entry.get('aliases')
                    if term and isinstance(raw_aliases, list):
                        for item in raw_aliases:
                            _add(term, str(item))
        except (ValueError, OSError):
            pass

    pmap_path = workspace_dir / 'tts_pronunciation.json'
    if pmap_path.is_file():
        try:
            pdoc = json.loads(pmap_path.read_text(encoding='utf-8'))
            replacements = pdoc.get('replacements') if isinstance(pdoc, dict) else None
            if isinstance(replacements, dict):
                for key, spoken in replacements.items():
                    k = str(key).strip()
                    v = str(spoken).strip()
                    # Only treat ASCII/acronym keys (e.g. PB -> プライベートブランド, POP -> ポップ) as spoken aliases,
                    # so kanji proper nouns (e.g. 新浜飲料 -> にいはま飲料) still require kanji recognition.
                    if k and v and k.isascii() and any(ch.isalpha() for ch in k):
                        _add(k, v)
        except (ValueError, OSError):
            pass

    return {k: tuple(v) for k, v in aliases.items()}


def load_workspace_initial_prompt(
    workspace_dir: Path | None,
    *,
    max_terms: int = 32,
    max_chars: int = 220,
) -> str:
    """Build a deterministic Whisper initial_prompt from workspace records glossary."""
    if workspace_dir is None or not workspace_dir.is_dir():
        return ''
    from .glossary import build_stt_initial_prompt, extract_glossary_candidates

    glossary_path = workspace_dir / 'glossary.json'
    if glossary_path.is_file():
        try:
            gdoc = json.loads(glossary_path.read_text(encoding='utf-8'))
            if isinstance(gdoc, dict) and isinstance(gdoc.get('entries'), list) and gdoc['entries']:
                return build_stt_initial_prompt(gdoc['entries'], max_terms=max_terms, max_chars=max_chars)
        except (ValueError, OSError):
            pass

    rec_path = workspace_dir / 'records' / 'index.json'
    if rec_path.is_file():
        try:
            doc = json.loads(rec_path.read_text(encoding='utf-8'))
            if isinstance(doc, dict):
                raw_glossary = doc.get('glossary')
                if isinstance(raw_glossary, list) and raw_glossary:
                    return build_stt_initial_prompt(raw_glossary, max_terms=max_terms, max_chars=max_chars)
                rec_texts = [
                    str(r.get('text', '')) for r in (doc.get('records') or [])
                    if isinstance(r, dict) and r.get('text')
                ]
                if rec_texts:
                    return build_stt_initial_prompt(
                        extract_glossary_candidates(rec_texts),
                        max_terms=max_terms,
                        max_chars=max_chars,
                    )
        except (ValueError, OSError):
            pass
    terms = load_workspace_glossary(workspace_dir)
    return build_stt_initial_prompt(terms, max_terms=max_terms, max_chars=max_chars)


def load_expected_trigger_turns(
    workspace_dir: Path | None,
    session_id: str = '',
) -> set[str] | None:
    """Load ground-truth interviewer turn IDs that should trigger an answer (`continue`/`shift`).

    Returns None when no matching `dialogue_checkpoints.json` exists for the session.
    """
    if workspace_dir is None or not workspace_dir.is_dir():
        return None
    cp_path = workspace_dir / 'dialogue_checkpoints.json'
    if not cp_path.is_file():
        return None
    try:
        doc = json.loads(cp_path.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return None
    if not isinstance(doc, dict):
        return None
    cp_session = str(doc.get('session_id') or '').strip()
    if session_id and cp_session and cp_session != session_id:
        return None
    checkpoints = doc.get('checkpoints')
    if not isinstance(checkpoints, list):
        return None
    expected: set[str] = set()
    for item in checkpoints:
        if not isinstance(item, dict):
            continue
        action = str(item.get('expected_action') or '').strip()
        turn_id = str(item.get('turn_id') or '').strip()
        raw_intents = item.get('expected_intents')
        is_no_action = (
            isinstance(raw_intents, list)
            and bool(raw_intents)
            and all(str(i).strip() == 'no_action' for i in raw_intents)
        )
        if turn_id and action in ('continue', 'shift') and not is_no_action:
            expected.add(turn_id)
    return expected


def extract_key_term_groups(reference: str, glossary: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Return `(proper_nouns, numeric_terms)` present in a reference utterance."""
    proper_nouns: list[str] = []
    for term in glossary:
        if term and term in reference and term not in proper_nouns:
            proper_nouns.append(term)
    numeric_terms: list[str] = []
    for m in _NUMBER_UNIT_RE.finditer(unicodedata.normalize('NFKC', reference)):
        tok = re.sub(r'\s+', '', m.group(0))
        if tok and tok not in proper_nouns and tok not in numeric_terms:
            numeric_terms.append(tok)
    return proper_nouns, numeric_terms


def extract_key_terms(reference: str, glossary: Sequence[str] = ()) -> list[str]:
    """Identify key proper nouns and concrete numbers present in a reference utterance."""
    proper_nouns, numeric_terms = extract_key_term_groups(reference, glossary)
    return [*proper_nouns, *numeric_terms]


def _term_matched_in_hyp(
    term: str,
    norm_hyp: str,
    term_aliases: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    candidates = [term]
    if term_aliases:
        candidates.extend(term_aliases.get(term, ()))
    return any((nt := normalize_stt_text(cand)) and nt in norm_hyp for cand in candidates)


class STTChunk(Strict):
    chunk_index: int = Field(ge=1)
    speaker: Literal['i', 'u']
    start_ns: int = Field(ge=0)
    end_ns: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    text: str
    pause: bool = False
    reason: str = ''
    decode_ms: int = Field(default=0, ge=0)
    uncertain_spans: list[tuple[str, float]] = Field(default_factory=list)
    first_token_prob: float | None = None


class STTTurnResult(Strict):
    turn_index: int = Field(ge=1)
    turn_id: str
    speaker: Literal['i', 'u']
    reference: str
    start_ns: int = Field(ge=0)
    end_ns: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    backchannel: bool = False
    chunks: list[STTChunk] = Field(default_factory=list)
    hypothesis: str = ''
    cer: float = Field(default=0.0, ge=0.0)
    edit_distance: int = Field(default=0, ge=0)
    reference_chars: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    mid_utterance_cut: bool = False
    cap_cuts: int = Field(default=0, ge=0)
    pause_triggers: int = Field(default=0, ge=0)
    end_to_final_ms: int | None = None
    key_terms: list[str] = Field(default_factory=list)
    missed_terms: list[str] = Field(default_factory=list)
    expected_trigger: bool | None = None
    trigger_hit: bool | None = None
    early_pause_count: int = Field(default=0, ge=0)

    @property
    def has_issue(self) -> bool:
        return (
            self.chunk_count == 0
            or self.mid_utterance_cut
            or self.cap_cuts > 0
            or bool(self.missed_terms)
            or self.cer >= 0.20
            or self.trigger_hit is False
        )


class STTHallucination(Strict):
    chunk_index: int = Field(ge=1)
    speaker: Literal['i', 'u']
    start_ns: int = Field(ge=0)
    end_ns: int = Field(ge=0)
    text: str
    reason: str = ''


class STTEvalSummary(Strict):
    total_turns: int = 0
    total_final_chunks: int = 0
    fragmentation_ratio: float = 0.0
    mid_utterance_cut_count: int = 0
    mid_utterance_cut_rate: float = 0.0
    cap_cut_count: int = 0
    pause_trigger_count: int = 0
    missed_turn_count: int = 0
    cer: float = 0.0
    interviewer_cer: float = 0.0
    applicant_cer: float = 0.0
    key_term_total: int = 0
    key_term_hits: int = 0
    term_recall: float | None = None
    proper_noun_total: int = 0
    proper_noun_hits: int = 0
    proper_noun_recall: float | None = None
    numeric_total: int = 0
    numeric_hits: int = 0
    numeric_recall: float | None = None
    hallucination_count: int = 0
    end_to_final_p50_ms: int | None = None
    end_to_final_p95_ms: int | None = None
    decode_p50_ms: int | None = None
    decode_p95_ms: int | None = None
    expected_trigger_count: int = 0
    trigger_hit_count: int = 0
    trigger_miss_count: int = 0
    trigger_recall: float | None = None
    spurious_pause_count: int = 0


class STTEvalReport(Strict):
    version: Literal[1] = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    workspace_name: str = ''
    session_id: str = ''
    backend: str = DEFAULT_ASR_BACKEND
    segmenter: str = DEFAULT_SEGMENTER
    device: str = 'auto'
    model: str = ''
    vad: str = 'auto'
    silence_ms: int = 550
    interviewer_silence_ms: int = 500
    cap_sec: float = 12.0
    initial_prompt: str = ''
    summary: STTEvalSummary
    turns: list[STTTurnResult] = Field(default_factory=list)
    hallucinations: list[STTHallucination] = Field(default_factory=list)
    raw_chunks: list[STTChunk] = Field(default_factory=list)


def _percentile_int(values: Sequence[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return int(ordered[idx])


def score_stt_events(
    timeline: dict,
    chunks: Sequence[STTChunk],
    *,
    glossary: Sequence[str] = (),
    term_aliases: Mapping[str, Sequence[str]] | None = None,
    expected_trigger_turns: set[str] | None = None,
    backend: str = DEFAULT_ASR_BACKEND,
    segmenter: str = DEFAULT_SEGMENTER,
    device: str = 'auto',
    model: str = '',
    vad: str = 'auto',
    silence_ms: int = 550,
    interviewer_silence_ms: int = 500,
    cap_sec: float = 12.0,
    initial_prompt: str = '',
) -> STTEvalReport:
    """Align emitted STT final chunks against ground-truth timeline turns and compute all metrics."""
    raw_turns = timeline.get('turns') or []
    margin_ns = 350_000_000  # 350 ms tolerance for VAD preroll / trailing silence

    buckets: list[list[STTChunk]] = [[] for _ in raw_turns]
    hallucinations: list[STTHallucination] = []
    valid_chunks = [c for c in chunks if c.text.strip()]

    for chunk in valid_chunks:
        best_idx = -1
        best_overlap = 0
        for idx, t in enumerate(raw_turns):
            if t.get('speaker') != chunk.speaker:
                continue
            t_start = int(t['start_ns']) - margin_ns
            t_end = int(t['end_ns']) + margin_ns
            overlap = min(chunk.end_ns, t_end) - max(chunk.start_ns, t_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx
        if best_idx >= 0:
            buckets[best_idx].append(chunk)
        else:
            hallucinations.append(STTHallucination(
                chunk_index=chunk.chunk_index,
                speaker=chunk.speaker,
                start_ns=chunk.start_ns,
                end_ns=chunk.end_ns,
                text=chunk.text,
                reason=chunk.reason,
            ))

    turn_results: list[STTTurnResult] = []
    total_err = total_ref = 0
    i_err = i_ref = 0
    u_err = u_ref = 0
    key_total = key_hits = 0
    pn_total = pn_hits = 0
    num_total = num_hits = 0
    end_to_final_values: list[int] = []

    for idx, t in enumerate(raw_turns, 1):
        speaker = t['speaker']
        ref_text = str(t['text'])
        start_ns = int(t['start_ns'])
        end_ns = int(t['end_ns'])
        dur_ms = int(t.get('duration_ms', round((end_ns - start_ns) / 1_000_000)))
        matched = sorted(buckets[idx - 1], key=lambda c: (c.start_ns, c.end_ns))
        hyp_text = ''.join(c.text.strip() for c in matched)

        norm_ref = normalize_stt_text(ref_text)
        norm_hyp = normalize_stt_text(hyp_text)
        dist = edit_distance(norm_ref, norm_hyp)
        ref_len = len(norm_ref)
        cer = (dist / ref_len) if ref_len > 0 else (0.0 if not norm_hyp else 1.0)

        total_err += dist
        total_ref += ref_len
        if speaker == 'i':
            i_err += dist
            i_ref += ref_len
        else:
            u_err += dist
            u_ref += ref_len

        proper_nouns, numeric_terms = extract_key_term_groups(ref_text, glossary)
        key_terms = [*proper_nouns, *numeric_terms]
        missed_pn = [term for term in proper_nouns if not _term_matched_in_hyp(term, norm_hyp, term_aliases)]
        missed_num = [term for term in numeric_terms if not _term_matched_in_hyp(term, norm_hyp)]
        missed_terms = [*missed_pn, *missed_num]
        pn_total += len(proper_nouns)
        pn_hits += len(proper_nouns) - len(missed_pn)
        num_total += len(numeric_terms)
        num_hits += len(numeric_terms) - len(missed_num)
        key_total += len(key_terms)
        key_hits += len(key_terms) - len(missed_terms)

        cap_cuts = sum(1 for c in matched if c.reason == 'cap')
        pause_triggers = sum(1 for c in matched if c.pause)
        early_pauses = max(0, pause_triggers - 1) if speaker == 'i' else 0
        expected_trigger: bool | None = None
        trigger_hit: bool | None = None
        if expected_trigger_turns is not None and speaker == 'i':
            expected_trigger = str(t['id']) in expected_trigger_turns
            if expected_trigger:
                trigger_hit = pause_triggers > 0

        end_to_final_ms: int | None = None
        if matched:
            last = matched[-1]
            # End-to-final includes audio trailing wait after turn end plus decode time.
            trail_ms = max(0, (last.end_ns - end_ns) // 1_000_000)
            end_to_final_ms = int(trail_ms + last.decode_ms)
            end_to_final_values.append(end_to_final_ms)

        turn_results.append(STTTurnResult(
            turn_index=idx,
            turn_id=str(t['id']),
            speaker=speaker,
            reference=ref_text,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ms=dur_ms,
            backchannel=bool(t.get('backchannel', False)),
            chunks=matched,
            hypothesis=hyp_text,
            cer=round(cer, 4),
            edit_distance=dist,
            reference_chars=ref_len,
            chunk_count=len(matched),
            mid_utterance_cut=len(matched) >= 2,
            cap_cuts=cap_cuts,
            pause_triggers=pause_triggers,
            end_to_final_ms=end_to_final_ms,
            key_terms=key_terms,
            missed_terms=missed_terms,
            expected_trigger=expected_trigger,
            trigger_hit=trigger_hit,
            early_pause_count=early_pauses,
        ))

    non_empty_turns = [r for r in turn_results if r.chunk_count > 0]
    frag = (mean(r.chunk_count for r in non_empty_turns) if non_empty_turns else 0.0)
    mid_cut_count = sum(1 for r in turn_results if r.mid_utterance_cut)
    decode_times = [c.decode_ms for c in valid_chunks if c.decode_ms > 0]

    expected_triggers = [r for r in turn_results if r.expected_trigger is True]
    trigger_hits = sum(1 for r in expected_triggers if r.trigger_hit is True)
    trigger_misses = len(expected_triggers) - trigger_hits
    trigger_recall = round(trigger_hits / len(expected_triggers), 4) if expected_triggers else None
    spurious_pauses = (
        sum(r.early_pause_count for r in turn_results if r.speaker == 'i')
        + sum(r.pause_triggers for r in turn_results if r.expected_trigger is False and not r.backchannel)
        + sum(1 for c in valid_chunks if c.speaker == 'i' and c.pause and c.chunk_index in {h.chunk_index for h in hallucinations})
    )

    summary = STTEvalSummary(
        total_turns=len(turn_results),
        total_final_chunks=len(valid_chunks),
        fragmentation_ratio=round(frag, 3),
        mid_utterance_cut_count=mid_cut_count,
        mid_utterance_cut_rate=round(mid_cut_count / len(turn_results), 4) if turn_results else 0.0,
        cap_cut_count=sum(1 for c in valid_chunks if c.reason == 'cap'),
        pause_trigger_count=sum(1 for c in valid_chunks if c.speaker == 'i' and c.pause),
        missed_turn_count=sum(1 for r in turn_results if r.chunk_count == 0),
        cer=round(total_err / total_ref, 4) if total_ref else 0.0,
        interviewer_cer=round(i_err / i_ref, 4) if i_ref else 0.0,
        applicant_cer=round(u_err / u_ref, 4) if u_ref else 0.0,
        key_term_total=key_total,
        key_term_hits=key_hits,
        term_recall=round(key_hits / key_total, 4) if key_total else None,
        proper_noun_total=pn_total,
        proper_noun_hits=pn_hits,
        proper_noun_recall=round(pn_hits / pn_total, 4) if pn_total else None,
        numeric_total=num_total,
        numeric_hits=num_hits,
        numeric_recall=round(num_hits / num_total, 4) if num_total else None,
        hallucination_count=len(hallucinations),
        end_to_final_p50_ms=_percentile_int(end_to_final_values, 0.50),
        end_to_final_p95_ms=_percentile_int(end_to_final_values, 0.95),
        decode_p50_ms=_percentile_int(decode_times, 0.50),
        decode_p95_ms=_percentile_int(decode_times, 0.95),
        expected_trigger_count=len(expected_triggers),
        trigger_hit_count=trigger_hits,
        trigger_miss_count=trigger_misses,
        trigger_recall=trigger_recall,
        spurious_pause_count=spurious_pauses,
    )
    return STTEvalReport(
        workspace_name=str(timeline.get('workspace') or ''),
        session_id=str(timeline.get('session_id') or ''),
        backend=backend,
        segmenter=segmenter,
        device=device,
        model=model,
        vad=vad,
        silence_ms=silence_ms,
        interviewer_silence_ms=interviewer_silence_ms,
        cap_sec=cap_sec,
        initial_prompt=initial_prompt,
        summary=summary,
        turns=turn_results,
        hallucinations=hallucinations,
        raw_chunks=valid_chunks,
    )


def _resolve_worker_python(repo_root: Path, python_exe: Path | None) -> Path:
    if python_exe is not None:
        return python_exe
    stt_py = repo_root / '.venv-stt' / 'bin' / 'python'
    if stt_py.is_file():
        return stt_py
    return Path(sys.executable)


def run_stt_session_eval(
    audio_dir: Path,
    *,
    repo_root: Path | None = None,
    workspace_dir: Path | None = None,
    backend: str = DEFAULT_ASR_BACKEND,
    segmenter: str = DEFAULT_SEGMENTER,
    device: str = 'auto',
    model_dir: Path | None = None,
    model: str = '',
    base_url: str = '',
    api_key: str = '',
    vad: str = 'auto',
    silence_ms: int = 550,
    interviewer_silence_ms: int = 500,
    cap_sec: float = 12.0,
    initial_prompt: str = '',
    python_exe: Path | None = None,
    decoder: Callable[[bytes], str] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> STTEvalReport:
    """Run an STT backend over a 2-ch synthesized interview audio directory and return STTEvalReport."""
    root = repo_root or Path(__file__).resolve().parents[2]
    timeline_path = audio_dir / 'timeline.json'
    i_wav = audio_dir / 'interviewer.wav'
    u_wav = audio_dir / 'applicant.wav'
    for required in (timeline_path, i_wav, u_wav):
        if not required.is_file():
            raise FileNotFoundError(f'必要な音声評価ファイルが見つかりません: {required}')

    timeline = json.loads(timeline_path.read_text(encoding='utf-8'))
    if workspace_dir is None and timeline.get('workspace'):
        candidate = root / 'examples' / 'workspaces' / str(timeline['workspace'])
        if candidate.is_dir():
            workspace_dir = candidate
    glossary = load_workspace_glossary(workspace_dir)
    expected_triggers = load_expected_trigger_turns(workspace_dir, str(timeline.get('session_id') or ''))

    i_pcm = read_wav_as_16k_pcm(i_wav)
    u_pcm = read_wav_as_16k_pcm(u_wav)
    total_frames = max(len(i_pcm), len(u_pcm)) // BYTES_PER_FRAME
    if len(i_pcm) < total_frames * BYTES_PER_FRAME:
        i_pcm = i_pcm + b'\x00' * (total_frames * BYTES_PER_FRAME - len(i_pcm))
    if len(u_pcm) < total_frames * BYTES_PER_FRAME:
        u_pcm = u_pcm + b'\x00' * (total_frames * BYTES_PER_FRAME - len(u_pcm))

    silence_frames = max(1, int(silence_ms * SAMPLE_RATE / 1000))
    interviewer_silence_frames = max(1, int(interviewer_silence_ms * SAMPLE_RATE / 1000))
    cap_frames = max(SAMPLE_RATE, int(cap_sec * SAMPLE_RATE))

    chunks: list[STTChunk] = []

    if decoder is not None:
        # Direct in-process evaluation (used by tests or lightweight local runners).
        seq = 0
        last_decode_ms = 0

        def timed_decode(pcm: bytes) -> str:
            nonlocal last_decode_ms
            t0 = monotonic_ns()
            text = decoder(pcm)
            last_decode_ms = (monotonic_ns() - t0) // 1_000_000
            return text

        def emit(event: dict) -> None:
            nonlocal seq
            if event.get('type') != 'final':
                return
            text = str(event.get('text') or '').strip()
            if not text:
                return
            seq += 1
            start_ns = int(event['start_frame']) * FRAME_NS
            end_ns = int(event['end_frame']) * FRAME_NS
            meta = getattr(decoder, 'last_meta', None) if decoder is not None else None
            raw_spans = (meta.get('uncertain_spans') if isinstance(meta, dict) else None) or event.get('uncertain_spans') or []
            first_prob = (
                meta.get('first_token_prob')
                if isinstance(meta, dict) and meta.get('first_token_prob') is not None
                else event.get('first_token_prob')
            )
            chunks.append(STTChunk(
                chunk_index=seq,
                speaker=event['speaker'],
                start_ns=start_ns,
                end_ns=end_ns,
                duration_ms=max(0, (end_ns - start_ns) // 1_000_000),
                text=text,
                pause=bool(event.get('pause', False)),
                reason=str(event.get('reason') or ''),
                decode_ms=last_decode_ms,
                uncertain_spans=[(str(s), float(p)) for s, p in raw_spans if isinstance(s, str)],
                first_token_prob=float(first_prob) if first_prob is not None else None,
            ))

        seg_cfg = SegmenterConfig(
            silence_frames=silence_frames,
            interviewer_silence_frames=interviewer_silence_frames,
            cap_frames=cap_frames,
        )
        seg = build_segmenter(segmenter, timed_decode, emit, seg_cfg)
        for frame in range(0, total_frames, MAX_CHUNK):
            end = min(total_frames, frame + MAX_CHUNK)
            seg.audio('i', frame, i_pcm[frame * 2:end * 2])
            seg.audio('u', frame, u_pcm[frame * 2:end * 2])
            if on_progress is not None and (frame == 0 or end == total_frames or (frame // MAX_CHUNK) % 25 == 0):
                on_progress(end, total_frames, f'{end / SAMPLE_RATE:.1f}s / {total_frames / SAMPLE_RATE:.1f}s')
        seg.flush(total_frames, 1)
    else:
        from .paths import models_dir as _models_dir

        py = _resolve_worker_python(root, python_exe)
        resolved_model_dir = model_dir or (_models_dir() / 'kotoba-whisper-v2.0')
        cmd = [
            str(py), '-m', 'livedeck.stt_worker',
            '--backend', backend,
            '--segmenter', segmenter,
            '--device', device,
            '--vad', vad,
            '--silence-ms', str(silence_ms),
            '--interviewer-silence-ms', str(interviewer_silence_ms),
            '--interim-ms', '0',
            '--cap-sec', str(cap_sec),
        ]
        if backend == 'kotoba':
            cmd.extend(['--model-dir', str(resolved_model_dir)])
        if model:
            cmd.extend(['--model', model])
        if base_url:
            cmd.extend(['--base-url', base_url])
        if api_key:
            cmd.extend(['--api-key', api_key])
        if initial_prompt:
            cmd.extend(['--initial-prompt', initial_prompt])

        env = {**os.environ, 'PYTHONPATH': str(root / 'src')}
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            ready_line = proc.stdout.readline()
            if not ready_line:
                err_out = proc.stderr.read() if proc.stderr else ''
                raise RuntimeError(f'STT ワーカーが起動できませんでした: {err_out.strip()}')
            ready_evt = json.loads(ready_line)
            if ready_evt.get('type') == 'error':
                raise RuntimeError(str(ready_evt.get('message') or 'STT 起動エラー'))
            if ready_evt.get('type') != 'ready':
                raise RuntimeError(f'想定外の STT イベント: {ready_evt}')

            writer_error: list[BaseException] = []

            def _feed_audio() -> None:
                assert proc.stdin is not None
                try:
                    for frame in range(0, total_frames, MAX_CHUNK):
                        end = min(total_frames, frame + MAX_CHUNK)
                        for spk, buf in (('i', i_pcm), ('u', u_pcm)):
                            pkt = {
                                'type': 'audio',
                                'speaker': spk,
                                'start_frame': frame,
                                'pcm': base64.b64encode(buf[frame * 2:end * 2]).decode('ascii'),
                            }
                            proc.stdin.write(json.dumps(pkt, separators=(',', ':')) + '\n')
                    proc.stdin.write(json.dumps({'type': 'flush', 'end_frame': total_frames, 'request_id': 1}) + '\n')
                    proc.stdin.write(json.dumps({'type': 'shutdown'}) + '\n')
                    proc.stdin.flush()
                except BaseException as exc:
                    writer_error.append(exc)
                finally:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass

            feeder = threading.Thread(target=_feed_audio, daemon=True)
            feeder.start()

            seq = 0
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                evt = json.loads(line)
                if evt.get('type') == 'error':
                    raise RuntimeError(str(evt.get('message') or 'STT 実行エラー'))
                if evt.get('type') == 'final':
                    text = str(evt.get('text') or '').strip()
                    if not text:
                        continue
                    seq += 1
                    start_ns = int(evt['start_frame']) * FRAME_NS
                    end_ns = int(evt['end_frame']) * FRAME_NS
                    raw_spans = evt.get('uncertain_spans') or []
                    first_prob = evt.get('first_token_prob')
                    chunks.append(STTChunk(
                        chunk_index=seq,
                        speaker=evt['speaker'],
                        start_ns=start_ns,
                        end_ns=end_ns,
                        duration_ms=max(0, (end_ns - start_ns) // 1_000_000),
                        text=text,
                        pause=bool(evt.get('pause', False)),
                        reason=str(evt.get('reason') or ''),
                        decode_ms=int(evt.get('decode_ms') or 0),
                        uncertain_spans=[(str(s), float(p)) for s, p in raw_spans if isinstance(s, str)],
                        first_token_prob=float(first_prob) if first_prob is not None else None,
                    ))
                    if on_progress is not None:
                        cur_sec = end_ns / 1e9
                        tot_sec = total_frames / SAMPLE_RATE
                        on_progress(int(evt['end_frame']), total_frames,
                                    f'#{seq} {cur_sec:.1f}s / {tot_sec:.1f}s ({evt["speaker"]}): {text[:24]}')
            feeder.join(timeout=10)
            proc.wait(timeout=30)
            if writer_error and not chunks:
                raise writer_error[0]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    model_label = model or (str(model_dir.name) if model_dir else ('kotoba-whisper-v2.0' if backend == 'kotoba' else ''))
    term_aliases = load_workspace_term_aliases(workspace_dir)
    return score_stt_events(
        timeline,
        chunks,
        glossary=glossary,
        term_aliases=term_aliases,
        expected_trigger_turns=expected_triggers,
        backend=backend,
        segmenter=segmenter,
        device=device,
        model=model_label,
        vad=vad,
        silence_ms=silence_ms,
        interviewer_silence_ms=interviewer_silence_ms,
        cap_sec=cap_sec,
        initial_prompt=initial_prompt,
    )


def save_stt_report(report: STTEvalReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(report.model_dump_json(indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)
    return path


def load_stt_report(path: Path) -> STTEvalReport:
    return STTEvalReport.model_validate_json(path.read_bytes())


def export_stt_conversation(
    report: STTEvalReport,
    workspace_dir: Path,
    *,
    name_suffix: str = ' (STT出力)',
) -> str:
    """Export STT final chunks as a ConversationStore live_stt session for downstream analyzer/replay evaluation."""
    store = ConversationStore(workspace_dir)
    base_id = report.session_id or 'session'
    turns = [
        Turn(
            id=f't{idx:04d}',
            speaker=c.speaker,
            start_ns=c.start_ns,
            end_ns=c.end_ns,
            text=c.text,
        )
        for idx, c in enumerate(sorted(report.raw_chunks, key=lambda x: (x.start_ns, x.end_ns)), 1)
    ]
    info = SessionInfo(
        name=f'{base_id}{name_suffix} [{report.backend}/{report.device}]',
        kind='practice',
        started_at=datetime.now(timezone.utc),
        variant='live_stt',
        base_session_id=base_id if _SESSION_ID.fullmatch(base_id) else None,
    )
    saved = store.create(info, turns)
    return saved.id


def compare_stt_reports(baseline: STTEvalReport, current: STTEvalReport) -> dict[str, tuple[float | None, float | None, float | None]]:
    b, c = baseline.summary, current.summary

    def _pair(bv: float | None, cv: float | None):
        return (bv, cv, None if bv is None or cv is None else cv - bv)

    return {
        'cer': _pair(b.cer, c.cer),
        'term_recall': _pair(b.term_recall, c.term_recall),
        'trigger_recall': _pair(b.trigger_recall, c.trigger_recall),
        'fragmentation_ratio': _pair(b.fragmentation_ratio, c.fragmentation_ratio),
        'mid_utterance_cut_rate': _pair(b.mid_utterance_cut_rate, c.mid_utterance_cut_rate),
        'pause_trigger_count': _pair(float(b.pause_trigger_count), float(c.pause_trigger_count)),
        'spurious_pause_count': _pair(float(b.spurious_pause_count), float(c.spurious_pause_count)),
        'hallucination_count': _pair(float(b.hallucination_count), float(c.hallucination_count)),
    }


def format_stt_markdown(report: STTEvalReport) -> str:
    s = report.summary
    term_str = '—' if s.term_recall is None else f'{s.term_recall:.1%} ({s.key_term_hits}/{s.key_term_total})'
    pn_str = '—' if s.proper_noun_recall is None else f'{s.proper_noun_recall:.1%} ({s.proper_noun_hits}/{s.proper_noun_total})'
    num_str = '—' if s.numeric_recall is None else f'{s.numeric_recall:.1%} ({s.numeric_hits}/{s.numeric_total})'
    trig_str = (
        '—'
        if s.trigger_recall is None
        else f'{s.trigger_recall:.1%} ({s.trigger_hit_count}/{s.expected_trigger_count}, miss={s.trigger_miss_count}, spurious={s.spurious_pause_count})'
    )
    lat_str = (f'{s.end_to_final_p50_ms} ms / {s.end_to_final_p95_ms} ms'
               if s.end_to_final_p50_ms is not None else '—')
    lines = [
        f'# STT Eval Report (`{report.session_id}`)',
        '',
        f'- Backend: `{report.backend}` · Segmenter: `{report.segmenter}` · Device: `{report.device}` · Model: `{report.model or "default"}` · VAD: `{report.vad}`',
        f'- Params: interviewer silence `{report.interviewer_silence_ms} ms`, applicant silence `{report.silence_ms} ms`, cap `{report.cap_sec:g} s`',
        '',
        '## Summary',
        '',
        '| Metric | Value |',
        '| --- | --- |',
        f'| Overall CER (Interviewer / Applicant) | {s.cer:.1%} ({s.interviewer_cer:.1%} / {s.applicant_cer:.1%}) |',
        f'| Key Term Recall (Overall) | {term_str} |',
        f'| Proper Noun / Numeric Recall | {pn_str} / {num_str} |',
        f'| Answer Trigger Recall (Pause) | {trig_str} |',
        f'| Final Chunks / Reference Turns | {s.total_final_chunks} / {s.total_turns} |',
        f'| Fragmentation Ratio (chunks/turn) | {s.fragmentation_ratio:.2f} |',
        f'| Mid-Utterance Cut Rate | {s.mid_utterance_cut_rate:.1%} ({s.mid_utterance_cut_count}/{s.total_turns}) |',
        f'| Forced Cap Cuts / Pause Triggers | {s.cap_cut_count} / {s.pause_trigger_count} |',
        f'| Missed Turns / Silence Hallucinations | {s.missed_turn_count} / {s.hallucination_count} |',
        f'| End-to-Final Latency p50 / p95 | {lat_str} |',
    ]
    issues = [t for t in report.turns if t.has_issue]
    if issues:
        lines.extend(['', f'## Turns with Issues ({len(issues)})', ''])
        for t in issues[:25]:
            flags = []
            if t.chunk_count == 0:
                flags.append('MISSED')
            if t.trigger_hit is False:
                flags.append('TRIGGER_MISS')
            if t.mid_utterance_cut:
                flags.append(f'{t.chunk_count}分割')
            if t.cap_cuts:
                flags.append(f'CAP×{t.cap_cuts}')
            if t.missed_terms:
                flags.append('語脱落:' + ','.join(t.missed_terms))
            if t.cer >= 0.20:
                flags.append(f'CER={t.cer:.0%}')
            lines.append(f'- `{t.turn_id}` ({t.speaker}) [{" / ".join(flags)}]: `{t.reference[:36]}` -> `{t.hypothesis[:36]}`')
    return '\n'.join(lines) + '\n'
