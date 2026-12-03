"""Deterministic Stage 4 E2E quality checks for cue_card outputs (0ms, no LLM judge required)."""

from __future__ import annotations

from collections.abc import Sequence
import re
import unicodedata

from pydantic import Field

from .responders.choice_cards import parse_choice_cards
from .responders.cue_card import parse_cue_card
from .responders.knowledge_card import parse_knowledge_card
from .responders.strategy_card import parse_strategy_card
from .workspace import Strict

HOOK_CHAR_LIMIT = 35
STEP_CHAR_LIMIT = 45
TOTAL_CHAR_LIMIT = 240
REDUNDANCY_WARN_THRESHOLD = 0.65

_NON_CUE_INTENTS = frozenset({'opening', 'closing', 'no_action', 'unknown'})
_RAW_ID_LEAK_RE = re.compile(r'\[\[S\d+\]\]|(?<![A-Za-z0-9_])S\d{1,4}(?![A-Za-z0-9_])')
# Concrete factual quantities (e.g., 12分, 6割, 118件, 30%, 2.5年, 10円, 1.3倍, 4人, 7社, 2L, 50万円).
_FACT_NUM_RE = re.compile(
    r'(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*'
    r'(?:%|％|割|倍|円|万円|億円|件|人|名|社|店舗|店|分|時間|秒|日|週間|か月|ヶ月|カ月|年|年半|リットル|L|ml|mL|箱|枚|本|回|冊|箇所)'
)
_DIGIT_TOKEN_RE = re.compile(r'\d+(?:\.\d+)?')
_JP_RUN_RE = re.compile(r'[a-z0-9]+|[\u3041-\u30ff\u3400-\u9fff々]+')


class CueCardQuality(Strict):
    applicable: bool = True
    structure_ok: bool | None = None
    hook_chars: int = 0
    step_count: int = 0
    max_step_chars: int = 0
    total_chars: int = 0
    glanceable_ok: bool | None = None
    raw_id_leaks: list[str] = Field(default_factory=list)
    citation_clean: bool | None = None
    caution_present: bool | None = None
    caution_required: bool = False
    caution_covered: bool | None = None
    gold_citation_recall: float | None = None
    shape_match: bool | None = None
    concept_recall: float | None = None
    ungrounded_numbers: list[str] = Field(default_factory=list)
    spoken_overlap_ratio: float | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def has_warning(self) -> bool:
        return bool(self.warnings)


def _normalize(text: str) -> str:
    return unicodedata.normalize('NFKC', text)


def _bigrams(text: str) -> set[str]:
    terms: set[str] = set()
    for run in _JP_RUN_RE.findall(_normalize(text).casefold()):
        if run.isascii() or len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[i:i + 2] for i in range(len(run) - 1))
    return terms


def _extract_factual_numbers(text: str) -> list[tuple[str, str]]:
    """Return (surface, numeric_value) pairs for concrete factual quantities, ignoring slot headers."""
    cleaned_lines = [
        re.sub(r'^(?:順\s*[1-3]|ステップ\s*[1-3]|[1-3][.)）])\s*[:：]?\s*', '', line.strip())
        for line in _normalize(text).splitlines()
    ]
    cleaned = '\n'.join(cleaned_lines)
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _FACT_NUM_RE.finditer(cleaned):
        surface = m.group(0).strip()
        num = m.group(1)
        if surface not in seen:
            seen.add(surface)
            found.append((surface, num))
    return found


_CAUTION_BOUNDARY_KEYWORDS = (
    '未計測', '未測定', '測って', '断定', '言い切ら', '言い過ぎ', '盛ら', '厳密',
    '目安', '非公開', '開示', '予定', '確認', '条件', '仮定', '誇張', '限定',
)


def _caution_matches_expected(caution_text: str, expected_cautions: Sequence[str]) -> bool:
    """Return True when the emitted caution line shares key terms or boundary cues with expected_cautions."""
    if not caution_text.strip():
        return False
    norm_caution = _normalize(caution_text).casefold()
    caution_terms = _bigrams(caution_text)
    expected_blob = '\n'.join(expected_cautions)
    norm_expected = _normalize(expected_blob).casefold()
    expected_terms = _bigrams(expected_blob)
    if caution_terms and expected_terms and (caution_terms & expected_terms):
        return True
    return any(kw in norm_caution and kw in norm_expected for kw in _CAUTION_BOUNDARY_KEYWORDS)


def _compute_concept_recall(answer_text: str, expected_concepts: Sequence[str]) -> float | None:
    """Compute fraction of expected concept groups (pipe-separated synonyms allowed) present in answer_text."""
    groups = [g.strip() for g in expected_concepts if g and g.strip()]
    if not groups:
        return None
    norm = _normalize(answer_text).casefold()
    hits = 0
    for group in groups:
        variants = [_normalize(v).casefold().strip() for v in group.split('|') if v.strip()]
        if any(v in norm for v in variants):
            hits += 1
    return round(hits / len(groups), 4)


def evaluate_cue_card(
    answer_text: str,
    *,
    intents: Sequence[str],
    grounding_texts: Sequence[str] = (),
    prior_spoken_texts: Sequence[str] = (),
    expected_cautions: Sequence[str] = (),
    gold_record_ids: Sequence[str] = (),
    cited_record_ids: Sequence[str] = (),
    expected_shape: str = '',
    expected_concepts: Sequence[str] = (),
    format_id: str = 'cue_card',
    error: str = '',
) -> CueCardQuality:
    """Deterministically evaluate Stage 4 structured answer quality across cue_card / knowledge_card / choice_cards."""
    if error or not answer_text.strip() or format_id in ('fixed_script', 'fixed_phrase', 'no_action'):
        return CueCardQuality(applicable=False)

    # Pure opening / closing / no_action / unknown turns use short fixed fallback text rather than LLM cards.
    if intents and all(i in _NON_CUE_INTENTS for i in intents):
        return CueCardQuality(applicable=False)

    total_chars = len(answer_text.strip())
    warnings: list[str] = []
    caution_text = ''
    shape_match: bool | None = None

    if format_id == 'knowledge_card':
        parsed = parse_knowledge_card(answer_text)
        if parsed is None:
            structure_ok = False
            hook_chars = step_count = max_step_chars = 0
            caution_present = False
            glanceable_ok = False
            if expected_shape in ('flow', 'compare'):
                shape_match = False
            warnings.append('専門解説カード形式（結論/流れ・比較）で出力されていません')
        else:
            conclusion = parsed.get('conclusion') or ''
            flow = parsed.get('flow') or []
            compare_rows = parsed.get('compare_rows') or []
            points = parsed.get('points') or []
            caution_text = parsed.get('caution') or ''
            hook_chars = len(conclusion)
            step_count = len(flow) or len(compare_rows) or len(points)
            max_step_chars = max(
                [len(s.get('title', '')) for s in flow]
                + [max((len(c) for c in r), default=0) for r in compare_rows]
                + [len(p) for p in points],
                default=0,
            )
            caution_present = bool(caution_text)
            structure_ok = bool(conclusion) and (step_count >= 1)
            if not conclusion:
                warnings.append('「結論:」スロットが欠落しています')
            if step_count == 0:
                warnings.append('図解・要点（流れ:/比較:/要点:）が不足しています')
            if expected_shape == 'flow':
                shape_match = len(flow) >= 3
                if not shape_match:
                    warnings.append(f'フロー図（流れ: 3ステップ以上）が不足しています（現在 {len(flow)} 件）')
            elif expected_shape == 'compare':
                shape_match = bool(parsed.get('compare_header')) and len(compare_rows) >= 2
                if not shape_match:
                    warnings.append(f'比較テーブル（比較: 見出し＋2行以上）が不足しています（現在 {len(compare_rows)} 行）')
            glanceable_ok = structure_ok and total_chars <= 360
    elif format_id == 'choice_cards':
        parsed = parse_choice_cards(answer_text)
        if parsed is None:
            structure_ok = False
            hook_chars = step_count = max_step_chars = 0
            caution_present = False
            glanceable_ok = False
            warnings.append('選択候補カード形式（候補1〜3）で出力されていません')
        else:
            choices = parsed.get('choices') or []
            caution_text = parsed.get('caution') or ''
            hook_chars = len(choices[0]['question']) if choices else 0
            step_count = len(choices)
            max_step_chars = max((len(c['question']) for c in choices), default=0)
            caution_present = bool(caution_text)
            all_have_aim = bool(choices) and all(bool(c.get('aim')) for c in choices)
            structure_ok = (1 <= step_count <= 3) and all_have_aim
            if not all_have_aim:
                warnings.append('質問候補に「ねらい（| 区切り）」が欠けている項目があります')
            glanceable_ok = structure_ok and total_chars <= 360
            if total_chars > 360:
                warnings.append(f'全体文字数が超過しています（{total_chars}文字 > 360文字）')
    elif format_id == 'strategy_card':
        parsed = parse_strategy_card(answer_text)
        if parsed is None:
            structure_ok = False
            hook_chars = 0
            step_count = 0
            max_step_chars = 0
            caution_present = False
            glanceable_ok = False
            warnings.append('回答骨子カード形式（方針/要素1〜3）で出力されていません')
        else:
            strategy = parsed.get('strategy') or ''
            points = parsed.get('points') or []
            caution_text = parsed.get('caution') or ''
            hook_chars = len(strategy)
            step_count = len(points)
            max_step_chars = max((len(s) for s in points), default=0)
            caution_present = bool(caution_text)
            structure_ok = bool(strategy) and (1 <= step_count <= 3)
            if not strategy:
                warnings.append('「方針」スロットが欠落しています')
            if step_count == 0 or step_count > 3:
                warnings.append(f'「話す要素」が {step_count} 件（推奨 1〜3 件）')
            strategy_limit = 42
            glanceable_ok = (
                structure_ok
                and hook_chars <= strategy_limit
                and max_step_chars <= STEP_CHAR_LIMIT
                and total_chars <= TOTAL_CHAR_LIMIT
            )
            if hook_chars > strategy_limit:
                warnings.append(f'方針が長すぎます（{hook_chars}文字 > {strategy_limit}文字）')
            if max_step_chars > STEP_CHAR_LIMIT:
                warnings.append(f'話す要素の1項目が長すぎます（{max_step_chars}文字 > {STEP_CHAR_LIMIT}文字）')
            if total_chars > TOTAL_CHAR_LIMIT:
                warnings.append(f'全体文字数が超過しています（{total_chars}文字 > {TOTAL_CHAR_LIMIT}文字）')
    else:
        parsed = parse_cue_card(answer_text)
        if parsed is None:
            structure_ok = False
            hook_chars = 0
            step_count = 0
            max_step_chars = 0
            caution_present = False
            glanceable_ok = False
            warnings.append('カンペカード形式（一言/順1〜3）で出力されていません')
        else:
            hook = parsed.get('hook') or ''
            steps = parsed.get('steps') or []
            caution_text = parsed.get('caution') or ''
            hook_chars = len(hook)
            step_count = len(steps)
            max_step_chars = max((len(s) for s in steps), default=0)
            caution_present = bool(caution_text)
            structure_ok = bool(hook) and (1 <= step_count <= 3)
            if not hook:
                warnings.append('「一言」スロットが欠落しています')
            if step_count == 0 or step_count > 3:
                warnings.append(f'「話す順」が {step_count} 件（推奨 1〜3 件）')
            glanceable_ok = (
                structure_ok
                and hook_chars <= HOOK_CHAR_LIMIT
                and max_step_chars <= STEP_CHAR_LIMIT
                and total_chars <= TOTAL_CHAR_LIMIT
            )
            if hook_chars > HOOK_CHAR_LIMIT:
                warnings.append(f'一言目が長すぎます（{hook_chars}文字 > {HOOK_CHAR_LIMIT}文字）')
            if max_step_chars > STEP_CHAR_LIMIT:
                warnings.append(f'話す順の1項目が長すぎます（{max_step_chars}文字 > {STEP_CHAR_LIMIT}文字）')
            if total_chars > TOTAL_CHAR_LIMIT:
                warnings.append(f'全体文字数が超過しています（{total_chars}文字 > {TOTAL_CHAR_LIMIT}文字）')

    cleaned_cautions = [str(c).strip() for c in expected_cautions if str(c).strip()]
    caution_required = bool(cleaned_cautions)
    caution_covered: bool | None = None
    if caution_required:
        if not caution_present:
            caution_covered = False
            warnings.append('参照資料に注意・事実境界がありますが「注意:」欄が抜けています')
        else:
            caution_covered = _caution_matches_expected(caution_text, cleaned_cautions)
            if not caution_covered:
                warnings.append('「注意:」欄が参照資料の事実境界を踏まえていません')

    gold_citation_recall: float | None = None
    gold_set = {str(r).strip() for r in gold_record_ids if str(r).strip()}
    if gold_set:
        cited_set = {str(r).strip() for r in cited_record_ids if str(r).strip()}
        gold_citation_recall = round(len(gold_set & cited_set) / len(gold_set), 4)
        if gold_citation_recall == 0.0:
            warnings.append('正解資料が回答案の出典（[[S*]]）として引用されていません')

    concept_recall = _compute_concept_recall(answer_text, expected_concepts)
    if concept_recall is not None and concept_recall < 0.6:
        warnings.append(f'重要概念カバー率が低いです（{concept_recall:.0%}）')

    leaks = list(dict.fromkeys(m.group(0) for m in _RAW_ID_LEAK_RE.finditer(_normalize(answer_text))))
    citation_clean = len(leaks) == 0
    if leaks:
        warnings.append(f'本文中に内部ID漏れ: {", ".join(leaks)}')

    # Check factual numbers in answer against all provided grounding texts (evidence + conversation + settings).
    ungrounded: list[str] = []
    if grounding_texts:
        grounding_blob = _normalize('\n'.join(t for t in grounding_texts if t))
        known_nums = set(_DIGIT_TOKEN_RE.findall(grounding_blob))
        for surface, num in _extract_factual_numbers(answer_text):
            if num not in known_nums:
                ungrounded.append(surface)
        if ungrounded:
            warnings.append(f'根拠外数値の疑い: {", ".join(ungrounded)}')

    overlap_ratio: float | None = None
    spoken_blob = '\n'.join(t for t in prior_spoken_texts if t and t.strip())
    if spoken_blob.strip():
        ans_terms = _bigrams(answer_text)
        spoken_terms = _bigrams(spoken_blob)
        if ans_terms and spoken_terms:
            overlap_ratio = round(len(ans_terms & spoken_terms) / len(ans_terms), 4)
            if overlap_ratio >= REDUNDANCY_WARN_THRESHOLD:
                warnings.append(f'既出発言との重複率が高いです（{overlap_ratio:.0%}）')

    return CueCardQuality(
        applicable=True,
        structure_ok=structure_ok,
        hook_chars=hook_chars,
        step_count=step_count,
        max_step_chars=max_step_chars,
        total_chars=total_chars,
        glanceable_ok=glanceable_ok,
        raw_id_leaks=leaks,
        citation_clean=citation_clean,
        caution_present=caution_present,
        caution_required=caution_required,
        caution_covered=caution_covered,
        gold_citation_recall=gold_citation_recall,
        shape_match=shape_match,
        concept_recall=concept_recall,
        ungrounded_numbers=ungrounded,
        spoken_overlap_ratio=overlap_ratio,
        warnings=warnings,
    )
