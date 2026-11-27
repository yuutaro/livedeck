"""Git-tracked lightweight Stage 4 (answer / e2e) benchmark score records and leaderboard."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean
from typing import Literal

from pydantic import Field

from .eval_engine import RunReport
from .workspace import Strict

DEFAULT_ANSWER_RESULTS_DIR = Path('eval/results/answer')


class AnswerSystemProfile(Strict):
    stage: Literal['answer', 'e2e'] = 'answer'
    responder: str = 'cue_card'
    classifier: str = 'gold'
    model: str = ''
    temperature: float | None = None
    qwen_thinking_disabled: bool | None = None
    avoid_repetition: bool | None = True

    def label(self) -> str:
        mdl = self.model.split('/')[-1] if self.model else 'offline'
        if self.stage == 'e2e':
            return f'{self.responder} ({self.classifier} / {mdl})'
        return f'{self.responder} ({mdl})'


class AnswerBenchmarkMetrics(Strict):
    total_cases: int = Field(ge=0)
    failed: int = Field(ge=0)
    cue_card_count: int = Field(ge=0)
    cue_card_structure_rate: float | None = None
    cue_card_glanceable_rate: float | None = None
    caution_required_count: int = 0
    caution_coverage_rate: float | None = None
    gold_citation_recall: float | None = None
    non_redundant_rate: float | None = None
    citation_clean_rate: float | None = None
    ungrounded_number_rate: float | None = None
    avg_spoken_overlap_ratio: float | None = None
    warning_case_count: int = 0
    first_sentence_p50_ms: float | None = None
    first_sentence_p95_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    intent_exact_match: float | None = None
    recall_at_3: float | None = None


class AnswerScoreRecord(Strict):
    version: Literal[1] = 1
    record_id: str = Field(min_length=8)
    suite: str = Field(min_length=1)
    groups: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec='seconds'))
    git_sha: str = ''
    logic_sha256: str = ''
    host: str = ''
    runner: str = ''
    system: AnswerSystemProfile
    metrics: AnswerBenchmarkMetrics


class AnswerLeaderboardRow(Strict):
    system_key: str
    label: str
    stage: str
    responder: str
    classifier: str
    model: str
    suite_count: int
    total_cases: int
    total_failed: int
    avg_structure_rate: float | None = None
    avg_glanceable_rate: float | None = None
    avg_caution_coverage: float | None = None
    avg_gold_citation_recall: float | None = None
    avg_non_redundant_rate: float | None = None
    avg_citation_clean: float | None = None
    avg_ungrounded_rate: float | None = None
    avg_spoken_overlap: float | None = None
    total_warning_cases: int = 0
    avg_first_sentence_p50_ms: float | None = None
    avg_latency_p50_ms: float | None = None
    avg_latency_p95_ms: float | None = None


def answer_system_key(system: AnswerSystemProfile) -> str:
    payload = {
        'stage': system.stage,
        'responder': system.responder.strip(),
        'classifier': system.classifier.strip(),
        'model': system.model.strip(),
        'temperature': system.temperature,
        'qwen_thinking_disabled': system.qwen_thinking_disabled,
        'avoid_repetition': system.avoid_repetition,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def answer_record_id(suite: str, groups: Sequence[str], system: AnswerSystemProfile) -> str:
    raw = f'{suite.strip()}|{",".join(sorted(groups))}|{answer_system_key(system)}'
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]


def score_record_from_report(
    report: RunReport,
    *,
    runner: str = '',
    host: str = '',
    updated_at: str = '',
) -> AnswerScoreRecord:
    if report.stage != 'answer':
        raise ValueError(
            f'Git 管理の Stage 4 スコア記録は単体評価 (stage="answer") のみ対象です（指定: {report.stage}）。'
        )
    groups = sorted({c.group for c in report.cases if c.group})
    system = AnswerSystemProfile(
        stage=report.stage,
        responder=report.responder or 'cue_card',
        classifier=report.classifier or ('gold' if report.stage == 'answer' else ''),
        model=report.model or '',
        temperature=report.temperature,
        qwen_thinking_disabled=report.qwen_thinking_disabled,
        avoid_repetition=report.avoid_repetition,
    )
    overlaps = [
        c.cue_card.spoken_overlap_ratio
        for c in report.cases
        if c.cue_card is not None and c.cue_card.applicable and c.cue_card.spoken_overlap_ratio is not None
    ]
    warn_count = sum(
        1 for c in report.cases
        if c.cue_card is not None and c.cue_card.applicable and c.cue_card.has_warning
    )
    s = report.summary
    metrics = AnswerBenchmarkMetrics(
        total_cases=s.total,
        failed=s.failed,
        cue_card_count=s.cue_card_count,
        cue_card_structure_rate=s.cue_card_structure_rate,
        cue_card_glanceable_rate=s.cue_card_glanceable_rate,
        caution_required_count=s.caution_required_count,
        caution_coverage_rate=s.caution_coverage_rate,
        gold_citation_recall=s.gold_citation_recall,
        non_redundant_rate=s.non_redundant_rate,
        citation_clean_rate=s.citation_clean_rate,
        ungrounded_number_rate=s.ungrounded_number_rate,
        avg_spoken_overlap_ratio=round(mean(overlaps), 4) if overlaps else None,
        warning_case_count=warn_count,
        first_sentence_p50_ms=s.first_sentence_p50_ms,
        first_sentence_p95_ms=s.first_sentence_p95_ms,
        latency_p50_ms=s.latency_p50_ms,
        latency_p95_ms=s.latency_p95_ms,
        intent_exact_match=s.intent_exact_match,
        recall_at_3=s.recall_at_3,
    )
    rid = answer_record_id(report.suite, groups, system)
    return AnswerScoreRecord(
        record_id=rid,
        suite=report.suite,
        groups=groups,
        updated_at=updated_at or report.created_at.isoformat(timespec='seconds'),
        git_sha=report.git_sha,
        logic_sha256=report.logic_sha256,
        host=host or platform.node(),
        runner=runner,
        system=system,
        metrics=metrics,
    )


def upsert_answer_score(
    report: RunReport,
    results_dir: Path = DEFAULT_ANSWER_RESULTS_DIR,
    *,
    runner: str = '',
    host: str = '',
    updated_at: str = '',
) -> tuple[AnswerScoreRecord, Path]:
    record = score_record_from_report(report, runner=runner, host=host, updated_at=updated_at)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f'{record.record_id}.json'
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(record.model_dump_json(indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)
    return record, path


def load_all_answer_scores(results_dir: Path = DEFAULT_ANSWER_RESULTS_DIR) -> list[AnswerScoreRecord]:
    if not results_dir.is_dir():
        return []
    out: list[AnswerScoreRecord] = []
    for path in sorted(results_dir.glob('*.json')):
        try:
            out.append(AnswerScoreRecord.model_validate_json(path.read_bytes()))
        except Exception:
            continue
    return out


def _opt_mean(values: Sequence[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    return mean(nums) if nums else None


def build_answer_leaderboard(
    records: Sequence[AnswerScoreRecord],
    *,
    stage: str | None = 'answer',
) -> list[AnswerLeaderboardRow]:
    filtered = [r for r in records if stage is None or r.system.stage == stage]
    by_sys: dict[str, list[AnswerScoreRecord]] = {}
    for r in filtered:
        by_sys.setdefault(answer_system_key(r.system), []).append(r)

    rows: list[AnswerLeaderboardRow] = []
    for key, items in by_sys.items():
        first = items[0].system
        rows.append(AnswerLeaderboardRow(
            system_key=key,
            label=first.label(),
            stage=first.stage,
            responder=first.responder,
            classifier=first.classifier,
            model=first.model,
            suite_count=len(items),
            total_cases=sum(i.metrics.total_cases for i in items),
            total_failed=sum(i.metrics.failed for i in items),
            avg_structure_rate=_opt_mean([i.metrics.cue_card_structure_rate for i in items]),
            avg_glanceable_rate=_opt_mean([i.metrics.cue_card_glanceable_rate for i in items]),
            avg_caution_coverage=_opt_mean([i.metrics.caution_coverage_rate for i in items]),
            avg_gold_citation_recall=_opt_mean([i.metrics.gold_citation_recall for i in items]),
            avg_non_redundant_rate=_opt_mean([i.metrics.non_redundant_rate for i in items]),
            avg_citation_clean=_opt_mean([i.metrics.citation_clean_rate for i in items]),
            avg_ungrounded_rate=_opt_mean([i.metrics.ungrounded_number_rate for i in items]),
            avg_spoken_overlap=_opt_mean([i.metrics.avg_spoken_overlap_ratio for i in items]),
            total_warning_cases=sum(i.metrics.warning_case_count for i in items),
            avg_first_sentence_p50_ms=_opt_mean([i.metrics.first_sentence_p50_ms for i in items]),
            avg_latency_p50_ms=_opt_mean([i.metrics.latency_p50_ms for i in items]),
            avg_latency_p95_ms=_opt_mean([i.metrics.latency_p95_ms for i in items]),
        ))

    rows.sort(key=lambda r: (
        -(r.avg_glanceable_rate if r.avg_glanceable_rate is not None else -1.0),
        -(r.avg_caution_coverage if r.avg_caution_coverage is not None else -1.0),
        r.avg_ungrounded_rate if r.avg_ungrounded_rate is not None else 1.0,
        r.avg_first_sentence_p50_ms if r.avg_first_sentence_p50_ms is not None else 1e9,
        r.label,
    ))
    return rows


def _fmt_pct(v: float | None) -> str:
    return '—' if v is None else f'{v:.1%}'


def _fmt_ms(v: float | None) -> str:
    return '—' if v is None else f'{v:.0f} ms'


def format_answer_leaderboard_markdown(
    records: Sequence[AnswerScoreRecord],
    *,
    stage: str | None = 'answer',
) -> str:
    rows = build_answer_leaderboard(records, stage=stage)
    if not rows:
        return '# Stage 4 Answer Leaderboard\n\nNo score records found.\n'
    lines = [
        '# Stage 4 Answer Leaderboard',
        '',
        '| # | System | Stage | Cases | Struct | Glance | Caution | Cite R | Non-Dup | Clean ID | Ungrounded | Warn | 1st p50 | Done p50 |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for idx, r in enumerate(rows, 1):
        lines.append(
            f'| {idx} | {r.label} | `{r.stage}` | {r.total_cases} | '
            f'{_fmt_pct(r.avg_structure_rate)} | {_fmt_pct(r.avg_glanceable_rate)} | '
            f'{_fmt_pct(r.avg_caution_coverage)} | {_fmt_pct(r.avg_gold_citation_recall)} | '
            f'{_fmt_pct(r.avg_non_redundant_rate)} | {_fmt_pct(r.avg_citation_clean)} | '
            f'{_fmt_pct(r.avg_ungrounded_rate)} | {r.total_warning_cases} | '
            f'{_fmt_ms(r.avg_first_sentence_p50_ms)} | {_fmt_ms(r.avg_latency_p50_ms)} |'
        )
    return '\n'.join(lines) + '\n'
