"""Git-tracked lightweight Stage 1.5 Refiner score records (`eval/results/refiner/<8-char>.json`) and leaderboard."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean

from pydantic import Field

from .refiner_eval import RefinerEvalReport, RefinerEvalSummary
from .stt_results import current_git_sha, default_host, default_runner, infer_situation, normalize_model_name
from .workspace import Strict


def default_results_dir(repo_root: Path) -> Path:
    return repo_root / 'eval' / 'results' / 'refiner'


class RefinerSystemSpec(Strict):
    refiner_id: str
    model: str = ''
    source_stt_backend: str = ''
    source_stt_segmenter: str = ''

    def short_label(self) -> str:
        model_part = f' ({self.model})' if self.model else ' (0ms)'
        return f'{self.refiner_id}{model_part}'


class RefinerDatasetSpec(Strict):
    workspace: str = ''
    session_id: str = ''
    situation: str = ''


class RefinerScoreRecord(Strict):
    version: int = 1
    record_id: str = ''
    recorded_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec='seconds'))
    runner: str = ''
    host: str = ''
    git_sha: str = ''
    system: RefinerSystemSpec
    dataset: RefinerDatasetSpec
    summary: RefinerEvalSummary


class RefinerLeaderboardRow(Strict):
    system: RefinerSystemSpec
    runs: int = 0
    raw_cer: float = 0.0
    refined_cer: float = 0.0
    cer_delta: float = 0.0
    raw_proper_noun_recall: float = 1.0
    refined_proper_noun_recall: float = 1.0
    proper_noun_delta: float = 0.0
    refined_numeric_recall: float = 1.0
    raw_fragmentation: float = 1.0
    refined_fragmentation: float = 1.0
    boundary_f1: float = 0.0
    over_merge_count: float = 0.0
    fabrication_warning_count: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0


def compute_record_id(system: RefinerSystemSpec, dataset: RefinerDatasetSpec) -> str:
    key = '|'.join((
        system.refiner_id,
        system.model,
        system.source_stt_backend,
        system.source_stt_segmenter,
        dataset.workspace,
        dataset.session_id,
    ))
    return hashlib.sha256(key.encode('utf-8')).hexdigest()[:8]


def record_from_report(
    report: RefinerEvalReport,
    *,
    repo_root: Path | None = None,
    runner: str | None = None,
    host: str | None = None,
    git_sha: str | None = None,
) -> RefinerScoreRecord:
    system = RefinerSystemSpec(
        refiner_id=report.refiner_id,
        model=normalize_model_name(report.model) if report.model else '',
        source_stt_backend=report.source_stt_backend,
        source_stt_segmenter=report.source_stt_segmenter,
    )
    dataset = RefinerDatasetSpec(
        workspace=report.workspace,
        session_id=report.session_id,
        situation=infer_situation(repo_root, report.workspace),
    )
    rec_id = compute_record_id(system, dataset)
    return RefinerScoreRecord(
        record_id=rec_id,
        runner=runner or default_runner(repo_root),
        host=host or default_host(),
        git_sha=git_sha if git_sha is not None else current_git_sha(repo_root),
        system=system,
        dataset=dataset,
        summary=report.summary,
    )


def save_refiner_score_record(record: RefinerScoreRecord, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    rec_id = record.record_id or compute_record_id(record.system, record.dataset)
    if not record.record_id:
        record = record.model_copy(update={'record_id': rec_id})
    path = results_dir / f'{rec_id}.json'
    path.write_text(json.dumps(record.model_dump(mode='json'), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return path


def load_refiner_score_records(results_dir: Path) -> list[RefinerScoreRecord]:
    if not results_dir.is_dir():
        return []
    records: list[RefinerScoreRecord] = []
    for path in sorted(results_dir.glob('*.json')):
        try:
            records.append(RefinerScoreRecord.model_validate_json(path.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            continue
    return records


def aggregate_refiner_leaderboard(records: Sequence[RefinerScoreRecord]) -> list[RefinerLeaderboardRow]:
    grouped: dict[tuple[str, str, str, str], list[RefinerScoreRecord]] = defaultdict(list)
    for rec in records:
        key = (
            rec.system.refiner_id,
            rec.system.model,
            rec.system.source_stt_backend,
            rec.system.source_stt_segmenter,
        )
        grouped[key].append(rec)

    rows: list[RefinerLeaderboardRow] = []
    for grp in grouped.values():
        s0 = grp[0].system
        rows.append(RefinerLeaderboardRow(
            system=s0,
            runs=len(grp),
            raw_cer=round(mean(r.summary.raw_cer for r in grp), 4),
            refined_cer=round(mean(r.summary.refined_cer for r in grp), 4),
            cer_delta=round(mean(r.summary.cer_delta for r in grp), 4),
            raw_proper_noun_recall=round(mean(r.summary.raw_proper_noun_recall for r in grp), 4),
            refined_proper_noun_recall=round(mean(r.summary.refined_proper_noun_recall for r in grp), 4),
            proper_noun_delta=round(mean(r.summary.proper_noun_delta for r in grp), 4),
            refined_numeric_recall=round(mean(r.summary.refined_numeric_recall for r in grp), 4),
            raw_fragmentation=round(mean(r.summary.raw_fragmentation for r in grp), 3),
            refined_fragmentation=round(mean(r.summary.refined_fragmentation for r in grp), 3),
            boundary_f1=round(mean(r.summary.boundary_f1 for r in grp), 4),
            over_merge_count=round(mean(r.summary.over_merge_count for r in grp), 2),
            fabrication_warning_count=round(mean(r.summary.fabrication_warning_count for r in grp), 2),
            latency_p50_ms=round(mean(r.summary.latency_p50_ms for r in grp), 1),
            latency_p95_ms=round(mean(r.summary.latency_p95_ms for r in grp), 1),
        ))

    rows.sort(key=lambda r: (r.refined_cer, -r.refined_proper_noun_recall, -r.boundary_f1, r.latency_p50_ms))
    return rows


def render_refiner_leaderboard_markdown(records: Sequence[RefinerScoreRecord]) -> str:
    rows = aggregate_refiner_leaderboard(records)
    if not rows:
        return '## 文章整形 (Stage 1.5) リーダーボード\n\n記録済みの文章整形評価スコアはまだありません。\n'
    lines = [
        '## 文章整形 (Stage 1.5) リーダーボード',
        '',
        '| Refiner | Model | Raw CER | Refined CER | ΔCER | 固有名詞再現率 (前→後) | 分断率 (前→後) | Boundary F1 | OverMerge | FabWarn | p50 / p95 ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(
            f'| `{r.system.refiner_id}` | {r.system.model or "—"} '
            f'| {r.raw_cer:.1%} | **{r.refined_cer:.1%}** | {r.cer_delta:+.1%} '
            f'| {r.raw_proper_noun_recall:.1%} → **{r.refined_proper_noun_recall:.1%}** '
            f'| {r.raw_fragmentation:.2f} → {r.refined_fragmentation:.2f} '
            f'| {r.boundary_f1:.1%} | {r.over_merge_count:g} | {r.fabrication_warning_count:g} '
            f'| {r.latency_p50_ms:.0f} / {r.latency_p95_ms:.0f} |'
        )
    return '\n'.join(lines) + '\n'
