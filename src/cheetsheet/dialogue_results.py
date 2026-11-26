"""Git-tracked lightweight mid-stage dialogue analyzer score records (<8-char hash>.json) and leaderboard."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import Field

from .dialogue_eval import DialogueEvalReport, DialogueEvalSummary
from .stt_results import (
    current_git_sha,
    default_host,
    default_runner,
    infer_situation,
    normalize_model_name,
)
from .title_similarity import primary_title_similarity_score
from .workspace import Strict


def default_dialogue_results_dir(repo_root: Path) -> Path:
    return repo_root / 'eval' / 'results' / 'dialogue'


class DialogueScoreDataset(Strict):
    workspace: str = ''
    session_id: str = ''
    situation: str = ''


class DialogueScoreSystem(Strict):
    analyzer: str
    model: str = ''


class DialogueScoreRecord(Strict):
    version: Literal[1] = 1
    record_id: str
    runner: str
    host: str
    git_sha: str = ''
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset: DialogueScoreDataset
    system: DialogueScoreSystem
    summary: DialogueEvalSummary


class DialogueLeaderboardRow(Strict):
    system_key: str
    system: DialogueScoreSystem
    session_count: int
    total_sessions: int
    sessions: list[str] = Field(default_factory=list)
    situations: list[str] = Field(default_factory=list)
    avg_action_exact_match: float
    avg_trigger_precision: float
    avg_trigger_recall: float
    avg_trigger_f1: float
    total_trigger_fp: int
    total_trigger_fn: int
    avg_intent_exact_match: float
    avg_live_recall_at_3: float
    avg_topic_bcubed_f1: float
    avg_topic_boundary_f1: float
    total_topic_leak_count: int
    avg_title_similarity: dict[str, float] = Field(default_factory=dict)
    avg_latency_p50_ms: int
    avg_latency_p95_ms: int
    latest_updated_at: datetime
    runners: list[str] = Field(default_factory=list)
    hosts: list[str] = Field(default_factory=list)


def _canonical_system_payload(system: DialogueScoreSystem) -> dict[str, object]:
    return {
        'analyzer': system.analyzer.strip(),
        'model': normalize_model_name(system.model) if system.model.strip() else '',
    }


def _canonical_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def compute_dialogue_system_key(system: DialogueScoreSystem) -> str:
    return hashlib.sha256(_canonical_json(_canonical_system_payload(system)).encode('utf-8')).hexdigest()[:8]


def compute_dialogue_record_id(dataset: DialogueScoreDataset, system: DialogueScoreSystem) -> str:
    payload: dict[str, object] = {
        'dataset': {
            'workspace': dataset.workspace.strip(),
            'session_id': dataset.session_id.strip(),
        },
        'system': _canonical_system_payload(system),
    }
    return hashlib.sha256(_canonical_json(payload).encode('utf-8')).hexdigest()[:8]


def dialogue_record_from_report(
    report: DialogueEvalReport,
    *,
    repo_root: Path | None = None,
    workspace_id: str = '',
    situation: str = '',
    runner: str | None = None,
    host: str | None = None,
    git_sha: str | None = None,
    updated_at: datetime | None = None,
) -> DialogueScoreRecord:
    ws_name = workspace_id.strip() or report.workspace_name.strip()
    resolved_situation = situation.strip() or infer_situation(repo_root, ws_name)
    dataset = DialogueScoreDataset(
        workspace=ws_name,
        session_id=report.session_id.strip(),
        situation=resolved_situation,
    )
    system = DialogueScoreSystem(
        analyzer=report.analyzer.strip(),
        model=normalize_model_name(report.model) if report.model.strip() else '',
    )
    record_id = compute_dialogue_record_id(dataset, system)
    return DialogueScoreRecord(
        record_id=record_id,
        runner=(runner.strip() if runner is not None and runner.strip() else default_runner(repo_root)),
        host=(host.strip() if host is not None and host.strip() else default_host()),
        git_sha=(git_sha.strip() if git_sha is not None else current_git_sha(repo_root)),
        updated_at=updated_at or datetime.now(timezone.utc),
        dataset=dataset,
        system=system,
        summary=report.summary.model_copy(deep=True),
    )


def save_dialogue_score_record(record: DialogueScoreRecord, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    target = results_dir / f'{record.record_id}.json'
    tmp = target.with_suffix('.json.tmp')
    tmp.write_text(record.model_dump_json(indent=2) + '\n', encoding='utf-8')
    tmp.replace(target)
    return target


def upsert_dialogue_score(
    report: DialogueEvalReport,
    results_dir: Path,
    *,
    repo_root: Path | None = None,
    workspace_id: str = '',
    situation: str = '',
    runner: str | None = None,
    host: str | None = None,
    git_sha: str | None = None,
    updated_at: datetime | None = None,
) -> tuple[DialogueScoreRecord, Path]:
    record = dialogue_record_from_report(
        report,
        repo_root=repo_root,
        workspace_id=workspace_id,
        situation=situation,
        runner=runner,
        host=host,
        git_sha=git_sha,
        updated_at=updated_at,
    )
    path = save_dialogue_score_record(record, results_dir)
    return record, path


def load_dialogue_score_record(path: Path) -> DialogueScoreRecord:
    return DialogueScoreRecord.model_validate_json(path.read_bytes())


def load_all_dialogue_scores(results_dir: Path) -> list[DialogueScoreRecord]:
    if not results_dir.is_dir():
        return []
    records = [load_dialogue_score_record(p) for p in sorted(results_dir.glob('*.json'))]
    records.sort(key=lambda r: (r.updated_at, r.record_id), reverse=True)
    return records


def _session_key(dataset: DialogueScoreDataset) -> str:
    return f'{dataset.workspace}/{dataset.session_id}' if dataset.workspace else dataset.session_id


def aggregate_dialogue_leaderboard(
    records: Sequence[DialogueScoreRecord],
    *,
    common_sessions_only: bool = False,
) -> list[DialogueLeaderboardRow]:
    if not records:
        return []

    by_system: dict[str, list[DialogueScoreRecord]] = defaultdict(list)
    all_sessions: set[str] = set()
    for rec in records:
        skey = compute_dialogue_system_key(rec.system)
        by_system[skey].append(rec)
        all_sessions.add(_session_key(rec.dataset))

    allowed_sessions = all_sessions
    if common_sessions_only:
        session_sets = [{_session_key(r.dataset) for r in recs} for recs in by_system.values()]
        allowed_sessions = set.intersection(*session_sets) if session_sets else set()
        if not allowed_sessions:
            return []

    total_sessions = len(allowed_sessions)
    rows: list[DialogueLeaderboardRow] = []

    for skey, recs in by_system.items():
        latest_per_session: dict[str, DialogueScoreRecord] = {}
        for rec in recs:
            sess = _session_key(rec.dataset)
            if sess not in allowed_sessions:
                continue
            prev = latest_per_session.get(sess)
            if prev is None or rec.updated_at >= prev.updated_at:
                latest_per_session[sess] = rec
        selected = sorted(latest_per_session.values(), key=lambda r: _session_key(r.dataset))
        if not selected:
            continue

        latest = max(selected, key=lambda r: r.updated_at)
        title_buckets: dict[str, list[float]] = defaultdict(list)
        for rec in selected:
            for eid, val in rec.summary.title_similarity.items():
                title_buckets[eid].append(val)
        avg_title = {eid: round(mean(vals), 4) for eid, vals in sorted(title_buckets.items()) if vals}

        rows.append(DialogueLeaderboardRow(
            system_key=skey,
            system=latest.system,
            session_count=len(selected),
            total_sessions=total_sessions,
            sessions=[_session_key(r.dataset) for r in selected],
            situations=sorted({r.dataset.situation for r in selected if r.dataset.situation}),
            avg_action_exact_match=round(mean(r.summary.action_exact_match for r in selected), 4),
            avg_trigger_precision=round(mean(r.summary.trigger_precision for r in selected), 4),
            avg_trigger_recall=round(mean(r.summary.trigger_recall for r in selected), 4),
            avg_trigger_f1=round(mean(r.summary.trigger_f1 for r in selected), 4),
            total_trigger_fp=sum(r.summary.trigger_fp for r in selected),
            total_trigger_fn=sum(r.summary.trigger_fn for r in selected),
            avg_intent_exact_match=round(mean(r.summary.intent_exact_match_on_triggers for r in selected), 4),
            avg_live_recall_at_3=round(mean(r.summary.live_recall_at_3 for r in selected), 4),
            avg_topic_bcubed_f1=round(mean(r.summary.topic_bcubed_f1 for r in selected), 4),
            avg_topic_boundary_f1=round(mean(r.summary.topic_boundary_f1 for r in selected), 4),
            total_topic_leak_count=sum(r.summary.topic_leak_count for r in selected),
            avg_title_similarity=avg_title,
            avg_latency_p50_ms=int(round(mean(r.summary.latency_p50_ms for r in selected))),
            avg_latency_p95_ms=int(round(mean(r.summary.latency_p95_ms for r in selected))),
            latest_updated_at=latest.updated_at,
            runners=sorted({r.runner for r in selected if r.runner}),
            hosts=sorted({r.host for r in selected if r.host}),
        ))

    def _sort_key(row: DialogueLeaderboardRow):
        primary_title = primary_title_similarity_score(row.avg_title_similarity)
        title_val = primary_title[1] if primary_title is not None else -1.0
        return (
            -row.avg_topic_bcubed_f1,
            -row.avg_trigger_f1,
            row.total_topic_leak_count,
            -title_val,
            row.avg_latency_p50_ms,
            row.system_key,
        )

    rows.sort(key=_sort_key)
    return rows


def format_dialogue_leaderboard_markdown(
    records: Sequence[DialogueScoreRecord],
    *,
    common_sessions_only: bool = False,
) -> str:
    rows = aggregate_dialogue_leaderboard(records, common_sessions_only=common_sessions_only)
    if not rows:
        if records and common_sessions_only:
            return '## 中段アナライザ リーダーボード（共通セッションなし）\n\n全システムに共通して評価済みのセッションがありません。\n'
        return '## 中段アナライザ リーダーボード\n\n記録済みの評価スコアはまだありません。\n'

    scope = '共通セッションのみ' if common_sessions_only else '全登録セッション横断'
    lines = [
        f'## 中段アナライザ リーダーボード（{scope} · {rows[0].total_sessions} セッション / {len(rows)} 構成）',
        '',
        '| # | Analyzer (`model`) | Sessions | Action | Trig F1 | Intent | R@3 | B-cubed F1 | Boundary F1 | Leak | Title Sim | p50 Lat |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for rank, row in enumerate(rows, 1):
        model_tag = f' (`{row.system.model}`)' if row.system.model else ''
        primary_title = primary_title_similarity_score(row.avg_title_similarity)
        title_str = '—' if primary_title is None else f'{primary_title[1]:.1%} ({primary_title[0]})'
        lines.append(
            f'| {rank} | `{row.system.analyzer}`{model_tag} | {row.session_count}/{row.total_sessions} | '
            f'{row.avg_action_exact_match:.1%} | {row.avg_trigger_f1:.1%} | {row.avg_intent_exact_match:.1%} | '
            f'{row.avg_live_recall_at_3:.1%} | {row.avg_topic_bcubed_f1:.1%} | {row.avg_topic_boundary_f1:.1%} | '
            f'{row.total_topic_leak_count} | {title_str} | {row.avg_latency_p50_ms} ms |'
        )
    return '\n'.join(lines) + '\n'
