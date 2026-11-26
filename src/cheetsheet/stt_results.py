"""Git-tracked lightweight STT score records (<8-char hash>.json) and cross-session leaderboard aggregation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import socket
from statistics import mean
import subprocess
from typing import Literal

from pydantic import Field

from .stt import DEFAULT_SEGMENTER
from .stt_eval import STTEvalReport, STTEvalSummary
from .workspace import Strict

_DEFAULT_MODELS: dict[str, str] = {
    'kotoba': 'kotoba-whisper-v2.0',
    'faster_whisper': 'kotoba-whisper-v2.0-faster',
    'openai_api': 'whisper-1',
}


def default_results_dir(repo_root: Path) -> Path:
    return repo_root / 'eval' / 'results' / 'stt'


def normalize_model_name(model: str, *, backend: str = '') -> str:
    """Normalize local paths or HF repo IDs to a stable portable model identifier."""
    cleaned = model.strip().rstrip('/\\')
    if not cleaned:
        return _DEFAULT_MODELS.get(backend.strip(), '')
    parts = [part for part in re.split(r'[/\\]+', cleaned) if part]
    return parts[-1] if parts else cleaned


def hash_initial_prompt(initial_prompt: str) -> str:
    text = initial_prompt.strip()
    if not text:
        return ''
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def default_runner(repo_root: Path | None = None) -> str:
    """Return `git config user.name`, falling back to OS username."""
    try:
        proc = subprocess.run(
            ['git', 'config', 'user.name'],
            cwd=str(repo_root) if repo_root is not None else None,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=3,
            check=False,
        )
        name = proc.stdout.strip()
        if proc.returncode == 0 and name:
            return name
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        user = getpass.getuser().strip()
        if user:
            return user
    except Exception:
        pass
    return os.environ.get('USER') or os.environ.get('USERNAME') or 'unknown'


def default_host() -> str:
    try:
        host = socket.gethostname().strip()
        if host:
            return host
    except OSError:
        pass
    return 'unknown'


def current_git_sha(repo_root: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=str(repo_root) if repo_root is not None else None,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=3,
            check=False,
        )
        sha = proc.stdout.strip()
        if proc.returncode == 0 and sha:
            return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return ''


def infer_situation(repo_root: Path | None, workspace_name: str) -> str:
    """Read optional `situation` field from workspace.json when present."""
    if repo_root is None or not workspace_name:
        return ''
    ws_json = repo_root / 'examples' / 'workspaces' / workspace_name / 'workspace.json'
    if not ws_json.is_file():
        return ''
    try:
        doc = json.loads(ws_json.read_text(encoding='utf-8'))
        val = doc.get('situation') if isinstance(doc, dict) else None
        return str(val).strip() if val else ''
    except (OSError, ValueError):
        return ''


class STTScoreDataset(Strict):
    workspace: str = ''
    session_id: str = ''
    situation: str = ''


class STTScoreSystem(Strict):
    backend: str
    model: str = ''
    segmenter: str = DEFAULT_SEGMENTER
    vad: str = 'auto'
    device: str = 'auto'
    silence_ms: int = 550
    interviewer_silence_ms: int = 900
    cap_sec: float = 12.0
    prompt_strategy: str = 'none'
    initial_prompt_sha256: str = ''


class STTScoreRecord(Strict):
    version: Literal[1] = 1
    record_id: str
    runner: str
    host: str
    git_sha: str = ''
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset: STTScoreDataset
    system: STTScoreSystem
    summary: STTEvalSummary


class STTLeaderboardRow(Strict):
    system_key: str
    system: STTScoreSystem
    session_count: int
    total_sessions: int
    sessions: list[str] = Field(default_factory=list)
    situations: list[str] = Field(default_factory=list)
    avg_cer: float
    avg_interviewer_cer: float
    avg_applicant_cer: float
    avg_term_recall: float | None = None
    avg_trigger_recall: float | None = None
    total_trigger_miss_count: int = 0
    avg_spurious_pause_count: float = 0.0
    avg_fragmentation_ratio: float
    avg_mid_utterance_cut_rate: float
    avg_cap_cut_count: float
    total_cap_cut_count: int
    total_hallucination_count: int
    avg_end_to_final_p50_ms: int | None = None
    avg_decode_p50_ms: int | None = None
    latest_updated_at: datetime
    runners: list[str] = Field(default_factory=list)
    hosts: list[str] = Field(default_factory=list)
    by_situation: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)


def _canonical_system_payload(system: STTScoreSystem) -> dict[str, object]:
    backend = system.backend.strip()
    return {
        'backend': backend,
        'model': normalize_model_name(system.model, backend=backend),
        'segmenter': system.segmenter.strip(),
        'vad': system.vad.strip(),
        'device': system.device.strip(),
        'silence_ms': int(system.silence_ms),
        'interviewer_silence_ms': int(system.interviewer_silence_ms),
        'cap_sec': round(float(system.cap_sec), 3),
        'prompt_strategy': system.prompt_strategy.strip() or 'none',
        'initial_prompt_sha256': system.initial_prompt_sha256.strip(),
    }


def _canonical_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def compute_system_key(system: STTScoreSystem) -> str:
    """Deterministic 8-char SHA-256 prefix identifying an STT system configuration."""
    return hashlib.sha256(_canonical_json(_canonical_system_payload(system)).encode('utf-8')).hexdigest()[:8]


def compute_record_id(dataset: STTScoreDataset, system: STTScoreSystem) -> str:
    """Deterministic 8-char SHA-256 prefix identifying (dataset session x system config)."""
    payload: dict[str, object] = {
        'dataset': {
            'workspace': dataset.workspace.strip(),
            'session_id': dataset.session_id.strip(),
        },
        'system': _canonical_system_payload(system),
    }
    return hashlib.sha256(_canonical_json(payload).encode('utf-8')).hexdigest()[:8]


def record_from_report(
    report: STTEvalReport,
    *,
    repo_root: Path | None = None,
    situation: str = '',
    prompt_strategy: str | None = None,
    runner: str | None = None,
    host: str | None = None,
    git_sha: str | None = None,
    updated_at: datetime | None = None,
) -> STTScoreRecord:
    """Build a Git-trackable STTScoreRecord from a full STTEvalReport."""
    resolved_situation = situation.strip() or infer_situation(repo_root, report.workspace_name)
    dataset = STTScoreDataset(
        workspace=report.workspace_name.strip(),
        session_id=report.session_id.strip(),
        situation=resolved_situation,
    )
    prompt_sha = hash_initial_prompt(report.initial_prompt)
    resolved_strategy = (
        prompt_strategy.strip()
        if prompt_strategy is not None and prompt_strategy.strip()
        else ('custom' if prompt_sha else 'none')
    )
    system = STTScoreSystem(
        backend=report.backend.strip(),
        model=normalize_model_name(report.model, backend=report.backend),
        segmenter=report.segmenter.strip(),
        vad=report.vad.strip(),
        device=report.device.strip(),
        silence_ms=int(report.silence_ms),
        interviewer_silence_ms=int(report.interviewer_silence_ms),
        cap_sec=round(float(report.cap_sec), 3),
        prompt_strategy=resolved_strategy,
        initial_prompt_sha256=prompt_sha,
    )
    record_id = compute_record_id(dataset, system)
    return STTScoreRecord(
        record_id=record_id,
        runner=(runner.strip() if runner is not None and runner.strip() else default_runner(repo_root)),
        host=(host.strip() if host is not None and host.strip() else default_host()),
        git_sha=(git_sha.strip() if git_sha is not None else current_git_sha(repo_root)),
        updated_at=updated_at or datetime.now(timezone.utc),
        dataset=dataset,
        system=system,
        summary=report.summary.model_copy(deep=True),
    )


def save_stt_score_record(record: STTScoreRecord, results_dir: Path) -> Path:
    """Atomically write `<record_id>.json` under `results_dir` (overwrites on same condition)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    target = results_dir / f'{record.record_id}.json'
    tmp = target.with_suffix('.json.tmp')
    tmp.write_text(record.model_dump_json(indent=2) + '\n', encoding='utf-8')
    tmp.replace(target)
    return target


def upsert_stt_score(
    report: STTEvalReport,
    results_dir: Path,
    *,
    repo_root: Path | None = None,
    situation: str = '',
    prompt_strategy: str | None = None,
    runner: str | None = None,
    host: str | None = None,
    git_sha: str | None = None,
    updated_at: datetime | None = None,
) -> tuple[STTScoreRecord, Path]:
    """Convert STTEvalReport to STTScoreRecord and upsert `<record_id>.json`."""
    record = record_from_report(
        report,
        repo_root=repo_root,
        situation=situation,
        prompt_strategy=prompt_strategy,
        runner=runner,
        host=host,
        git_sha=git_sha,
        updated_at=updated_at,
    )
    path = save_stt_score_record(record, results_dir)
    return record, path


def load_stt_score_record(path: Path) -> STTScoreRecord:
    return STTScoreRecord.model_validate_json(path.read_bytes())


def load_all_stt_scores(results_dir: Path) -> list[STTScoreRecord]:
    if not results_dir.is_dir():
        return []
    records = [load_stt_score_record(path) for path in sorted(results_dir.glob('*.json'))]
    records.sort(key=lambda r: (r.updated_at, r.record_id), reverse=True)
    return records


def _session_key(dataset: STTScoreDataset) -> str:
    return f'{dataset.workspace}/{dataset.session_id}' if dataset.workspace else dataset.session_id


def aggregate_stt_leaderboard(
    records: Sequence[STTScoreRecord],
    *,
    common_sessions_only: bool = False,
) -> list[STTLeaderboardRow]:
    """Group STT score records by system config and compute cross-session averages."""
    if not records:
        return []

    by_system: dict[str, list[STTScoreRecord]] = defaultdict(list)
    all_sessions: set[str] = set()
    for rec in records:
        skey = compute_system_key(rec.system)
        by_system[skey].append(rec)
        all_sessions.add(_session_key(rec.dataset))

    allowed_sessions: set[str] = all_sessions
    if common_sessions_only:
        session_sets = [{_session_key(r.dataset) for r in recs} for recs in by_system.values()]
        allowed_sessions = set.intersection(*session_sets) if session_sets else set()
        if not allowed_sessions:
            return []

    total_sessions = len(allowed_sessions)
    rows: list[STTLeaderboardRow] = []

    for skey, recs in by_system.items():
        # Deduplicate by session keeping the latest updated_at if any duplicates exist.
        latest_per_session: dict[str, STTScoreRecord] = {}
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
        term_values = [r.summary.term_recall for r in selected if r.summary.term_recall is not None]
        trig_values = [r.summary.trigger_recall for r in selected if r.summary.trigger_recall is not None]
        lat_values = [r.summary.end_to_final_p50_ms for r in selected if r.summary.end_to_final_p50_ms is not None]
        dec_values = [r.summary.decode_p50_ms for r in selected if r.summary.decode_p50_ms is not None]

        sit_groups: dict[str, list[STTScoreRecord]] = defaultdict(list)
        for rec in selected:
            sit_label = rec.dataset.situation or 'unspecified'
            sit_groups[sit_label].append(rec)

        by_situation: dict[str, dict[str, float | int | None]] = {}
        for sit_label in sorted(sit_groups):
            s_recs = sit_groups[sit_label]
            s_terms = [r.summary.term_recall for r in s_recs if r.summary.term_recall is not None]
            s_trigs = [r.summary.trigger_recall for r in s_recs if r.summary.trigger_recall is not None]
            by_situation[sit_label] = {
                'sessions': len(s_recs),
                'avg_cer': round(mean(r.summary.cer for r in s_recs), 4),
                'avg_term_recall': round(mean(s_terms), 4) if s_terms else None,
                'avg_trigger_recall': round(mean(s_trigs), 4) if s_trigs else None,
                'avg_mid_utterance_cut_rate': round(mean(r.summary.mid_utterance_cut_rate for r in s_recs), 4),
            }

        rows.append(STTLeaderboardRow(
            system_key=skey,
            system=latest.system,
            session_count=len(selected),
            total_sessions=total_sessions,
            sessions=[_session_key(r.dataset) for r in selected],
            situations=sorted({r.dataset.situation for r in selected if r.dataset.situation}),
            avg_cer=round(mean(r.summary.cer for r in selected), 4),
            avg_interviewer_cer=round(mean(r.summary.interviewer_cer for r in selected), 4),
            avg_applicant_cer=round(mean(r.summary.applicant_cer for r in selected), 4),
            avg_term_recall=round(mean(term_values), 4) if term_values else None,
            avg_trigger_recall=round(mean(trig_values), 4) if trig_values else None,
            total_trigger_miss_count=sum(r.summary.trigger_miss_count for r in selected),
            avg_spurious_pause_count=round(mean(r.summary.spurious_pause_count for r in selected), 1),
            avg_fragmentation_ratio=round(mean(r.summary.fragmentation_ratio for r in selected), 3),
            avg_mid_utterance_cut_rate=round(mean(r.summary.mid_utterance_cut_rate for r in selected), 4),
            avg_cap_cut_count=round(mean(r.summary.cap_cut_count for r in selected), 1),
            total_cap_cut_count=sum(r.summary.cap_cut_count for r in selected),
            total_hallucination_count=sum(r.summary.hallucination_count for r in selected),
            avg_end_to_final_p50_ms=int(round(mean(lat_values))) if lat_values else None,
            avg_decode_p50_ms=int(round(mean(dec_values))) if dec_values else None,
            latest_updated_at=latest.updated_at,
            runners=sorted({r.runner for r in selected if r.runner}),
            hosts=sorted({r.host for r in selected if r.host}),
            by_situation=by_situation,
        ))

    rows.sort(
        key=lambda row: (
            row.avg_cer,
            row.avg_mid_utterance_cut_rate,
            -(row.avg_term_recall if row.avg_term_recall is not None else -1.0),
            row.system_key,
        )
    )
    return rows


def format_stt_leaderboard_markdown(
    records: Sequence[STTScoreRecord],
    *,
    common_sessions_only: bool = False,
) -> str:
    """Render cross-session STT leaderboard as GitHub-flavored Markdown."""
    rows = aggregate_stt_leaderboard(records, common_sessions_only=common_sessions_only)
    if not rows:
        if records and common_sessions_only:
            return '## STT リーダーボード（共通セッションなし）\n\n全システムに共通して評価済みのセッションがありません。\n'
        return '## STT リーダーボード\n\n記録済みの STT 評価スコアはまだありません。\n'

    scope = '共通セッションのみ' if common_sessions_only else '全登録セッション横断'
    lines = [
        f'## STT リーダーボード（{scope} · {rows[0].total_sessions} セッション / {len(rows)} 構成）',
        '',
        '| # | System (`ASR × Segmenter`) | Params | Sessions | Avg CER | Term Recall | Trig Rec | Frag | Mid-Cut | CAP | Halluc | p50 Lat | Runner / Host |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for rank, row in enumerate(rows, 1):
        sys_cfg = row.system
        sys_label = f'`{sys_cfg.backend}` × `{sys_cfg.segmenter}` ({sys_cfg.model or "default"} / {sys_cfg.vad} / {sys_cfg.device})'
        prompt_tag = sys_cfg.prompt_strategy if sys_cfg.prompt_strategy != 'none' else 'no-prompt'
        params = f'cap={sys_cfg.cap_sec:g}s, sil={sys_cfg.interviewer_silence_ms}/{sys_cfg.silence_ms}ms, {prompt_tag}'
        term_str = '—' if row.avg_term_recall is None else f'{row.avg_term_recall:.1%}'
        trig_str = '—' if row.avg_trigger_recall is None else f'{row.avg_trigger_recall:.1%}'
        lat_str = '—' if row.avg_end_to_final_p50_ms is None else f'{row.avg_end_to_final_p50_ms} ms'
        cap_str = f'{row.avg_cap_cut_count:g}' if row.session_count > 1 else str(row.total_cap_cut_count)
        who = f'{",".join(row.runners)} / {",".join(row.hosts)}'
        lines.append(
            f'| {rank} | {sys_label} | {params} | {row.session_count}/{row.total_sessions} | '
            f'{row.avg_cer:.1%} | {term_str} | {trig_str} | {row.avg_fragmentation_ratio:.2f} | '
            f'{row.avg_mid_utterance_cut_rate:.1%} | {cap_str} | {row.total_hallucination_count} | '
            f'{lat_str} | {who} |'
        )

    all_situations = sorted({sit for row in rows for sit in row.by_situation if sit != 'unspecified'})
    if all_situations:
        lines.extend([
            '',
            '### シチュエーション別内訳',
            '',
            '| System | Situation | Sessions | Avg CER | Term Recall | Mid-Cut |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ])
        for row in rows:
            sys_short = f'`{row.system.backend}` × `{row.system.segmenter}` ({row.system.device})'
            for sit, metrics in row.by_situation.items():
                term = metrics['avg_term_recall']
                term_s = '—' if term is None else f'{float(term):.1%}'
                lines.append(
                    f'| {sys_short} | `{sit}` | {metrics["sessions"]} | '
                    f'{float(metrics["avg_cer"]):.1%} | {term_s} | {float(metrics["avg_mid_utterance_cut_rate"]):.1%} |'
                )

    return '\n'.join(lines) + '\n'
