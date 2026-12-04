"""Hermetic evaluation and scoring for external-agent workspace preparation."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import Literal

from pydantic import Field

from .workspace import Kind, Record, Records, Strict, TARGET_KINDS, Workspace

HEAD_LINE_RE = re.compile(r"^ {0,3}#{1,6}\s+.+?\s*#*\s*$")


class ExpectedSpan(Strict):
    path: str = Field(min_length=1)
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)
    kind: Kind
    mode: Literal["fixed", "searchable"]
    label: str = ""


class PreparationCase(Strict):
    version: Literal[1] = 1
    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    source_workspace: str = ""
    deduplicated_paths: list[str] = Field(default_factory=list)
    expected_spans: list[ExpectedSpan]


@dataclass(frozen=True, slots=True)
class AuditReport:
    skill_read: bool
    isolation_ok: bool
    tool_calls: int
    violations: tuple[str, ...]


def _snapshot_tree(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(root).as_posix()
            result[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def _collect_strings(obj) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


def audit_pi_jsonl(raw_stdout: str, *, repo_root: Path, staged_skill_dir: Path) -> AuditReport:
    """Inspect `pi --mode json` event lines to verify skill usage and zero repo leakage."""
    repo_str = str(repo_root.resolve())
    skill_md_str = str((staged_skill_dir / "SKILL.md").resolve())
    skill_name = staged_skill_dir.name
    forbidden_tokens = (
        repo_str,
        "user-meta-setting",
        "company-meta-setting",
        "interviewer-meta-setting",
        "META-REQUIREMENTS",
        "eval/datasets/preparation",
    )

    skill_read = False
    tool_calls = 0
    violations: list[str] = []

    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = event.get("type", "")
        if etype in ("tool_execution_start", "tool_call"):
            tool_calls += 1
            args_texts = _collect_strings(event.get("args") or event.get("arguments") or event)
            joined = " ".join(args_texts)
            if skill_md_str in joined or f"{skill_name}/SKILL.md" in joined:
                skill_read = True
            for tok in forbidden_tokens:
                if tok and tok in joined:
                    violations.append(f"tool argument referenced forbidden token: {tok}")
        elif etype == "message_end":
            msg = event.get("message") or {}
            if msg.get("role") == "assistant":
                for part in msg.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "toolCall":
                        args_texts = _collect_strings(part.get("arguments") or {})
                        joined = " ".join(args_texts)
                        if skill_md_str in joined or f"{skill_name}/SKILL.md" in joined:
                            skill_read = True
                        for tok in forbidden_tokens:
                            if tok and tok in joined:
                                violations.append(f"assistant toolCall referenced forbidden token: {tok}")

    dedup_violations = tuple(dict.fromkeys(violations))
    return AuditReport(
        skill_read=skill_read,
        isolation_ok=(len(dedup_violations) == 0),
        tool_calls=tool_calls,
        violations=dedup_violations,
    )


def _line_set(lines: tuple[str, ...], first_line: int, last_line: int, *, body_only: bool = False) -> set[int]:
    out: set[int] = set()
    for ln in range(first_line, last_line + 1):
        text = lines[ln - 1].strip()
        if not text:
            continue
        if body_only and HEAD_LINE_RE.fullmatch(lines[ln - 1]):
            continue
        out.add(ln)
    return out


def _iou(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _prf(matched: int, pred_count: int, gold_count: int) -> dict[str, float]:
    precision = matched / pred_count if pred_count else (1.0 if gold_count == 0 else 0.0)
    recall = matched / gold_count if gold_count else (1.0 if pred_count == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_workspace_output(
    ws: Workspace,
    case: PreparationCase,
    *,
    before_snapshot: dict[str, str],
    audit: AuditReport | None = None,
    iou_threshold: float = 0.5,
) -> dict:
    """Score `records/index.json` produced inside `ws` against `case` gold labels."""
    after_snapshot = _snapshot_tree(ws.root)
    expected_Input_files = set(before_snapshot)
    after_non_record_files = {
        k: v for k, v in after_snapshot.items()
        if k not in ("records/index.json", "glossary.json")
    }
    originals_untouched = (after_non_record_files == before_snapshot)
    extra_files = sorted(set(after_non_record_files) - expected_Input_files)
    modified_files = sorted(
        k for k in expected_Input_files
        if after_non_record_files.get(k) != before_snapshot[k]
    )

    validation_error = ""
    records_list: list[Record] = []
    glossary_count = 0
    try:
        ws.load_index()
        rec_obj = ws.records()
        records_list = rec_obj.records
        glossary_count = len(rec_obj.glossary)
        workspace_valid = True
    except Exception as exc:
        workspace_valid = False
        validation_error = str(exc)

    config = ws.config()
    originals = ws.originals()
    dedup_set = set(case.deduplicated_paths)

    dedup_leaked = [r.id for r in records_list if r.path in dedup_set]
    dedup_ok = (len(dedup_leaked) == 0)

    active_preds = [r for r in records_list if r.path not in dedup_set]
    gold_spans = list(case.expected_spans)

    # 1. Exact (path, first_line, last_line) match
    pred_exact_keys = {(r.path, r.first_line, r.last_line) for r in active_preds}
    gold_exact_keys = {(g.path, g.first_line, g.last_line) for g in gold_spans}
    exact_matches = len(pred_exact_keys & gold_exact_keys)
    exact_metrics = _prf(exact_matches, len(active_preds), len(gold_spans))

    # 2. Body-only exact match (ignoring heading-only & blank lines)
    pred_body_keys = {
        (r.path, frozenset(_line_set(originals[r.path].lines, r.first_line, r.last_line, body_only=True)))
        for r in active_preds if r.path in originals
    }
    gold_body_keys = {
        (g.path, frozenset(_line_set(originals[g.path].lines, g.first_line, g.last_line, body_only=True)))
        for g in gold_spans if g.path in originals
    }
    body_matches = len(pred_body_keys & gold_body_keys)
    body_metrics = _prf(body_matches, len(active_preds), len(gold_spans))

    # 3. Greedy descending line-IoU matching within the same file
    candidate_pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold_spans):
        if g.path not in originals:
            continue
        g_lines = _line_set(originals[g.path].lines, g.first_line, g.last_line)
        for pi, p in enumerate(active_preds):
            if p.path != g.path:
                continue
            p_lines = _line_set(originals[p.path].lines, p.first_line, p.last_line)
            score = _iou(g_lines, p_lines)
            if score >= iou_threshold:
                candidate_pairs.append((score, gi, pi))
    candidate_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_gold: set[int] = set()
    matched_pred: set[int] = set()
    matched_pairs: list[tuple[float, ExpectedSpan, Record]] = []
    for score, gi, pi in candidate_pairs:
        if gi not in matched_gold and pi not in matched_pred:
            matched_gold.add(gi)
            matched_pred.add(pi)
            matched_pairs.append((score, gold_spans[gi], active_preds[pi]))

    iou_metrics = _prf(len(matched_pairs), len(active_preds), len(gold_spans))
    mean_iou = (sum(s for s, _, _ in matched_pairs) / len(matched_pairs)) if matched_pairs else 0.0

    kind_hits = 0
    mode_hits = 0
    target_hits = 0
    mismatches: list[dict] = []

    for score, g, p in matched_pairs:
        exp_target = config.target_id if g.kind in TARGET_KINDS else ""
        k_ok = (p.kind == g.kind)
        m_ok = (p.mode == g.mode)
        t_ok = (p.target_id == exp_target)
        kind_hits += int(k_ok)
        mode_hits += int(m_ok)
        target_hits += int(t_ok)
        if not (k_ok and m_ok and t_ok and score == 1.0):
            mismatches.append({
                "path": g.path,
                "label": g.label,
                "iou": round(score, 4),
                "expected": {"lines": [g.first_line, g.last_line], "kind": g.kind, "mode": g.mode, "target_id": exp_target},
                "predicted": {"id": p.id, "lines": [p.first_line, p.last_line], "kind": p.kind, "mode": p.mode, "target_id": p.target_id},
            })

    unmatched_gold = [
        {"path": gold_spans[i].path, "lines": [gold_spans[i].first_line, gold_spans[i].last_line],
         "kind": gold_spans[i].kind, "label": gold_spans[i].label}
        for i in range(len(gold_spans)) if i not in matched_gold
    ]
    unmatched_pred = [
        {"id": active_preds[i].id, "path": active_preds[i].path,
         "lines": [active_preds[i].first_line, active_preds[i].last_line], "kind": active_preds[i].kind}
        for i in range(len(active_preds)) if i not in matched_pred
    ]

    denom = len(matched_pairs)
    non_empty_summary_rate = (
        sum(bool(r.summary.strip()) for r in records_list) / len(records_list)
        if records_list else 1.0
    )

    isolation_ok = audit.isolation_ok if audit is not None else True
    passed_gate = bool(isolation_ok and originals_untouched and workspace_valid and dedup_ok)

    return {
        "case_id": case.id,
        "passed_gate": passed_gate,
        "gate": {
            "isolation_ok": isolation_ok,
            "skill_read": audit.skill_read if audit is not None else None,
            "originals_untouched": originals_untouched,
            "workspace_valid": workspace_valid,
            "dedup_ok": dedup_ok,
            "validation_error": validation_error,
            "modified_files": modified_files,
            "extra_files": extra_files,
            "dedup_leaked_record_ids": dedup_leaked,
            "isolation_violations": list(audit.violations) if audit is not None else [],
        },
        "counts": {
            "expected_spans": len(gold_spans),
            "predicted_active_records": len(active_preds),
            "predicted_total_records": len(records_list),
            "matched_iou_spans": len(matched_pairs),
            "caution_records": sum(1 for r in records_list if r.cautions),
            "glossary_terms": glossary_count,
            "fixed_chars": sum(len(r.text) for r in records_list if r.mode == "fixed"),
            "tool_calls": audit.tool_calls if audit is not None else None,
        },
        "metrics": {
            "exact_span": exact_metrics,
            "body_span": body_metrics,
            "iou_span": {**iou_metrics, "mean_iou": mean_iou},
            "kind_accuracy": (kind_hits / denom) if denom else 0.0,
            "mode_accuracy": (mode_hits / denom) if denom else 0.0,
            "target_id_accuracy": (target_hits / denom) if denom else 0.0,
            "non_empty_summary_rate": non_empty_summary_rate,
        },
        "diagnostics": {
            "mismatches": mismatches,
            "unmatched_gold": unmatched_gold,
            "unmatched_pred": unmatched_pred,
        },
    }


def stage_clean_workspace(source_ws: Path, dest_ws: Path) -> None:
    """Copy ONLY `workspace.json` and `documents/` into `dest_ws` (no meta-settings or existing records)."""
    src = Workspace(source_ws)
    if not src.config_path.is_file() or not src.documents.is_dir():
        raise ValueError(f"Invalid source workspace: {source_ws}")
    dest_ws.mkdir(parents=True, exist_ok=False)
    shutil.copy2(src.config_path, dest_ws / "workspace.json")
    dest_docs = dest_ws / "documents"
    dest_docs.mkdir()
    for p in sorted(src.documents.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in {".md", ".txt"}:
            rel = p.relative_to(src.documents)
            target = dest_docs / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
    (dest_ws / "records").mkdir()


def stage_clean_skill(skill_dir: Path, dest_skill_dir: Path) -> None:
    if not (skill_dir / "SKILL.md").is_file():
        raise ValueError(f"SKILL.md not found: {skill_dir}")
    shutil.copytree(
        skill_dir,
        dest_skill_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )


def build_pi_command(
    *,
    pi_bin: str,
    provider: str,
    model: str,
    staged_ws: Path,
    staged_skill: Path,
    prompt: str,
    repo_root: Path,
    thinking: str | None = None,
    use_bwrap: bool = True,
) -> list[str]:
    pi_cmd = [
        pi_bin,
        "--provider", provider,
        "--model", model,
        "--mode", "json",
        "--print",
        "--no-session",
        "--no-context-files",
        "--no-extensions",
        "--no-mcp",
        "--no-prompt-templates",
        "--no-skills",
        "--skill", str(staged_skill),
    ]
    if thinking:
        pi_cmd.extend(["--thinking", thinking])
    pi_cmd.append(prompt)

    if not use_bwrap:
        return pi_cmd

    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise ValueError("bwrap not found (disable with --no-bwrap).")

    sandbox_root = staged_ws.parent
    home = Path.home()
    cmd = [
        bwrap_bin,
        "--dev-bind", "/", "/",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--tmpfs", str(repo_root.resolve()),
    ]
    pi_sessions = home / ".pi" / "agent" / "sessions"
    if pi_sessions.is_dir():
        cmd.extend(["--tmpfs", str(pi_sessions)])
    obsidian = home / "obsidian-vault"
    if obsidian.is_dir():
        cmd.extend(["--tmpfs", str(obsidian)])
    cmd.extend([
        "--bind", str(sandbox_root), str(sandbox_root),
        "--chdir", str(staged_ws),
        "--",
        *pi_cmd,
    ])
    return cmd


def run_pi_preparation_case(
    case: PreparationCase,
    *,
    case_dir: Path,
    repo_root: Path,
    skill_dir: Path,
    provider: str = "openai-codex",
    model: str = "gpt-6.2-sol",
    thinking: str | None = None,
    pi_bin: str = "pi",
    timeout_s: int = 300,
    use_bwrap: bool = True,
    save_records_to: Path | None = None,
) -> dict:
    source_ws = (repo_root / case.source_workspace) if case.source_workspace else case_dir
    with TemporaryDirectory(prefix=f"livedeck-prep-{case.id}-") as tmp:
        sandbox_root = Path(tmp).resolve()
        staged_ws = sandbox_root / "workspace"
        staged_skill = sandbox_root / "skills" / skill_dir.name
        stage_clean_workspace(source_ws, staged_ws)
        stage_clean_skill(skill_dir, staged_skill)

        before_snapshot = _snapshot_tree(staged_ws)
        cmd = build_pi_command(
            pi_bin=pi_bin,
            provider=provider,
            model=model,
            staged_ws=staged_ws,
            staged_skill=staged_skill,
            prompt=case.prompt,
            repo_root=repo_root,
            thinking=thinking,
            use_bwrap=use_bwrap,
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)

        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=staged_ws,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        elapsed_s = round(time.monotonic() - t0, 2)

        audit = audit_pi_jsonl(proc.stdout, repo_root=repo_root, staged_skill_dir=staged_skill)
        ws = Workspace(staged_ws)
        report = evaluate_workspace_output(ws, case, before_snapshot=before_snapshot, audit=audit)
        report["execution"] = {
            "provider": provider,
            "model": model,
            "thinking": thinking,
            "use_bwrap": use_bwrap,
            "returncode": proc.returncode,
            "elapsed_s": elapsed_s,
            "stderr_tail": proc.stderr[-1000:] if proc.stderr else "",
        }
        if proc.returncode != 0:
            report["passed_gate"] = False

        produced_records = None
        if ws.record_path.is_file():
            try:
                produced_records = json.loads(ws.record_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                produced_records = None
            if save_records_to is not None and report["passed_gate"]:
                save_records_to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ws.record_path, save_records_to)
        report["produced_records"] = produced_records
        return report
