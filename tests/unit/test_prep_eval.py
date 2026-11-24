import json
from pathlib import Path
import subprocess
import sys

import pytest

from cheetsheet.prep_eval import (
    AuditReport,
    ExpectedSpan,
    PreparationCase,
    _snapshot_tree,
    audit_pi_jsonl,
    evaluate_workspace_output,
    stage_clean_workspace,
)
from cheetsheet.workspace import Workspace, WorkspaceConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "skills" / "ldc-prepare" / "scripts" / "ldc_records.py"


def run_script(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        input=input_text,
        capture_output=True,
        text=True,
    )


def test_skill_script_builds_workspace_compatible_records_and_rejects_missing_lines(tmp_path):
    ws = Workspace.create(tmp_path / "ws", WorkspaceConfig(name="新浜テスト", target_id="niihama"))
    (ws.documents / "メモ.md").write_text(
        "# メモタイトル\n\n冒頭の整理メモ。\n\n## 基本プロフィール\n経営学部4年。\n\n## 志望理由\n売場提案に関心がある。\n",
        encoding="utf-8",
    )
    (ws.documents / "ES.md").write_text("# ES\n## 志望理由\n売場提案に関心。\n", encoding="utf-8")

    # Missing line 3 (preamble) must fail
    bad_spec = {
        "files": [
            {
                "path": "メモ.md",
                "ignored_lines": [1],
                "spans": [
                    {"first_line": 5, "last_line": 6, "kind": "profile", "title": "基本プロフィール", "summary": "基本情報。"},
                    {"first_line": 8, "last_line": 9, "kind": "motivation", "title": "志望理由", "summary": "志望動機。"},
                ],
            },
            {"path": "ES.md", "ignored_lines": [1, 2, 3], "spans": []},
        ]
    }
    bad_res = run_script("build", str(ws.root), "--spec", "-", input_text=json.dumps(bad_spec))
    assert bad_res.returncode == 2
    assert "未処理の非空行" in bad_res.stderr
    assert not ws.record_path.exists()

    # Fixing ignored_lines=[1, 3] succeeds and passes Workspace.load_index() + editable_hash()
    bad_spec["files"][0]["ignored_lines"] = [1, 3]
    ok_res = run_script("build", str(ws.root), "--spec", "-", input_text=json.dumps(bad_spec))
    assert ok_res.returncode == 0, ok_res.stderr
    index = ws.load_index()
    assert len(index.sources) == 2
    loaded_records = ws.records().records
    for r in loaded_records:
        assert r.generated_hash == r.editable_hash()
    assert loaded_records[0].kind == "profile" and loaded_records[0].target_id == ""
    assert loaded_records[1].kind == "motivation" and loaded_records[1].target_id == "niihama"


def test_stage_clean_workspace_strips_meta_settings_and_existing_records(tmp_path):
    staged = tmp_path / "staged"
    stage_clean_workspace(REPO_ROOT / "examples" / "workspaces" / "niihama-beverage", staged)
    assert (staged / "workspace.json").is_file()
    assert (staged / "documents" / "ES.md").is_file()
    assert not (staged / "user-meta-setting.md").exists()
    assert not (staged / "company-meta-setting.md").exists()
    assert not (staged / "interviewer-meta-setting.md").exists()
    assert not (staged / "README.md").exists()
    assert not (staged / "records" / "index.json").exists()


def test_evaluate_workspace_output_scores_spans_dedup_and_tampering(tmp_path):
    ws = Workspace.create(tmp_path / "ws", WorkspaceConfig(name="テスト", target_id="t1"))
    (ws.documents / "本人.md").write_text("# タイトル\n## 紹介\n4年生です。\n## 経験\n品出しをした。\n", encoding="utf-8")
    (ws.documents / "ES.md").write_text("# ES\n品出しをした。\n", encoding="utf-8")
    before = _snapshot_tree(ws.root)

    case = PreparationCase(
        id="unit",
        prompt="変換して",
        deduplicated_paths=["ES.md"],
        expected_spans=[
            ExpectedSpan(path="本人.md", first_line=2, last_line=3, kind="profile", mode="fixed", label="紹介"),
            ExpectedSpan(path="本人.md", first_line=4, last_line=5, kind="experience", mode="searchable", label="経験"),
        ],
    )

    spec = {
        "files": [
            {
                "path": "本人.md",
                "ignored_lines": [1],
                "spans": [
                    {"first_line": 2, "last_line": 3, "kind": "profile", "title": "紹介", "summary": "学年情報。"},
                    {"first_line": 4, "last_line": 5, "kind": "experience", "title": "経験", "summary": "品出しの経験。"},
                ],
            },
            {"path": "ES.md", "ignored_lines": [1, 2], "spans": []},
        ]
    }
    assert run_script("build", str(ws.root), "--spec", "-", input_text=json.dumps(spec)).returncode == 0

    clean_audit = AuditReport(skill_read=True, isolation_ok=True, tool_calls=3, violations=())
    report = evaluate_workspace_output(ws, case, before_snapshot=before, audit=clean_audit)
    assert report["passed_gate"] is True
    assert report["metrics"]["exact_span"]["f1"] == pytest.approx(1.0)
    assert report["metrics"]["kind_accuracy"] == pytest.approx(1.0)

    # Extra junk file inside workspace fails originals_untouched gate
    (ws.root / "scratch.json").write_text("{}", encoding="utf-8")
    tampered = evaluate_workspace_output(ws, case, before_snapshot=before, audit=clean_audit)
    assert tampered["passed_gate"] is False
    assert tampered["gate"]["originals_untouched"] is False
    assert tampered["gate"]["extra_files"] == ["scratch.json"]


def test_audit_pi_jsonl_detects_repo_leakage(tmp_path):
    skill_dir = tmp_path / "skills" / "ldc-prepare"
    events = "\n".join([
        json.dumps({"type": "tool_execution_start", "toolName": "read", "args": {"path": str(skill_dir / "SKILL.md")}}),
        json.dumps({"type": "tool_execution_start", "toolName": "read", "args": {"path": str(REPO_ROOT / "user-meta-setting.md")}}),
    ])
    audit = audit_pi_jsonl(events, repo_root=REPO_ROOT, staged_skill_dir=skill_dir)
    assert audit.skill_read is True
    assert audit.isolation_ok is False
    assert len(audit.violations) >= 1
