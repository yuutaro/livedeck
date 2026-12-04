"""Unit tests for skills/livedeck-review/scripts/export_session_yaml.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "skills" / "livedeck-review" / "scripts" / "export_session_yaml.py"


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _seed_session(ws_root: Path, session_id: str, *, kind: str = "interview", with_topics: bool = True) -> Path:
    sdir = ws_root / "sessions" / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "session.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "一次面接テスト",
                "kind": kind,
                "started_at": "2026-12-02T19:30:00+09:00",
                "variant": "live_stt",
                "base_session_id": None,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        sdir / "raw_chunks.jsonl",
        [
            {
                "chunk_id": "t0001",
                "speaker": "i",
                "text": "志望動機を教えてください。",
                "start_ns": 1_000_000,
                "end_ns": 3_000_000,
                "backchannel": False,
                "uncertain_spans": [["志望", 0.42]],
            }
        ],
    )
    _write_jsonl(
        sdir / "speech_units.jsonl",
        [
            {
                "unit_id": "t0001",
                "speaker": "i",
                "text": "志望動機を教えてください。",
                "start_ns": 1_000_000,
                "end_ns": 3_000_000,
                "source_chunk_ids": ["t0001"],
                "backchannel": False,
                "refined": True,
            },
            {
                "unit_id": "t0002",
                "speaker": "u",
                "text": "はい。",
                "start_ns": 3_100_000,
                "end_ns": 3_500_000,
                "source_chunk_ids": ["t0002"],
                "backchannel": True,
                "refined": False,
            },
            {
                "unit_id": "t0003",
                "speaker": "u",
                "text": "売場改善の経験から御社の営業職に魅力を感じました。",
                "start_ns": 3_600_000,
                "end_ns": 9_000_000,
                "source_chunk_ids": ["t0003"],
                "backchannel": False,
                "refined": True,
            },
            {
                "unit_id": "t0004",
                "speaker": "i",
                "text": "本日はありがとうございました。",
                "start_ns": 10_000_000,
                "end_ns": 12_000_000,
                "source_chunk_ids": ["t0004"],
                "backchannel": False,
                "refined": False,
            },
        ],
    )
    if with_topics:
        _write_jsonl(
            sdir / "topics.jsonl",
            [
                {
                    "topic_id": "top01",
                    "label": "志望動機",
                    "status": "closed",
                    "unit_ids": ["t0001", "t0002", "t0003"],
                    "resolved_question": "なぜ当社を志望したのか？",
                    "intents": ["motivation"],
                    "spoken_points": ["スーパーの品出し経験から売場改善に関心"],
                }
            ],
        )
    else:
        (sdir / "topics.jsonl").write_text("", encoding="utf-8")

    _write_jsonl(
        sdir / "answers.jsonl",
        [
            {
                "answer_key": 1,
                "unit_id": "t0001",
                "question": "志望動機を教えてください。",
                "text": "## 結論\n売場改善の原体験と御社の地域密着営業が一致しています。",
                "format_id": "strategy_card",
                "intents": ["motivation"],
                "citations": [],
            }
        ],
    )
    return sdir


def test_list_and_export_session_yaml_strips_noise_and_nests_topics(tmp_path):
    _seed_session(tmp_path, "2026-12-01_10-00-00-practice", kind="practice")
    _seed_session(tmp_path, "2026-12-02_19-30-00-first", kind="interview")

    list_res = _run_script("list", str(tmp_path), "--kind", "interview")
    assert list_res.returncode == 0, list_res.stderr
    assert "2026-12-02_19-30-00-first" in list_res.stdout
    assert "2026-12-01_10-00-00-practice" not in list_res.stdout

    exp_res = _run_script("export", str(tmp_path), "--session", "2026-12-02_19-30-00-first")
    assert exp_res.returncode == 0, exp_res.stderr
    out = exp_res.stdout

    # Clean metadata & topic hierarchy
    assert "name: 一次面接テスト" in out
    assert "kind: interview" in out
    assert "label: 志望動機" in out
    assert "- motivation" in out
    assert "speaker: interviewer" in out
    assert "speaker: applicant" in out
    assert "answer: 結論 / 売場改善の原体験と御社の地域密着営業が一致しています。" in out
    # Trailing unassigned unit is preserved under 未分類
    assert "label: 未分類" in out
    assert "本日はありがとうございました。" in out
    # Backchannel excluded by default
    assert "text: はい。" not in out
    # System noise stripped
    for forbidden in ("start_ns", "end_ns", "uncertain_spans", "source_chunk_ids", "top01", "t0001", "format_id"):
        assert forbidden not in out


def test_export_without_topics_falls_back_and_supports_no_answers(tmp_path):
    sdir = _seed_session(tmp_path, "2026-12-02_20-00-00-flat", kind="practice", with_topics=False)

    exp_res = _run_script("export", str(sdir), "--no-answers", "--include-backchannels")
    assert exp_res.returncode == 0, exp_res.stderr
    out = exp_res.stdout
    assert "label: 会話全体" in out
    assert "text: はい。" in out
    assert "answer:" not in out


def test_export_supports_u_prefixed_unit_ids_and_source_spans(tmp_path):
    sdir = tmp_path / "sessions" / "2027-04-15_05-30-00-uformat"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "session.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "新フォーマット検証",
                "kind": "interview",
                "started_at": "2027-04-15T05:30:00Z",
                "variant": "live_stt",
                "base_session_id": None,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        sdir / "speech_units.jsonl",
        [
            {
                "unit_id": "u0004",
                "speaker": "i",
                "text": "なるほど、ありがとうございます。",
                "start_ns": 1_000_000,
                "end_ns": 2_000_000,
                "source_chunk_ids": ["t0001"],
                "source_spans": [{"chunk_id": "t0001", "start_char": 0, "end_char": 16}],
                "backchannel": False,
                "refined": True,
            },
            {
                "unit_id": "u0002",
                "speaker": "u",
                "text": "はい。",
                "start_ns": 2_100_000,
                "end_ns": 2_500_000,
                "source_chunk_ids": ["t0002"],
                "source_spans": [{"chunk_id": "t0002", "start_char": 0, "end_char": 3}],
                "backchannel": True,
                "refined": False,
            },
            {
                "unit_id": "u0005",
                "speaker": "i",
                "text": "志望動機を教えてください。",
                "start_ns": 2_600_000,
                "end_ns": 4_000_000,
                "source_chunk_ids": ["t0001"],
                "source_spans": [{"chunk_id": "t0001", "start_char": 16, "end_char": 29}],
                "backchannel": False,
                "refined": True,
            },
        ],
    )
    _write_jsonl(
        sdir / "topics.jsonl",
        [
            {
                "topic_id": "topic-001",
                "label": "志望動機",
                "status": "closed",
                "unit_ids": ["u0004", "u0002", "u0005"],
                "resolved_question": "志望動機を教えてください。",
                "intents": ["motivation"],
                "spoken_points": [],
            }
        ],
    )
    _write_jsonl(
        sdir / "answers.jsonl",
        [
            {
                "answer_key": 4_000_000,
                "unit_id": "u0005",
                "question": "志望動機を教えてください。",
                "text": "地域密着の営業スタイルに共感しました。",
                "format_id": "strategy_card",
                "intents": ["motivation"],
                "citations": [],
            }
        ],
    )

    exp_res = _run_script("export", str(sdir))
    assert exp_res.returncode == 0, exp_res.stderr
    out = exp_res.stdout
    assert "label: 志望動機" in out
    assert "text: なるほど、ありがとうございます。" in out
    assert "text: 志望動機を教えてください。" in out
    assert "answer: 地域密着の営業スタイルに共感しました。" in out
    assert "text: はい。" not in out
    for forbidden in ("source_spans", "start_char", "end_char", "u0004", "u0005", "t0001"):
        assert forbidden not in out
