#!/usr/bin/env python3
"""Self-contained YAML exporter for LiveDeck interview sessions (for external AI review).

Reads the 5-file entity JSONL layout under `<workspace>/sessions/<session_id>/`
and emits a clean, token-efficient YAML transcript grouped by topic, stripping
internal IDs, nanosecond timestamps, ASR uncertainty spans, and UI metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

SPEAKER_LABEL = {
    "i": "interviewer",
    "u": "applicant",
}

_YAML_RESERVED = frozenset({
    "null", "Null", "NULL", "~",
    "true", "True", "TRUE",
    "false", "False", "FALSE",
    "yes", "Yes", "YES",
    "no", "No", "NO",
    "on", "On", "ON",
    "off", "Off", "OFF",
})
_YAML_NUM_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_YAML_SPECIAL_START = ("-", "?", ":", ",", "[", "]", "{", "}", "#", "&", "*", "!", "|", ">", "'", '"', "%", "@", "`", " ")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text == "":
        return '""'
    needs_quote = (
        text in _YAML_RESERVED
        or bool(_YAML_NUM_RE.fullmatch(text))
        or text.startswith(_YAML_SPECIAL_START)
        or text.endswith(" ")
        or any(ch in text for ch in (": ", " #", "\t", "\r", '"', "'", "[", "]", "{", "}"))
        or text.endswith(":")
    )
    if needs_quote:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t")
        return f'"{escaped}"'
    return text


def _dump_yaml_lines(obj: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return [f"{pad}{{}}"]
        lines: list[str] = []
        for k, v in obj.items():
            key = _yaml_scalar(k)
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{pad}{key}: {{}}")
                else:
                    lines.append(f"{pad}{key}:")
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{key}: []")
                else:
                    lines.append(f"{pad}{key}:")
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            elif isinstance(v, str) and "\n" in v:
                lines.append(f"{pad}{key}: |-")
                for sub in v.splitlines():
                    lines.append(f"{pad}  {sub}" if sub else "")
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(v)}")
        return lines

    if isinstance(obj, list):
        if not obj:
            return [f"{pad}[]"]
        lines = []
        for item in obj:
            if isinstance(item, dict):
                if not item:
                    lines.append(f"{pad}- {{}}")
                    continue
                items = list(item.items())
                first_k, first_v = items[0]
                first_key = _yaml_scalar(first_k)
                if isinstance(first_v, (dict, list)) and first_v:
                    lines.append(f"{pad}- {first_key}:")
                    lines.extend(_dump_yaml_lines(first_v, indent + 4))
                elif isinstance(first_v, str) and "\n" in first_v:
                    lines.append(f"{pad}- {first_key}: |-")
                    for sub in first_v.splitlines():
                        lines.append(f"{pad}    {sub}" if sub else "")
                else:
                    lines.append(f"{pad}- {first_key}: {_yaml_scalar(first_v)}")
                for k, v in items[1:]:
                    key = _yaml_scalar(k)
                    if isinstance(v, dict):
                        if not v:
                            lines.append(f"{pad}  {key}: {{}}")
                        else:
                            lines.append(f"{pad}  {key}:")
                            lines.extend(_dump_yaml_lines(v, indent + 4))
                    elif isinstance(v, list):
                        if not v:
                            lines.append(f"{pad}  {key}: []")
                        else:
                            lines.append(f"{pad}  {key}:")
                            lines.extend(_dump_yaml_lines(v, indent + 4))
                    elif isinstance(v, str) and "\n" in v:
                        lines.append(f"{pad}  {key}: |-")
                        for sub in v.splitlines():
                            lines.append(f"{pad}    {sub}" if sub else "")
                    else:
                        lines.append(f"{pad}  {key}: {_yaml_scalar(v)}")
            elif isinstance(item, list):
                lines.append(f"{pad}-")
                lines.extend(_dump_yaml_lines(item, indent + 2))
            elif isinstance(item, str) and "\n" in item:
                lines.append(f"{pad}- |-")
                for sub in item.splitlines():
                    lines.append(f"{pad}  {sub}" if sub else "")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return lines

    return [f"{pad}{_yaml_scalar(obj)}"]


def dump_yaml(data: Any) -> str:
    return "\n".join(_dump_yaml_lines(data)) + "\n"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{lineno}: JSON パースに失敗しました ({exc})") from None
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _summarize_answer(text: str, *, full: bool = False, max_chars: int = 240) -> str:
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _MD_HEADING_RE.sub("", raw_line.strip())
        if not line or set(line) <= {"-", "=", "*"}:
            continue
        cleaned_lines.append(line)
    if not cleaned_lines:
        return ""
    if full:
        return "\n".join(cleaned_lines)
    joined = " / ".join(cleaned_lines)
    if len(joined) > max_chars:
        return joined[: max_chars - 1].rstrip() + "…"
    return joined


def _resolve_session_dir(target: Path, session_id: str | None) -> Path:
    resolved = target.expanduser().resolve()
    if (resolved / "session.json").is_file():
        return resolved

    sessions_dir = resolved / "sessions" if (resolved / "sessions").is_dir() else resolved
    if not sessions_dir.is_dir():
        raise ValueError(f"セッションディレクトリが見つかりません: {resolved}")

    if session_id:
        candidate = sessions_dir / session_id
        if not (candidate / "session.json").is_file():
            raise ValueError(f"指定されたセッションが見つかりません: {candidate}")
        return candidate

    candidates = [
        p for p in sorted(sessions_dir.iterdir(), reverse=True)
        if p.is_dir() and not p.is_symlink() and (p / "session.json").is_file()
    ]
    if not candidates:
        raise ValueError(f"利用可能なセッションがありません: {sessions_dir}")

    # Prefer latest non-example session (interview/practice), fallback to latest overall.
    for cand in candidates:
        try:
            meta = json.loads((cand / "session.json").read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if meta.get("kind") in ("interview", "practice"):
            return cand
    return candidates[0]


def list_sessions(ws_or_sessions: Path, *, kind_filter: str | None = None) -> list[dict[str, Any]]:
    resolved = ws_or_sessions.expanduser().resolve()
    sessions_dir = resolved / "sessions" if (resolved / "sessions").is_dir() else resolved
    if not sessions_dir.is_dir():
        raise ValueError(f"sessions ディレクトリが見つかりません: {resolved}")

    rows: list[dict[str, Any]] = []
    for p in sorted(sessions_dir.iterdir(), reverse=True):
        meta_path = p / "session.json"
        if not p.is_dir() or p.is_symlink() or not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        kind = str(meta.get("kind", "example"))
        if kind_filter and kind != kind_filter:
            continue
        rows.append({
            "session_id": p.name,
            "name": str(meta.get("name", p.name)),
            "kind": kind,
            "started_at": str(meta.get("started_at", "")),
            "unit_count": len(_read_jsonl(p / "speech_units.jsonl")),
            "topic_count": len(_read_jsonl(p / "topics.jsonl")),
            "answer_count": len(_read_jsonl(p / "answers.jsonl")),
        })
    return rows


def build_session_review_data(
    session_dir: Path,
    *,
    include_answers: bool = True,
    full_answers: bool = False,
    include_backchannels: bool = False,
) -> dict[str, Any]:
    meta_path = session_dir / "session.json"
    if not meta_path.is_file():
        raise ValueError(f"session.json が見つかりません: {session_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))

    units_raw = _read_jsonl(session_dir / "speech_units.jsonl")
    topics_raw = _read_jsonl(session_dir / "topics.jsonl")
    answers_raw = _read_jsonl(session_dir / "answers.jsonl")

    # Index answers by unit_id (keep the latest answer per unit_id)
    answers_by_unit: dict[str, dict[str, Any]] = {}
    for ans in answers_raw:
        uid = str(ans.get("unit_id", "")).strip()
        if uid:
            answers_by_unit[uid] = ans

    # Index speech units by unit_id while preserving chronological order
    units_by_id: dict[str, dict[str, Any]] = {}
    ordered_unit_ids: list[str] = []
    for u in units_raw:
        uid = str(u.get("unit_id", "")).strip()
        if not uid:
            continue
        if not include_backchannels and bool(u.get("backchannel", False)):
            continue
        text = str(u.get("text", "")).strip()
        if not text:
            continue
        units_by_id[uid] = u
        ordered_unit_ids.append(uid)

    def _format_unit(uid: str) -> dict[str, Any]:
        u = units_by_id[uid]
        raw_speaker = str(u.get("speaker", "i"))
        entry: dict[str, Any] = {
            "speaker": SPEAKER_LABEL.get(raw_speaker, raw_speaker),
            "text": str(u.get("text", "")).strip(),
        }
        if include_answers and uid in answers_by_unit:
            ans = answers_by_unit[uid]
            summary = _summarize_answer(str(ans.get("text", "")), full=full_answers)
            if summary:
                entry["answer"] = summary
        return entry

    topics_out: list[dict[str, Any]] = []
    assigned_ids: set[str] = set()

    if topics_raw:
        for topic in topics_raw:
            t_unit_ids = [
                str(uid) for uid in (topic.get("unit_ids") or [])
                if str(uid) in units_by_id and str(uid) not in assigned_ids
            ]
            assigned_ids.update(t_unit_ids)
            if not t_unit_ids and not (topic.get("spoken_points") or []):
                continue
            t_obj: dict[str, Any] = {
                "label": str(topic.get("label", "")).strip() or "無題の話題",
            }
            intents = [str(i).strip() for i in (topic.get("intents") or []) if str(i).strip()]
            if intents:
                t_obj["intents"] = intents
            spoken_points = [str(p).strip() for p in (topic.get("spoken_points") or []) if str(p).strip()]
            if spoken_points:
                t_obj["spoken_points"] = spoken_points
            t_obj["units"] = [_format_unit(uid) for uid in t_unit_ids]
            topics_out.append(t_obj)

        remaining_ids = [uid for uid in ordered_unit_ids if uid not in assigned_ids]
        if remaining_ids:
            topics_out.append({
                "label": "未分類",
                "units": [_format_unit(uid) for uid in remaining_ids],
            })
    elif ordered_unit_ids:
        topics_out.append({
            "label": "会話全体",
            "units": [_format_unit(uid) for uid in ordered_unit_ids],
        })

    return {
        "session": {
            "name": str(meta.get("name", session_dir.name)),
            "kind": str(meta.get("kind", "example")),
            "started_at": str(meta.get("started_at", "")),
        },
        "topics": topics_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List available sessions in a workspace.")
    p_list.add_argument("workspace", type=Path, nargs="?", default=Path("."))
    p_list.add_argument("--kind", choices=("interview", "practice", "example"), default=None)

    p_export = sub.add_parser("export", help="Export a session as clean review YAML.")
    p_export.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Workspace directory or specific session directory.",
    )
    p_export.add_argument("--session", default=None, help="Session ID (subdirectory name under sessions/).")
    p_export.add_argument("--no-answers", action="store_true", help="Omit AI-generated answer summaries.")
    p_export.add_argument("--full-answers", action="store_true", help="Include full cleaned answer text instead of concise summary.")
    p_export.add_argument("--include-backchannels", action="store_true", help="Include short backchannel utterances.")
    p_export.add_argument("--output", default="-", help="Output file path, or '-' for stdout (default).")

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        if args.command == "list":
            rows = list_sessions(args.workspace, kind_filter=args.kind)
            sys.stdout.write(dump_yaml({"sessions": rows}))
            return 0
        if args.command == "export":
            session_dir = _resolve_session_dir(args.target, args.session)
            data = build_session_review_data(
                session_dir,
                include_answers=not args.no_answers,
                full_answers=args.full_answers,
                include_backchannels=args.include_backchannels,
            )
            yaml_text = dump_yaml(data)
            if args.output == "-":
                sys.stdout.write(yaml_text)
            else:
                out_path = Path(args.output).expanduser().resolve()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(yaml_text, encoding="utf-8")
            return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
