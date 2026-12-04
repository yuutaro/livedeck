#!/usr/bin/env python3
"""Self-contained deterministic compiler and linter for LiveDeck workspace records."""

import argparse
from collections import Counter
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

KINDS = frozenset((
    "profile", "self_intro", "experience", "research", "es",
    "motivation", "company", "job", "values", "constraints", "knowledge",
    "reverse_question",
))
TARGET_KINDS = frozenset(("motivation", "company", "job"))
FIXED_KINDS = frozenset(("profile", "self_intro", "values", "constraints", "reverse_question"))
GLOSSARY_CATEGORIES = ("company", "person", "organization", "product", "place", "term", "other")
_GLOSSARY_CAT_RANK = {c: i for i, c in enumerate(GLOSSARY_CATEGORIES)}
ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")
HEAD_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
SUFFIXES = {".md", ".txt"}

_READING_RE = re.compile(
    r"([\u4e00-\u9fff々\u30a1-\u30fc]{1,8}(?:\s[\u4e00-\u9fff々]{1,6})?)"
    r"[（(]([\u3041-\u3096ー\s]{2,20})[）)]"
)
_DOUBLE_QUOTE_RE = re.compile(r"『([^』\n]{2,24})』")
_COMPANY_RE = re.compile(
    r"([\u4e00-\u9fff々\u30a1-\u30fa\u30fcA-Za-z0-9]{2,14}"
    r"(?:株式会社|有限会社|合同会社|ビバレッジ|ベンディングサービス|ホールディングス|コーポレーション))"
)
_ORG_RE = re.compile(
    r"([\u4e00-\u9fff々\u30a1-\u30fa\u30fc]{2,12}(?:国立大学|県立大学|市立大学|大学|学部|支社|営業所|駅前店))"
)
_PLACE_RE = re.compile(r"([\u4e00-\u9fff々]{2,6}(?:県|市|区))")
_ACRONYM_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[\u30a1-\u30fa\u30fc]{2,8}[A-Z]{2,5}|[A-Z]{2,8}(?:[0-9]{0,2})?)(?![A-Za-z0-9])"
)
_STOP_TERMS = frozenset({
    "OK", "NG", "ID", "URL", "HTTP", "HTTPS", "JSON", "HTML", "CSS", "PDF", "TXT",
    "A4", "A5", "B1", "B2", "B3", "B4", "QR", "PC", "HP", "UI", "UX", "AI", "IT",
    "LINE", "SNS", "CSV", "API", "WAV", "PCM", "STT", "TTS", "LLM", "LiveDeck",
    "全国", "国内", "県内", "地域", "市内", "本社", "支社", "営業所", "大学", "学部",
    "国立大学", "県立大学", "市立大学", "年制大学", "経営学部", "中央区",
})
_STRIP_LEAD_RE = re.compile(r"^(?:の|に|を|は|が|と|で|へ|や|から|まで|より|及び|および|または)+")


def extract_glossary_candidates(texts, max_items: int = 40) -> list[dict[str, str]]:
    counts: Counter[str] = Counter()
    best: dict[str, dict[str, str]] = {}

    def _rec(raw_term: str, cat: str, reading: str = "") -> None:
        t = unicodedata.normalize("NFKC", raw_term).strip()
        t = re.sub(r"\s+", " ", t)
        t = re.sub(r"[（(][\u3041-\u3096ー\s]+[）)]", "", t).strip()
        t = _STRIP_LEAD_RE.sub("", t).strip()
        if not t or len(t) < 2 or len(t) > 28 or t.upper() in _STOP_TERMS or t in _STOP_TERMS or t.isdigit():
            return
        if any(ch in t for ch in "。、！？?!\n"):
            return
        if " " in t and all("\u4e00" <= c <= "\u9fff" or c == " " for c in t):
            t = t.replace(" ", "")
        key = re.sub(r"\s+", "", t).casefold()
        counts[key] += 1
        r = re.sub(r"\s+", "", unicodedata.normalize("NFKC", reading)).strip()
        cur = best.get(key)
        if cur is None:
            best[key] = {"term": t, "reading": r, "category": cat}
        else:
            if not cur["reading"] and r:
                cur["reading"] = r
            if _GLOSSARY_CAT_RANK[cat] < _GLOSSARY_CAT_RANK[cur["category"]]:
                cur["category"] = cat

    for blob in texts:
        if not blob:
            continue
        for m in _READING_RE.finditer(blob):
            _rec(m.group(1), "person" if " " in m.group(1).strip() else "term", m.group(2))
        for m in _DOUBLE_QUOTE_RE.finditer(blob):
            rm = _READING_RE.search(m.group(1))
            _rec(m.group(1), "product", rm.group(2) if rm else "")
        for m in _COMPANY_RE.finditer(blob):
            _rec(m.group(1), "company")
        for m in _ORG_RE.finditer(blob):
            _rec(m.group(1), "place" if m.group(1).endswith("駅前店") else "organization")
        for m in _PLACE_RE.finditer(blob):
            if len(m.group(1)) >= 3:
                _rec(m.group(1), "place")
        for m in _ACRONYM_RE.finditer(blob):
            _rec(m.group(0), "term")

    ranked = sorted(
        best.items(),
        key=lambda kv: (_GLOSSARY_CAT_RANK[kv[1]["category"]], -counts[kv[0]], len(kv[1]["term"]), kv[1]["term"]),
    )
    return [entry for _, entry in ranked[:max_items]]


def read_config(ws_root: Path) -> dict:
    cfg_path = ws_root / "workspace.json"
    if not cfg_path.is_file():
        raise ValueError(f"workspace.json が見つかりません: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not str(data.get("name", "")).strip():
        raise ValueError("workspace.json の形式が不正です。")
    return {
        "version": 1,
        "name": str(data["name"]),
        "target_id": str(data.get("target_id", "")),
        "situation": str(data.get("situation", "")),
        "answer_policy": str(data.get("answer_policy", "")),
    }


def read_originals(ws_root: Path) -> dict:
    docs_dir = ws_root / "documents"
    if not docs_dir.is_dir() or docs_dir.is_symlink():
        raise ValueError(f"documents/ ディレクトリを確認してください: {docs_dir}")
    originals = {}
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in SUFFIXES or path.is_symlink() or not path.is_file():
            continue
        raw = path.read_bytes()
        rel = path.relative_to(docs_dir).as_posix()
        lines = tuple(raw.decode("utf-8-sig").splitlines())
        originals[rel] = {
            "path": rel,
            "lines": lines,
        }
    return originals


def headings_at(lines: tuple[str, ...], first_line: int) -> list[str]:
    stack: list[tuple[int, str]] = []
    for line in lines[:first_line]:
        m = HEAD_RE.fullmatch(line)
        if m:
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2)))
    return [title for _, title in stack]


def excerpt(lines: tuple[str, ...], first_line: int, last_line: int, path: str) -> str:
    if not (1 <= first_line <= last_line <= len(lines)):
        raise ValueError(f"行範囲が原本の範囲外です: {path}:{first_line}..{last_line} (全{len(lines)}行)")
    return "\n".join(lines[first_line - 1:last_line])


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            f.flush()
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def validate_records_payload(payload: dict, originals: dict, config: dict) -> list[str]:
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("records/index.json の version が不正です。")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("records が配列ではありません。")

    seen_ids: set[str] = set()
    warnings: list[str] = []
    fixed_chars = 0

    for r in records:
        rid = r.get("id", "")
        if not isinstance(rid, str) or not ID_RE.fullmatch(rid) or rid in seen_ids:
            raise ValueError(f"不正または重複したレコード ID です: {rid!r}")
        seen_ids.add(rid)
        kind = r.get("kind")
        if kind not in KINDS:
            raise ValueError(f"不正な kind です ({rid}): {kind!r}")
        mode = r.get("mode")
        if mode not in ("fixed", "searchable"):
            raise ValueError(f"不正な mode です ({rid}): {mode!r}")
        target = r.get("target_id", "")
        if kind in TARGET_KINDS:
            if not config["target_id"].strip() or target != config["target_id"]:
                raise ValueError(f"応募先固有の種別 ({kind}) には workspace.json と一致する target_id が必要です: {rid}")
        elif target != "":
            raise ValueError(f"応募先非依存の種別 ({kind}) の target_id は空文字列である必要があります: {rid}")

        path = r.get("path")
        doc = originals.get(path)
        if doc is None:
            raise ValueError(f"原本パスが見つかりません: {rid}")
        first_line, last_line = r.get("first_line"), r.get("last_line")
        if type(first_line) is not int or type(last_line) is not int:
            raise ValueError(f"行番号は整数である必要があります: {rid}")
        expected_text = excerpt(doc["lines"], first_line, last_line, path)
        if not expected_text.strip() or r.get("text") != expected_text:
            raise ValueError(f"text が原本抜粋と一致しないか空です: {rid}")
        if r.get("headings") != headings_at(doc["lines"], first_line):
            raise ValueError(f"headings が原本の見出し階層と一致しません: {rid}")
        if not isinstance(r.get("title"), str) or not r["title"].strip():
            raise ValueError(f"title が空です: {rid}")
        if not isinstance(r.get("summary"), str):
            raise ValueError(f"summary は文字列である必要があります: {rid}")
        cautions = r.get("cautions", [])
        if not isinstance(cautions, list) or not all(isinstance(c, str) for c in cautions):
            raise ValueError(f"cautions は文字列配列である必要があります: {rid}")

        char_len = len(expected_text)
        if char_len > 1200:
            warnings.append(f"長大レコード警告 ({rid}, {char_len}字): 複数の話題が混在していないか確認してください。")
        if mode == "fixed":
            fixed_chars += char_len

    glossary = payload.get("glossary", [])
    if not isinstance(glossary, list):
        raise ValueError("glossary は配列である必要があります。")
    for entry in glossary:
        if not isinstance(entry, dict) or not str(entry.get("term", "")).strip():
            raise ValueError(f"glossary 要素に term が必要です: {entry!r}")
        cat = entry.get("category", "term")
        if cat not in GLOSSARY_CATEGORIES:
            raise ValueError(f"不正な glossary category です: {cat!r}")

    if fixed_chars > 3500:
        warnings.append(f"固定注入(fixed)の合計文字数が多めです ({fixed_chars}字): 骨格レコードのみ fixed に絞ることを推奨します。")
    return warnings


def cmd_inspect(ws_root: Path) -> int:
    config = read_config(ws_root)
    originals = read_originals(ws_root)
    rec_path = ws_root / "records" / "index.json"
    existing_info = {"exists": False}
    if rec_path.is_file():
        try:
            prev = json.loads(rec_path.read_text(encoding="utf-8"))
            protected_paths = sorted({
                r["path"] for r in prev.get("records", [])
                if r.get("locked") and r.get("path")
            })
            prev_paths = {r.get("path", "") for r in prev.get("records", []) if r.get("path")}
            removed_paths = sorted(prev_paths - set(originals))
            existing_info = {
                "exists": True,
                "record_count": len(prev.get("records", [])),
                "protected_paths": protected_paths,
                "removed_paths": removed_paths,
            }
        except Exception as exc:
            existing_info = {"exists": True, "error": str(exc)}

    docs_out = []
    for path, doc in originals.items():
        headings = []
        numbered = []
        for idx, line in enumerate(doc["lines"], 1):
            m = HEAD_RE.fullmatch(line)
            if m:
                headings.append({"line": idx, "level": len(m.group(1)), "title": m.group(2)})
            numbered.append(f"{idx}: {line}")
        docs_out.append({
            "path": path,
            "line_count": len(doc["lines"]),
            "char_count": sum(len(line) for line in doc["lines"]),
            "headings": headings,
            "numbered_lines": numbered,
        })

    candidates = extract_glossary_candidates(
        [config["name"], config["situation"]] + ["\n".join(d["lines"]) for d in originals.values()]
    )
    cues_dir = ws_root / "cues"
    cue_files = sorted(p.name for p in cues_dir.glob("*.md") if p.is_file() and not p.is_symlink()) if cues_dir.is_dir() else []
    print(json.dumps({
        "config": config,
        "existing_records": existing_info,
        "glossary_file_exists": (ws_root / "glossary.json").is_file(),
        "cue_files": cue_files,
        "glossary_candidates": candidates,
        "documents": docs_out,
    }, ensure_ascii=False, indent=2))
    return 0


def materialize_file(row: dict, doc: dict, config: dict, used_ids: set[str]) -> list[dict]:
    path = doc["path"]
    lines = doc["lines"]
    ignored_raw = row.get("ignored_lines", [])
    spans_raw = row.get("spans", [])
    if not isinstance(ignored_raw, list) or not isinstance(spans_raw, list):
        raise ValueError(f"{path}: ignored_lines と spans は配列にしてください。")

    ignored: set[int] = set()
    for n in ignored_raw:
        if type(n) is not int or not (1 <= n <= len(lines)):
            raise ValueError(f"{path}: ignored_lines の行番号 {n!r} が範囲外です (1..{len(lines)})。")
        ignored.add(n)

    covered: set[int] = set()
    built: list[dict] = []

    for span in spans_raw:
        if not isinstance(span, dict):
            raise ValueError(f"{path}: span 要素がオブジェクトではありません。")
        first_line = span.get("first_line")
        last_line = span.get("last_line")
        kind = span.get("kind")
        title = str(span.get("title", "")).strip()
        summary = str(span.get("summary", "")).strip()
        raw_cautions = span.get("cautions", [])
        if not isinstance(raw_cautions, list):
            raise ValueError(f"{path}:{first_line}..{last_line}: cautions は文字列配列にしてください。")
        cautions = list(dict.fromkeys(str(c).strip() for c in raw_cautions if str(c).strip()))
        if type(first_line) is not int or type(last_line) is not int:
            raise ValueError(f"{path}: first_line / last_line は整数にしてください。")
        if kind not in KINDS:
            raise ValueError(f"{path}:{first_line}..{last_line}: 不正な kind {kind!r} (許可: {sorted(KINDS)})")
        mode = span.get("mode") or ("fixed" if kind in FIXED_KINDS else "searchable")
        if mode not in ("fixed", "searchable"):
            raise ValueError(f"{path}:{first_line}..{last_line}: 不正な mode {mode!r}")

        text = excerpt(lines, first_line, last_line, path)
        span_lines = set(range(first_line, last_line + 1))
        overlap = sorted(span_lines & (covered | ignored))
        if not text.strip() or not title or overlap:
            raise ValueError(
                f"{path}:{first_line}..{last_line}: 空のスパン、title 空欄、または他スパン/ignored_lines との重複があります (重複行: {overlap[:10]})。"
            )
        covered.update(span_lines)

        target = config["target_id"] if kind in TARGET_KINDS else ""
        if kind in TARGET_KINDS and not target.strip():
            raise ValueError(f"{path}:{first_line}..{last_line}: {kind} には workspace.json の target_id 設定が必要です。")

        raw_id = span.get("id")
        if raw_id is None or str(raw_id).strip() == "":
            seed = f"{path}:{first_line}:{last_line}".encode("utf-8")
            rec_id = "r-" + hashlib.sha256(seed).hexdigest()[:20]
        else:
            rec_id = str(raw_id).strip()
            if not ID_RE.fullmatch(rec_id):
                raise ValueError(f"{path}:{first_line}..{last_line}: 不正な ID 形式です: {rec_id!r}")
        if rec_id in used_ids:
            raise ValueError(f"{path}:{first_line}..{last_line}: レコード ID が重複しています: {rec_id}")
        used_ids.add(rec_id)

        rec = {
            "id": rec_id,
            "kind": kind,
            "target_id": target,
            "title": title,
            "summary": summary,
            "cautions": cautions,
            "mode": mode,
            "path": path,
            "first_line": first_line,
            "last_line": last_line,
            "headings": headings_at(lines, first_line),
            "text": text,
            "locked": bool(span.get("locked", False)),
        }
        built.append(rec)

    missing = [i for i, line in enumerate(lines, 1) if line.strip() and i not in (covered | ignored)]
    if missing:
        raise ValueError(
            f"{path}: 未処理の非空行があります (spans または ignored_lines に入れてください): {missing[:25]}"
        )
    return built


def cmd_build(ws_root: Path, spec_arg: str, keep_unchanged: bool, overwrite_glossary: bool = False) -> int:
    config = read_config(ws_root)
    originals = read_originals(ws_root)
    rec_path = ws_root / "records" / "index.json"
    previous_bytes = rec_path.read_bytes() if rec_path.is_file() else None
    previous = json.loads(previous_bytes.decode("utf-8")) if previous_bytes is not None else None

    raw_spec = sys.stdin.read() if spec_arg == "-" else Path(spec_arg).read_text(encoding="utf-8")
    spec = json.loads(raw_spec)
    files_list = spec.get("files") if isinstance(spec, dict) else None
    if not isinstance(files_list, list):
        raise ValueError('spec JSON には {"files": [...]} の配列が必要です。')

    by_path: dict[str, dict] = {}
    for row in files_list:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("files 内の各要素には文字列の path が必要です。")
        p = row["path"]
        if p in by_path:
            raise ValueError(f"spec 内で path が重複しています: {p}")
        if p not in originals:
            raise ValueError(f"documents/ に存在しない path が指定されました: {p}")
        by_path[p] = row

    kept_by_path: dict[str, list[dict]] = {}
    if previous is not None and keep_unchanged:
        for path, doc in originals.items():
            if path in by_path:
                continue
            prev_recs = [r for r in previous.get("records", []) if r.get("path") == path]
            if not prev_recs:
                raise ValueError(f"変更された原本 {path} が spec に含まれていません。")
            for r in prev_recs:
                if excerpt(doc["lines"], r["first_line"], r["last_line"], path) != r.get("text"):
                    raise ValueError(f"変更された原本 {path} が spec に含まれていません。")
            kept_by_path[path] = prev_recs

    missing_files = [p for p in originals if p not in by_path and p not in kept_by_path]
    if missing_files:
        raise ValueError(f"spec に以下の原本ファイルが含まれていません: {missing_files}")

    used_ids: set[str] = {r["id"] for recs in kept_by_path.values() for r in recs}
    all_records: list[dict] = []
    for path in originals:
        if path in kept_by_path:
            all_records.extend(kept_by_path[path])
        else:
            all_records.extend(materialize_file(by_path[path], originals[path], config, used_ids))

    all_records.sort(key=lambda r: (r["path"], r["first_line"], r["id"]))
    raw_glossary = spec.get("glossary")
    if isinstance(raw_glossary, list) and raw_glossary:
        glossary_out = []
        seen_terms: set[str] = set()
        for entry in raw_glossary:
            if not isinstance(entry, dict):
                continue
            term = str(entry.get("term", "")).strip()
            if not term:
                continue
            key = re.sub(r"\s+", "", unicodedata.normalize("NFKC", term)).casefold()
            if key in seen_terms:
                continue
            seen_terms.add(key)
            cat = str(entry.get("category", "term")).strip() or "term"
            if cat not in GLOSSARY_CATEGORIES:
                cat = "term"
            glossary_out.append({
                "term": term,
                "reading": str(entry.get("reading", "")).strip(),
                "category": cat,
            })
    elif previous is not None and keep_unchanged and isinstance(previous.get("glossary"), list) and previous["glossary"]:
        glossary_out = previous["glossary"]
    else:
        glossary_out = extract_glossary_candidates(
            [config["name"], config["situation"]] + ["\n".join(d["lines"]) for d in originals.values()]
        )
    payload = {
        "version": 1,
        "records": all_records,
        "glossary": glossary_out,
    }
    warnings = validate_records_payload(payload, originals, config)

    if read_config(ws_root) != config or read_originals(ws_root) != originals:
        raise ValueError("ビルド中に原本または設定が変更されました。再実行してください。")
    current_bytes = rec_path.read_bytes() if rec_path.is_file() else None
    if current_bytes != previous_bytes:
        raise ValueError("ビルド中に records/index.json が変更されました。再実行してください。")

    atomic_write_json(rec_path, payload)

    glossary_path = ws_root / "glossary.json"
    if glossary_path.is_symlink():
        raise ValueError(f"glossary.json にシンボリックリンクは使用できません: {glossary_path}")
    if overwrite_glossary or not glossary_path.exists():
        atomic_write_json(glossary_path, {"version": 1, "entries": glossary_out})
        glossary_status = "written"
    else:
        glossary_status = "preserved"

    report = _summary_report(payload, originals, warnings)
    report["glossary_file"] = glossary_status
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _summary_report(payload: dict, originals: dict, warnings: list[str]) -> dict:
    records = payload["records"]
    by_kind: dict[str, dict[str, int]] = {}
    covered_paths = {r["path"] for r in records}
    for r in records:
        entry = by_kind.setdefault(r["kind"], {"count": 0, "chars": 0})
        entry["count"] += 1
        entry["chars"] += len(r["text"])
    fixed_records = [r for r in records if r["mode"] == "fixed"]
    searchable_records = [r for r in records if r["mode"] == "searchable"]
    return {
        "status": "ok",
        "document_count": len(originals),
        "record_count": len(records),
        "caution_record_count": sum(1 for r in records if r.get("cautions")),
        "glossary_count": len(payload.get("glossary") or ()),
        "deduplicated_or_empty_documents": sorted(set(originals) - covered_paths),
        "fixed": {"count": len(fixed_records), "chars": sum(len(r["text"]) for r in fixed_records)},
        "searchable": {"count": len(searchable_records), "chars": sum(len(r["text"]) for r in searchable_records)},
        "by_kind": by_kind,
        "warnings": warnings,
    }


def cmd_lint(ws_root: Path) -> int:
    config = read_config(ws_root)
    originals = read_originals(ws_root)
    rec_path = ws_root / "records" / "index.json"
    if not rec_path.is_file():
        raise ValueError(f"records/index.json がまだ作成されていません: {rec_path}")
    payload = json.loads(rec_path.read_text(encoding="utf-8"))
    warnings = validate_records_payload(payload, originals, config)
    print(json.dumps(_summary_report(payload, originals, warnings), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect workspace config, line numbers, and headings.")
    p_inspect.add_argument("workspace", type=Path, nargs="?", default=Path("."))

    p_build = sub.add_parser("build", help="Materialize and validate records/index.json and glossary.json from a span spec.")
    p_build.add_argument("workspace", type=Path, nargs="?", default=Path("."))
    p_build.add_argument("--spec", required=True, help="Path to JSON spec file, or '-' to read from stdin.")
    p_build.add_argument("--keep-unchanged", action="store_true", help="Keep existing records for unchanged omitted files.")
    p_build.add_argument(
        "--overwrite-glossary",
        action="store_true",
        help="Overwrite existing standalone glossary.json (default preserves hand-edited glossary.json).",
    )

    p_lint = sub.add_parser("lint", help="Validate existing records/index.json against originals.")
    p_lint.add_argument("workspace", type=Path, nargs="?", default=Path("."))

    args = parser.parse_args(argv)
    ws_root = args.workspace.expanduser().resolve()
    try:
        if args.command == "inspect":
            return cmd_inspect(ws_root)
        if args.command == "build":
            return cmd_build(ws_root, args.spec, args.keep_unchanged, args.overwrite_glossary)
        if args.command == "lint":
            return cmd_lint(ws_root)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
