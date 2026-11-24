"""Evaluate isolated `pi` + skill conversion from workspace `documents/` to `records/index.json`."""

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
from statistics import mean

from cheetsheet.prep_eval import PreparationCase, run_pi_preparation_case


def load_cases(dataset_dir: Path, selected: list[str] | None = None) -> list[tuple[Path, PreparationCase]]:
    cases_dir = dataset_dir / "cases"
    files = sorted(cases_dir.glob("*.json"))
    if not files:
        raise ValueError(f"評価ケースが見つかりません: {cases_dir}")
    loaded: list[tuple[Path, PreparationCase]] = []
    wanted = set(selected or ())
    for path in files:
        case = PreparationCase.model_validate_json(path.read_text(encoding="utf-8"))
        if not wanted or case.id in wanted:
            loaded.append((path.parent, case))
    if wanted and len(loaded) != len(wanted):
        found = {c.id for _, c in loaded}
        raise ValueError(f"指定されたケースが見つかりません: {sorted(wanted - found)}")
    return loaded


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=repo_root / "eval/datasets/preparation")
    parser.add_argument("--case", action="append", dest="cases", help="Case ID to run (repeatable; default: all).")
    parser.add_argument("--skill", type=Path, default=repo_root / "skills/ldc-prepare")
    parser.add_argument("--provider", default="openai-codex")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--thinking", default=None)
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--no-bwrap", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--write-back-workspace", action="store_true",
                        help="If a case passes all gates, write produced records/index.json back to source_workspace.")
    args = parser.parse_args()

    try:
        cases = load_cases(args.dataset, args.cases)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")

    reports = []
    for case_dir, case in cases:
        save_to = (repo_root / case.source_workspace / "records" / "index.json") if (
            args.write_back_workspace and case.source_workspace
        ) else None
        report = run_pi_preparation_case(
            case,
            case_dir=case_dir,
            repo_root=repo_root,
            skill_dir=args.skill.resolve(),
            provider=args.provider,
            model=args.model,
            thinking=args.thinking,
            pi_bin=args.pi_bin,
            timeout_s=args.timeout,
            use_bwrap=not args.no_bwrap,
            save_records_to=save_to,
        )
        reports.append(report)
        m = report["metrics"]
        g = report["gate"]
        ex = report["execution"]
        print(
            f"[{case.id}] gate={'PASS' if report['passed_gate'] else 'FAIL'} "
            f"(iso={g['isolation_ok']}, orig={g['originals_untouched']}, valid={g['workspace_valid']}, dedup={g['dedup_ok']}) | "
            f"exact_F1={m['exact_span']['f1']:.2%} body_F1={m['body_span']['f1']:.2%} "
            f"iou_F1={m['iou_span']['f1']:.2%} kind={m['kind_accuracy']:.2%} mode={m['mode_accuracy']:.2%} | "
            f"{ex['elapsed_s']}s ({report['counts']['tool_calls']} tool calls)"
        )
        if not report["passed_gate"]:
            print(f"  gate details: {json.dumps(g, ensure_ascii=False)}")
        for mm in report["diagnostics"]["mismatches"][:5]:
            print(f"  mismatch: {mm['path']} ({mm['label']}): expected={mm['expected']} got={mm['predicted']}")

    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "thinking": args.thinking,
        "skill": str(args.skill),
        "case_count": len(reports),
        "gate_pass_count": sum(r["passed_gate"] for r in reports),
        "macro_exact_f1": mean(r["metrics"]["exact_span"]["f1"] for r in reports),
        "macro_body_f1": mean(r["metrics"]["body_span"]["f1"] for r in reports),
        "macro_iou_f1": mean(r["metrics"]["iou_span"]["f1"] for r in reports),
        "macro_kind_accuracy": mean(r["metrics"]["kind_accuracy"] for r in reports),
        "macro_mode_accuracy": mean(r["metrics"]["mode_accuracy"] for r in reports),
        "cases": reports,
    }

    out_path = args.output or (
        repo_root / "artifacts" / "eval" / "preparation"
        / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{args.model.replace('/', '_')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {out_path}")
    return int(summary["gate_pass_count"] != summary["case_count"])


if __name__ == "__main__":
    raise SystemExit(main())
