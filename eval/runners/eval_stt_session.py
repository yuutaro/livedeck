"""Headless CLI runner for 2-ch interview session STT evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

from cheetsheet.stt_eval import (
    compare_stt_reports,
    export_stt_conversation,
    format_stt_markdown,
    load_stt_report,
    run_stt_session_eval,
    save_stt_report,
)


def build_parser(repo_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio-dir', type=Path, required=True,
                        help='Directory containing timeline.json, interviewer.wav, and applicant.wav')
    parser.add_argument('--workspace', type=Path, help='Optional workspace directory (for glossary & session export)')
    parser.add_argument('--backend', choices=('kotoba', 'faster_whisper', 'openai_api'), default='kotoba')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    parser.add_argument('--model-dir', type=Path, default=repo_root / 'models' / 'kotoba-whisper-v2.0')
    parser.add_argument('--model', default='', help='Model ID for faster_whisper or openai_api')
    parser.add_argument('--base-url', default='', help='OpenAI-compatible API base URL')
    parser.add_argument('--api-key', default='')
    parser.add_argument('--vad', choices=('auto', 'silero', 'rms'), default='auto')
    parser.add_argument('--silence-ms', type=int, default=550)
    parser.add_argument('--interviewer-silence-ms', type=int, default=900)
    parser.add_argument('--cap-sec', type=float, default=12.0)
    parser.add_argument('--initial-prompt', default='')
    parser.add_argument('--python', type=Path, dest='python_exe', help='Python executable for stt_worker')
    parser.add_argument('--output', type=Path, help='Save STTEvalReport JSON to this path')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--compare', type=Path, help='Baseline STTEvalReport JSON for diff')
    parser.add_argument('--export-session', action='store_true',
                        help='Export STT output as <session_id>-stt under workspace/sessions/')
    return parser


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    args = build_parser(repo_root).parse_args(argv)
    report = run_stt_session_eval(
        args.audio_dir,
        repo_root=repo_root,
        workspace_dir=args.workspace,
        backend=args.backend,
        device=args.device,
        model_dir=args.model_dir,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        vad=args.vad,
        silence_ms=args.silence_ms,
        interviewer_silence_ms=args.interviewer_silence_ms,
        cap_sec=args.cap_sec,
        initial_prompt=args.initial_prompt,
        python_exe=args.python_exe,
        on_progress=lambda done, total, msg: print(f'[STT] {msg}', file=sys.stderr),
    )

    if not args.no_save:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        out = args.output or (
            repo_root / 'artifacts' / 'eval' / 'stt' / f'{stamp}-{report.session_id}-{report.backend}-{report.device}.json'
        )
        save_stt_report(report, out)
        print(f'Saved STT report: {out}', file=sys.stderr)

    print(format_stt_markdown(report))

    if args.compare:
        diff = compare_stt_reports(load_stt_report(args.compare), report)
        print('## Diff vs Baseline')
        for key, (bv, cv, dv) in diff.items():
            if bv is None or cv is None or dv is None:
                continue
            print(f'- `{key}`: {bv:.4f} -> {cv:.4f} ({dv:+.4f})')

    if args.export_session:
        ws = args.workspace or (repo_root / 'examples' / 'workspaces' / report.workspace_name)
        sid = export_stt_conversation(report, ws)
        print(f'Exported STT conversation session: {sid}', file=sys.stderr)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
