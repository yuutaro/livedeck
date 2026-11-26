"""Headless CLI runner for 2-ch interview session STT evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

from cheetsheet.stt import DEFAULT_ASR_BACKEND, DEFAULT_SEGMENTER, list_asr_backends, list_segmenters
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
    parser.add_argument('--audio-dir', type=Path,
                        help='Directory containing timeline.json, interviewer.wav, and applicant.wav')
    parser.add_argument('--workspace', type=Path, help='Optional workspace directory (for glossary & session export)')
    parser.add_argument('--backend', default=DEFAULT_ASR_BACKEND, help=f'ASR backend ID (default: {DEFAULT_ASR_BACKEND})')
    parser.add_argument('--segmenter', default=DEFAULT_SEGMENTER, help=f'Segmenter strategy ID (default: {DEFAULT_SEGMENTER})')
    parser.add_argument('--list-backends', action='store_true', help='List registered ASR backends and exit')
    parser.add_argument('--list-segmenters', action='store_true', help='List registered segmenter strategies and exit')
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
    parser = build_parser(repo_root)
    args = parser.parse_args(argv)
    if args.list_backends or args.list_segmenters:
        if args.list_backends:
            for spec in list_asr_backends():
                print(f'{spec.id}\t{spec.label} — {spec.description}')
        if args.list_segmenters:
            for spec in list_segmenters():
                print(f'{spec.id}\t{spec.label} — {spec.description}')
        return 0
    if args.audio_dir is None:
        parser.error('--audio-dir is required unless --list-backends / --list-segmenters is passed')
    report = run_stt_session_eval(
        args.audio_dir,
        repo_root=repo_root,
        workspace_dir=args.workspace,
        backend=args.backend,
        segmenter=args.segmenter,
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
