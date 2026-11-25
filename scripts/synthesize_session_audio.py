"""Synthesize realistic two-speaker interview audio from a saved conversation.jsonl using Gemini TTS.

Outputs (under artifacts/audio/<workspace>/<session_id>/ by default, gitignored):
- clips/<turn_id>_<speaker>.wav  : per-utterance cached 24kHz 16-bit mono WAV
- mixed.wav                      : full interview mix for human listening check
- interviewer.wav / applicant.wav: time-aligned separate speaker tracks (for 2-ch live STT testing)
- timeline.json                  : exact start_ns / end_ns / duration_ms per turn
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import re
import sys
import wave

import httpx

from cheetsheet.conversations import ConversationStore
from cheetsheet.dialogue import is_backchannel


DEFAULT_MODEL = 'gemini-2.5-flash-preview-tts'
DEFAULT_INTERVIEWER_VOICE = 'Charon'  # calm, natural male voice (Kusunoki)
DEFAULT_APPLICANT_VOICE = 'Aoede'     # natural, clear female voice (Haruka)
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # 16-bit PCM

_SPEAKER_PROMPTS = {
    'i': (
        '次のセリフを、日本の新卒採用オンライン一次面接の面接官（30代前半男性・温厚で親しみやすい人事担当）として、'
        '自然な会話調の日本語でそのまま読み上げてください。\n\n'
    ),
    'u': (
        '次のセリフを、日本の新卒採用オンライン一次面接を受けている大学4年生の女性応募者として、'
        '誠実で落ち着いた自然な会話調の日本語でそのまま読み上げてください。\n\n'
    ),
}


def load_pronunciation_map(workspace_dir: Path, custom_path: Path | None = None) -> dict[str, str]:
    path = custom_path or (workspace_dir / 'tts_pronunciation.json')
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text(encoding='utf-8'))
    mapping = doc.get('replacements') if isinstance(doc, dict) else None
    if not isinstance(mapping, dict):
        return {}
    return {str(k): str(v) for k, v in mapping.items() if str(k)}


def apply_pronunciation_map(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    out = text
    # Longest-key-first prevents partial replacements (e.g. "PB商品" before "PB").
    for src in sorted(mapping.keys(), key=len, reverse=True):
        out = out.replace(src, mapping[src])
    return out


def load_google_api_key(repo_root: Path) -> str:
    if key := os.getenv('GOOGLE_API_KEY', '').strip():
        return key
    env_path = repo_root / '.env'
    if env_path.is_file():
        for raw in env_path.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('GOOGLE_API_KEY='):
                val = line.split('=', 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError('GOOGLE_API_KEY が環境変数または .env に見つかりません。')


def _parse_rate(mime_type: str) -> int:
    m = re.search(r'rate=(\d+)', mime_type or '')
    return int(m.group(1)) if m else SAMPLE_RATE


def _write_wav(path: Path, pcm: bytes, rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def _read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), 'rb') as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != SAMPLE_WIDTH:
            raise ValueError(f'想定外の WAV 形式です: {path}')
        return wf.readframes(wf.getnframes()), wf.getframerate()


async def synthesize_utterance(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    model: str,
    speaker: str,
    text: str,
    voice_name: str,
    max_retries: int = 5,
) -> tuple[bytes, int]:
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    prompt = _SPEAKER_PROMPTS.get(speaker, '') + text
    payload = {
        'contents': [{'parts': [{'text': prompt}]}],
        'generationConfig': {
            'responseModalities': ['AUDIO'],
            'speechConfig': {
                'voiceConfig': {
                    'prebuiltVoiceConfig': {
                        'voiceName': voice_name,
                    }
                }
            },
        },
    }
    backoff = 2.0
    last_err = ''
    for attempt in range(1, max_retries + 1):
        try:
            resp = await client.post(url, params={'key': api_key}, json=payload, timeout=90.0)
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
                for part in parts:
                    inline = part.get('inlineData')
                    if inline and inline.get('data'):
                        pcm = base64.b64decode(inline['data'])
                        rate = _parse_rate(inline.get('mimeType', ''))
                        if pcm:
                            return pcm, rate
                last_err = f'empty audio payload (attempt {attempt})'
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_err = f'HTTP {resp.status_code}: {resp.text[:200]}'
            else:
                raise RuntimeError(f'Gemini TTS error HTTP {resp.status_code}: {resp.text[:300]}')
        except httpx.HTTPError as exc:
            last_err = str(exc)
        if attempt < max_retries:
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.8, 20.0)
    raise RuntimeError(f'Gemini TTS failed after {max_retries} attempts: {last_err}')


def _gap_seconds(prev_speaker: str | None, cur_speaker: str, cur_text: str) -> float:
    if prev_speaker is None:
        return 0.4
    if is_backchannel(cur_text):
        return 0.18
    if prev_speaker == cur_speaker:
        return 0.45
    return 0.55


def _silence_pcm(seconds: float, rate: int) -> bytes:
    frames = max(0, int(round(seconds * rate)))
    return b'\x00' * (frames * SAMPLE_WIDTH)


async def run_synthesis(
    *,
    workspace_dir: Path,
    session_id: str,
    out_dir: Path,
    api_key: str,
    model: str,
    interviewer_voice: str,
    applicant_voice: str,
    concurrency: int,
    limit: int | None,
    force: bool,
    only_ids: set[str] | None = None,
    pronunciation_map: dict[str, str] | None = None,
) -> Path:
    conv = ConversationStore(workspace_dir).load(session_id)
    turns = conv.turns[:limit] if limit else conv.turns
    clips_dir = out_dir / 'clips'
    clips_dir.mkdir(parents=True, exist_ok=True)
    pmap = pronunciation_map or {}

    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(turns)
    done = 0

    async with httpx.AsyncClient() as client:
        async def _worker(turn):
            nonlocal done
            clip_path = clips_dir / f'{turn.id}_{turn.speaker}.wav'
            should_retake = force or (only_ids is not None and turn.id in only_ids)
            if clip_path.is_file() and not should_retake:
                done += 1
                print(f'[{done}/{total}] CACHED {clip_path.name}', file=sys.stderr)
                return clip_path
            if only_ids is not None and turn.id not in only_ids and not clip_path.is_file():
                # Missing clip still needs synthesis so full track assembly succeeds.
                pass
            voice = interviewer_voice if turn.speaker == 'i' else applicant_voice
            tts_text = apply_pronunciation_map(turn.text, pmap)
            async with sem:
                pcm, rate = await synthesize_utterance(
                    client,
                    api_key=api_key,
                    model=model,
                    speaker=turn.speaker,
                    text=tts_text,
                    voice_name=voice,
                )
            _write_wav(clip_path, pcm, rate)
            done += 1
            dur_s = len(pcm) / (SAMPLE_WIDTH * rate)
            tag = 'RETAKE' if should_retake else 'OK'
            print(f'[{done}/{total}] {tag} {clip_path.name} ({dur_s:.2f}s)', file=sys.stderr)
            return clip_path

        await asyncio.gather(*(_worker(t) for t in turns))

    # Assemble full mixed track + separate speaker tracks + exact timeline metadata.
    mixed_chunks: list[bytes] = []
    i_chunks: list[bytes] = []
    u_chunks: list[bytes] = []
    timeline_rows: list[dict] = []
    cursor_frames = 0
    rate = SAMPLE_RATE
    prev_speaker: str | None = None

    for turn in turns:
        clip_path = clips_dir / f'{turn.id}_{turn.speaker}.wav'
        pcm, clip_rate = _read_wav_pcm(clip_path)
        rate = clip_rate
        gap_s = _gap_seconds(prev_speaker, turn.speaker, turn.text)
        gap_pcm = _silence_pcm(gap_s, rate)
        mixed_chunks.append(gap_pcm)
        i_chunks.append(gap_pcm)
        u_chunks.append(gap_pcm)
        cursor_frames += len(gap_pcm) // SAMPLE_WIDTH

        n_frames = len(pcm) // SAMPLE_WIDTH
        start_ns = int(cursor_frames * 1_000_000_000 / rate)
        end_ns = int((cursor_frames + n_frames) * 1_000_000_000 / rate)
        zeros = b'\x00' * len(pcm)
        mixed_chunks.append(pcm)
        if turn.speaker == 'i':
            i_chunks.append(pcm)
            u_chunks.append(zeros)
        else:
            i_chunks.append(zeros)
            u_chunks.append(pcm)

        timeline_rows.append({
            'id': turn.id,
            'speaker': turn.speaker,
            'text': turn.text,
            'backchannel': is_backchannel(turn.text),
            'start_ns': start_ns,
            'end_ns': end_ns,
            'duration_ms': round((end_ns - start_ns) / 1_000_000),
            'clip': f'clips/{clip_path.name}',
        })
        cursor_frames += n_frames
        prev_speaker = turn.speaker

    tail = _silence_pcm(0.6, rate)
    for buf in (mixed_chunks, i_chunks, u_chunks):
        buf.append(tail)

    _write_wav(out_dir / 'mixed.wav', b''.join(mixed_chunks), rate)
    _write_wav(out_dir / 'interviewer.wav', b''.join(i_chunks), rate)
    _write_wav(out_dir / 'applicant.wav', b''.join(u_chunks), rate)

    total_sec = (cursor_frames / rate) + 0.6
    timeline_path = out_dir / 'timeline.json'
    timeline_path.write_text(
        json.dumps(
            {
                'version': 1,
                'workspace': workspace_dir.name,
                'session_id': session_id,
                'model': model,
                'voices': {'i': interviewer_voice, 'u': applicant_voice},
                'sample_rate': rate,
                'total_duration_sec': round(total_sec, 2),
                'turns': timeline_rows,
            },
            ensure_ascii=False,
            indent=2,
        ) + '\n',
        encoding='utf-8',
    )
    print(
        f'Done: {out_dir / "mixed.wav"} ({total_sec / 60:.1f} min, {len(turns)} turns)',
        file=sys.stderr,
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=repo_root / 'examples/workspaces/niihama-beverage')
    parser.add_argument('--session', default='2027-04-15_05-30-00-main1-live')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--interviewer-voice', default=DEFAULT_INTERVIEWER_VOICE)
    parser.add_argument('--applicant-voice', default=DEFAULT_APPLICANT_VOICE)
    parser.add_argument('--concurrency', type=int, default=3)
    parser.add_argument('--limit', type=int, help='Synthesize only the first N turns (smoke test)')
    parser.add_argument('--force', action='store_true', help='Re-synthesize even if cached clip exists')
    parser.add_argument('--only', nargs='+', metavar='TURN_ID',
                        help='Re-synthesize only the specified turn IDs (e.g. t0001 t0054) and re-assemble full tracks')
    parser.add_argument('--pronunciation', type=Path,
                        help='Optional pronunciation map JSON (default: <workspace>/tts_pronunciation.json if present)')
    args = parser.parse_args(argv)

    api_key = load_google_api_key(repo_root)
    out_dir = args.out_dir or (repo_root / 'artifacts' / 'audio' / args.workspace.name / args.session)
    pmap = load_pronunciation_map(args.workspace, args.pronunciation)
    asyncio.run(run_synthesis(
        workspace_dir=args.workspace,
        session_id=args.session,
        out_dir=out_dir,
        api_key=api_key,
        model=args.model,
        interviewer_voice=args.interviewer_voice,
        applicant_voice=args.applicant_voice,
        concurrency=args.concurrency,
        limit=args.limit,
        force=args.force,
        only_ids=set(args.only) if args.only else None,
        pronunciation_map=pmap,
    ))
    return 0


if __name__ == '__main__':
    sys.exit(main())
