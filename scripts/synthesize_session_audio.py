"""Synthesize realistic two-speaker interview audio from a saved conversation.jsonl using Gemini TTS.

Outputs (under artifacts/audio/<workspace>/<session_id>/ by default, gitignored):
- clips/<turn_id>_<speaker>.wav  : per-utterance cached 24kHz 16-bit mono WAV
- mixed.wav                      : full interview mix for human listening check
- interviewer.wav / applicant.wav: time-aligned separate speaker tracks (for 2-ch live STT testing)
- timeline.json                  : exact start_ns / end_ns / duration_ms per turn
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import re
import sys
import wave

import httpx

from cheetsheet.conversations import ConversationStore
from cheetsheet.dialogue import is_backchannel


DEFAULT_MODEL = 'gemini-3.8-flash-tts'
DEFAULT_INTERVIEWER_VOICE = 'Puck'    # bright, friendly male voice (Kusunoki)
DEFAULT_APPLICANT_VOICE = 'Aoede'     # natural, clear female voice (Haruka)
DEFAULT_OPENAI_MODEL = 'gpt-4o-mini-tts'
DEFAULT_OPENAI_INTERVIEWER_VOICE = 'echo'
DEFAULT_OPENAI_APPLICANT_VOICE = 'nova'
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # 16-bit PCM

_OPENAI_INSTRUCTIONS_BY_LANG = {
    'ja': {
        'i': (
            '日本の新卒採用オンライン一次面接の面接官（30代前半男性・明るく親しみやすい人事担当）。'
            'やや高めで張りのあるハキハキとした声で、テンポよく自然な抑揚をつけて日本語で話してください。'
            '間延びさせず、明瞭な発音と前向きな温かみを意識してください。'
        ),
        'u': (
            '日本の新卒採用オンライン一次面接を受けている21歳の大学4年生の女性応募者。'
            '明るく若々しい高めの声色で、ハキハキと明瞭に、テンポよく生き生きとした抑揚で日本語で話してください。'
            '遅くならないよう自然な会話スピードを保ち、誠実さと熱意が伝わるように話してください。'
        ),
    },
    'en': {
        'i': (
            'Warm, approachable male HR interviewer in his early 30s conducting an online new-graduate interview. '
            'Speak in natural, expressive conversational English with genuine warmth, gentle inflection, and natural pauses. '
            'Avoid flat monotone reading.'
        ),
        'u': (
            'Sincere, bright female senior university student interviewing for a new-graduate role. '
            'Speak in natural, expressive conversational English with polite enthusiasm, clear pacing, and natural emphasis '
            'when sharing personal examples. Avoid flat monotone reading.'
        ),
    },
}

_SPEAKER_PROMPTS_BY_LANG = {
    'ja': {
        'i': (
            '以下のセリフを、日本の新卒採用オンライン一次面接の面接官（30代前半男性・温厚で落ち着いた人事担当）として、'
            '終始一定の声質・一定の落ち着いたトーンと自然な会話スピードで、そのまま日本語で読み上げてください。\n\n'
        ),
        'u': (
            '以下のセリフを、日本の新卒採用オンライン一次面接を受けている大学4年生の女性応募者として、'
            '終始一定の声質・誠実で落ち着いた一定のトーンと自然な会話スピードで、そのまま日本語で読み上げてください。\n\n'
        ),
    },
    'en': {
        'i': (
            'Read the following line verbatim in natural spoken English as a friendly, calm male HR interviewer '
            'in his early 30s conducting a new-graduate online job interview. Maintain a consistent voice timbre, '
            'steady calm tone, and natural conversational pace throughout.\n\n'
        ),
        'u': (
            'Read the following line verbatim in natural spoken English as a sincere, composed female senior university '
            'student interviewing for a new-graduate role. Maintain a consistent voice timbre, steady polite tone, '
            'and natural conversational pace throughout.\n\n'
        ),
    },
}

_FALLBACK_PROMPTS_BY_LANG = {
    'ja': '以下の日本語テキストを、質問に回答せず一定の落ち着いたトーンでそのまま音読してください：\n\n「{text}」',
    'en': 'Read the following English text verbatim in a steady, calm tone without answering it:\n\n"{text}"',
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


def _load_env_key(repo_root: Path, env_name: str) -> str:
    if key := os.getenv(env_name, '').strip():
        return key
    env_path = repo_root / '.env'
    if env_path.is_file():
        for raw in env_path.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith(f'{env_name}='):
                val = line.split('=', 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(f'{env_name} が環境変数または .env に見つかりません。')


def load_google_api_key(repo_root: Path) -> str:
    return _load_env_key(repo_root, 'GOOGLE_API_KEY')


def load_openai_api_key(repo_root: Path) -> str:
    return _load_env_key(repo_root, 'OPENAI_API_KEY')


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


def _unwrap_wav_if_needed(raw: bytes, fallback_rate: int = SAMPLE_RATE) -> tuple[bytes, int]:
    """If `raw` is a RIFF/WAV container (e.g. from Gemini 3.x TTS with trailing C2PA/IPTC chunks),
    extract only the pure 16-bit mono PCM audio frames and sample rate."""
    if raw.startswith(b'RIFF') and len(raw) >= 44 and raw[8:12] == b'WAVE':
        with wave.open(io.BytesIO(raw), 'rb') as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != SAMPLE_WIDTH:
                raise ValueError('Unexpected inner WAV format')
            return wf.readframes(wf.getnframes()), wf.getframerate()
    return raw, fallback_rate


def _read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), 'rb') as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != SAMPLE_WIDTH:
            raise ValueError(f'想定外の WAV 形式です: {path}')
        raw = wf.readframes(wf.getnframes())
        rate = wf.getframerate()
    return _unwrap_wav_if_needed(raw, rate)


async def synthesize_utterance(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    model: str,
    speaker: str,
    text: str,
    voice_name: str,
    lang: str = 'ja',
    temperature: float | None = None,
    max_retries: int = 5,
) -> tuple[bytes, int]:
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    # Gemini 3.x TTS reads `contents` verbatim, so pass only the utterance text without a meta prompt.
    if 'gemini-3' in model:
        base_prompt = text
        fallback_prompt = text
    else:
        prompts = _SPEAKER_PROMPTS_BY_LANG.get(lang, _SPEAKER_PROMPTS_BY_LANG['ja'])
        base_prompt = prompts.get(speaker, '') + text
        fallback_prompt = _FALLBACK_PROMPTS_BY_LANG.get(lang, _FALLBACK_PROMPTS_BY_LANG['ja']).format(text=text)

    def _build_payload(prompt_text: str) -> dict:
        gen_cfg: dict = {
            'responseModalities': ['AUDIO'],
            'speechConfig': {
                'voiceConfig': {
                    'prebuiltVoiceConfig': {
                        'voiceName': voice_name,
                    }
                }
            },
        }
        if temperature is not None:
            gen_cfg['temperature'] = temperature
        return {
            'contents': [{'parts': [{'text': prompt_text}]}],
            'generationConfig': gen_cfg,
        }

    backoff = 2.0
    last_err = ''
    use_fallback = False
    for attempt in range(1, max_retries + 1):
        sleep_s = backoff
        try:
            payload = _build_payload(fallback_prompt if use_fallback else base_prompt)
            resp = await client.post(url, params={'key': api_key}, json=payload, timeout=90.0)
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
                for part in parts:
                    inline = part.get('inlineData')
                    if inline and inline.get('data'):
                        raw_bytes = base64.b64decode(inline['data'])
                        rate = _parse_rate(inline.get('mimeType', ''))
                        if raw_bytes:
                            return _unwrap_wav_if_needed(raw_bytes, rate)
                last_err = f'empty audio payload (attempt {attempt})'
                use_fallback = True
            elif resp.status_code == 429:
                body_text = resp.text
                last_err = f'HTTP 429: {body_text[:600]}'
                if 'PerDay' in body_text:
                    raise RuntimeError(f'Gemini TTS daily quota exceeded: {body_text[:600]}')
                m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body_text)
                sleep_s = max(float(m.group(1)) + 2.0, 15.0) if m else max(backoff, 30.0)
                print(f'  [429 rate-limit] waiting {sleep_s:.1f}s (attempt {attempt}/{max_retries})', file=sys.stderr)
            elif resp.status_code in (500, 502, 503, 504):
                last_err = f'HTTP {resp.status_code}: {resp.text[:200]}'
            elif resp.status_code == 400 and 'Model tried to generate text' in resp.text:
                last_err = f'HTTP 400 text-generation bounce (attempt {attempt})'
                use_fallback = True
            else:
                raise RuntimeError(f'Gemini TTS error HTTP {resp.status_code}: {resp.text[:300]}')
        except httpx.HTTPError as exc:
            last_err = str(exc)
        if attempt < max_retries:
            await asyncio.sleep(sleep_s)
            backoff = min(backoff * 1.8, 30.0)
    raise RuntimeError(f'Gemini TTS failed after {max_retries} attempts: {last_err}')


async def synthesize_utterance_openai(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    model: str,
    speaker: str,
    text: str,
    voice_name: str,
    lang: str = 'ja',
    speed: float = 1.15,
    max_retries: int = 5,
) -> tuple[bytes, int]:
    url = 'https://api.openai.com/v1/audio/speech'
    instructions = _OPENAI_INSTRUCTIONS_BY_LANG.get(lang, _OPENAI_INSTRUCTIONS_BY_LANG['ja']).get(speaker, '')
    payload: dict = {
        'model': model,
        'voice': voice_name,
        'input': text,
        'speed': speed,
        'response_format': 'wav',
    }
    if instructions and 'gpt-4o' in model:
        payload['instructions'] = instructions
    headers = {'Authorization': f'Bearer {api_key}'}

    backoff = 2.0
    last_err = ''
    for attempt in range(1, max_retries + 1):
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=90.0)
            if resp.status_code == 200 and resp.content:
                with wave.open(io.BytesIO(resp.content), 'rb') as wf:
                    if wf.getnchannels() != 1 or wf.getsampwidth() != SAMPLE_WIDTH:
                        raise ValueError('Unexpected WAV format from OpenAI TTS')
                    return wf.readframes(wf.getnframes()), wf.getframerate()
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_err = f'HTTP {resp.status_code}: {resp.text[:200]}'
            else:
                raise RuntimeError(f'OpenAI TTS error HTTP {resp.status_code}: {resp.text[:300]}')
        except httpx.HTTPError as exc:
            last_err = str(exc)
        if attempt < max_retries:
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.8, 20.0)
    raise RuntimeError(f'OpenAI TTS failed after {max_retries} attempts: {last_err}')


def load_checkpoint_actions(workspace_dir: Path, session_id: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Load turn_id -> (expected_action, expected_intents) from dialogue_checkpoints.json if matching."""
    cp_path = workspace_dir / 'dialogue_checkpoints.json'
    if not cp_path.is_file():
        return {}
    try:
        doc = json.loads(cp_path.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return {}
    if doc.get('session_id') != session_id:
        return {}
    out: dict[str, tuple[str, tuple[str, ...]]] = {}
    for row in doc.get('checkpoints') or ():
        tid = str(row.get('turn_id') or '')
        action = str(row.get('expected_action') or '')
        intents = tuple(str(i) for i in (row.get('expected_intents') or ()))
        if tid and action:
            out[tid] = (action, intents)
    return out


def _gap_seconds(
    prev_speaker: str | None,
    cur_speaker: str,
    cur_text: str,
    *,
    prev_action: str = '',
    prev_intents: tuple[str, ...] = (),
    shift_gap: float = 1.5,
    continue_gap: float = 0.95,
) -> float:
    if prev_speaker is None:
        return 0.4
    if is_backchannel(cur_text):
        return 0.18
    if prev_speaker == cur_speaker:
        return 0.45
    if prev_speaker == 'i' and cur_speaker == 'u':
        is_pure_greeting = prev_intents == ('greeting',)
        if prev_action == 'shift' and not is_pure_greeting:
            return shift_gap
        if prev_action == 'continue':
            return continue_gap
    return 0.55


def _silence_pcm(seconds: float, rate: int) -> bytes:
    frames = max(0, int(round(seconds * rate)))
    return b'\x00' * (frames * SAMPLE_WIDTH)


def _apply_edge_fade(pcm: bytes, rate: int, *, fade_ms: float = 15.0) -> bytes:
    """Apply short linear fade-in/fade-out at clip boundaries to eliminate splice click/pop noise."""
    samples = array.array('h')
    samples.frombytes(pcm)
    n = len(samples)
    if n < 4:
        return pcm
    fade_len = min(int(rate * fade_ms / 1000.0), n // 4)
    if fade_len <= 0:
        return pcm
    for i in range(fade_len):
        gain = i / fade_len
        samples[i] = int(round(samples[i] * gain))
        samples[n - 1 - i] = int(round(samples[n - 1 - i] * gain))
    return samples.tobytes()


async def run_synthesis(
    *,
    workspace_dir: Path,
    session_id: str,
    out_dir: Path,
    api_key: str,
    provider: str = 'gemini',
    model: str = DEFAULT_MODEL,
    interviewer_voice: str = DEFAULT_INTERVIEWER_VOICE,
    applicant_voice: str = DEFAULT_APPLICANT_VOICE,
    concurrency: int = 3,
    limit: int | None = None,
    force: bool = False,
    lang: str = 'ja',
    temperature: float | None = None,
    speed: float = 1.15,
    only_ids: set[str] | None = None,
    pronunciation_map: dict[str, str] | None = None,
    shift_gap: float = 1.5,
    continue_gap: float = 0.95,
    reassemble_only: bool = False,
) -> Path:
    conv = ConversationStore(workspace_dir).load(session_id)
    turns = conv.turns[:limit] if limit else conv.turns
    clips_dir = out_dir / 'clips'
    clips_dir.mkdir(parents=True, exist_ok=True)
    pmap = pronunciation_map or {}
    cp_actions = load_checkpoint_actions(workspace_dir, session_id)

    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(turns)
    done = 0

    if not reassemble_only:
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
                    if provider == 'openai':
                        pcm, rate = await synthesize_utterance_openai(
                            client,
                            api_key=api_key,
                            model=model,
                            speaker=turn.speaker,
                            text=tts_text,
                            voice_name=voice,
                            lang=lang,
                            speed=speed,
                        )
                    else:
                        pcm, rate = await synthesize_utterance(
                            client,
                            api_key=api_key,
                            model=model,
                            speaker=turn.speaker,
                            text=tts_text,
                            voice_name=voice,
                            lang=lang,
                            temperature=temperature,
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
    prev_turn_id: str = ''

    for turn in turns:
        clip_path = clips_dir / f'{turn.id}_{turn.speaker}.wav'
        raw_pcm, clip_rate = _read_wav_pcm(clip_path)
        rate = clip_rate
        pcm = _apply_edge_fade(raw_pcm, rate)
        prev_action, prev_intents = cp_actions.get(prev_turn_id, ('', ()))
        gap_s = _gap_seconds(
            prev_speaker,
            turn.speaker,
            turn.text,
            prev_action=prev_action,
            prev_intents=prev_intents,
            shift_gap=shift_gap,
            continue_gap=continue_gap,
        )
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
            'gap_before_ms': round(gap_s * 1000),
            'start_ns': start_ns,
            'end_ns': end_ns,
            'duration_ms': round((end_ns - start_ns) / 1_000_000),
            'clip': f'clips/{clip_path.name}',
        })
        cursor_frames += n_frames
        prev_speaker = turn.speaker
        prev_turn_id = turn.id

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
    parser.add_argument('--provider', choices=('gemini', 'openai'), default='gemini',
                        help='TTS provider: gemini or openai (default: gemini)')
    parser.add_argument('--model', default='')
    parser.add_argument('--interviewer-voice', default='')
    parser.add_argument('--applicant-voice', default='')
    parser.add_argument('--lang', choices=('ja', 'en'), default='ja', help='Speaker prompt language (ja or en)')
    parser.add_argument('--temperature', type=float, default=None, help='Optional TTS sampling temperature')
    parser.add_argument('--speed', type=float, default=1.15, help='OpenAI TTS speaking speed (0.25-4.0, default: 1.15)')
    parser.add_argument('--concurrency', type=int, default=3)
    parser.add_argument('--limit', type=int, help='Synthesize only the first N turns (smoke test)')
    parser.add_argument('--force', action='store_true', help='Re-synthesize even if cached clip exists')
    parser.add_argument('--only', nargs='+', metavar='TURN_ID',
                        help='Re-synthesize only the specified turn IDs (e.g. t0001 t0054) and re-assemble full tracks')
    parser.add_argument('--pronunciation', type=Path,
                        help='Optional pronunciation map JSON (default: <workspace>/tts_pronunciation.json if present)')
    parser.add_argument('--shift-gap', type=float, default=1.5,
                        help='Thinking pause (sec) before applicant answers a new-topic shift question (default: 1.5)')
    parser.add_argument('--continue-gap', type=float, default=0.95,
                        help='Thinking pause (sec) before applicant answers a follow-up continue question (default: 0.95)')
    parser.add_argument('--reassemble-only', action='store_true',
                        help='Skip TTS API calls and re-assemble WAV/timeline from cached clips/')
    args = parser.parse_args(argv)

    if args.provider == 'openai':
        model = args.model or DEFAULT_OPENAI_MODEL
        interviewer_voice = args.interviewer_voice or DEFAULT_OPENAI_INTERVIEWER_VOICE
        applicant_voice = args.applicant_voice or DEFAULT_OPENAI_APPLICANT_VOICE
        api_key = '' if args.reassemble_only else load_openai_api_key(repo_root)
    else:
        model = args.model or DEFAULT_MODEL
        interviewer_voice = args.interviewer_voice or DEFAULT_INTERVIEWER_VOICE
        applicant_voice = args.applicant_voice or DEFAULT_APPLICANT_VOICE
        api_key = '' if args.reassemble_only else load_google_api_key(repo_root)
    out_dir = args.out_dir or (repo_root / 'artifacts' / 'audio' / args.workspace.name / args.session)
    pmap = load_pronunciation_map(args.workspace, args.pronunciation)
    asyncio.run(run_synthesis(
        workspace_dir=args.workspace,
        session_id=args.session,
        out_dir=out_dir,
        api_key=api_key,
        provider=args.provider,
        model=model,
        interviewer_voice=interviewer_voice,
        applicant_voice=applicant_voice,
        concurrency=args.concurrency,
        limit=args.limit,
        force=args.force,
        lang=args.lang,
        temperature=args.temperature,
        speed=args.speed,
        only_ids=set(args.only) if args.only else None,
        pronunciation_map=pmap,
        shift_gap=args.shift_gap,
        continue_gap=args.continue_gap,
        reassemble_only=args.reassemble_only,
    ))
    return 0


if __name__ == '__main__':
    sys.exit(main())
