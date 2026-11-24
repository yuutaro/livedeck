"""Run both worker VADs on identical dual-channel IngCrowd PCM and save events."""

import argparse
import base64
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

from .eval_stt import normalize, distance
from tools.label_sentence_boundaries import read_eaf

ROOT = Path(__file__).resolve().parents[2]
WORD = re.compile('ごめん|ゴメン|御免')


def stats(turns, path):
    events = [e for line in path.open(encoding='utf-8') if (e := json.loads(line))['type'] == 'final' and e['text']]
    summary = Counter(finals=len(events))
    for e in events:
        if WORD.search(e['text']):
            summary['gomen'] += 1
            if not any(t.speaker == ('speaker_1' if e['speaker'] == 'i' else 'speaker_2')
                       and t.start_ms * 16 < e['end_frame'] and t.end_ms * 16 > e['start_frame'] for t in turns):
                summary['gomen_outside_annotation'] += 1
    errors = reference_chars = 0
    for number, speaker in enumerate(('i', 'u'), 1):
        ref = normalize(''.join(t.text for t in turns if t.speaker == f'speaker_{number}'))
        hyp = normalize(''.join(e['text'] for e in events if e['speaker'] == speaker))
        errors += distance(ref, hyp)
        reference_chars += len(ref)
    return {**dict.fromkeys(('gomen', 'gomen_outside_annotation'), 0), **summary,
            'cer_with_eaf_markers': round(errors / reference_chars, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eaf', type=Path)
    args = parser.parse_args()
    path = args.eaf
    turns = read_eaf(path)
    with ExitStack() as stack:
        inputs = [stack.enter_context(wave.open(str(path.with_name(f'{path.stem}_individual_audio{i}.wav')), 'rb'))
                  for i in (1, 2)]
        if any((w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2) for w in inputs) or inputs[0].getnframes() != inputs[1].getnframes():
            raise ValueError('Expected two aligned 16 kHz mono PCM16 files')
        data = stack.enter_context(tempfile.TemporaryFile())

        def write(**event):
            data.write((json.dumps(event) + '\n').encode())

        frame = 0
        while first := inputs[0].readframes(400):
            for speaker, pcm in zip(('i', 'u'), (first, inputs[1].readframes(400)), strict=True):
                write(type='audio', speaker=speaker, start_frame=frame, pcm=base64.b64encode(pcm).decode())
            frame += len(first) // 2
        write(type='flush', request_id=0, end_frame=frame)
        write(type='shutdown')
        for mode in ('rms', 'silero'):
            data.seek(0)
            target = path.with_name(f'kotoba-{mode}-events.jsonl')
            temp = target.with_suffix('.tmp')
            with temp.open('wb') as output:
                subprocess.run([str(ROOT / '.venv-stt/bin/python'), '-m', 'cheetsheet.stt_worker', '--vad', mode,
                                '--model-dir', str(ROOT / 'models/kotoba-whisper-v2.0')],
                               stdin=data, stdout=output, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
                               check=True, timeout=180)
            temp.replace(target)
            print(mode, stats(turns, target), flush=True)


if __name__ == '__main__':
    main()
