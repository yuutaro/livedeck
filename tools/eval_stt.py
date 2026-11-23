"""Evaluate the CUDA worker locally on time-aligned IngCrowd Japanese dialogue."""

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import re
from time import perf_counter
import unicodedata
import wave
from xml.etree import ElementTree

from cheetsheet.stt_engine import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if not c.isspace() and unicodedata.category(c)[0] != "P")


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        nxt = [i]
        for j, right in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (left != right)))
        row = nxt
    return row[-1]


def clips(eaf, minimum, maximum):
    xml = ElementTree.parse(eaf)
    times = {node.get("TIME_SLOT_ID"): int(node.get("TIME_VALUE")) * 16
             for node in xml.findall("./TIME_ORDER/TIME_SLOT") if node.get("TIME_VALUE") is not None}
    for tier in xml.findall("./TIER"):
        speaker = {"speaker_1": "i", "speaker_2": "u"}.get(tier.get("TIER_ID"))
        if not speaker:
            continue
        for node in tier.findall(".//ALIGNABLE_ANNOTATION"):
            text = node.findtext("ANNOTATION_VALUE", "").strip()
            start, end = (times.get(node.get(f"TIME_SLOT_REF{n}")) for n in (1, 2))
            if (start is not None and end is not None and minimum <= end - start <= maximum
                    and len(normalize(text)) >= 4 and not re.search(r"[<>＜＞()（）\[\]]", text)):
                yield (start, end, speaker, node.get("ANNOTATION_ID"), text)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return round(ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower), 2)


async def evaluate(args):
    worker = await asyncio.create_subprocess_exec(
        str(ROOT / ".venv-stt/bin/python"), "-m", "cheetsheet.stt_worker", "--model-dir",
        str(ROOT / "models/kotoba-whisper-v2.0"), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )

    async def read():
        line = await asyncio.wait_for(worker.stdout.readline(), 60)
        if not line:
            raise RuntimeError("STT worker disconnected")
        event = json.loads(line)
        if event["type"] == "error":
            raise RuntimeError(event["message"])
        return event

    async def send(**event):
        worker.stdin.write((json.dumps(event) + "\n").encode())
        await worker.stdin.drain()

    records = []
    try:
        if (await read())["type"] != "ready":
            raise RuntimeError("STT worker was not ready")
        wavs = {}
        for number, speaker in enumerate(("i", "u"), 1):
            with wave.open(str(args.eaf.with_suffix("").with_name(args.eaf.stem + f"_individual_audio{number}.wav")), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                    raise ValueError("Expected 16 kHz mono PCM16 speaker files")
                wavs[speaker] = wav.readframes(wav.getnframes())
        cases = sorted(clips(args.eaf, SAMPLE_RATE, 6 * SAMPLE_RATE))[:args.limit]
        if not cases:
            raise ValueError("No matching annotated clips")
        frame = 0
        for request_id, (start, end, speaker, id_, reference) in enumerate(cases, 1):
            audio = wavs[speaker][start * 2:end * 2]
            if len(audio) != (end - start) * 2:
                raise ValueError("Annotation extends beyond the audio")
            origin = perf_counter()
            for offset in range(0, end - start, 640):
                chunk = audio[offset * 2:(offset + 640) * 2]
                await asyncio.sleep(max(0.0, origin + (offset + len(chunk) // 2) / SAMPLE_RATE - perf_counter()))
                await send(type="audio", speaker=speaker, start_frame=frame + offset,
                           pcm=base64.b64encode(chunk).decode("ascii"))
            frame += end - start
            cutoff = perf_counter()
            await send(type="flush", end_frame=frame, request_id=request_id)
            result = []
            while True:
                event = await read()
                if event["type"] == "final":
                    if event["speaker"] != speaker or event["end_frame"] > frame:
                        raise RuntimeError("Unexpected speaker or cutoff violation")
                    result.append(event["text"])
                if event["type"] == "flushed":
                    if (event["request_id"], event["end_frame"]) != (request_id, frame):
                        raise RuntimeError("Unexpected flush acknowledgement")
                    break
            latency = (perf_counter() - cutoff) * 1_000
            hypothesis = "".join(result)
            a, b = normalize(reference), normalize(hypothesis)
            records.append(dict(id=id_, speaker=speaker, reference=reference, hypothesis=hypothesis,
                                errors=distance(a, b), reference_chars=len(a), flush_ms=round(latency, 2),
                                exact_tail=b.endswith(a[-4:])))
        await send(type="shutdown")
        if await asyncio.wait_for(worker.wait(), 10):
            raise RuntimeError("Unclean worker exit")
    finally:
        if worker.returncode is None:
            worker.kill()
            await worker.wait()
    times = [record["flush_ms"] for record in records]
    summary = dict(clips=len(records), cer=sum(r["errors"] for r in records) / sum(r["reference_chars"] for r in records),
                   exact_tail_rate=sum(r["exact_tail"] for r in records) / len(records),
                   flush_p50_ms=percentile(times, .50), flush_p95_ms=percentile(times, .95), flush_max_ms=max(times))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "clips": records}, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))
    if args.max_p95_ms is not None and summary["flush_p95_ms"] > args.max_p95_ms:
        raise SystemExit("Flush p95 above the configured threshold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eaf", type=Path)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--max-p95-ms", type=float)
    asyncio.run(evaluate(parser.parse_args()))
