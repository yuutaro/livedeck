"""Run the real local STT worker on a 16 kHz mono PCM16 WAV file."""

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
from time import perf_counter
import wave

from cheetsheet.stt_engine import MAX_CHUNK, SAMPLE_RATE


ROOT = Path(__file__).resolve().parents[1]


async def smoke(args):
    with wave.open(str(args.wav), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
            raise SystemExit("Expected 16 kHz mono PCM16 WAV")
        frame = 0
        commands = []
        while pcm := wav.readframes(MAX_CHUNK):
            commands.append({"type": "audio", "speaker": "i", "start_frame": frame,
                             "pcm": base64.b64encode(pcm).decode("ascii")})
            frame += len(pcm) // 2
    commands.append({"type": "flush", "request_id": 1, "end_frame": frame})
    commands.append({"type": "shutdown"})
    payload = "".join(json.dumps(command) + "\n" for command in commands).encode("utf-8")
    start = perf_counter()
    worker = await asyncio.create_subprocess_exec(
        str(ROOT / ".venv-stt/bin/python"), "-m", "cheetsheet.stt_worker",
        "--model-dir", str(ROOT / "models/kotoba-whisper-v2.0"),
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(90):
            ready = json.loads(await worker.stdout.readline())
            if ready.get("type") != "ready":
                raise SystemExit(f"STT setup failed: {ready}")
            elapsed_ready = perf_counter() - start
            start = perf_counter()
            output, _ = await worker.communicate(payload)
    finally:
        if worker.returncode is None:
            worker.kill()
            await worker.wait()
    events = list(map(json.loads, output.decode("utf-8").splitlines()))
    transcript = "".join(e["text"] for e in events if e["type"] == "final")
    if (worker.returncode or not transcript or not any(e["type"] == "interim" for e in events)
            or {"type": "flushed", "request_id": 1, "end_frame": frame} not in events
            or (args.expect and args.expect not in transcript)):
        raise SystemExit(f"STT smoke failed: {events}")
    print(transcript)
    print(f"ready={elapsed_ready:.2f}s, submitted PCM through flush and exit={perf_counter()-start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--expect", help="Required substring of the final transcript")
    asyncio.run(smoke(parser.parse_args()))
