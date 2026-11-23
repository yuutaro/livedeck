"""Offline Kotoba-Whisper worker. Run with the dedicated STT Python environment."""

import argparse
import json
import sys
import traceback
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from typing import TextIO

from .stt_engine import AUTO_PAUSE_FRAMES, SAMPLE_RATE, SPEAKERS, Segmenter


class SileroVAD:
    """Independent CPU recurrent state for each audio source."""

    def __init__(self):
        import torch
        from silero_vad import load_silero_vad

        self.torch = torch
        self.models = {speaker: load_silero_vad() for speaker in SPEAKERS}

    def __call__(self, speaker: str, pcm: bytes) -> bool:
        torch = self.torch
        with torch.inference_mode():
            samples = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768.0
            return self.models[speaker](samples, SAMPLE_RATE).item() >= 0.5

    def reset(self, speaker: str):
        self.models[speaker].reset_states()


def load_kotoba(model_path: Path) -> Callable[[bytes], str]:
    if not (model_path / "model.safetensors").is_file():
        raise FileNotFoundError("Kotoba-Whisper v2.0 model.safetensors is missing")
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the STT environment")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_path), local_files_only=True, use_safetensors=True,
        trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                   feature_extractor=processor.feature_extractor, device="cuda:0")

    def decode(pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        return asr({"raw": samples, "sampling_rate": SAMPLE_RATE},
                   generate_kwargs={"language": "ja", "task": "transcribe"})["text"]

    return decode


def run_worker(load_decoder: Callable[[], Callable[[bytes], str]], stdin: TextIO, stdout: TextIO,
               *, load_vad=None) -> int:
    def emit(event: dict) -> None:
        print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), file=stdout, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            segmenter = Segmenter(load_decoder(), emit, interviewer_silence_frames=AUTO_PAUSE_FRAMES,
                                  vad=load_vad() if load_vad is not None else None)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            emit({"type": "error", "code": "setup", "message": "Kotoba-Whisper v2.0 を起動できません。モデル・CUDA・STT の依存関係を確認してください。"})
            return 1
        emit({"type": "ready"})
        for line in stdin:
            try:
                if len(line) > 16_384:
                    raise ValueError("oversize JSON line")
                command = json.loads(line)
                if not isinstance(command, dict):
                    raise ValueError("expected a JSON object")
                if command.get("type") == "shutdown":
                    return 0
                segmenter.handle(command)
            except Exception:
                traceback.print_exc(file=sys.stderr)
                # Stop rather than accept a flush for a range with missing or invalid audio.
                emit({"type": "error", "code": "stream", "message": "音声の文字起こしを続行できません。"})
                return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--vad", choices=("silero", "rms"), default="silero", help="rms is for baseline comparison")
    args = parser.parse_args()
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(run_worker(lambda: load_kotoba(args.model_dir.resolve()), sys.stdin, sys.stdout,
                                load_vad=SileroVAD if args.vad == "silero" else None))
