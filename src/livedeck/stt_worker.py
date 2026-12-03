"""Pluggable STT worker supporting local Kotoba-Whisper (CUDA/CPU), faster-whisper, and OpenAI-compatible HTTP API."""

from __future__ import annotations

import argparse
import array
from collections.abc import Callable
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
from time import monotonic_ns
import traceback
from typing import TextIO
import wave

from .stt import (
    ASRConfig,
    DEFAULT_ASR_BACKEND,
    DEFAULT_SEGMENTER,
    SegmenterConfig,
    build_asr_decoder,
    build_segmenter,
)
from .stt_engine import AUTO_PAUSE_FRAMES, DEFAULT_INTERVIEWER_SILENCE_MS, SAMPLE_RATE, SPEAKERS, Segmenter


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


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


_KOTOBA_MAX_PROMPT_TOKENS = 48
_ECHO_STRIP_RE = re.compile(r'[\s、,。．.・/]+')


def _filter_prompt_echo(text: str, prompt_text: str) -> str:
    """Drop ASR hallucination where the model echoes the glossary/context prompt verbatim on short/silent audio."""
    cleaned = text.strip()
    prompt = prompt_text.strip()
    if not cleaned or not prompt:
        return cleaned
    norm_text = _ECHO_STRIP_RE.sub('', cleaned).casefold()
    norm_prompt = _ECHO_STRIP_RE.sub('', prompt).casefold()
    if not norm_text or not norm_prompt:
        return cleaned
    # 1. Exact match or substantial contiguous copy of the prompt
    if norm_text == norm_prompt:
        return ""
    if len(norm_text) >= 12 and norm_text in norm_prompt:
        return ""
    if len(norm_prompt) >= 16 and norm_prompt in norm_text:
        return ""
    # 2. Comma/touten-separated glossary enumeration (>= 4 glossary terms making up >= 80% of output)
    terms = [t.strip() for t in re.split(r'[、,\n]+', prompt) if len(t.strip()) >= 2]
    if len(terms) >= 4:
        hit_terms = [t for t in dict.fromkeys(terms) if t.casefold() in cleaned.casefold()]
        if len(hit_terms) >= 4:
            remainder = cleaned.casefold()
            for t in sorted(hit_terms, key=len, reverse=True):
                remainder = remainder.replace(t.casefold(), '')
            remainder = _ECHO_STRIP_RE.sub('', remainder)
            if len(remainder) / max(1, len(norm_text)) < 0.20:
                return ""
    return cleaned


def _trim_kotoba_prompt(processor, prompt_text: str, *, max_tokens: int = _KOTOBA_MAX_PROMPT_TOKENS):
    """Trim comma-separated prompt terms so Kotoba-Whisper's 2-layer decoder stays within safe prompt_ids length."""
    terms = [t.strip() for t in prompt_text.replace(",", "、").split("、") if t.strip()]
    if not terms:
        return None
    chosen: list[str] = []
    best_ids = None
    for term in terms:
        cand = "、".join([*chosen, term])
        ids = processor.get_prompt_ids(cand, return_tensors="pt")
        if int(ids.shape[-1]) <= max_tokens:
            chosen.append(term)
            best_ids = ids
        else:
            break
    return best_ids


def load_kotoba(model_path: Path, *, device: str = "auto", initial_prompt: str = "") -> Callable[[bytes], str]:
    if not (model_path / "model.safetensors").is_file():
        raise FileNotFoundError("Kotoba-Whisper v2.0 model.safetensors is missing")
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    has_cuda = torch.cuda.is_available()
    if device == "cuda" and not has_cuda:
        raise RuntimeError("CUDA is not available in the STT environment")
    use_cuda = (device == "cuda") or (device == "auto" and has_cuda)
    target_device = "cuda:0" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_path), local_files_only=True, use_safetensors=True,
        trust_remote_code=False, dtype=dtype,
        attn_implementation="sdpa" if use_cuda else "eager",
    )
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                   feature_extractor=processor.feature_extractor, device=target_device)

    generate_kwargs: dict = {"language": "ja", "task": "transcribe"}
    prompt_text = initial_prompt.strip()
    if prompt_text and hasattr(processor, "get_prompt_ids"):
        try:
            prompt_ids = _trim_kotoba_prompt(processor, prompt_text)
            if prompt_ids is not None:
                if use_cuda:
                    prompt_ids = prompt_ids.to("cuda:0")
                generate_kwargs["prompt_ids"] = prompt_ids
        except Exception:
            pass

    def decode(pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        raw = asr({"raw": samples, "sampling_rate": SAMPLE_RATE},
                  generate_kwargs=generate_kwargs)["text"]
        return _filter_prompt_echo(raw, prompt_text)

    return decode


def load_faster_whisper(
    model_name: str,
    *,
    device: str = "auto",
    compute_type: str = "",
    language: str = "auto",
    initial_prompt: str = "",
) -> Callable[[bytes], str]:
    import numpy as np
    from faster_whisper import WhisperModel

    resolved_device = device
    if device == "auto":
        try:
            import torch
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            resolved_device = "cpu"
    resolved_compute = compute_type or ("float16" if resolved_device == "cuda" else "int8")
    cpu_threads = min(8, os.cpu_count() or 4)
    model = WhisperModel(model_name, device=resolved_device, compute_type=resolved_compute, cpu_threads=cpu_threads)
    prompt = initial_prompt.strip() or None
    lang_code = language.strip().lower()
    resolved_lang = None if not lang_code or lang_code == "auto" else lang_code

    def decode(pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        segments, _ = model.transcribe(
            samples,
            language=resolved_lang,
            beam_size=1 if resolved_device == "cpu" else 3,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt,
        )
        return "".join(seg.text for seg in segments).strip()

    return decode


_QWEN3_LANG_MAP = {
    "ja": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "en": "English",
    "english": "English",
    "zh": "Chinese",
    "chinese": "Chinese",
}


def _resolve_qwen3_language(language: str) -> str | None:
    cleaned = language.strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    return _QWEN3_LANG_MAP.get(cleaned.lower(), cleaned)


_PUNCT_ONLY_RE = re.compile(r'^[。、，．・！？!?「」『』（）()\s]+$')


_QWEN3_ASR_HEADER_RE = re.compile(r"^.*?<asr_text>\s*", re.DOTALL)


def _strip_qwen3_header_groups(groups: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Strip Qwen3-ASR's `language <Lang><asr_text>` prefix emitted when force_language is None."""
    if not groups:
        return groups
    joined = "".join(t for t, _ in groups)
    m = _QWEN3_ASR_HEADER_RE.match(joined)
    if not m:
        return groups
    drop = m.end()
    trimmed: list[tuple[str, float]] = []
    pos = 0
    for txt, prob in groups:
        end = pos + len(txt)
        if end <= drop:
            pos = end
            continue
        if pos < drop:
            rem = txt[drop - pos:]
            if rem:
                trimmed.append((rem, prob))
        else:
            trimmed.append((txt, prob))
        pos = end
    return trimmed


def _extract_qwen3_confidence(
    tokenizer,
    gen_ids,
    scores,
    *,
    low_threshold: float = 0.65,
    max_spans: int = 8,
) -> tuple[str, list[tuple[str, float]], float | None]:
    """Decode generated token IDs with UTF-8 boundary grouping and extract low-confidence spans."""
    import torch

    eos_id = getattr(tokenizer, "eos_token_id", None)
    groups: list[tuple[str, float]] = []
    buf_ids: list[int] = []
    buf_probs: list[float] = []

    for step, score in enumerate(scores):
        if step >= len(gen_ids):
            break
        tid = int(gen_ids[step].item())
        if eos_id is not None and tid == eos_id:
            break
        probs = torch.softmax(score[0].float(), dim=-1)
        p = float(probs[tid].item())
        buf_ids.append(tid)
        buf_probs.append(p)
        decoded = tokenizer.decode(buf_ids, skip_special_tokens=True)
        if "\ufffd" in decoded:
            continue
        if decoded:
            groups.append((decoded, min(buf_probs)))
        buf_ids.clear()
        buf_probs.clear()

    if buf_ids:
        decoded = tokenizer.decode(buf_ids, skip_special_tokens=True).replace("\ufffd", "")
        if decoded:
            groups.append((decoded, min(buf_probs)))

    groups = _strip_qwen3_header_groups(groups)
    full_text = "".join(t for t, _ in groups).strip()
    first_prob = round(groups[0][1], 3) if groups else None

    # Merge adjacent low-confidence groups into readable spans.
    spans: list[tuple[str, float]] = []
    cur_txt: list[str] = []
    cur_min = 1.0
    for txt, p in groups:
        if p < low_threshold and not _PUNCT_ONLY_RE.fullmatch(txt):
            cur_txt.append(txt)
            cur_min = min(cur_min, p)
        else:
            if cur_txt:
                span_text = "".join(cur_txt).strip()
                if span_text and not _PUNCT_ONLY_RE.fullmatch(span_text):
                    spans.append((span_text, round(cur_min, 3)))
                cur_txt.clear()
                cur_min = 1.0
    if cur_txt:
        span_text = "".join(cur_txt).strip()
        if span_text and not _PUNCT_ONLY_RE.fullmatch(span_text):
            spans.append((span_text, round(cur_min, 3)))

    return full_text, spans[:max_spans], first_prob


def load_qwen3_asr(
    model_name_or_path: str,
    *,
    device: str = "auto",
    language: str = "ja",
    initial_prompt: str = "",
    max_new_tokens: int = 256,
) -> Callable[[bytes], str]:
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    has_cuda = torch.cuda.is_available()
    if device == "cuda" and not has_cuda:
        raise RuntimeError("CUDA is not available in the STT environment")
    use_cuda = (device == "cuda") or (device == "auto" and has_cuda)
    target_device = "cuda:0" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32

    model = Qwen3ASRModel.from_pretrained(
        model_name_or_path,
        dtype=dtype,
        device_map=target_device,
        attn_implementation="sdpa" if use_cuda else "eager",
        max_inference_batch_size=1,
        max_new_tokens=max_new_tokens,
    )
    context_text = initial_prompt.strip()
    qwen_lang = _resolve_qwen3_language(language)
    text_prompt = model._build_text_prompt(context=context_text, force_language=qwen_lang)

    def decode(pcm: bytes) -> str:
        decode.last_meta = None
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        inputs = model.processor(text=[text_prompt], audio=[samples], return_tensors="pt", padding=True)
        inputs = inputs.to(model.model.device).to(model.model.dtype)
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                output_scores=True,
            )
        gen_ids = out.sequences[0, in_len:]
        raw, uncertain_spans, first_prob = _extract_qwen3_confidence(
            model.processor.tokenizer,
            gen_ids,
            out.scores,
        )
        filtered = _filter_prompt_echo(raw, context_text)
        if filtered:
            decode.last_meta = {
                "uncertain_spans": [[s, p] for s, p in uncertain_spans],
                "first_token_prob": first_prob,
            }
        return filtered

    decode.last_meta = None
    return decode


def load_openai_api(
    base_url: str,
    model: str,
    *,
    api_key: str = "",
    language: str = "auto",
    initial_prompt: str = "",
    timeout_s: float = 30.0,
) -> Callable[[bytes], str]:
    import httpx

    endpoint = f"{base_url.rstrip('/')}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.Client(timeout=timeout_s, follow_redirects=False)
    prompt = initial_prompt.strip()
    lang_code = language.strip().lower()
    resolved_lang = "" if not lang_code or lang_code == "auto" else lang_code

    def decode(pcm: bytes) -> str:
        wav_bytes = _pcm_to_wav_bytes(pcm, SAMPLE_RATE)
        data = {"model": model, "response_format": "json"}
        if resolved_lang:
            data["language"] = resolved_lang
        if prompt:
            data["prompt"] = prompt
        resp = client.post(
            endpoint,
            headers=headers,
            data=data,
            files={"file": ("segment.wav", wav_bytes, "audio/wav")},
        )
        resp.raise_for_status()
        body = resp.json()
        return str(body.get("text", "")).strip()

    return decode


def _load_vad_mode(mode: str):
    if mode == "rms":
        return None
    if mode == "silero":
        return SileroVAD()
    # auto: prefer Silero VAD if available, otherwise fall back to RMS
    try:
        return SileroVAD()
    except Exception:
        return None


def run_worker(
    load_decoder: Callable[[], Callable[[bytes], str]],
    stdin: TextIO,
    stdout: TextIO,
    *,
    load_vad=None,
    segmenter_id: str = DEFAULT_SEGMENTER,
    silence_frames: int = 8800,
    interviewer_silence_frames: int = AUTO_PAUSE_FRAMES,
    interim_frames: int = 19200,
    cap_frames: int = 12 * SAMPLE_RATE,
) -> int:
    def emit(event: dict) -> None:
        print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), file=stdout, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            cfg = SegmenterConfig(
                silence_frames=silence_frames,
                interviewer_silence_frames=interviewer_silence_frames,
                interim_frames=interim_frames,
                cap_frames=cap_frames,
                vad=load_vad() if load_vad is not None else None,
            )
            decoder = load_decoder()

            def emit_with_meta(event: dict) -> None:
                if event.get("type") == "final":
                    meta = getattr(decoder, "last_meta", None)
                    if isinstance(meta, dict):
                        if meta.get("uncertain_spans"):
                            event = {**event, "uncertain_spans": meta["uncertain_spans"]}
                        if meta.get("first_token_prob") is not None:
                            event = {**event, "first_token_prob": meta["first_token_prob"]}
                emit(event)

            segmenter = build_segmenter(segmenter_id, decoder, emit_with_meta, cfg)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({"type": "error", "code": "setup",
                  "message": f"Failed to start transcription engine: {exc}"})
            return 1
        cmd_queue: queue.Queue[str | None] = queue.Queue()
        segmenter.should_skip_interim = lambda: cmd_queue.qsize() >= 12

        def _stdin_reader() -> None:
            try:
                for raw_line in stdin:
                    cmd_queue.put(raw_line)
            finally:
                cmd_queue.put(None)

        reader = threading.Thread(target=_stdin_reader, name="stt-stdin-reader", daemon=True)
        reader.start()
        emit({"type": "ready"})
        while True:
            line = cmd_queue.get()
            if line is None:
                break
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
                emit({"type": "error", "code": "stream", "message": "Unable to continue audio transcription."})
                return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=DEFAULT_ASR_BACKEND, help=f"ASR backend ID (default: {DEFAULT_ASR_BACKEND})")
    parser.add_argument("--segmenter", default="auto", help="Segmenter strategy ID or 'auto' (model default)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--model-dir", type=Path, help="Local Kotoba-Whisper model directory (for --backend kotoba)")
    parser.add_argument("--model", default="", help="Model ID for faster_whisper or openai_api")
    parser.add_argument("--base-url", default="", help="Base URL for OpenAI-compatible transcription API")
    parser.add_argument("--api-key", default="", help="API key for OpenAI-compatible transcription API (falls back to LIVEDECK_STT_API_KEY)")
    parser.add_argument("--compute-type", default="", help="faster-whisper compute type (e.g. int8, float16)")
    parser.add_argument("--language", default="auto", help="ASR language code ('auto', 'ja', 'en', ...)")
    parser.add_argument("--initial-prompt", default="", help="Optional vocabulary/domain hint prompt")
    parser.add_argument("--vad", choices=("auto", "silero", "rms"), default="auto")
    parser.add_argument("--silence-ms", type=int, default=550, help="Applicant silence threshold in ms (default: 550)")
    parser.add_argument(
        "--interviewer-silence-ms",
        type=int,
        default=DEFAULT_INTERVIEWER_SILENCE_MS,
        help=f"Interviewer silence threshold in ms (default: {DEFAULT_INTERVIEWER_SILENCE_MS})",
    )
    parser.add_argument("--interim-ms", type=int, default=1200, help="Interim decode interval in ms; 0 disables interim decodes (default: 1200)")
    parser.add_argument("--cap-sec", type=float, default=12.0, help="Hard segment cap in seconds (default: 12.0)")
    parser.add_argument("--smoke-test", type=Path, default=None, help="Run a one-shot transcription smoke test on a WAV file and exit")
    return parser


def _read_wav_pcm_16k(wav_path: Path) -> bytes:
    """Read a WAV file and return 16kHz 16-bit mono PCM bytes."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit (expected 16-bit)")
    samples = array.array("h")
    samples.frombytes(raw)
    if channels > 1:
        mono = array.array("h")
        for i in range(0, len(samples), channels):
            chunk = samples[i:i + channels]
            mono.append(int(sum(chunk) / len(chunk)))
        samples = mono
    if rate != SAMPLE_RATE and len(samples) > 0:
        n = len(samples)
        out_n = max(1, int(n * SAMPLE_RATE / rate))
        out = array.array("h")
        for i in range(out_n):
            pos = i * rate / SAMPLE_RATE
            idx = int(pos)
            frac = pos - idx
            s0 = samples[min(idx, n - 1)]
            s1 = samples[min(idx + 1, n - 1)]
            out.append(int(round(s0 + (s1 - s0) * frac)))
        samples = out
    return samples.tobytes()


def run_smoke_test(
    make_decoder: Callable[[], Callable[[bytes], str]],
    wav_path: Path,
    out_stream: TextIO,
    *,
    backend: str = "",
    model: str = "",
) -> int:
    """Load the ASR decoder, transcribe a single WAV file, emit one JSON result line, and exit."""
    try:
        if not wav_path.is_file():
            raise FileNotFoundError(f"Smoke test audio file not found: {wav_path}")
        pcm = _read_wav_pcm_16k(wav_path)
        t0 = monotonic_ns()
        with redirect_stdout(sys.stderr):
            decoder = make_decoder()
        model_load_ms = (monotonic_ns() - t0) // 1_000_000
        t1 = monotonic_ns()
        with redirect_stdout(sys.stderr):
            text = (decoder(pcm) or "").strip()
        decode_ms = (monotonic_ns() - t1) // 1_000_000
        payload = {
            "ok": True,
            "text": text,
            "model_load_ms": int(model_load_ms),
            "decode_ms": int(decode_ms),
            "backend": backend,
            "model": model,
        }
        out_stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        out_stream.flush()
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "backend": backend,
            "model": model,
        }
        out_stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        out_stream.flush()
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")

    def make_decoder() -> Callable[[bytes], str]:
        cfg = ASRConfig(
            device=args.device,
            model_dir=args.model_dir,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key or os.getenv("LIVEDECK_STT_API_KEY", ""),
            compute_type=args.compute_type,
            language=args.language,
            initial_prompt=args.initial_prompt,
        )
        return build_asr_decoder(args.backend, cfg)

    if args.smoke_test is not None:
        return run_smoke_test(
            make_decoder,
            args.smoke_test,
            sys.stdout,
            backend=args.backend,
            model=args.model or (str(args.model_dir) if args.model_dir else ""),
        )

    silence_frames = max(1, int(args.silence_ms * SAMPLE_RATE / 1000))
    interviewer_silence_frames = max(1, int(args.interviewer_silence_ms * SAMPLE_RATE / 1000))
    interim_frames = 0 if args.interim_ms <= 0 else max(1, int(args.interim_ms * SAMPLE_RATE / 1000))
    cap_frames = max(SAMPLE_RATE, int(args.cap_sec * SAMPLE_RATE))
    from .stt import resolve_segmenter_id
    return run_worker(
        make_decoder,
        sys.stdin,
        sys.stdout,
        load_vad=lambda: _load_vad_mode(args.vad),
        segmenter_id=resolve_segmenter_id(args.backend, args.segmenter),
        silence_frames=silence_frames,
        interviewer_silence_frames=interviewer_silence_frames,
        interim_frames=interim_frames,
        cap_frames=cap_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
