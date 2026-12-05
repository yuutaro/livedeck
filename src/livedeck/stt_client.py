"""QProcess transport for the local STT adapter."""

import base64
import json
import logging
import os
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from .i18n import tr
from .paths import is_frozen, models_dir, stt_venv_python, stt_worker_pythonpath
from .stt_engine import DEFAULT_INTERVIEWER_SILENCE_MS, Event, MAX_CHUNK, SPEAKERS

LOG = logging.getLogger(__name__)


class LocalSTT(QObject):
    ready = Signal()
    transcript = Signal(object)  # normalized interim/final event
    flushed = Signal(object)     # request id and cutoff frame
    failed = Signal(str)

    def __init__(
        self,
        root: Path,
        parent=None,
        *,
        command: tuple[str, ...] | None = None,
        initial_prompt: str = "",
    ):
        super().__init__(parent)
        self.root = root
        self._custom_command = command
        self._initial_prompt = initial_prompt.strip()
        self._backend = ""
        self._local_model = ""
        self._segmenter = "auto"
        self._language = "auto"
        self._interviewer_silence_ms = DEFAULT_INTERVIEWER_SILENCE_MS
        self._api_base_url = ""
        self._api_model = ""
        self._api_key = ""
        self.command = self._build_command()
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(root))
        self._apply_process_env()
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._diagnostics)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(lambda: self._fail(tr('stt.timeout')))
        self.buffer = bytearray()
        self.is_ready = False
        self.stopping = False
        self.broken = False
        self.pending: tuple[int, int] | None = None

    def _resolve_model_dir(self, name: str) -> Path:
        primary = models_dir() / name
        if primary.is_dir():
            return primary
        fallback = self.root / "models" / name
        if fallback.is_dir():
            return fallback
        return primary

    def _apply_process_env(self) -> None:
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", str(stt_worker_pythonpath(self.root)))
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        if self._api_key:
            env.insert("LIVEDECK_STT_API_KEY", self._api_key)
        else:
            env.remove("LIVEDECK_STT_API_KEY")
        self.process.setProcessEnvironment(env)

    def _resolve_worker_launcher(self, *, backend: str = "") -> list[str]:
        """Resolve the subprocess launcher for `stt_worker` across Linux, Windows, pip, and frozen builds."""
        env_py = os.getenv('LIVEDECK_STT_PYTHON', '').strip()
        if env_py:
            return [env_py, '-m', 'livedeck.stt_worker']
        if backend == 'openai_api':
            if is_frozen():
                return [sys.executable, '--stt-worker']
            return [sys.executable, '-m', 'livedeck.stt_worker']
        if sys.platform == 'win32':
            venv_py = self.root / '.venv-stt' / 'Scripts' / 'python.exe'
        else:
            venv_py = self.root / '.venv-stt' / 'bin' / 'python'
        if venv_py.is_file():
            return [str(venv_py), '-m', 'livedeck.stt_worker']
        managed_py = stt_venv_python()
        if managed_py.is_file():
            return [str(managed_py), '-m', 'livedeck.stt_worker']
        if is_frozen():
            return [sys.executable, '--stt-worker']
        return [sys.executable, '-m', 'livedeck.stt_worker']

    def _resolve_qwen_model_arg(self) -> str:
        qwen_17 = self._resolve_model_dir("Qwen3-ASR-1.7B")
        qwen_06 = self._resolve_model_dir("Qwen3-ASR-0.6B")
        sel = self._local_model.strip().lower()
        if sel in {"qwen3-asr-0.6b", "qwen3-asr-0.6b-local", "0.6b"}:
            return str(qwen_06) if qwen_06.is_dir() else "Qwen/Qwen3-ASR-0.6B"
        if sel in {"qwen3-asr-1.7b", "1.7b"}:
            return str(qwen_17) if qwen_17.is_dir() else "Qwen/Qwen3-ASR-1.7B"
        # Auto-fallback: prefer installed local model (1.7B, then 0.6B) before triggering remote download.
        if qwen_17.is_dir():
            return str(qwen_17)
        if qwen_06.is_dir():
            return str(qwen_06)
        return "Qwen/Qwen3-ASR-1.7B"

    def _build_command(self) -> tuple[str, ...]:
        if self._custom_command is not None:
            return self._custom_command
        qwen_17 = self._resolve_model_dir("Qwen3-ASR-1.7B")
        qwen_06 = self._resolve_model_dir("Qwen3-ASR-0.6B")
        kotoba_dir = self._resolve_model_dir("kotoba-whisper-v2.0")
        faster_dir = self._resolve_model_dir("kotoba-whisper-v2.0-faster")
        backend = self._backend
        if not backend:
            if qwen_17.is_dir() or qwen_06.is_dir():
                backend = "qwen3_asr"
            elif faster_dir.is_dir():
                backend = "faster_whisper"
            elif kotoba_dir.is_dir():
                backend = "kotoba"
            else:
                backend = "qwen3_asr"
        cmd: list[str] = self._resolve_worker_launcher(backend=backend)
        if backend == "qwen3_asr":
            cmd.extend(["--backend", "qwen3_asr", "--model", self._resolve_qwen_model_arg()])
        elif backend == "faster_whisper":
            cmd.extend(["--backend", "faster_whisper"])
            if faster_dir.is_dir():
                cmd.extend(["--model", str(faster_dir)])
        elif backend == "kotoba":
            cmd.extend(["--backend", "kotoba", "--model-dir", str(kotoba_dir)])
        elif backend == "openai_api":
            cmd.extend(["--backend", "openai_api"])
            if self._api_base_url:
                cmd.extend(["--base-url", self._api_base_url])
            if self._api_model:
                cmd.extend(["--model", self._api_model])
        else:
            cmd.extend(["--backend", backend])
        if self._segmenter:
            cmd.extend(["--segmenter", self._segmenter])
        if self._language:
            cmd.extend(["--language", self._language])
        cmd.extend(["--interviewer-silence-ms", str(self._interviewer_silence_ms)])
        if self._initial_prompt:
            cmd.extend(["--initial-prompt", self._initial_prompt])
        return tuple(cmd)

    def set_stt_options(
        self,
        *,
        backend: str = "",
        segmenter: str = "auto",
        interviewer_silence_ms: int | None = None,
        language: str | None = None,
        local_model: str | None = None,
        api_base_url: str | None = None,
        api_model: str | None = None,
        api_key: str | None = None,
    ) -> bool:
        b = backend.strip()
        s = segmenter.strip() or "auto"
        lang = (language.strip() or "auto") if language is not None else self._language
        sil = (
            max(200, min(3000, int(interviewer_silence_ms)))
            if interviewer_silence_ms is not None
            else self._interviewer_silence_ms
        )
        loc_model = local_model.strip() if local_model is not None else self._local_model
        base_url = api_base_url.strip() if api_base_url is not None else self._api_base_url
        model = api_model.strip() if api_model is not None else self._api_model
        key = api_key.strip() if api_key is not None else self._api_key
        changed = (
            (b != self._backend)
            or (s != self._segmenter)
            or (lang != self._language)
            or (sil != self._interviewer_silence_ms)
            or (loc_model != self._local_model)
            or (base_url != self._api_base_url)
            or (model != self._api_model)
            or (key != self._api_key)
        )
        self._backend = b
        self._segmenter = s
        self._language = lang
        self._interviewer_silence_ms = sil
        self._local_model = loc_model
        self._api_base_url = base_url
        self._api_model = model
        self._api_key = key
        self._apply_process_env()
        self.command = self._build_command()
        return changed

    def set_initial_prompt(self, prompt: str) -> bool:
        cleaned = prompt.strip()
        changed = cleaned != self._initial_prompt
        self._initial_prompt = cleaned
        self.command = self._build_command()
        return changed

    def start(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            raise RuntimeError("STT is already running")
        self.command = self._build_command()
        self.buffer.clear()
        self.stopping = self.broken = self.is_ready = False
        self.pending = None
        self.timer.start(60_000)
        self.process.start(self.command[0], list(self.command[1:]))

    def _fail(self, message: str):
        if self.stopping or self.broken:
            return
        self.broken = True
        self.is_ready = False
        self.pending = None
        self.timer.stop()
        self.process.kill()
        self.failed.emit(message)

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._fail(tr('stt.start_failed'))
        else:
            self._fail(tr('stt.disconnected'))

    def _finished(self, *_):
        self._read()
        self._fail(tr('stt.exited'))

    def _diagnostics(self):
        data = bytes(self.process.readAllStandardError())
        if data:
            LOG.debug("STT stderr: %s", data.decode("utf-8", errors="replace").rstrip())

    def _read(self):
        self.buffer.extend(bytes(self.process.readAllStandardOutput()))
        while not self.stopping and not self.broken and (index := self.buffer.find(b"\n")) >= 0:
            line = bytes(self.buffer[:index])
            del self.buffer[:index + 1]
            try:
                if len(line) > 16_384:
                    raise ValueError("oversize event")
                self._event(json.loads(line))
            except (ValueError, TypeError, KeyError):
                self._fail(tr('stt.invalid_response'))
        if len(self.buffer) > 16_384:
            self._fail(tr('stt.invalid_response'))

    def _event(self, event: Event):
        if not isinstance(event, dict):
            raise ValueError("expected an object")
        kind = event["type"]
        if kind == "error":
            self._fail(event["message"] if isinstance(event["message"], str) else tr('stt.generic_error'))
        elif kind == "ready" and not self.is_ready:
            self.timer.stop()
            self.is_ready = True
            self.ready.emit()
        elif kind in {"interim", "final"} and self.is_ready:
            start, end = event["start_frame"], event["end_frame"]
            if (event["speaker"] not in SPEAKERS or type(start) is not int or type(end) is not int
                    or not 0 <= start < end or not isinstance(event["text"], str)):
                raise ValueError("invalid transcript")
            self.transcript.emit(event)
        elif kind == "flushed" and self.is_ready:
            if self.pending != (event["request_id"], event["end_frame"]):
                raise ValueError("unexpected flush")
            self.timer.stop()
            self.pending = None
            self.flushed.emit(event)
        else:
            raise ValueError("unexpected STT event")

    def _write(self, event: Event) -> bool:
        if self.process.bytesToWrite() > 2 * 1024 * 1024:
            self._fail(tr('stt.lagging'))
            return False
        data = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
        if self.process.write(data) != len(data):
            self._fail(tr('stt.send_failed'))
            return False
        return True

    def audio(self, speaker: str, start: int, pcm: bytes) -> bool:
        if not self.is_ready:
            return False
        if not 0 < len(pcm) <= MAX_CHUNK * 2 or len(pcm) % 2:
            raise ValueError("invalid PCM length")
        return self._write({"type": "audio", "speaker": speaker, "start_frame": start,
                            "pcm": base64.b64encode(pcm).decode("ascii")})

    def flush(self, cutoff: int, request_id: int, speakers: tuple[str, ...] | None = None) -> bool:
        if not self.is_ready or self.pending is not None:
            return False
        self.pending = request_id, cutoff
        payload = {"type": "flush", "end_frame": cutoff, "request_id": request_id}
        if speakers is not None:
            payload["speakers"] = list(speakers)
        if self._write(payload):
            self.timer.start(8_000)
            return True
        return False

    def stop(self):
        self.timer.stop()
        self.stopping = True
        self.is_ready = False
        self.pending = None
        if self.process.state() == QProcess.ProcessState.NotRunning:
            return
        self.process.write(b'{"type":"shutdown"}\n')
        self.process.closeWriteChannel()
        if not self.process.waitForFinished(250):
            self.process.terminate()
            if not self.process.waitForFinished(250):
                self.process.kill()
                self.process.waitForFinished(500)
