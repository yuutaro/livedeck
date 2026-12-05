"""Managed local STT runtime setup (via `uv`) and external STT server process manager."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from time import monotonic, monotonic_ns

import httpx
from PySide6.QtCore import QObject, QProcess, QThread, QTimer, Signal

from .paths import bundle_root, bundled_uv_path, is_frozen, repo_root, stt_venv_dir, stt_venv_python, stt_worker_pythonpath

LOG = logging.getLogger(__name__)

RUNTIME_READY_MARKER = '.livedeck_runtime_ready'
STT_VENV_PYTHON_VERSION = '3.14'
PYTORCH_CUDA_INDEX = 'https://download.pytorch.org/whl/cu124'
PYTORCH_CPU_INDEX = 'https://download.pytorch.org/whl/cpu'


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    id: str
    packages: tuple[str, ...]
    needs_torch: bool
    probe_module: str


STT_RUNTIME_PROFILES: dict[str, RuntimeProfile] = {
    'qwen3_asr': RuntimeProfile(
        id='qwen3_asr',
        packages=('qwen-asr', 'silero-vad', 'soundfile', 'httpx'),
        needs_torch=True,
        probe_module='qwen_asr',
    ),
    'faster_whisper': RuntimeProfile(
        id='faster_whisper',
        packages=('faster-whisper', 'silero-vad', 'httpx'),
        needs_torch=False,
        probe_module='faster_whisper',
    ),
    'kotoba': RuntimeProfile(
        id='kotoba',
        packages=('transformers', 'accelerate', 'silero-vad', 'soundfile', 'httpx'),
        needs_torch=True,
        probe_module='transformers',
    ),
}


class RuntimeSetupCancelled(Exception):
    """Raised when the user cancels STT runtime installation."""


def find_uv_binary(*, root: Path | None = None) -> Path | None:
    """Return the bundled `uv` binary if available, otherwise fall back to PATH."""
    bundled = bundled_uv_path(root=root)
    if bundled is not None:
        return bundled
    found = shutil.which('uv')
    return Path(found) if found else None


def detect_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU is accessible via `nvidia-smi`."""
    smi = shutil.which('nvidia-smi')
    if not smi:
        return False
    try:
        proc = subprocess.run(
            [smi, '-L'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=3,
            check=False,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def is_current_python_stt_ready(profile_id: str = 'qwen3_asr') -> bool:
    """Return True when running from a non-frozen Python environment that already has the backend installed."""
    if is_frozen():
        return False
    profile = STT_RUNTIME_PROFILES.get(profile_id, STT_RUNTIME_PROFILES['qwen3_asr'])
    return importlib.util.find_spec(profile.probe_module) is not None


def read_stt_runtime_info(venv_dir: Path | None = None) -> dict | None:
    """Read metadata for an installed app-managed STT runtime, if ready."""
    target = stt_venv_dir() if venv_dir is None else Path(venv_dir)
    marker = target / RUNTIME_READY_MARKER
    if not marker.is_file() or not stt_venv_python(target).is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def is_stt_runtime_installed(venv_dir: Path | None = None) -> bool:
    """Return True when the app-managed STT runtime venv is ready to execute."""
    return read_stt_runtime_info(venv_dir) is not None


def remove_stt_runtime(venv_dir: Path | None = None) -> None:
    """Remove the app-managed STT runtime venv directory."""
    target = stt_venv_dir() if venv_dir is None else Path(venv_dir)
    if target.exists():
        shutil.rmtree(target)


def _default_run_subprocess(
    cmd: list[str],
    *,
    is_cancelled: Callable[[], bool] | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    """Run a subprocess, streaming output lines and polling for cancellation."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    lines: list[str] = []
    try:
        while True:
            if is_cancelled is not None and is_cancelled():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeSetupCancelled('STT runtime setup cancelled by user.')
            line = proc.stdout.readline() if proc.stdout is not None else ''
            if line:
                cleaned = line.rstrip()
                if cleaned:
                    lines.append(cleaned)
                    LOG.info('[stt-runtime] %s', cleaned)
                    if log_cb is not None:
                        log_cb(cleaned)
            elif proc.poll() is not None:
                break
        rc = proc.wait()
        return rc, '\n'.join(lines)
    finally:
        if proc.stdout is not None:
            proc.stdout.close()


def write_error_log_txt(path: Path, title: str, lines: list[str]) -> Path:
    """Write a diagnostic error log report to a UTF-8 `.txt` file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f'=== {title} ===',
        f'Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}',
        f'Platform: {sys.platform}',
        f'Python: {sys.version.splitlines()[0]}',
        '',
    ]
    target.write_text('\n'.join(header + lines) + '\n', encoding='utf-8')
    return target


def setup_stt_runtime_sync(
    profile_id: str = 'qwen3_asr',
    *,
    venv_dir: Path | None = None,
    uv_bin: Path | None = None,
    use_cuda: bool | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    runner: Callable[[list[str]], tuple[int, str]] | None = None,
) -> Path:
    """Create `<data_dir>/stt-venv` using `uv` and install the selected local STT runtime."""
    profile = STT_RUNTIME_PROFILES.get(profile_id)
    if profile is None:
        raise ValueError(f'Unknown STT runtime profile: {profile_id}')

    uv = uv_bin if uv_bin is not None else find_uv_binary()
    if uv is None:
        raise FileNotFoundError(
            'uv binary not found. Install uv or use the official LiveDeck desktop bundle.'
        )

    target = stt_venv_dir() if venv_dir is None else Path(venv_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    py_exe = stt_venv_python(target)
    cuda = detect_nvidia_gpu() if use_cuda is None else bool(use_cuda)

    def _emit(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    def _run(cmd: list[str]) -> None:
        if is_cancelled is not None and is_cancelled():
            raise RuntimeSetupCancelled('STT runtime setup cancelled by user.')
        LOG.info('[stt-runtime] $ %s', ' '.join(cmd))
        if log_cb is not None:
            log_cb(f'$ {" ".join(cmd)}')
        if runner is not None:
            rc, out = runner(cmd)
            if out and log_cb is not None:
                for line in out.splitlines():
                    if line.strip():
                        log_cb(line.strip())
        else:
            rc, out = _default_run_subprocess(cmd, is_cancelled=is_cancelled, log_cb=log_cb)
        if rc != 0:
            snippet = out.strip().splitlines()[-1] if out.strip() else f'exit code {rc}'
            raise RuntimeError(f'Command failed ({cmd[0]}): {snippet}')

    _emit(10, 'venv')
    _run([str(uv), 'venv', '--python', STT_VENV_PYTHON_VERSION, '--clear', str(target)])

    if profile.needs_torch:
        _emit(35, 'torch_cuda' if cuda else 'torch_cpu')
        torch_backend = 'auto' if cuda else 'cpu'
        _run([
            str(uv),
            'pip',
            'install',
            '--python',
            str(py_exe),
            f'--torch-backend={torch_backend}',
            'torch',
            'torchaudio',
            *profile.packages,
        ])
    else:
        _emit(60, 'packages')
        _run([str(uv), 'pip', 'install', '--python', str(py_exe), *profile.packages])

    marker = target / RUNTIME_READY_MARKER
    meta = {
        'profile': profile.id,
        'device': 'cuda' if cuda else 'cpu',
        'installed_at': datetime.now(timezone.utc).isoformat(),
    }
    marker.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    _emit(100, 'done')
    return py_exe


class SttRuntimeSetupWorker(QThread):
    """Background Qt worker that builds the managed local STT runtime via `uv`."""

    progress = Signal(int, str)
    log_line = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        profile_id: str = 'qwen3_asr',
        *,
        venv_dir: Path | None = None,
        uv_bin: Path | None = None,
        use_cuda: bool | None = None,
        runner: Callable[[list[str]], tuple[int, str]] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._profile_id = profile_id
        self._venv_dir = venv_dir
        self._uv_bin = uv_bin
        self._use_cuda = use_cuda
        self._runner = runner
        self._cancel_requested = False
        self.log_lines: list[str] = []

    def cancel(self) -> None:
        self._cancel_requested = True

    def _record_log(self, line: str) -> None:
        self.log_lines.append(line)
        self.log_line.emit(line)

    def run(self) -> None:
        try:
            py_exe = setup_stt_runtime_sync(
                self._profile_id,
                venv_dir=self._venv_dir,
                uv_bin=self._uv_bin,
                use_cuda=self._use_cuda,
                progress_cb=lambda pct, stage: self.progress.emit(pct, stage),
                log_cb=self._record_log,
                is_cancelled=lambda: self._cancel_requested,
                runner=self._runner,
            )
            self.finished_ok.emit(str(py_exe))
        except RuntimeSetupCancelled:
            self.cancelled.emit()
        except Exception as exc:
            LOG.exception('[stt-runtime] Setup failed for profile %s: %s', self._profile_id, exc)
            self._record_log(f'ERROR: {exc}')
            self.failed.emit(str(exc))


def test_external_stt_connection(
    base_url: str,
    api_key: str = '',
    *,
    timeout_s: float = 8.0,
) -> tuple[bool, int, str]:
    """Verify reachability of an OpenAI-compatible external STT server."""
    url = base_url.strip().rstrip('/')
    if not url:
        return False, 0, 'Base URL is empty.'
    t0 = monotonic_ns()
    key = api_key.strip() or os.getenv('LIVEDECK_STT_API_KEY', '').strip()
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    probe_urls = [f'{url}/models']
    if url.endswith('/v1'):
        probe_urls.append(f'{url[:-3]}/health')
    probe_urls.append(f'{url}/health')
    last_err = ''
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=False) as client:
            for probe in probe_urls:
                resp = client.get(probe, headers=headers)
                elapsed_ms = int((monotonic_ns() - t0) // 1_000_000)
                if 200 <= resp.status_code < 300:
                    return True, elapsed_ms, ''
                if resp.status_code in (401, 403):
                    return False, elapsed_ms, f'HTTP {resp.status_code}: authentication failed.'
                if resp.status_code == 404:
                    last_err = f'HTTP 404 ({probe})'
                    continue
                return False, elapsed_ms, f'HTTP {resp.status_code}'
        elapsed_ms = int((monotonic_ns() - t0) // 1_000_000)
        # Server responded (404 on /models and /health) — reachable even if health endpoints are disabled.
        return True, elapsed_ms, last_err
    except (httpx.HTTPError, OSError, ValueError) as exc:
        elapsed_ms = int((monotonic_ns() - t0) // 1_000_000)
        return False, elapsed_ms, str(exc)


class ExternalSttServerManager(QObject):
    """Manage the lifecycle of an optional user-configured local STT HTTP server process."""

    state_changed = Signal(str)  # 'stopped' | 'starting' | 'running' | 'error'
    log_line = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        parent=None,
        *,
        health_check_fn: Callable[[str], bool] | None = None,
        startup_timeout_s: float = 60.0,
    ):
        super().__init__(parent)
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._on_output)
        self._process.started.connect(self._on_started)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_process_error)
        self._health_timer = QTimer(self)
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self._poll_health)
        self._health_check_fn = health_check_fn
        self._startup_timeout_s = startup_timeout_s
        self._base_url = ''
        self._started_at = 0.0
        self._stopping = False
        self._state = 'stopped'
        self._logs: deque[str] = deque(maxlen=120)

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    @property
    def recent_logs(self) -> list[str]:
        return list(self._logs)

    def _set_state(self, new_state: str) -> None:
        if new_state != self._state:
            self._state = new_state
            self.state_changed.emit(new_state)

    def start(self, command: str, *, base_url: str = '') -> None:
        cmd_text = command.strip()
        if not cmd_text:
            self._set_state('error')
            self.error_occurred.emit('Server launch command is empty.')
            return
        if self.is_running:
            self.stop()
        try:
            argv = shlex.split(cmd_text, posix=(sys.platform != 'win32'))
        except ValueError as exc:
            self._set_state('error')
            self.error_occurred.emit(f'Invalid command syntax: {exc}')
            return
        if not argv:
            self._set_state('error')
            self.error_occurred.emit('Server launch command is empty.')
            return
        self._stopping = False
        self._base_url = base_url.strip()
        self._started_at = monotonic()
        self._logs.clear()
        self._set_state('starting')
        self._process.start(argv[0], argv[1:])

    def stop(self) -> None:
        self._stopping = True
        self._health_timer.stop()
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.terminate()
            if not self._process.waitForFinished(1000):
                self._process.kill()
                self._process.waitForFinished(1000)
        self._set_state('stopped')

    def _on_started(self) -> None:
        if self._base_url:
            self._health_timer.start()
            self._poll_health()
        else:
            self._set_state('running')

    def _poll_health(self) -> None:
        if self._stopping or not self.is_running:
            self._health_timer.stop()
            return
        ok = False
        if self._health_check_fn is not None:
            try:
                ok = bool(self._health_check_fn(self._base_url))
            except Exception:
                ok = False
        else:
            ok, _, _ = test_external_stt_connection(self._base_url, timeout_s=1.0)
        if ok:
            self._health_timer.stop()
            self._set_state('running')
        elif (monotonic() - self._started_at) >= self._startup_timeout_s:
            self._health_timer.stop()
            self._set_state('running')

    def _on_output(self) -> None:
        raw = bytes(self._process.readAllStandardOutput()).decode('utf-8', errors='replace')
        for line in raw.splitlines():
            self._logs.append(line)
            self.log_line.emit(line)

    def _on_finished(self, exit_code: int, _exit_status) -> None:
        self._health_timer.stop()
        self._on_output()
        if self._stopping:
            self._set_state('stopped')
        else:
            self._set_state('error')
            self.error_occurred.emit(f'External STT server exited unexpectedly (code {exit_code}).')

    def _on_process_error(self, error) -> None:
        if self._stopping:
            return
        self._health_timer.stop()
        if error == QProcess.ProcessError.FailedToStart:
            self._set_state('error')
            self.error_occurred.emit('Failed to start external STT server command.')


# ---------------------------------------------------------------------------
# STT smoke test (one-shot transcription using bundled test WAV)
# ---------------------------------------------------------------------------

def stt_test_audio_path(language: str = 'auto', *, fallback_lang: str = 'en') -> Path:
    """Return the bundled 16kHz test WAV matching the selected STT or UI language."""
    lang = (language or '').strip().lower()
    if lang.startswith('ja'):
        code = 'ja'
    elif lang.startswith('en'):
        code = 'en'
    else:
        code = 'ja' if (fallback_lang or '').strip().lower().startswith('ja') else 'en'
    filename = f'stt_test_{code}.wav'
    candidates = (
        Path(__file__).resolve().parent / 'assets' / filename,
        bundle_root() / 'livedeck' / 'assets' / filename,
    )
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


class SttSmokeTestWorker(QThread):
    """Run `stt_worker --smoke-test <wav>` in a subprocess using the exact LocalSTT launcher."""

    finished_ok = Signal(dict)
    failed = Signal(str, str)  # (summary_error, full_log)

    def __init__(
        self,
        *,
        backend: str,
        local_model: str = '',
        language: str = 'auto',
        fallback_lang: str = 'en',
        api_base_url: str = '',
        api_model: str = '',
        api_key: str = '',
        wav_path: Path | None = None,
        timeout_s: float = 120.0,
        root: Path | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._backend = backend
        self._local_model = local_model
        self._language = language
        self._fallback_lang = fallback_lang
        self._api_base_url = api_base_url
        self._api_model = api_model
        self._api_key = api_key
        self._wav_path = wav_path
        self._timeout_s = timeout_s
        self._root = repo_root() if root is None else Path(root)
        self._cancelled = False
        self._proc: subprocess.Popen | None = None

    def cancel(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def run(self) -> None:
        wav = self._wav_path or stt_test_audio_path(self._language, fallback_lang=self._fallback_lang)
        if not wav.is_file():
            self.failed.emit(f'Test audio file not found: {wav}', f'Missing asset: {wav}')
            return

        try:
            from .stt_client import LocalSTT
            helper = LocalSTT(self._root)
            helper.set_stt_options(
                backend=self._backend,
                local_model=self._local_model,
                language=self._language,
                api_base_url=self._api_base_url,
                api_model=self._api_model,
                api_key=self._api_key,
            )
            cmd = [*helper.command, '--smoke-test', str(wav)]
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}', f'Failed to build STT command: {exc}')
            return

        env = os.environ.copy()
        env['PYTHONPATH'] = str(stt_worker_pythonpath(self._root))
        if self._api_key:
            env['LIVEDECK_STT_API_KEY'] = self._api_key
        else:
            env.pop('LIVEDECK_STT_API_KEY', None)

        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self._root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8',
                errors='replace',
            )
            try:
                stdout, stderr = self._proc.communicate(timeout=self._timeout_s)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                stdout, stderr = self._proc.communicate()
                if self._cancelled:
                    self.failed.emit('Cancelled', stderr or '')
                    return
                full_log = f'Command: {" ".join(cmd)}\n\nSTDOUT:\n{stdout}\n\nSTDERR:\n{stderr}'
                self.failed.emit(f'Timed out after {int(self._timeout_s)}s', full_log)
                return

            if self._cancelled:
                self.failed.emit('Cancelled', stderr or '')
                return

            parsed = None
            for line in reversed((stdout or '').splitlines()):
                s = line.strip()
                if s.startswith('{') and s.endswith('}'):
                    try:
                        parsed = json.loads(s)
                        break
                    except json.JSONDecodeError:
                        continue

            full_log = (
                f'Command: {" ".join(cmd)}\n'
                f'Exit code: {self._proc.returncode}\n\n'
                f'STDOUT:\n{stdout}\n\n'
                f'STDERR:\n{stderr}'
            )
            if isinstance(parsed, dict) and parsed.get('ok'):
                self.finished_ok.emit(parsed)
                return
            if isinstance(parsed, dict) and parsed.get('error'):
                self.failed.emit(str(parsed['error']), full_log)
                return
            err_tail = next((ln.strip() for ln in reversed((stderr or '').splitlines()) if ln.strip()), '')
            summary = err_tail or f'STT worker exited with code {self._proc.returncode}'
            self.failed.emit(summary, full_log)
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}', f'Command: {" ".join(cmd)}\nError: {exc}')
        finally:
            self._proc = None
