"""Local STT model catalog and on-demand HuggingFace downloader with progress & cancellation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
import threading
import time
import traceback

from PySide6.QtCore import QThread, Signal

from .paths import models_dir

LOG = logging.getLogger(__name__)

_DOWNLOADING_MARKER = '.livedeck_downloading'
_WEIGHT_PATTERNS = ('*.safetensors', 'model.bin', 'pytorch_model*.bin', '*.onnx')


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    repo_id: str
    local_dirname: str
    backend_id: str
    approx_size_mb: int
    recommended: bool = False
    languages: tuple[str, ...] = ()
    required_files: tuple[str, ...] = ('config.json',)


MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id='qwen3-asr-1.7b',
        repo_id='Qwen/Qwen3-ASR-1.7B',
        local_dirname='Qwen3-ASR-1.7B',
        backend_id='qwen3_asr',
        approx_size_mb=3400,
        recommended=True,
    ),
    ModelSpec(
        id='qwen3-asr-0.6b',
        repo_id='Qwen/Qwen3-ASR-0.6B',
        local_dirname='Qwen3-ASR-0.6B',
        backend_id='qwen3_asr',
        approx_size_mb=1200,
    ),
    ModelSpec(
        id='kotoba-whisper-v2.0-faster',
        repo_id='kotoba-tech/kotoba-whisper-v2.0-faster',
        local_dirname='kotoba-whisper-v2.0-faster',
        backend_id='faster_whisper',
        approx_size_mb=1500,
        languages=('ja',),
    ),
    ModelSpec(
        id='kotoba-whisper-v2.0',
        repo_id='kotoba-tech/kotoba-whisper-v2.0',
        local_dirname='kotoba-whisper-v2.0',
        backend_id='kotoba',
        approx_size_mb=1500,
        languages=('ja',),
    ),
)

_CATALOG_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODEL_CATALOG}


def list_models() -> tuple[ModelSpec, ...]:
    return MODEL_CATALOG


def get_model_spec(model_id: str) -> ModelSpec:
    spec = _CATALOG_BY_ID.get(model_id)
    if spec is None:
        available = ', '.join(_CATALOG_BY_ID)
        raise ValueError(f'Unknown model ID: {model_id} (available: {available})')
    return spec


def default_model_for_backend(backend_id: str) -> ModelSpec | None:
    for spec in MODEL_CATALOG:
        if spec.backend_id == backend_id and spec.recommended:
            return spec
    for spec in MODEL_CATALOG:
        if spec.backend_id == backend_id:
            return spec
    return None


def model_dir_for(model_id: str, *, root: Path | None = None) -> Path:
    spec = get_model_spec(model_id)
    base = models_dir() if root is None else Path(root)
    return base / spec.local_dirname


def is_model_installed(model_id: str, *, root: Path | None = None) -> bool:
    """Return True when the model directory is present, complete, and contains weights."""
    spec = get_model_spec(model_id)
    target = model_dir_for(model_id, root=root)
    if not target.is_dir() or target.is_symlink():
        return False
    if (target / _DOWNLOADING_MARKER).exists():
        return False
    for req in spec.required_files:
        if not (target / req).is_file():
            return False
    return any(any(target.glob(pattern)) for pattern in _WEIGHT_PATTERNS)


def installed_model_size_bytes(model_id: str, *, root: Path | None = None) -> int:
    target = model_dir_for(model_id, root=root)
    if not target.is_dir() or target.is_symlink():
        return 0
    total = 0
    for path in target.rglob('*'):
        if path.is_file() and not path.is_symlink():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def delete_model(model_id: str, *, root: Path | None = None) -> bool:
    """Delete a locally downloaded model directory. Returns True if removed."""
    target = model_dir_for(model_id, root=root)
    if not target.exists():
        return False
    if target.is_symlink():
        raise ValueError(f'Refusing to delete symlinked model path: {target}')
    shutil.rmtree(target)
    return True


def format_size_mb(size_bytes: int) -> str:
    if size_bytes <= 0:
        return '0 MB'
    mb = size_bytes / (1024 * 1024)
    if mb >= 1024:
        return f'{mb / 1024:.2f} GB'
    return f'{mb:.0f} MB'


class ModelDownloadCancelled(RuntimeError):
    """Raised internally when a user cancels an active model download."""


ProgressCallback = Callable[[int, int, str], None]


def _dir_size_bytes(directory: Path) -> int:
    """Return total bytes currently written under `directory` (including HF incomplete cache files)."""
    total = 0
    try:
        for root_str, _dirs, files in os.walk(directory):
            for fname in files:
                if fname == _DOWNLOADING_MARKER:
                    continue
                try:
                    total += (Path(root_str) / fname).stat().st_size
                except OSError:
                    continue
    except OSError:
        return 0
    return total


def _estimate_total_bytes(spec: ModelSpec, *, query_hub: bool = True) -> int:
    """Query exact total repo bytes via HfApi (falling back to `spec.approx_size_mb`)."""
    fallback = max(1, int(spec.approx_size_mb * 1024 * 1024))
    if not query_hub:
        return fallback
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(spec.repo_id, files_metadata=True, timeout=5.0)
        sizes = [int(getattr(s, 'size', 0) or 0) for s in (getattr(info, 'siblings', None) or ())]
        total = sum(sz for sz in sizes if sz > 0)
        if total > 0:
            return total
    except Exception:
        pass
    return fallback


def _make_progress_tqdm_class(
    cancel_event: threading.Event,
    on_progress: ProgressCallback | None,
    *,
    has_byte_bar: list[bool] | None = None,
    prefer_disk_poll: list[bool] | None = None,
):
    """Build a tqdm-compatible progress class for `huggingface_hub.snapshot_download`."""
    lock = threading.Lock()
    bars: dict[int, object] = {}  # id -> _CancelableProgressTqdm instance
    next_id = [0]

    def _emit() -> None:
        if on_progress is None:
            return
        with lock:
            instances = list(bars.values())
            byte_bars = [b for b in instances if b._is_bytes and int(b.total or 0) > 0]
            if byte_bars:
                if has_byte_bar is not None:
                    has_byte_bar[0] = True
                done = sum(int(b.n or 0) for b in byte_bars)
                total = sum(int(b.total or 0) for b in byte_bars)
                raw_desc = str(byte_bars[-1].desc or '')
                low = raw_desc.lower()
                if 'reconstruct' in low or 'incomplete total' in low or low.startswith('downloading bytes'):
                    has_dual_xet = (
                        len(byte_bars) >= 2
                        and any('reconstruct' in str(b.desc or '').lower() for b in byte_bars)
                        and any('download' in str(b.desc or '').lower() for b in byte_bars)
                    )
                    divisor = 2 if has_dual_xet else 1
                    desc = f'{format_size_mb(done // divisor)} / {format_size_mb(total // divisor)}'
                else:
                    desc = raw_desc
            else:
                if prefer_disk_poll is not None and prefer_disk_poll[0]:
                    return
                file_bars = [b for b in instances if int(b.total or 0) > 0]
                if not file_bars:
                    return
                done = sum(int(b.n or 0) for b in file_bars)
                total = sum(int(b.total or 0) for b in file_bars)
                desc = file_bars[-1].desc
        on_progress(int(done), int(total), str(desc or ''))

    class _CancelableProgressTqdm:
        _lock = threading.RLock()

        def __init__(self, iterable=None, *args, **kwargs):
            del args
            if cancel_event.is_set():
                raise ModelDownloadCancelled('Download cancelled.')
            self._iterable = iterable
            self.total = int(kwargs.get('total') or 0)
            self.n = int(kwargs.get('initial') or 0)
            self.desc = str(kwargs.get('desc') or '')
            unit = str(kwargs.get('unit') or '')
            self._unit = unit or 'it'
            self._start_t = time.monotonic()
            self._is_bytes = unit.upper() in ('B', 'BYTES') or bool(kwargs.get('unit_scale'))
            self.disable = bool(kwargs.get('disable', False))
            with lock:
                self._id = next_id[0]
                next_id[0] += 1
                bars[self._id] = self
            _emit()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()
            return False

        def __iter__(self):
            if self._iterable is None:
                return
            for item in self._iterable:
                if cancel_event.is_set():
                    raise ModelDownloadCancelled('Download cancelled.')
                yield item
                self.update(1)

        def update(self, n: int | float | None = 1):
            if cancel_event.is_set():
                raise ModelDownloadCancelled('Download cancelled.')
            if n:
                self.n += int(n)
            _emit()

        def set_description(self, desc: str = '', refresh: bool = True):
            del refresh
            self.desc = str(desc or '')
            _emit()

        def set_description_str(self, desc: str = '', refresh: bool = True):
            self.set_description(desc, refresh=refresh)

        def set_postfix(self, ordered_dict=None, refresh: bool = True, **kwargs):
            del ordered_dict, refresh, kwargs

        def set_postfix_str(self, s: str = '', refresh: bool = True):
            del s, refresh

        @property
        def format_dict(self) -> dict:
            elapsed = max(0.0, time.monotonic() - self._start_t)
            rate = (self.n / elapsed) if elapsed > 0 and self.n > 0 else None
            return {
                'n': self.n,
                'total': self.total,
                'elapsed': elapsed,
                'rate': rate,
                'unit': self._unit,
            }

        def reset(self, total: int | None = None):
            self.n = 0
            if total is not None:
                self.total = int(total)
            _emit()

        def refresh(self, nolock: bool = False, lock_args=None):
            del nolock, lock_args
            _emit()

        def clear(self, nolock: bool = False):
            del nolock

        def display(self, msg=None, pos=None):
            del msg, pos

        def unpause(self):
            pass

        @classmethod
        def write(cls, s: str, file=None, end: str = '\n', nolock: bool = False):
            del s, file, end, nolock

        def close(self):
            pass

        @classmethod
        def get_lock(cls):
            return cls._lock

        @classmethod
        def set_lock(cls, new_lock):
            cls._lock = new_lock

    return _CancelableProgressTqdm


def download_model_sync(
    model_id: str,
    *,
    root: Path | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    snapshot_download_fn=None,
) -> Path:
    """Download a model into `models_dir()` with resume, progress reporting, and cancellation."""
    spec = get_model_spec(model_id)
    target = model_dir_for(model_id, root=root)
    if target.is_symlink():
        raise ValueError(f'Model directory must not be a symlink: {target}')
    target.mkdir(parents=True, exist_ok=True)
    marker = target / _DOWNLOADING_MARKER
    marker.write_text('downloading\n', encoding='utf-8')

    ev = cancel_event if cancel_event is not None else threading.Event()
    use_real_hub = snapshot_download_fn is None
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download
        snapshot_download_fn = snapshot_download

    has_byte_bar = [False]
    prefer_disk_poll = [False]
    last_log_bucket = [-1]
    last_log_t = [0.0]

    def _logged_progress(done: int, total: int, detail: str) -> None:
        if total > 0:
            pct = max(0, min(100, int(done * 100 // total)))
            bucket = pct // 10
            now = time.monotonic()
            if bucket > last_log_bucket[0] or (now - last_log_t[0] >= 5.0 and pct < 100):
                last_log_bucket[0] = max(last_log_bucket[0], bucket)
                last_log_t[0] = now
                LOG.info('[model-dl] %s: %d%% (%s)', model_id, pct, detail)
        if on_progress is not None:
            on_progress(done, total, detail)

    LOG.info('[model-dl] Starting download: %s (%s) -> %s', model_id, spec.repo_id, target)
    tqdm_cls = _make_progress_tqdm_class(
        ev,
        _logged_progress,
        has_byte_bar=has_byte_bar,
        prefer_disk_poll=prefer_disk_poll,
    )

    stop_poll = threading.Event()
    poll_thread: threading.Thread | None = None
    total_bytes = _estimate_total_bytes(spec, query_hub=use_real_hub) if on_progress is not None else 0
    if on_progress is not None and use_real_hub and total_bytes > 0:
        prefer_disk_poll[0] = True

        def _poll_disk_progress() -> None:
            last_done = -1
            while not stop_poll.wait(0.4):
                if ev.is_set() or has_byte_bar[0]:
                    return
                done = _dir_size_bytes(target)
                if done != last_done and done > 0:
                    last_done = done
                    clamped = min(done, max(1, total_bytes - 1))
                    done_gb = clamped / (1024 ** 3)
                    total_gb = total_bytes / (1024 ** 3)
                    _logged_progress(clamped, total_bytes, f'{done_gb:.2f} / {total_gb:.2f} GB')

        poll_thread = threading.Thread(target=_poll_disk_progress, daemon=True)
        poll_thread.start()

    try:
        snapshot_download_fn(
            repo_id=spec.repo_id,
            local_dir=str(target),
            tqdm_class=tqdm_cls,
        )
    except ModelDownloadCancelled:
        LOG.info('[model-dl] Cancelled: %s', model_id)
        raise
    finally:
        stop_poll.set()
        if poll_thread is not None:
            poll_thread.join(timeout=1.0)
    if ev.is_set():
        LOG.info('[model-dl] Cancelled: %s', model_id)
        raise ModelDownloadCancelled('Download cancelled.')
    if on_progress is not None and prefer_disk_poll[0] and not has_byte_bar[0] and total_bytes > 0:
        total_gb = total_bytes / (1024 ** 3)
        _logged_progress(total_bytes, total_bytes, f'{total_gb:.2f} / {total_gb:.2f} GB')
    marker.unlink(missing_ok=True)
    LOG.info('[model-dl] Completed: %s -> %s', model_id, target)
    return target


class ModelDownloadWorker(QThread):
    """Background QThread running `download_model_sync` with PySide6 progress/cancel signals."""

    progress = Signal(str, object, object, str)  # (model_id, done, total, detail) — object avoids 32-bit int overflow (>2.1GB)
    finished_ok = Signal(str, str)         # (model_id, local_dir_str)
    cancelled = Signal(str)                # (model_id,)
    failed = Signal(str, str)              # (model_id, error_message)

    def __init__(
        self,
        model_id: str,
        *,
        root: Path | None = None,
        snapshot_download_fn=None,
        parent=None,
    ):
        super().__init__(parent)
        self.model_id = model_id
        self._root = root
        self._snapshot_download_fn = snapshot_download_fn
        self._cancel_event = threading.Event()
        self.last_error_details: list[str] = []

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        def _on_progress(done: int, total: int, detail: str) -> None:
            self.progress.emit(self.model_id, done, total, detail)

        try:
            path = download_model_sync(
                self.model_id,
                root=self._root,
                cancel_event=self._cancel_event,
                on_progress=_on_progress,
                snapshot_download_fn=self._snapshot_download_fn,
            )
        except ModelDownloadCancelled:
            self.cancelled.emit(self.model_id)
        except Exception as exc:
            LOG.exception('[model-dl] Download failed for %s: %s', self.model_id, exc)
            self.last_error_details = [
                f'Model ID: {self.model_id}',
                f'Error: {exc}',
                '',
                traceback.format_exc().rstrip(),
            ]
            self.failed.emit(self.model_id, str(exc))
        else:
            self.finished_ok.emit(self.model_id, str(path))
