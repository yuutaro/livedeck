"""Catalog of bundled sample workspaces and on-demand demo audio downloader."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

import httpx
from PySide6.QtCore import QThread, Signal

from .paths import cache_dir, repo_root, workspaces_dir

LOG = logging.getLogger(__name__)

DEFAULT_DEMO_ASSETS_BASE_URL = (
    'https://github.com/yuutaro/livedeck/releases/download/demo-assets-v1'
)


@dataclass(frozen=True, slots=True)
class DemoAudioPreset:
    preset_id: str
    session_id: str
    duration_min: int
    turn_count: int
    approx_mb: int
    zip_filename: str
    sha256: str = ''
    recommended: bool = False


@dataclass(frozen=True, slots=True)
class SampleWorkspaceSpec:
    sample_id: str
    lang: str
    source_relpath: str
    default_dirname: str
    presets: tuple[DemoAudioPreset, ...]


SAMPLE_WORKSPACES: tuple[SampleWorkspaceSpec, ...] = (
    SampleWorkspaceSpec(
        sample_id='niihama-beverage-ja',
        lang='ja',
        source_relpath='examples/workspaces/niihama-beverage-ja',
        default_dirname='niihama-beverage-ja',
        presets=(
            DemoAudioPreset(
                preset_id='quick',
                session_id='2027-04-15_05-30-00-quick',
                duration_min=2,
                turn_count=10,
                approx_mb=9,
                zip_filename='niihama-beverage-ja-quick.zip',
                sha256='35821175ba14d09a8143283a4663ca6069f945a2fa221b2b3ebd2185fd61e96a',
                recommended=True,
            ),
            DemoAudioPreset(
                preset_id='demo1',
                session_id='2027-04-15_05-30-00-demo1',
                duration_min=20,
                turn_count=84,
                approx_mb=93,
                zip_filename='niihama-beverage-ja-demo1.zip',
                sha256='99ffe4c90dd6efa550367bfebc25654083111b96f72cde39bace68f1fea7e40c',
                recommended=False,
            ),
        ),
    ),
    SampleWorkspaceSpec(
        sample_id='niihama-beverage-en',
        lang='en',
        source_relpath='examples/workspaces/niihama-beverage-en',
        default_dirname='niihama-beverage-en',
        presets=(
            DemoAudioPreset(
                preset_id='quick',
                session_id='2027-04-15_05-30-00-quick',
                duration_min=2,
                turn_count=10,
                approx_mb=8,
                zip_filename='niihama-beverage-en-quick.zip',
                sha256='4ede7c0d44ca8ad15917c5db149fd91572d1297c09be8a2f3d20a364fabc8c7e',
                recommended=True,
            ),
            DemoAudioPreset(
                preset_id='demo1',
                session_id='2027-04-15_05-30-00-demo1',
                duration_min=20,
                turn_count=84,
                approx_mb=89,
                zip_filename='niihama-beverage-en-demo1.zip',
                sha256='14e6c68fe13c7128fa7260f4029a215e8f0096c64e0a71690638c3734beb5fde',
                recommended=False,
            ),
        ),
    ),
)

_BY_ID: dict[str, SampleWorkspaceSpec] = {s.sample_id: s for s in SAMPLE_WORKSPACES}


def list_sample_workspaces() -> tuple[SampleWorkspaceSpec, ...]:
    return SAMPLE_WORKSPACES


def get_sample_workspace(sample_id: str) -> SampleWorkspaceSpec | None:
    return _BY_ID.get((sample_id or '').strip())


def default_sample_for_language(lang: str) -> SampleWorkspaceSpec:
    code = (lang or '').strip().lower()
    if code.startswith('ja'):
        return _BY_ID['niihama-beverage-ja']
    return _BY_ID['niihama-beverage-en']


def get_demo_preset(sample_id: str, preset_id: str) -> DemoAudioPreset | None:
    spec = get_sample_workspace(sample_id)
    if spec is None:
        return None
    for p in spec.presets:
        if p.preset_id == preset_id:
            return p
    return None


def sample_workspace_source_dir(sample_id: str, *, root: Path | None = None) -> Path:
    spec = get_sample_workspace(sample_id)
    if spec is None:
        raise ValueError(f'Unknown sample workspace: {sample_id}')
    if root is not None:
        return Path(root) / spec.source_relpath
    repo_candidate = repo_root() / spec.source_relpath
    if repo_candidate.is_dir():
        return repo_candidate
    pkg_candidate = Path(__file__).resolve().parent / 'sample_workspaces' / spec.default_dirname
    if pkg_candidate.is_dir():
        return pkg_candidate
    return repo_candidate


def import_sample_workspace(
    sample_id: str,
    dest_root: Path | None = None,
    *,
    root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Copy a bundled sample workspace into the user's workspaces directory."""
    spec = get_sample_workspace(sample_id)
    if spec is None:
        raise ValueError(f'Unknown sample workspace: {sample_id}')
    src = sample_workspace_source_dir(sample_id, root=root)
    if not src.is_dir():
        raise FileNotFoundError(f'Sample workspace not found: {src}')
    ws_root = workspaces_dir() if dest_root is None else Path(dest_root)
    ws_root.mkdir(parents=True, exist_ok=True)
    dest = ws_root / spec.default_dirname
    if dest.exists():
        if not overwrite:
            return dest
        shutil.rmtree(dest)

    def _ignore(_dirpath: str, names: list[str]) -> set[str]:
        return {n for n in names if n.lower().endswith('.wav') or n == '__pycache__'}

    shutil.copytree(src, dest, ignore=_ignore)
    return dest


def demo_audio_cache_dir(sample_id: str, preset_id: str, *, cache_root: Path | None = None) -> Path:
    base = cache_dir() if cache_root is None else Path(cache_root)
    return base / 'demo-audio' / sample_id / preset_id


def demo_audio_download_url(sample_id: str, preset_id: str, *, base_url: str | None = None) -> str:
    preset = get_demo_preset(sample_id, preset_id)
    if preset is None:
        raise ValueError(f'Unknown demo audio preset: {sample_id}/{preset_id}')
    root_url = (
        base_url
        if base_url is not None
        else os.getenv('LIVEDECK_DEMO_ASSETS_BASE_URL', '').strip() or DEFAULT_DEMO_ASSETS_BASE_URL
    ).rstrip('/')
    return f'{root_url}/{preset.zip_filename}'


def _check_audio_triplet(directory: Path) -> tuple[Path, Path, Path | None] | None:
    interviewer = directory / 'interviewer.wav'
    applicant = directory / 'applicant.wav'
    if interviewer.is_file() and applicant.is_file():
        mixed = directory / 'mixed.wav'
        return (interviewer, applicant, mixed if mixed.is_file() else None)
    return None


def resolve_demo_audio(
    sample_id: str,
    preset_id: str,
    *,
    cache_root: Path | None = None,
    root: Path | None = None,
) -> tuple[Path, Path, Path | None] | None:
    """Return `(interviewer.wav, applicant.wav, mixed.wav | None)` if locally available."""
    preset = get_demo_preset(sample_id, preset_id)
    if preset is None:
        return None
    # 1. Downloaded cache directory
    cached = _check_audio_triplet(demo_audio_cache_dir(sample_id, preset_id, cache_root=cache_root))
    if cached is not None:
        return cached
    # 2. Explicit environment override directory (useful for local testing / offline demos)
    env_dir = os.getenv('LIVEDECK_DEMO_AUDIO_DIR', '').strip()
    if env_dir:
        for candidate in (
            Path(env_dir) / sample_id / preset.session_id,
            Path(env_dir) / sample_id / preset_id,
        ):
            found = _check_audio_triplet(candidate)
            if found is not None:
                return found
    # 3. Dev repo artifacts/audio fallback (not present in frozen bundles)
    base = repo_root() if root is None else Path(root)
    dev_dir = base / 'artifacts' / 'audio' / sample_id / preset.session_id
    return _check_audio_triplet(dev_dir)


def list_available_demo_presets(
    sample_id: str,
    *,
    cache_root: Path | None = None,
    root: Path | None = None,
) -> list[DemoAudioPreset]:
    spec = get_sample_workspace(sample_id)
    if spec is None:
        return []
    return [
        p for p in spec.presets
        if resolve_demo_audio(sample_id, p.preset_id, cache_root=cache_root, root=root) is not None
    ]


class DemoAudioDownloadCancelled(Exception):
    """Raised when the user cancels a demo audio download."""


def download_demo_audio_sync(
    sample_id: str,
    preset_id: str,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    url_override: str | None = None,
    cache_root: Path | None = None,
    timeout_s: float = 120.0,
) -> tuple[Path, Path, Path | None]:
    """Download and extract a demo audio ZIP archive into the cache directory."""
    preset = get_demo_preset(sample_id, preset_id)
    if preset is None:
        raise ValueError(f'Unknown demo audio preset: {sample_id}/{preset_id}')
    url = url_override or demo_audio_download_url(sample_id, preset_id)
    target_dir = demo_audio_cache_dir(sample_id, preset_id, cache_root=cache_root)
    target_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix='livedeck-demo-dl-') as tmp:
        zip_path = Path(tmp) / preset.zip_filename
        hasher = hashlib.sha256()
        with httpx.Client(follow_redirects=True, timeout=timeout_s) as client:
            with client.stream('GET', url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get('content-length') or 0)
                downloaded = 0
                with zip_path.open('wb') as fh:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if cancel_check is not None and cancel_check():
                            raise DemoAudioDownloadCancelled('Download cancelled')
                        if not chunk:
                            continue
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(downloaded, total)

        if preset.sha256 and not url_override and hasher.hexdigest().lower() != preset.sha256.lower():
            raise ValueError(
                f'Checksum mismatch for {preset.zip_filename}: '
                f'expected {preset.sha256}, got {hasher.hexdigest()}'
            )

        extracted: dict[str, Path] = {}
        wanted = {'interviewer.wav', 'applicant.wav', 'mixed.wav'}
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                if name not in wanted:
                    continue
                dest_file = target_dir / name
                tmp_file = target_dir / f'.{name}.tmp'
                with zf.open(member, 'r') as src_f, tmp_file.open('wb') as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                tmp_file.replace(dest_file)
                extracted[name] = dest_file

        if 'interviewer.wav' not in extracted or 'applicant.wav' not in extracted:
            raise ValueError(
                f'Archive {preset.zip_filename} is missing required interviewer.wav / applicant.wav'
            )

    triplet = _check_audio_triplet(target_dir)
    if triplet is None:
        raise RuntimeError(f'Extracted audio files missing in {target_dir}')
    return triplet


class DemoAudioDownloadWorker(QThread):
    """Background Qt thread for downloading a demo audio preset."""

    progress = Signal(int, int)  # (downloaded_bytes, total_bytes)
    finished_ok = Signal(str, str)  # (sample_id, preset_id)
    failed = Signal(str)

    def __init__(
        self,
        sample_id: str,
        preset_id: str,
        *,
        url_override: str | None = None,
        cache_root: Path | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._sample_id = sample_id
        self._preset_id = preset_id
        self._url_override = url_override
        self._cache_root = cache_root
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            download_demo_audio_sync(
                self._sample_id,
                self._preset_id,
                progress_cb=lambda d, t: self.progress.emit(int(d), int(t)),
                cancel_check=lambda: self._cancelled,
                url_override=self._url_override,
                cache_root=self._cache_root,
            )
            self.finished_ok.emit(self._sample_id, self._preset_id)
        except DemoAudioDownloadCancelled:
            self.failed.emit('Cancelled')
        except Exception as exc:
            LOG.exception('[demo-audio] Download failed for %s/%s: %s', self._sample_id, self._preset_id, exc)
            self.failed.emit(f'{type(exc).__name__}: {exc}')
