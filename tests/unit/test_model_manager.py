"""Unit and GUI tests for local STT model catalog, HuggingFace downloader, and ModelManagerWidget."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest
from PySide6.QtCore import QEventLoop, QTimer

from livedeck.model_manager import (
    ModelDownloadCancelled,
    ModelDownloadWorker,
    default_model_for_backend,
    delete_model,
    download_model_sync,
    format_size_mb,
    get_model_spec,
    installed_model_size_bytes,
    is_model_installed,
    list_models,
    model_dir_for,
)
from livedeck.model_manager_view import ModelManagerWidget


def test_catalog_and_installation_detection(tmp_path: Path):
    specs = list_models()
    assert any(s.id == 'qwen3-asr-1.7b' and s.recommended for s in specs)
    assert default_model_for_backend('qwen3_asr').id == 'qwen3-asr-1.7b'
    assert default_model_for_backend('faster_whisper').id == 'kotoba-whisper-v2.0-faster'
    with pytest.raises(ValueError, match='Unknown model ID'):
        get_model_spec('nonexistent-model')

    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is False
    target = model_dir_for('qwen3-asr-0.6b', root=tmp_path)
    target.mkdir(parents=True)
    # Missing weights -> not installed
    (target / 'config.json').write_text('{}', encoding='utf-8')
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is False

    # Add weights -> installed
    (target / 'model.safetensors').write_bytes(b'x' * 2048)
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is True
    assert installed_model_size_bytes('qwen3-asr-0.6b', root=tmp_path) >= 2048

    # Downloading marker present -> treated as incomplete/not installed
    (target / '.livedeck_downloading').write_text('downloading\n', encoding='utf-8')
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is False
    (target / '.livedeck_downloading').unlink()
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is True

    assert delete_model('qwen3-asr-0.6b', root=tmp_path) is True
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is False
    assert delete_model('qwen3-asr-0.6b', root=tmp_path) is False
    assert format_size_mb(0) == '0 MB'
    assert format_size_mb(1536 * 1024 * 1024) == '1.50 GB'


def test_download_model_sync_progress_and_cancel(tmp_path: Path):
    progress_events: list[tuple[int, int, str]] = []

    def fake_snapshot_ok(*, repo_id: str, local_dir: str, tqdm_class):
        assert repo_id == 'Qwen/Qwen3-ASR-0.6B'
        out = Path(local_dir)
        bar = tqdm_class(total=1000, desc='model.safetensors', unit='B', unit_scale=True)
        bar.update(400)
        bar.update(600)
        bar.close()
        (out / 'config.json').write_text('{}', encoding='utf-8')
        (out / 'model.safetensors').write_bytes(b'0' * 1000)
        return local_dir

    path = download_model_sync(
        'qwen3-asr-0.6b',
        root=tmp_path,
        on_progress=lambda d, t, desc: progress_events.append((d, t, desc)),
        snapshot_download_fn=fake_snapshot_ok,
    )
    assert path == tmp_path / 'Qwen3-ASR-0.6B'
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is True
    assert progress_events[-1] == (1000, 1000, 'model.safetensors')

    # Cancellation via cancel_event stops immediately and leaves downloading marker
    cancel_ev = threading.Event()

    def fake_snapshot_cancel(*, repo_id: str, local_dir: str, tqdm_class):
        del repo_id, local_dir
        bar = tqdm_class(total=1000, desc='weights', unit='B', unit_scale=True)
        bar.update(200)
        cancel_ev.set()
        bar.update(200)

    with pytest.raises(ModelDownloadCancelled):
        download_model_sync(
            'qwen3-asr-1.7b',
            root=tmp_path,
            cancel_event=cancel_ev,
            snapshot_download_fn=fake_snapshot_cancel,
        )
    assert is_model_installed('qwen3-asr-1.7b', root=tmp_path) is False


def test_model_manager_widget_download_and_delete(qt_app, tmp_path: Path):
    def fake_snapshot(*, repo_id: str, local_dir: str, tqdm_class):
        del repo_id
        out = Path(local_dir)
        bar = tqdm_class(total=500, desc='model.safetensors', unit='B', unit_scale=True)
        bar.update(500)
        bar.close()
        (out / 'config.json').write_text('{}', encoding='utf-8')
        (out / 'model.safetensors').write_bytes(b'1' * 500)
        return local_dir

    widget = ModelManagerWidget(
        models_root=tmp_path,
        snapshot_download_fn=fake_snapshot,
        confirm_delete=False,
    )
    changed: list[str] = []
    loop = QEventLoop()
    widget.model_changed.connect(lambda mid: (changed.append(mid), loop.quit()))
    QTimer.singleShot(5000, loop.quit)

    widget.start_download('qwen3-asr-0.6b')
    loop.exec()

    assert changed == ['qwen3-asr-0.6b']
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is True
    assert widget._rows['qwen3-asr-0.6b']['del_btn'].isHidden() is False
    assert widget._rows['qwen3-asr-0.6b']['dl_btn'].isHidden() is True

    # Delete model via widget handler
    widget._delete_clicked('qwen3-asr-0.6b')
    assert is_model_installed('qwen3-asr-0.6b', root=tmp_path) is False
    assert changed == ['qwen3-asr-0.6b', 'qwen3-asr-0.6b']


def test_stt_backends_resolve_from_models_dir(tmp_path: Path, monkeypatch):
    from livedeck.stt import ASRConfig
    from livedeck.stt.backends import _resolve_qwen3_model_id

    monkeypatch.setenv('LIVEDECK_MODELS_DIR', str(tmp_path))
    target = tmp_path / 'Qwen3-ASR-0.6B'
    target.mkdir(parents=True)
    resolved = _resolve_qwen3_model_id(ASRConfig(model='0.6b'))
    assert resolved == str(target.resolve())


def test_cancelable_progress_tqdm_exposes_format_dict_for_hf_xet():
    from livedeck.model_manager import _make_progress_tqdm_class

    events: list[tuple[int, int, str]] = []
    has_byte_bar = [False]
    cls = _make_progress_tqdm_class(
        threading.Event(),
        lambda done, total, desc: events.append((done, total, desc)),
        has_byte_bar=has_byte_bar,
    )
    # Simulate huggingface_hub >= 1.33 Xet reporter: starts with total=0, then mutates bar.total directly.
    transfer = cls(total=0, unit='B', unit_scale=True, desc='Downloading bytes')
    reconstruct = cls(total=0, unit='B', unit_scale=True, desc='Reconstructing (incomplete total...)')
    transfer.total = 3_400_000_000
    reconstruct.total = 3_400_000_000
    reconstruct.refresh()
    transfer.update(1_700_000_000)
    reconstruct.update(1_700_000_000)

    assert has_byte_bar[0] is True
    done, total, desc = events[-1]
    assert done == 3_400_000_000
    assert total == 6_800_000_000
    assert 'Reconstructing' not in desc
    assert 'GB' in desc

    fd = transfer.format_dict
    assert fd['n'] == 1_700_000_000
    assert fd['total'] == 3_400_000_000
    assert fd['unit'] == 'B'
    assert 'rate' in fd
    transfer.set_postfix_str('1.0 MB/s', refresh=False)
