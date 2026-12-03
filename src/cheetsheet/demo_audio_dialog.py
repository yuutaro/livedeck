"""Dialog for downloading and launching sample workspace demo interview audio."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .i18n import tr
from .sample_catalog import (
    DemoAudioDownloadWorker,
    DemoAudioPreset,
    get_sample_workspace,
    resolve_demo_audio,
)


class _PresetRowCard(QFrame):
    def __init__(
        self,
        sample_id: str,
        preset: DemoAudioPreset,
        *,
        on_download: Callable[[str], None],
        on_cancel: Callable[[str], None],
        on_run: Callable[[str], None],
        cache_root: Path | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.sample_id = sample_id
        self.preset = preset
        self._cache_root = cache_root
        self._downloading = False

        self.setStyleSheet(
            'QFrame { background: #1a212b; border: 1px solid #2b3544; border-radius: 8px; }'
            'QLabel { border: none; background: transparent; }'
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        title_key = 'demo.preset_quick_title' if preset.preset_id == 'quick' else 'demo.preset_full_title'
        self.title_lbl = QLabel(
            tr(title_key, minutes=preset.duration_min, turns=preset.turn_count)
        )
        self.title_lbl.setStyleSheet('font-weight: 600; font-size: 13px;')
        head.addWidget(self.title_lbl)

        head.addStretch(1)
        self.status_badge = QLabel()
        self.status_badge.setStyleSheet(
            'padding: 2px 8px; border-radius: 9px; font-size: 11px; font-weight: 600;'
        )
        head.addWidget(self.status_badge)
        lay.addLayout(head)

        desc_key = 'demo.preset_quick_desc' if preset.preset_id == 'quick' else 'demo.preset_full_desc'
        self.desc_lbl = QLabel(tr(desc_key, mb=preset.approx_mb))
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet('color: #8f9baa; font-size: 12px;')
        lay.addWidget(self.desc_lbl)

        self.progress = QProgressBar()
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)
        self.progress.hide()
        lay.addWidget(self.progress)

        self.progress_lbl = QLabel('')
        self.progress_lbl.setStyleSheet('color: #7db4ff; font-size: 11px;')
        self.progress_lbl.hide()
        lay.addWidget(self.progress_lbl)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addStretch(1)
        self.download_btn = QPushButton(tr('demo.btn_download'))
        self.download_btn.setMinimumHeight(32)
        self.download_btn.clicked.connect(lambda: on_download(preset.preset_id))
        actions.addWidget(self.download_btn)

        self.cancel_btn = QPushButton(tr('common.cancel'))
        self.cancel_btn.setMinimumHeight(32)
        self.cancel_btn.clicked.connect(lambda: on_cancel(preset.preset_id))
        self.cancel_btn.hide()
        actions.addWidget(self.cancel_btn)

        self.run_btn = QPushButton(tr('demo.btn_run_this'))
        self.run_btn.setProperty('primary', True)
        self.run_btn.setMinimumHeight(32)
        self.run_btn.clicked.connect(lambda: on_run(preset.preset_id))
        actions.addWidget(self.run_btn)
        lay.addLayout(actions)

        self.refresh_state()

    def refresh_state(self) -> None:
        ready = resolve_demo_audio(self.sample_id, self.preset.preset_id, cache_root=self._cache_root) is not None
        if self._downloading:
            self.status_badge.setText(tr('demo.status_downloading'))
            self.status_badge.setStyleSheet(
                'background: #233856; color: #7db4ff; padding: 2px 8px; '
                'border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.download_btn.hide()
            self.run_btn.hide()
            self.cancel_btn.show()
            self.progress.show()
            self.progress_lbl.show()
        elif ready:
            self.status_badge.setText(tr('demo.status_ready'))
            self.status_badge.setStyleSheet(
                'background: #173a2b; color: #5ce1a3; padding: 2px 8px; '
                'border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.download_btn.hide()
            self.cancel_btn.hide()
            self.progress.hide()
            self.progress_lbl.hide()
            self.run_btn.show()
        else:
            self.status_badge.setText(tr('demo.status_not_downloaded', mb=self.preset.approx_mb))
            self.status_badge.setStyleSheet(
                'background: #2b3340; color: #aeb9c8; padding: 2px 8px; '
                'border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.download_btn.show()
            self.download_btn.setEnabled(True)
            self.cancel_btn.hide()
            self.progress.hide()
            self.progress_lbl.hide()
            self.run_btn.hide()

    def set_downloading(self, active: bool) -> None:
        self._downloading = active
        if active:
            self.progress.setRange(0, 0)
            self.progress_lbl.setText(tr('demo.downloading_starting'))
        self.refresh_state()

    def set_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            self.progress.setRange(0, 100)
            pct = min(100, int(downloaded * 100 / total))
            self.progress.setValue(pct)
            self.progress_lbl.setText(
                tr(
                    'demo.downloading_pct',
                    done_mb=f'{downloaded / (1024 * 1024):.1f}',
                    total_mb=f'{total / (1024 * 1024):.1f}',
                    pct=pct,
                )
            )
        else:
            self.progress.setRange(0, 0)
            self.progress_lbl.setText(
                tr('demo.downloading_bytes', done_mb=f'{downloaded / (1024 * 1024):.1f}')
            )


class DemoAudioDialog(QDialog):
    """Modal dialog for managing and launching sample workspace demo audio."""

    def __init__(
        self,
        sample_id: str,
        parent: QWidget | None = None,
        *,
        cache_root: Path | None = None,
        worker_factory: Callable[..., DemoAudioDownloadWorker] | None = None,
    ):
        super().__init__(parent)
        self.sample_id = sample_id
        self._cache_root = cache_root
        self._worker_factory = worker_factory or DemoAudioDownloadWorker
        self._worker: DemoAudioDownloadWorker | None = None
        self._active_preset_id: str | None = None
        self.selected_preset_id: str | None = None

        self.setWindowTitle(tr('demo.dialog_title'))
        self.setMinimumSize(560, 400)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        desc = QLabel(tr('demo.dialog_desc'))
        desc.setWordWrap(True)
        desc.setStyleSheet('color: #aeb9c8; font-size: 12px;')
        lay.addWidget(desc)

        self._cards: dict[str, _PresetRowCard] = {}
        spec = get_sample_workspace(sample_id)
        if spec is not None:
            for preset in spec.presets:
                card = _PresetRowCard(
                    sample_id,
                    preset,
                    on_download=self._start_download,
                    on_cancel=self._cancel_download,
                    on_run=self._choose_and_run,
                    cache_root=cache_root,
                    parent=self,
                )
                self._cards[preset.preset_id] = card
                lay.addWidget(card)

        self.error_lbl = QLabel('')
        self.error_lbl.setWordWrap(True)
        self.error_lbl.setStyleSheet('color: #ff627d; font-size: 12px;')
        self.error_lbl.hide()
        lay.addWidget(self.error_lbl)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.close_btn = QPushButton(tr('common.close'))
        self.close_btn.clicked.connect(self.reject)
        footer.addWidget(self.close_btn)
        lay.addLayout(footer)

    def _start_download(self, preset_id: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.error_lbl.hide()
        self._active_preset_id = preset_id
        for pid, card in self._cards.items():
            if pid == preset_id:
                card.set_downloading(True)
            else:
                card.download_btn.setEnabled(False)
                card.run_btn.setEnabled(False)

        worker = self._worker_factory(
            self.sample_id,
            preset_id,
            cache_root=self._cache_root,
            parent=self,
        )
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.start()

    def _cancel_download(self, _preset_id: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def _on_progress(self, downloaded: int, total: int) -> None:
        if self._active_preset_id and self._active_preset_id in self._cards:
            self._cards[self._active_preset_id].set_progress(downloaded, total)

    def _on_finished(self, _sample_id: str, preset_id: str) -> None:
        self._active_preset_id = None
        for card in self._cards.values():
            card.set_downloading(False)
            card.run_btn.setEnabled(True)
        if preset_id in self._cards:
            self._cards[preset_id].refresh_state()

    def _on_failed(self, error: str) -> None:
        self._active_preset_id = None
        for card in self._cards.values():
            card.set_downloading(False)
            card.run_btn.setEnabled(True)
        if error != 'Cancelled':
            self.error_lbl.setText(tr('demo.download_error', error=error))
            self.error_lbl.show()

    def _choose_and_run(self, preset_id: str) -> None:
        self.selected_preset_id = preset_id
        self.accept()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)
        super().closeEvent(event)
