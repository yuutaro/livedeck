"""Reusable PySide6 widget for inspecting, downloading, cancelling, and deleting local STT models."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .i18n import tr
from .model_manager import (
    ModelDownloadWorker,
    ModelSpec,
    delete_model,
    format_size_mb,
    installed_model_size_bytes,
    is_model_installed,
    list_models,
)
from .paths import models_dir
from .stt_runtime import write_error_log_txt


class ModelManagerWidget(QWidget):
    """Embeddable local STT model manager (used in SettingsPage and Setup Wizard)."""

    model_changed = Signal(str)  # emitted when a model is installed or deleted

    def __init__(
        self,
        parent=None,
        *,
        models_root: Path | None = None,
        snapshot_download_fn=None,
        confirm_delete: bool = True,
    ):
        super().__init__(parent)
        self._models_root = models_root
        self._snapshot_download_fn = snapshot_download_fn
        self._confirm_delete = confirm_delete
        self._worker: ModelDownloadWorker | None = None
        self._active_model_id: str | None = None
        self._last_error_logs: list[str] = []
        self._rows: dict[str, dict[str, QWidget]] = {}

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(8)

        storage_root = models_dir() if models_root is None else Path(models_root)
        self.path_label = QLabel(tr('models.storage_path', path=str(storage_root)))
        self.path_label.setStyleSheet('color: #8f9baa; font-size: 11px;')
        self.path_label.setWordWrap(True)
        root_layout.addWidget(self.path_label)

        for spec in list_models():
            row_card = self._build_row(spec)
            root_layout.addWidget(row_card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(14)
        self.progress_bar.hide()
        root_layout.addWidget(self.progress_bar)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.status_label = QLabel('')
        self.status_label.setStyleSheet('color: #aab3bf; font-size: 12px;')
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        status_row.addWidget(self.status_label, 1)
        self.save_log_btn = QPushButton(tr('stt_runtime.btn_save_error_log'))
        self.save_log_btn.clicked.connect(self._on_save_log_clicked)
        self.save_log_btn.hide()
        status_row.addWidget(self.save_log_btn)
        root_layout.addLayout(status_row)

        self.refresh()

    def _build_row(self, spec: ModelSpec) -> QFrame:
        card = QFrame()
        card.setStyleSheet(
            'QFrame { background: #1a212b; border: 1px solid #2b3544; border-radius: 7px; }'
        )
        lay = QHBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(10)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(2)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)
        name_lbl = QLabel(spec.local_dirname)
        name_lbl.setStyleSheet('border: none; background: transparent; color: #f1f3f6; font-weight: bold; font-size: 13px;')
        title_row.addWidget(name_lbl)

        rec_badge = None
        if spec.recommended:
            rec_badge = QLabel(tr('models.badge_recommended'))
            rec_badge.setStyleSheet(
                'background: rgba(143, 141, 255, 0.18); color: #b7b6ff; '
                'border: 1px solid rgba(143, 141, 255, 0.45); border-radius: 4px; '
                'padding: 1px 6px; font-size: 10px; font-weight: bold;'
            )
            title_row.addWidget(rec_badge)

        status_badge = QLabel()
        title_row.addWidget(status_badge)
        title_row.addStretch(1)
        left.addLayout(title_row)

        meta_lbl = QLabel()
        meta_lbl.setStyleSheet('border: none; background: transparent; color: #8f9baa; font-size: 11px;')
        left.addWidget(meta_lbl)
        lay.addLayout(left, 1)

        dl_btn = QPushButton(tr('models.btn_download'))
        dl_btn.clicked.connect(lambda _checked=False, mid=spec.id: self.start_download(mid))
        lay.addWidget(dl_btn)

        cancel_btn = QPushButton(tr('models.btn_cancel'))
        cancel_btn.clicked.connect(self.cancel_download)
        cancel_btn.hide()
        lay.addWidget(cancel_btn)

        del_btn = QPushButton(tr('models.btn_delete'))
        del_btn.clicked.connect(lambda _checked=False, mid=spec.id: self._delete_clicked(mid))
        lay.addWidget(del_btn)

        self._rows[spec.id] = {
            'spec': spec,
            'rec_badge': rec_badge,
            'status_badge': status_badge,
            'meta_lbl': meta_lbl,
            'dl_btn': dl_btn,
            'cancel_btn': cancel_btn,
            'del_btn': del_btn,
        }
        return card

    def retranslate(self) -> None:
        storage_root = models_dir() if self._models_root is None else Path(self._models_root)
        self.path_label.setText(tr('models.storage_path', path=str(storage_root)))
        self.save_log_btn.setText(tr('stt_runtime.btn_save_error_log'))
        for refs in self._rows.values():
            if refs['rec_badge'] is not None:
                refs['rec_badge'].setText(tr('models.badge_recommended'))
            refs['dl_btn'].setText(tr('models.btn_download'))
            refs['cancel_btn'].setText(tr('models.btn_cancel'))
            refs['del_btn'].setText(tr('models.btn_delete'))
        self.refresh()

    @property
    def is_downloading(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def refresh(self) -> None:
        busy = self.is_downloading
        for model_id, refs in self._rows.items():
            spec: ModelSpec = refs['spec']
            installed = is_model_installed(model_id, root=self._models_root)
            is_this_active = busy and self._active_model_id == model_id

            badge: QLabel = refs['status_badge']
            if is_this_active:
                badge.setText(tr('models.badge_downloading'))
                badge.setStyleSheet(
                    'background: rgba(252, 183, 0, 0.16); color: #fcb700; '
                    'border: 1px solid rgba(252, 183, 0, 0.45); border-radius: 4px; '
                    'padding: 1px 6px; font-size: 10px; font-weight: bold;'
                )
            elif installed:
                badge.setText(tr('models.badge_installed'))
                badge.setStyleSheet(
                    'background: rgba(61, 214, 140, 0.16); color: #3dd68c; '
                    'border: 1px solid rgba(61, 214, 140, 0.45); border-radius: 4px; '
                    'padding: 1px 6px; font-size: 10px; font-weight: bold;'
                )
            else:
                badge.setText(tr('models.badge_not_installed'))
                badge.setStyleSheet(
                    'background: rgba(143, 155, 170, 0.14); color: #8f9baa; '
                    'border: 1px solid rgba(143, 155, 170, 0.35); border-radius: 4px; '
                    'padding: 1px 6px; font-size: 10px;'
                )

            lang_txt = tr('models.meta_ja_only') if spec.languages == ('ja',) else tr('models.meta_multilingual')
            if installed:
                disk = format_size_mb(installed_model_size_bytes(model_id, root=self._models_root))
                size_txt = tr('models.meta_size_installed', size=disk)
            else:
                approx = format_size_mb(spec.approx_size_mb * 1024 * 1024)
                size_txt = tr('models.meta_size_approx', size=approx)
            refs['meta_lbl'].setText(f'{spec.repo_id}  ·  {size_txt}  ·  {lang_txt}')

            refs['dl_btn'].setVisible(not installed and not is_this_active)
            refs['dl_btn'].setEnabled(not busy)
            refs['cancel_btn'].setVisible(is_this_active)
            refs['del_btn'].setVisible(installed and not is_this_active)
            refs['del_btn'].setEnabled(not busy)

    def start_download(self, model_id: str) -> None:
        if self.is_downloading:
            return
        self._active_model_id = model_id
        self._last_error_logs = []
        self.save_log_btn.hide()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.status_label.setText(tr('models.status_starting', model=model_id))
        self.status_label.show()

        worker = ModelDownloadWorker(
            model_id,
            root=self._models_root,
            snapshot_download_fn=self._snapshot_download_fn,
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_finished_ok)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        self.refresh()
        worker.start()

    def cancel_download(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _on_progress(self, model_id: str, done: int, total: int, detail: str) -> None:
        if total > 0:
            pct = max(0, min(100, int(done * 100 // total)))
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(pct)
            info = detail or f'{done}/{total}'
            self.status_label.setText(tr('models.status_progress', model=model_id, pct=pct, detail=info))
        else:
            self.progress_bar.setRange(0, 0)

    def _finish_worker(self) -> None:
        if self._worker is not None:
            self._worker.wait(2000)
            self._worker.deleteLater()
            self._worker = None
        self._active_model_id = None
        self.progress_bar.hide()

    def _on_finished_ok(self, model_id: str, _local_dir: str) -> None:
        self._finish_worker()
        self.status_label.setText(tr('models.status_done', model=model_id))
        self.status_label.show()
        self.refresh()
        self.model_changed.emit(model_id)

    def _on_cancelled(self, model_id: str) -> None:
        self._finish_worker()
        self.status_label.setText(tr('models.status_cancelled', model=model_id))
        self.status_label.show()
        self.refresh()

    def _on_failed(self, model_id: str, error: str) -> None:
        if self._worker is not None and self._worker.last_error_details:
            self._last_error_logs = list(self._worker.last_error_details)
        else:
            self._last_error_logs = [f'Model ID: {model_id}', f'Error: {error}']
        self._finish_worker()
        self.status_label.setText(tr('models.status_failed', model=model_id, error=error))
        self.status_label.show()
        self.save_log_btn.show()
        self.refresh()

    def save_error_log(self, path: Path) -> Path:
        return write_error_log_txt(path, 'LiveDeck STT Model Download Error Log', self._last_error_logs)

    def _on_save_log_clicked(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self,
            tr('stt_runtime.save_error_log_title'),
            'livedeck-stt-model-error.txt',
            'Text Files (*.txt);;All Files (*)',
        )
        if selected:
            saved = self.save_error_log(Path(selected))
            self.status_label.setText(tr('stt_runtime.error_log_saved', path=str(saved)))
            self.status_label.show()

    def _delete_clicked(self, model_id: str) -> None:
        if self.is_downloading:
            return
        if self._confirm_delete:
            ans = QMessageBox.question(
                self,
                tr('models.delete_confirm_title'),
                tr('models.delete_confirm_body', model=model_id),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        if delete_model(model_id, root=self._models_root):
            self.status_label.setText(tr('models.status_deleted', model=model_id))
            self.status_label.show()
            self.refresh()
            self.model_changed.emit(model_id)
