from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt

from cheetsheet.gui import MainWindow
from cheetsheet.session import Session
from cheetsheet.workspace import Workspace


class _DummySTT:
    is_ready = False

    def __init__(self):
        from PySide6.QtCore import QObject, Signal

        class _Sig(QObject):
            ready = Signal()
            transcript = Signal(object)
            flushed = Signal(object)
            failed = Signal(str)

        self._s = _Sig()
        self.ready = self._s.ready
        self.transcript = self._s.transcript
        self.flushed = self._s.flushed
        self.failed = self._s.failed

    def start(self):
        self.is_ready = True

    def stop(self):
        self.is_ready = False


class _DummyCapture:
    running = False

    def __init__(self):
        from PySide6.QtCore import QObject, Signal

        class _Sig(QObject):
            ready = Signal()
            failed = Signal(str)

        self._s = _Sig()
        self.ready = self._s.ready
        self.failed = self._s.failed

    def start(self, *args):
        self.running = True

    def stop(self):
        self.running = False


def test_workspace_inspector_displays_records_filters_and_coverage(qt_app, tmp_path):
    niihama = Path(__file__).resolve().parents[2] / 'examples/workspaces/niihama-beverage'
    session = Session(_DummySTT(), _DummyCapture())
    storage = QSettings(str(tmp_path / 'ws-view.ini'), QSettings.Format.IniFormat)
    window = MainWindow(
        session,
        storage=storage,
        sources=lambda: [],
        playback_streams=lambda: [],
        workspace_path=niihama,
    )
    window.show()
    try:
        ws_page = window.workspace_page
        window.tabs.setCurrentWidget(ws_page)
        qt_app.processEvents()

        # Loaded all 35 records and 9 documents, without the old in-app prepare button.
        assert '準備済み' in ws_page.status_badge.text()
        assert ws_page.record_list.count() == 35
        assert ws_page.doc_list.count() == 9
        assert ws_page.detail_summary.text().strip() != '—'
        assert ws_page.detail_excerpt.toPlainText().strip() != ''
        assert not hasattr(ws_page, 'prepare')

        # Kind filter narrows to experience (9 records)
        idx_exp = ws_page.kind_filter.findData('experience')
        assert idx_exp > 0
        ws_page.kind_filter.setCurrentIndex(idx_exp)
        assert ws_page.record_list.count() == 9

        # Search filter narrows further to POP record
        ws_page.search_input.setText('案内POP')
        assert ws_page.record_list.count() >= 1
        assert '案内POP' in ws_page.detail_title.text() or '案内POP' in ws_page.detail_excerpt.toPlainText()

        # Coverage tab shows ES.md as 0 records (excluded) and experience file with records
        ws_page.subtabs.setCurrentIndex(1)
        qt_app.processEvents()
        es_row = next(
            i for i in range(ws_page.doc_list.count())
            if ws_page.doc_list.item(i).data(Qt.ItemDataRole.UserRole) == 'ES.md'
        )
        ws_page.doc_list.setCurrentRow(es_row)
        assert 'レコード 0件' in ws_page.cov_meta.text()
        assert '除外' in ws_page.cov_viewer.toPlainText()

        # Settings tab shows target_id and situation
        ws_page.subtabs.setCurrentIndex(2)
        qt_app.processEvents()
        assert 'niihama-beverage' in ws_page.cfg_target.text()
        assert '新浜飲料' in ws_page.cfg_situation.toPlainText()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
