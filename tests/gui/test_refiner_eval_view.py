"""GUI tests for RefinerEvalPage, SettingsPage refiner selector, and MainWindow minWidth <= 1280px."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from livedeck.gui import MainWindow
from livedeck.refiner_eval import RefinerEvalReport, RefinerEvalRow, RefinerEvalSummary
from livedeck.refiner_eval_view import RefinerEvalPage
from livedeck.refiners import DEFAULT_REFINER
from livedeck.session import Session


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_refiner_eval_page_renders_three_column_table_and_kpi(qt_app, tmp_path: Path):
    page = RefinerEvalPage(repo_root=tmp_path)
    assert [page.refiner_combo.itemText(i) for i in range(page.refiner_combo.count())] == [
        'passthrough', 'merge_bubbles_v1', 'llm_refiner_v1',
    ]

    report = RefinerEvalReport(
        refiner_id='llm_refiner_v1',
        model='Qwen3-30B',
        workspace='niihama-beverage',
        session_id='s01',
        summary=RefinerEvalSummary(
            total_turns=1,
            raw_chunk_count=2,
            refined_unit_count=1,
            raw_cer=0.12,
            refined_cer=0.02,
            cer_delta=-0.10,
            raw_proper_noun_recall=0.5,
            refined_proper_noun_recall=1.0,
            proper_noun_delta=0.5,
            raw_fragmentation=2.0,
            refined_fragmentation=1.0,
            boundary_f1=1.0,
            latency_p50_ms=220.0,
            latency_p95_ms=340.0,
        ),
        rows=[
            RefinerEvalRow(
                turn_id='t001',
                speaker='u',
                start_ms=0,
                end_ms=3000,
                gold_text='新居浜飲料の瀬戸内緑茶です。',
                raw_chunks=['にい浜飲料の', 'せとうち緑茶です。'],
                refined_units=['新居浜飲料の瀬戸内緑茶です。'],
                raw_cer=0.12,
                refined_cer=0.0,
                cer_delta=-0.12,
                raw_chunk_count=2,
                refined_unit_count=1,
                flags=['typo_fixed', 'merged'],
            ),
        ],
    )
    page.load_report(report)
    assert page.table.rowCount() == 1
    assert '新居浜飲料の瀬戸内緑茶です。' in page.table.item(0, 3).text()
    assert 'typo_fixed' in page.table.item(0, 6).text()
    assert page.kpi_label.isVisibleTo(page)
    page.deleteLater()
    qt_app.processEvents()


def test_main_window_developer_tabs_and_min_width(qt_app, tmp_path: Path):
    storage = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    storage.setValue('ui/show_developer_views', True)

    class _DummySignal:
        def connect(self, *_): pass

    class _DummySTT:
        ready = _DummySignal()
        failed = _DummySignal()
        transcript = _DummySignal()
        flushed = _DummySignal()
        is_ready = False
        def start(self): pass
        def stop(self): pass

    class _DummyCapture:
        ready = _DummySignal()
        failed = _DummySignal()
        running = False
        def start(self, *_): pass
        def stop(self): pass

    session = Session(_DummySTT(), _DummyCapture())
    win = MainWindow(
        session,
        storage=storage,
        sources=lambda: [],
        playback_streams=lambda: [],
    )
    try:
        titles = [win.tabs.tabText(i) for i in range(win.tabs.count())]
        assert 'STT 評価' in titles
        assert '文章整形評価' in titles
        assert 'アナライザ評価' in titles
        assert titles.index('STT 評価') < titles.index('文章整形評価') < titles.index('アナライザ評価')
        assert win.settings.selected_refiner() == DEFAULT_REFINER
        assert win.interview.pipeline_panel.isVisibleTo(win.interview)
        win.interview.pipeline_panel.update_state({
            'stt': 'decoding',
            'refiner_u': 'running',
            'refiner_i': 'idle',
            'analyzer': 'running',
            'responder': 'streaming',
            'scheduler': 'queued',
            'rev': 3,
        })
        assert '認識中' in win.interview.pipeline_panel._pills['stt'].text()
        assert '整形中' in win.interview.pipeline_panel._pills['refiner_u'].text()
        assert 'キュー待ち (r3)' in win.interview.pipeline_panel._pills['scheduler'].text()
        import sys
        max_hint_w = 1920 if sys.platform == 'win32' else 1280
        assert win.minimumWidth() <= 1280
        assert win.minimumSizeHint().width() <= max_hint_w
    finally:
        win.close()
        win.deleteLater()
        session.deleteLater()
        qt_app.processEvents()


def test_transcript_view_lifecycle_stages_and_stream_animation(qt_app):
    from livedeck.core import Speaker
    from livedeck.transcript_layout import Fragment
    from livedeck.transcript_view import TranscriptView

    view = TranscriptView()
    view.set_stream_animation(True)
    frags = (
        Fragment(Speaker.INTERVIEWER, 0, 1_000_000_000, '自己紹介をお願いいたします。', True, 'refined'),
        Fragment(Speaker.USER, 1_500_000_000, 3_000_000_000, '愛媛大学の山本と申します。よろしくお願いします。', True, 'refining'),
        Fragment(Speaker.USER, 3_200_000_000, 4_000_000_000, '学生時代はゼミ活動に力を入れました。', True, 'stt_final'),
        Fragment(Speaker.INTERVIEWER, 4_200_000_000, 4_200_000_000, '追加で質問があります', False, 'stt_interim'),
    )
    view.set_turns(frags)
    # Initially reveals progressively rather than all at once for long final turns
    assert view._stream_timer.isActive()
    # Advance ticks until fully revealed
    for _ in range(30):
        view._tick_stream()
    assert not view._stream_timer.isActive()
    plain = view.toPlainText()
    assert '自己紹介をお願いいたします。' in plain
    assert '[整形中]' in plain
    assert '[認識中]' in plain
    view.deleteLater()
    qt_app.processEvents()
