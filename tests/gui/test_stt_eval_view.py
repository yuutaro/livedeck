from PySide6.QtCore import QSettings

from cheetsheet.audio import PulseCapture
from cheetsheet.gui import MainWindow
from cheetsheet.llm import LLMConfig
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT
from cheetsheet.stt_eval import STTChunk, score_stt_events
from cheetsheet.stt_eval_view import STTEvalPage


def _sample_report(cer_error: bool = True, *, include_missing: bool = True):
    turns = [
        {
            'id': 't0001', 'speaker': 'i', 'text': '新浜飲料を志望した理由を教えてください。',
            'backchannel': False, 'start_ns': 1_000_000_000, 'end_ns': 4_000_000_000, 'duration_ms': 3000,
        },
        {
            'id': 't0002', 'speaker': 'u', 'text': 'はい、無糖飲料の案内POPを設置しました。',
            'backchannel': False, 'start_ns': 5_000_000_000, 'end_ns': 8_000_000_000, 'duration_ms': 3000,
        },
    ]
    if include_missing:
        turns.append({
            'id': 't0003', 'speaker': 'i', 'text': '地方配属についてどうお考えですか。',
            'backchannel': False, 'start_ns': 10_000_000_000, 'end_ns': 13_000_000_000, 'duration_ms': 3000,
        })
    timeline = {
        'workspace': 'niihama-beverage',
        'session_id': '2027-04-15_05-30-00-main1-live',
        'turns': turns,
    }
    chunks = [
        STTChunk(
            chunk_index=1, speaker='i', start_ns=1_000_000_000, end_ns=2_500_000_000, duration_ms=1500,
            text='新山飲料を志望した' if cer_error else '新浜飲料を志望した',
            pause=False, reason='cap', decode_ms=100,
        ),
        STTChunk(
            chunk_index=2, speaker='i', start_ns=2_500_000_000, end_ns=4_300_000_000, duration_ms=1800,
            text='理由を教えてください。', pause=True, reason='pause', decode_ms=110,
        ),
        STTChunk(
            chunk_index=3, speaker='u', start_ns=5_000_000_000, end_ns=8_100_000_000, duration_ms=3100,
            text='はい、無糖飲料の案内POPを設置しました。', pause=True, reason='pause', decode_ms=90,
        ),
    ]
    return score_stt_events(
        timeline,
        chunks,
        glossary=('新浜飲料', '無糖飲料'),
        expected_trigger_turns={'t0001', 't0003'},
        backend='kotoba',
        device='cpu',
    )


def test_stt_eval_page_two_tabs_inspector_and_matplotlib_report(qt_app, tmp_path):
    results_dir = tmp_path / 'stt-results'
    page = STTEvalPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock'),
        repo_root=tmp_path,
        results_dir=results_dir,
    )
    assert page.main_tabs.count() == 2
    assert page.main_tabs.tabText(0) == '会話ビュー'
    assert page.main_tabs.tabText(1) == 'レポート'

    report = _sample_report(cer_error=True, include_missing=True)
    baseline = _sample_report(cer_error=False, include_missing=True)
    page.load_report(report)

    # 3 emitted chunks + 1 missing turn placeholder = 4 bubbles in conversation view
    assert page.conversation_view.bubble_count() == 4
    assert page.segmenter_combo.count() >= 3
    assert page.backend_combo.count() >= 3

    # Model-dependent segmenter filtering: qwen3_asr includes vad_region_v1, kotoba hides it unless show_all is checked
    page.backend_combo.setCurrentIndex(page.backend_combo.findData('qwen3_asr'))
    assert page.segmenter_combo.findData('vad_region_v1') >= 0
    assert page.segmenter_combo.findData('vad_region_window_v1') >= 0
    page.backend_combo.setCurrentIndex(page.backend_combo.findData('kotoba'))
    assert page.segmenter_combo.findData('vad_region_v1') == -1
    page.show_all_segmenters_check.setChecked(True)
    assert page.segmenter_combo.findData('vad_region_v1') >= 0
    page.show_all_segmenters_check.setChecked(False)
    assert '分割倍率' in page.summary_bar.text()
    assert 'トリガー再現' in page.summary_bar.text()
    assert 'reason=cap' in page.chunks_view.toPlainText()
    assert 'PAUSE発火' in page.chunks_view.toPlainText()

    # Filter to trigger-miss only -> shows only t0003 missing placeholder
    page.filter_combo.setCurrentIndex(page.filter_combo.findData('trigger_miss'))
    assert page.conversation_view.bubble_count() == 1
    assert '見逃し (MISS)' in page.turn_meta.text()

    # Restore all and jump across issue turns
    page.filter_combo.setCurrentIndex(page.filter_combo.findData('all'))
    assert page.conversation_view.bubble_count() == 4
    page._select_key(('turn', 't0001'))
    assert 't0001' in page.turn_meta.text()
    page._jump_issue(1)
    assert 't0003' in page.turn_meta.text()

    # Baseline comparison reflects in summary and inspector
    page.set_baseline(baseline)
    assert '比較差分:' in page.summary_bar.text()
    assert 'ベースライン比較:' in page.turn_meta.text()

    # Completing an eval writes lightweight JSON and auto-populates matplotlib chart & table without file dialog
    page._on_completed(report, '')
    saved_scores = list(results_dir.glob('*.json'))
    assert len(saved_scores) == 1
    assert page.leaderboard_table.rowCount() == 1
    assert len(page.chart_canvas.figure.axes) == 4
    page.close()
    page.deleteLater()
    qt_app.processEvents()


def test_main_window_shows_stt_eval_tab_in_developer_mode(qt_app, tmp_path):
    del qt_app
    storage = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    storage.clear()
    stt = LocalSTT(tmp_path)
    capture = PulseCapture(stt.audio, stt.flush)
    session = Session(stt, capture)
    window = MainWindow(session, storage=storage, sources=lambda: [], playback_streams=lambda: [])
    try:
        stt_idx = window.tabs.indexOf(window.stt_eval_page)
        assert stt_idx >= 0
        assert not window.tabs.isTabVisible(stt_idx)
        window.settings.developer_mode.setChecked(True)
        assert window.tabs.isTabVisible(stt_idx)
    finally:
        window.close()
