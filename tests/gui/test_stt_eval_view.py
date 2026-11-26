from pathlib import Path

from PySide6.QtCore import QSettings

from cheetsheet.audio import PulseCapture
from cheetsheet.gui import MainWindow
from cheetsheet.llm import LLMConfig
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT
from cheetsheet.stt_eval import STTChunk, score_stt_events
from cheetsheet.stt_eval_view import STTEvalPage


def _sample_report(cer_error: bool = True):
    timeline = {
        'workspace': 'niihama-beverage',
        'session_id': '2027-04-15_05-30-00-main1-live',
        'turns': [
            {
                'id': 't0001', 'speaker': 'i', 'text': '新浜飲料を志望した理由を教えてください。',
                'backchannel': False, 'start_ns': 1_000_000_000, 'end_ns': 4_000_000_000, 'duration_ms': 3000,
            },
            {
                'id': 't0002', 'speaker': 'u', 'text': 'はい、無糖飲料の案内POPを設置しました。',
                'backchannel': False, 'start_ns': 5_000_000_000, 'end_ns': 8_000_000_000, 'duration_ms': 3000,
            },
        ],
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
    return score_stt_events(timeline, chunks, glossary=('新浜飲料', '無糖飲料'), backend='kotoba', device='cpu')


def test_stt_eval_page_renders_chunks_filters_and_baseline_diff(qt_app, tmp_path):
    del qt_app
    results_dir = tmp_path / 'stt-results'
    page = STTEvalPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock'),
        repo_root=tmp_path,
        results_dir=results_dir,
    )
    report = _sample_report(cer_error=True)
    baseline = _sample_report(cer_error=False)
    page.load_report(report)

    assert page.turn_list.count() == 2
    assert page.conversation_view.bubble_count() == 3
    assert page.segmenter_combo.count() >= 3
    assert page.backend_combo.count() >= 3
    assert '分割倍率' in page.summary_bar.text()
    assert 'CAP×1' in page.turn_list.item(0).text()
    assert '2分割' in page.turn_list.item(0).text()
    assert 'reason=cap' in page.chunks_view.toPlainText()
    assert 'PAUSE発火' in page.chunks_view.toPlainText()

    # Filter to split-only turns
    page.filter_combo.setCurrentIndex(page.filter_combo.findData('split'))
    assert page.turn_list.count() == 1

    # Set baseline and verify diff appears in summary and detail
    page.set_baseline(baseline)
    assert '比較差分:' in page.summary_bar.text()
    assert 'ベースライン比較:' in page.turn_meta.text()

    # Completing an eval records lightweight score JSON and renders leaderboard in Markdown tab
    page._on_completed(report, '')
    saved_scores = list(results_dir.glob('*.json'))
    assert len(saved_scores) == 1
    assert 'STT リーダーボード' in page.markdown_view.toPlainText()
    page.close()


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
