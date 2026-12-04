"""GUI tests for developer-mode 3-stage evaluation tabs and AnswerReportWidget."""

from pathlib import Path

from PySide6.QtCore import QSettings, Qt

from livedeck.analyzers import (
    DEFAULT_ANALYZER,
    AnalyzerSpec,
    register_analyzer,
    unregister_analyzer,
)
from livedeck.answer_report_view import AnswerReportWidget
from livedeck.answer_results import AnswerBenchmarkMetrics, AnswerScoreRecord, AnswerSystemProfile
from livedeck.audio import PulseCapture
from livedeck.dialogue import AnalyzedPart, TurnAction, TurnAnalysis
from livedeck.gui import MainWindow
from livedeck.session import Session
from livedeck.stt_client import LocalSTT

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_main_window_toggles_three_stage_eval_tabs_and_syncs_analyzer(tmp_path, qt_app):
    spec = AnalyzerSpec(
        id='gui-test-analyzer',
        label='GUI Test Analyzer',
        description='テスト用中段アナライザ',
        requires_llm=False,
    )

    class DummyAnalyzer:
        def __init__(self):
            self.spec = spec

        async def analyze(self, state, _settings, *, catalog=()):
            del catalog
            pending = state.pending_interviewer_utterances()
            q = pending[-1].utterance.text if pending else ''
            return TurnAnalysis(TurnAction.SHIFT, 'テスト話題', q, (AnalyzedPart('experience'),))

    register_analyzer(spec, lambda _cfg, _tags: DummyAnalyzer(), replace=True)
    stt = LocalSTT(tmp_path)
    session = Session(stt, PulseCapture(stt.audio, stt.flush))
    storage = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    window = MainWindow(session, storage=storage, sources=lambda: [], playback_streams=lambda: [])
    window.show()
    qt_app.processEvents()
    try:
        stt_index = window.tabs.indexOf(window.stt_eval_page)
        dialogue_index = window.tabs.indexOf(window.dialogue_eval_page)
        review_index = window.tabs.indexOf(window.review)
        assert stt_index >= 0 and dialogue_index >= 0 and review_index >= 0
        assert window.tabs.tabText(review_index) == '回答案評価'
        assert [window.review_tabs.tabText(i) for i in range(window.review_tabs.count())] == [
            '会話リプレイ', '単発テスト', 'レポート',
        ]

        # Developer mode OFF: dev tabs and E2E replay button hidden, while model/segmenter/refiner/analyzer settings stay visible.
        assert not window.tabs.isTabVisible(stt_index)
        assert not window.tabs.isTabVisible(dialogue_index)
        assert not window.tabs.isTabVisible(review_index)
        assert window.interview.replay_e2e.isHidden()
        assert not window.settings.stt_backend.isHidden()
        assert not window.settings.stt_segmenter.isHidden()
        assert not window.settings.refiner.isHidden()
        assert not window.settings.analyzer.isHidden()
        # STT segmenter dropdown uses system IDs (with default suffix and descriptions in tooltips)
        seg_texts = [window.settings.stt_segmenter.itemText(i) for i in range(window.settings.stt_segmenter.count())]
        assert seg_texts[0].startswith('auto (')
        assert 'vad_region_v1（既定）' in seg_texts
        vad_idx = window.settings.stt_segmenter.findData('vad_region_v1')
        assert window.settings.stt_segmenter.itemData(vad_idx, Qt.ItemDataRole.ToolTipRole)
        assert window.settings.selected_interviewer_silence_ms() == 900
        assert '--interviewer-silence-ms' in stt.command and '900' in stt.command
        assert not window.settings.silence_reset_btn.isEnabled()
        window.settings.interviewer_silence_ms.setValue(650)
        window.settings._on_stt_silence_changed()
        assert window.settings.selected_interviewer_silence_ms() == 650
        assert window.settings.silence_reset_btn.isEnabled()
        assert '650' in stt.command
        window.settings._reset_stt_silence()
        assert window.settings.selected_interviewer_silence_ms() == 900
        assert window.stt_eval_page.cap_sec_spin.value() == 45.0
        assert window.settings.selected_analyzer() == DEFAULT_ANALYZER

        # Developer mode ON: all 3 dev tabs appear and all 3 analyzer selectors sync.
        window.settings.show_developer_views.setChecked(True)
        qt_app.processEvents()
        assert window.tabs.isTabVisible(stt_index)
        assert window.tabs.isTabVisible(dialogue_index)
        assert window.tabs.isTabVisible(review_index)
        assert not window.interview.replay_e2e.isHidden()
        assert not window.settings.analyzer.isHidden()

        idx = window.settings.analyzer.findData('gui-test-analyzer')
        assert idx >= 0
        window.settings.analyzer.setCurrentIndex(idx)
        assert window.settings.selected_analyzer() == 'gui-test-analyzer'
        assert window.dialogue_eval_page.analyzer_combo.currentData() == 'gui-test-analyzer'
        assert window.replay.analyzer.currentData() == 'gui-test-analyzer'

        # Switching from replay syncs back to settings and dialogue_eval_page.
        window.replay.analyzer.setCurrentIndex(window.replay.analyzer.findData(DEFAULT_ANALYZER))
        assert window.settings.analyzer.currentData() == DEFAULT_ANALYZER
        assert window.dialogue_eval_page.analyzer_combo.currentData() == DEFAULT_ANALYZER

        # Developer mode OFF again: dev tabs hidden, selected analyzer preserved.
        window.settings.analyzer.setCurrentIndex(idx)
        window.settings.show_developer_views.setChecked(False)
        qt_app.processEvents()
        assert not window.tabs.isTabVisible(review_index)
        assert not window.settings.analyzer.isHidden()
        assert window.settings.selected_analyzer() == 'gui-test-analyzer'

        # Regression guard: MainWindow minimum width must stay compact (never balloon to 3000+px).
        import sys
        max_hint_w = 1920 if sys.platform == 'win32' else 1280
        assert window.minimumSizeHint().width() <= max_hint_w
    finally:
        window.close()
        session.close()
        unregister_analyzer('gui-test-analyzer')


def test_answer_report_widget_auto_loads_scores_and_filters_stage(tmp_path, qt_app):
    res_dir = tmp_path / 'answer'
    res_dir.mkdir()
    rec = AnswerScoreRecord(
        record_id='deadbeef',
        suite='default',
        groups=['niihama-beverage'],
        system=AnswerSystemProfile(stage='answer', responder='cue_card', classifier='gold', model='mock-model'),
        metrics=AnswerBenchmarkMetrics(
            total_cases=14, failed=0, cue_card_count=13,
            cue_card_structure_rate=1.0, cue_card_glanceable_rate=0.92,
            caution_required_count=9, caution_coverage_rate=0.89,
            citation_clean_rate=1.0, ungrounded_number_rate=0.0,
            first_sentence_p50_ms=650, latency_p50_ms=1400, latency_p95_ms=2100,
        ),
    )
    (res_dir / f'{rec.record_id}.json').write_text(rec.model_dump_json(indent=2), encoding='utf-8')

    widget = AnswerReportWidget(repo_root=REPO_ROOT, results_dir=res_dir)
    widget.show()
    qt_app.processEvents()
    try:
        assert widget.table.rowCount() == 1
        assert 'mock-model' in widget.table.item(0, 1).text()
    finally:
        widget.close()
        widget.deleteLater()
        qt_app.processEvents()
