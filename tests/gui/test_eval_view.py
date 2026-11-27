from pathlib import Path

from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtTest import QTest

from cheetsheet.analyzers import (
    DEFAULT_ANALYZER,
    AnalyzerSpec,
    register_analyzer,
    unregister_analyzer,
)
from cheetsheet.audio import PulseCapture
from cheetsheet.core import AnswerDelta
from cheetsheet.dialogue import AnalyzedPart, TurnAction, TurnAnalysis
from cheetsheet.eval_view import EvalBenchmarkPage
from cheetsheet.gui import MainWindow
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.llm import LLMConfig
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT

REPO_ROOT = Path(__file__).resolve().parents[2]


def _wait_worker(page: EvalBenchmarkPage, qt_app):
    if page.worker is not None:
        loop = QEventLoop()
        page.worker.finished.connect(loop.quit)
        QTimer.singleShot(5000, loop.quit)
        loop.exec()
        if page.worker is not None:
            page.worker.wait(1000)
        qt_app.processEvents()
    assert page.worker is None


def test_eval_benchmark_page_runs_retrieval_and_compares_reports(tmp_path, qt_app):
    class DummyModel:
        async def stream(self, _request):
            yield AnswerDelta('比較テスト回答。')

    async def classify(question, _history):
        return [IntentPart(Intent.EXPERIENCE, 0, len(question))]

    page = EvalBenchmarkPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock-model'),
        repo_root=REPO_ROOT,
        model_factory=lambda _cfg: IntentPlanner(classify, lambda _prompt: DummyModel()),
        results_dir=tmp_path / 'answer_results',
    )
    page.show()
    qt_app.processEvents()

    # Run offline retrieval stage on aoba-demo group.
    idx_group = page.group_combo.findData('aoba-demo')
    assert idx_group > 0
    page.group_combo.setCurrentIndex(idx_group)
    page.stage_combo.setCurrentIndex(page.stage_combo.findData('retrieval'))
    QTest.mouseClick(page.run_button, Qt.MouseButton.LeftButton)
    _wait_worker(page, qt_app)

    assert page.report is not None
    assert page.report.stage == 'retrieval'
    assert page.case_list.count() == 6
    assert 'Recall@3' in page.summary_bar.text()

    # Run intent stage via mock planner and compare against retrieval report (and verify diff UI).
    first_report = page.report
    page.stage_combo.setCurrentIndex(page.stage_combo.findData('intent'))
    QTest.mouseClick(page.run_button, Qt.MouseButton.LeftButton)
    _wait_worker(page, qt_app)

    assert page.report is not None and page.report.stage == 'intent'
    page.set_baseline(first_report)
    assert page.diff is not None
    assert page.base_box.isVisible()
    page.filter_combo.setCurrentIndex(page.filter_combo.findData('mismatch'))
    assert page.case_list.count() > 0

    page.clear_baseline()
    assert page.baseline is None and not page.base_box.isVisible()
    page.close()


def test_main_window_toggles_eval_benchmark_tab_with_developer_mode(tmp_path, qt_app):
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
        eval_index = window.tabs.indexOf(window.eval_page)
        dialogue_index = window.tabs.indexOf(window.dialogue_eval_page)
        assert eval_index >= 0 and dialogue_index >= 0
        # Developer mode OFF: dev tabs and settings analyzer selector are hidden, default forced.
        assert not window.tabs.isTabVisible(eval_index)
        assert not window.tabs.isTabVisible(dialogue_index)
        assert window.settings.analyzer.isHidden()
        assert window.settings.selected_analyzer() == DEFAULT_ANALYZER

        # Developer mode ON: dev tabs and settings analyzer selector appear, and all 4 selectors sync.
        window.settings.developer_mode.setChecked(True)
        qt_app.processEvents()
        assert window.tabs.isTabVisible(eval_index)
        assert window.tabs.isTabVisible(dialogue_index)
        assert not window.settings.analyzer.isHidden()

        idx = window.settings.analyzer.findData('gui-test-analyzer')
        assert idx >= 0
        window.settings.analyzer.setCurrentIndex(idx)
        assert window.settings.selected_analyzer() == 'gui-test-analyzer'
        assert window.dialogue_eval_page.analyzer_combo.currentData() == 'gui-test-analyzer'
        assert window.replay.analyzer.currentData() == 'gui-test-analyzer'
        assert window.eval_page.analyzer_combo.currentData() == 'gui-test-analyzer'

        # Switching from eval_page syncs back to settings, dialogue_eval_page, and replay.
        window.eval_page.analyzer_combo.setCurrentIndex(window.eval_page.analyzer_combo.findData(DEFAULT_ANALYZER))
        assert window.settings.analyzer.currentData() == DEFAULT_ANALYZER
        assert window.dialogue_eval_page.analyzer_combo.currentData() == DEFAULT_ANALYZER
        assert window.replay.analyzer.currentData() == DEFAULT_ANALYZER

        # Developer mode OFF again: hidden and falls back to default analyzer.
        window.settings.analyzer.setCurrentIndex(idx)
        window.settings.developer_mode.setChecked(False)
        qt_app.processEvents()
        assert not window.tabs.isTabVisible(eval_index)
        assert not window.tabs.isTabVisible(dialogue_index)
        assert window.settings.analyzer.isHidden()
        assert window.settings.selected_analyzer() == DEFAULT_ANALYZER
    finally:
        window.close()
        session.close()
        unregister_analyzer('gui-test-analyzer')


def test_eval_benchmark_page_renders_stage4_cue_card_and_quality_warnings(tmp_path, qt_app):
    class MixedCueModel:
        def __init__(self):
            self.calls = 0

        async def stream(self, _request):
            self.calls += 1
            if self.calls == 1:
                yield AnswerDelta('一言: 結論から簡潔に話します\n順1: 資料に基づく具体例\n注意: 盛らない')
            else:
                # Deliberate raw ID leak + ungrounded number warning.
                yield AnswerDelta('一言: S18の通り売上99%増です\n順1: 根拠外の数字を出す')

    async def classify(question, _history):
        return [IntentPart(Intent.EXPERIENCE, 0, len(question))]

    model = MixedCueModel()
    results_dir = tmp_path / 'answer_results'
    page = EvalBenchmarkPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock-model'),
        repo_root=REPO_ROOT,
        model_factory=lambda _cfg: IntentPlanner(classify, lambda _prompt: model),
        results_dir=results_dir,
    )
    page.show()
    qt_app.processEvents()
    try:
        page.group_combo.setCurrentIndex(page.group_combo.findData('aoba-demo'))
        page.stage_combo.setCurrentIndex(page.stage_combo.findData('e2e'))
        QTest.mouseClick(page.run_button, Qt.MouseButton.LeftButton)
        _wait_worker(page, qt_app)

        assert page.report is not None and page.report.stage == 'e2e'
        assert '構造遵守' in page.summary_bar.text()
        assert 'ID清潔' in page.summary_bar.text()
        assert '根拠外数値' in page.summary_bar.text()
        assert page.answer_view.stack.currentWidget() is page.answer_view.rich_view

        # Lightweight score auto-recorded and reflected in Report tab.
        assert page.report_table.rowCount() == 1
        assert len(list(results_dir.glob('*.json'))) == 1

        # Select a warned case and verify quality diagnostics appear in case_meta.
        page.filter_combo.setCurrentIndex(page.filter_combo.findData('mismatch'))
        assert page.case_list.count() > 0
        assert 'カンペ品質' in page.case_meta.toPlainText()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()
