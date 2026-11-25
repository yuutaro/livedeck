from pathlib import Path

from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtTest import QTest

from cheetsheet.audio import PulseCapture
from cheetsheet.classifiers import (
    DEFAULT_CLASSIFIER,
    ClassifierSpec,
    full_span_parts,
    register_classifier,
    unregister_classifier,
)
from cheetsheet.core import AnswerDelta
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
    spec = ClassifierSpec(
        id='gui-test-classifier',
        label='GUI Test Classifier',
        description='テスト用判定器',
        requires_llm=False,
    )

    class DummyClassifier:
        def __init__(self):
            self.spec = spec

        async def classify(self, cutoff, _settings):
            return full_span_parts(cutoff.question, [Intent.EXPERIENCE])

    register_classifier(spec, lambda _cfg: DummyClassifier(), replace=True)
    stt = LocalSTT(tmp_path)
    session = Session(stt, PulseCapture(stt.audio, stt.flush))
    storage = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    window = MainWindow(session, storage=storage, sources=lambda: [], playback_streams=lambda: [])
    window.show()
    qt_app.processEvents()
    try:
        eval_index = window.tabs.indexOf(window.eval_page)
        assert eval_index >= 0
        # Developer mode OFF: benchmark tab and settings classifier selector are hidden, baseline forced.
        assert not window.tabs.isTabVisible(eval_index)
        assert window.settings.classifier.isHidden()
        assert window.settings.selected_classifier() == DEFAULT_CLASSIFIER

        # Developer mode ON: benchmark tab and settings classifier selector appear, and all 3 selectors sync.
        window.settings.developer_mode.setChecked(True)
        qt_app.processEvents()
        assert window.tabs.isTabVisible(eval_index)
        assert not window.settings.classifier.isHidden()

        idx = window.settings.classifier.findData('gui-test-classifier')
        assert idx >= 0
        window.settings.classifier.setCurrentIndex(idx)
        assert window.settings.selected_classifier() == 'gui-test-classifier'
        assert window.replay.classifier.currentData() == 'gui-test-classifier'
        assert window.eval_page.classifier_combo.currentData() == 'gui-test-classifier'

        # Switching from eval_page syncs back to settings and replay.
        window.eval_page.classifier_combo.setCurrentIndex(window.eval_page.classifier_combo.findData(DEFAULT_CLASSIFIER))
        assert window.settings.classifier.currentData() == DEFAULT_CLASSIFIER
        assert window.replay.classifier.currentData() == DEFAULT_CLASSIFIER

        # Developer mode OFF again: hidden and falls back to baseline.
        window.settings.classifier.setCurrentIndex(idx)
        window.settings.developer_mode.setChecked(False)
        qt_app.processEvents()
        assert not window.tabs.isTabVisible(eval_index)
        assert window.settings.classifier.isHidden()
        assert window.settings.selected_classifier() == DEFAULT_CLASSIFIER
    finally:
        window.close()
        session.close()
        unregister_classifier('gui-test-classifier')
