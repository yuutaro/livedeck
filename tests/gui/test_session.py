import asyncio
import os
from pathlib import Path
from time import monotonic

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QSettings, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from livedeck.audio import AudioSource, PlaybackStream
from livedeck.core import AnswerDelta, InterviewSettings, Speaker
from livedeck.gui import MainWindow
from livedeck.search import DocumentIndex
from livedeck.session import Session


class STT(QObject):
    ready = Signal()
    transcript = Signal(object)
    flushed = Signal(object)
    failed = Signal(str)
    is_ready = False

    def start(self):
        self.is_ready = True
        self.ready.emit()

    def stop(self):
        self.is_ready = False

    def turn(self, speaker, start, end, text, kind="final", *, pause=False):
        self.transcript.emit({"type": kind, "speaker": speaker, "start_frame": start,
                              "end_frame": end, "text": text, "pause": pause})

    def ack(self, id_, frame):
        self.flushed.emit({"request_id": id_, "end_frame": frame})


class Capture(QObject):
    ready = Signal()
    failed = Signal(str)
    running = False

    def __init__(self):
        super().__init__()
        self.cuts = []
        self.frame = 100

    def start(self, *sources):
        self.running = True
        self.ready.emit()

    def request_cut(self, id_, *, speakers=None):
        self.cuts.append(id_)
        self.cut_speakers = getattr(self, 'cut_speakers', [])
        self.cut_speakers.append(speakers)
        return self.frame

    def stop(self):
        self.running = False


def until(condition, timeout=3):
    deadline = monotonic() + timeout
    while not condition() and monotonic() < deadline:
        QTest.qWait(5)
    assert condition()


@pytest.fixture
def session(qt_app):
    stt, capture = STT(), Capture()
    session = Session(stt, capture)
    try:
        yield session, stt, capture
    finally:
        session.close()
        assert not stt.is_ready and not capture.running
        qt_app.processEvents()


def test_main_navigation_shares_workspace_and_keeps_reports_read_only(session, tmp_path):
    session, _, _ = session
    storage = QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat)
    demo = Path(__file__).resolve().parents[2] / 'examples/workspaces/aoba-demo'
    window = MainWindow(session, storage=storage, sources=lambda: [], playback_streams=lambda: [], workspace_path=demo)
    window.show()
    try:
        tabs = window.tabs
        review = tabs.indexOf(window.review)
        stt_eval = tabs.indexOf(window.stt_eval_page)
        refiner_eval = tabs.indexOf(window.refiner_eval_page)
        dialogue_eval = tabs.indexOf(window.dialogue_eval_page)
        assert [tabs.tabText(i) for i in range(tabs.count())] == [
            '面接', 'ワークスペース', 'STT 評価', '文章整形評価', 'アナライザ評価', '回答案評価', '設定',
        ]
        assert (
            not tabs.isTabVisible(review)
            and not tabs.isTabVisible(stt_eval)
            and not tabs.isTabVisible(refiner_eval)
            and not tabs.isTabVisible(dialogue_eval)
        )
        assert tabs.isTabVisible(tabs.indexOf(window.workspace_page))
        assert all('資料準備済み' in widget.text() for widget in window.workspace_labels)
        window.workspace_buttons[0].click()
        assert tabs.currentWidget() is window.workspace_page

        window.settings.show_developer_views.setChecked(True)
        assert tabs.isTabVisible(review)
        tabs.setCurrentWidget(window.review)
        window.workspace_buttons[1].click()
        assert tabs.currentWidget() is window.workspace_page
        tabs.setCurrentWidget(window.review)
        window.replay_sessions.setCurrentIndex(window.replay_sessions.findData('2026-01-15_02-30-00-aoba2'))
        window.replay_open.click()
        assert window.replay.conversation.id == '2026-01-15_02-30-00-aoba2'
        assert window.replay.generate_all.isVisible() and window.replay.generate_all.isEnabled()
        assert window.replay_open.isVisible()
        window.workspace_buttons[1].click()
        window.workspace_page.clear()
        tabs.setCurrentWidget(window.review)
        assert window.replay.conversation is None and not window.replay_open.isEnabled()
        assert all(widget.text() == 'ワークスペース未選択' for widget in window.workspace_labels)
        window.settings.show_developer_views.setChecked(False)
        assert not tabs.isTabVisible(review) and tabs.currentWidget() is window.settings
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_session_waits_for_matching_flush_and_excludes_generated_answer(session):
    session, stt, capture = session
    requests = []
    views = []
    timings = []

    class Model:
        async def stream(self, request):
            requests.append(request)
            yield AnswerDelta("AI案A" if len(requests) == 1 else "本人のBに沿った案")
            await asyncio.sleep(0.02)
            yield AnswerDelta("です。")

    session.timing_changed.connect(timings.append)
    session.proposal_changed.connect(lambda proposal: views.append(proposal.text if proposal else None))
    assert not session.can_start
    session.boot()
    session.start("monitor", "mic", InterviewSettings(), DocumentIndex(), Model())
    stt.turn("i", 10, 100, "未確定の質問", "interim")
    assert session.interims[Speaker.INTERVIEWER] == "未確定の質問"
    assert not session.interview.history
    session.ask()
    session.ask()
    stt.ack(99, 100)
    assert not requests and capture.cuts == [1] and not session.can_ask
    stt.turn("i", 10, 100, "最近の苦労は何ですか？")
    stt.ack(1, 100)
    until(lambda: session.can_ask)
    assert views == [None, None, "AI案A", "AI案Aです。"]
    assert 0 <= timings[-1].flush_ms <= timings[-1].first_sentence_ms <= timings[-1].completion_ms

    stt.turn("u", 101, 180, "実際にはBを話しました。")
    stt.turn("i", 190, 200, "どんな工夫をしましたか？")
    stt.turn("u", 201, 210, "区切りより後")
    capture.frame = 200
    session.ask()
    stt.ack(2, 200)
    until(lambda: session.can_ask)
    assert [turn.text for turn in requests[-1].cutoff.history] == [
        "最近の苦労は何ですか？", "実際にはBを話しました。", "どんな工夫をしましたか？"]
    assert len(session.interview.history) == 4


def test_session_missing_question_and_input_failure_are_recoverable_states(session):
    session, stt, capture = session
    session.boot()
    session.start("monitor", "mic", InterviewSettings(), DocumentIndex(), None)
    session.ask()
    stt.turn("u", 1, 100, "本人だけです。")
    stt.ack(1, 100)
    assert session.can_ask and "聞き取れません" in session.status
    capture.failed.emit("音声入力が停止しました。")
    assert not session.can_ask and not session.can_start and "起動し直して" in session.status


def test_auto_pause_and_manual_cut_share_one_pending_request(session):
    session, stt, capture = session
    requests = []

    class Model:
        async def stream(self, request):
            requests.append(request)
            yield AnswerDelta("回答です。")

    session.boot()
    session.start("monitor", "mic", InterviewSettings(), DocumentIndex(), Model(), auto_answer=True)
    stt.turn("u", 0, 10, "本人の発言", pause=True)
    stt.turn("i", 10, 20, "途中の文")
    assert capture.cuts == []
    stt.turn("i", 20, 100, "何をしましたか？", pause=True)
    session.ask()
    assert capture.cuts == [1]
    stt.ack(1, 100)
    until(lambda: session.can_ask)
    capture.frame = 200
    session.ask()
    stt.turn("i", 101, 200, "どんな工夫をしましたか？", pause=True)
    stt.ack(2, 200)
    until(lambda: session.can_ask)
    assert len(requests) == 2 and capture.cuts == [1, 2]
    assert requests[-1].cutoff.question == "どんな工夫をしましたか？"


def test_gui_two_turns_settings_and_screenshots(session, tmp_path):
    import hashlib
    from livedeck.workspace import Record, Records, Workspace, WorkspaceConfig

    session, stt, capture = session
    storage = QSettings(str(tmp_path / "test.ini"), QSettings.Format.IniFormat)
    ws = Workspace.create(tmp_path / 'ws-demo', WorkspaceConfig(name='模擬面接デモ', situation='研究開発職の模擬面接'))
    profile = ws.documents / "実績.md"
    raw_text = "# プロジェクトA\n研究用のUIを設計しました。\n\n# プロジェクトB\n新メンバー向けに演習と手順書を用意しました。\n"
    profile.write_text(raw_text, encoding='utf-8')
    recs = Records(
        records=[
            Record(id='rec-a', kind='experience', title='プロジェクトA', mode='searchable',
                   path='実績.md', first_line=1, last_line=2, headings=['プロジェクトA'],
                   text='# プロジェクトA\n研究用のUIを設計しました。'),
            Record(id='rec-b', kind='experience', title='プロジェクトB', mode='searchable',
                   path='実績.md', first_line=4, last_line=5, headings=['プロジェクトB'],
                   text='# プロジェクトB\n新メンバー向けに演習と手順書を用意しました。'),
        ],
    )
    ws.publish(recs, ws.originals(), ws.config(), None)
    requests = []

    class Model:
        async def stream(self, request):
            requests.append(request)
            answer = "研究用のUIを設計しました。" if len(requests) == 1 else "演習と手順書を用意しました。"
            yield AnswerDelta(answer, (request.evidence[0].id,))

    streams = [PlaybackStream(42, "Discord", "desk.monitor")]
    window = MainWindow(session, storage=storage, model_factory=lambda config: Model(),
                        playback_streams=lambda: streams,
                        sources=lambda: [AudioSource("desk.monitor", "通話用出力", True),
                                         AudioSource("usb-mic", "USB マイク", False)],
                        workspace_path=ws.root)
    target = Path(os.getenv("LIVEDECK_SCREENSHOTS", tmp_path))
    target.mkdir(parents=True, exist_ok=True)
    view = window.interview
    window.show()
    try:
        until(lambda: view.start.isEnabled())
        window.tabs.setCurrentWidget(window.settings)
        assert window.settings.session_inputs(ws)[:2] == ("@DEFAULT_MONITOR@", "@DEFAULT_SOURCE@")
        window.settings.monitor.setCurrentIndex(window.settings.monitor.findData(streams[0]))
        assert window.settings.session_inputs(ws)[0] == streams[0]
        streams.clear()
        window.settings.refresh_sources()
        with pytest.raises(ValueError, match="見つかりません"):
            window.settings.session_inputs(ws)
        window.settings.monitor.setCurrentIndex(window.settings.monitor.findData("desk.monitor"))
        window.settings.mic.setCurrentIndex(1)
        window.settings.key.setText("never-persist-this-token")
        window.settings.save()
        assert "never-persist-this-token" not in (tmp_path / "test.ini").read_text()
        assert storage.value("audio/monitor") == "desk.monitor"
        assert window.grab().save(str(target / "settings.png"))
        window.tabs.setCurrentWidget(view)
        QTest.mouseClick(view.start, Qt.MouseButton.LeftButton)
        assert view.ask.isEnabled()
        assert view.source_card.isHidden() and view.question.isHidden()
        stt.turn("i", 0, 90, "プロジェクトAで担当した研究用UIは", "interim")
        assert not hasattr(view, 'history_mode') and not hasattr(window.replay, 'history_mode')
        assert view.history._mode == window.replay.history._mode == 'topic_chat_a'
        transcript = view.history.toPlainText()
        assert '00:00' in transcript and '面接官' in transcript
        assert view.timeline_legend.isVisible()
        until(lambda: view.history.toPlainText().count('プロジェクトAで担当した研究用UIは') == 1)
        cursor = view.history.document().find('プロジェクトA')
        assert cursor.charFormat().foreground().color().name() == '#b1bac7'
        assert cursor.charFormat().fontItalic()
        assert len(view.history._interim_ends) == 1
        if QApplication.cursorFlashTime() > 0:
            assert view.history._caret_timer.isActive()
            until(lambda: not view.history._caret_visible)
        QTest.mouseClick(view.ask, Qt.MouseButton.LeftButton)
        stt.turn("i", 0, 100, "プロジェクトAで担当した研究用UIは何ですか？")
        until(lambda: view.history.toPlainText().count('プロジェクトAで担当した研究用UIは何ですか？') == 1)
        cursor = view.history.document().find('プロジェクトA')
        assert cursor.charFormat().foreground().color().name() == '#ffffff'
        assert not cursor.charFormat().fontItalic()
        assert not view.history._interim_ends
        assert not view.history._caret_timer.isActive()
        stt.ack(1, 100)
        until(lambda: view.ask.isEnabled())
        assert "研究用のUI" in view.answer.toPlainText()

        stt.turn("u", 110, 170, "プロジェクトBで新メンバーの教育をしました。")
        stt.turn("i", 180, 200, "そのとき、どんな工夫をしましたか？")
        capture.frame = 200
        QTest.mouseClick(view.ask, Qt.MouseButton.LeftButton)
        stt.ack(2, 200)
        until(lambda: view.ask.isEnabled())
        assert "演習と手順書" in view.answer.toPlainText()
        until(lambda: "プロジェクトBで新メンバーの教育" in view.history.toPlainText())
        assert "研究用のUIを設計しました" not in view.history.toPlainText()
        assert requests[1].cutoff.history[1].speaker is Speaker.USER
        assert view.source_card.isVisible() and not view.sources_body.isVisible() and view.question.isVisible()
        assert "出典（1件）" in view.sources_toggle.text()
        QTest.mouseClick(view.sources_toggle, Qt.MouseButton.LeftButton)
        assert view.sources_body.isVisible() and view.sources.isVisible()
        assert view.sources.count() == 1 and "実績.md" in view.sources.item(0).text()
        assert "演習と手順書" in view.excerpt.toPlainText()
        assert view.timing.text().startswith("生成 ")
        view.set_show_developer_views(True)
        assert "1文目" in view.timing.text() and "完了" in view.timing.text()
        view.set_show_developer_views(False)
        assert view.timing.text().startswith("生成 ")
        # Verify live keyboard navigation: Up steps to previous answer, Down returns to latest, Esc clears selection
        # Also verify manual Enter (ask(force=True) emitting question="") never wipes previous answers!
        prev_answer_count = len(view._answers)
        assert prev_answer_count >= 2
        view.live_question("")
        assert len(view._answers) == prev_answer_count
        view._handle_live_shortcut('prev')
        assert view._selected is not None and view.latest_button.isVisible()
        view._handle_live_shortcut('latest')
        assert view._selected is None and not view.latest_button.isVisible()
        view._handle_live_shortcut('prev')
        assert view._selected is not None
        view._handle_live_shortcut('next')
        view._handle_live_shortcut('next')
        assert view._selected is None
        assert window.grab().save(str(target / "interview.png"))
        QTest.mouseClick(view.end, Qt.MouseButton.LeftButton)
        assert not capture.running and not view.ask.isEnabled()
        assert view.save_session_bar.isVisible()
        assert "プロジェクトBで新メンバーの教育" in view.history.toPlainText()
        QTest.mouseClick(view.save_interview_btn, Qt.MouseButton.LeftButton)
        assert not view.save_session_bar.isVisible()
        assert window.workspace_page.session_list.count() == 1
        until(lambda: view.start.isEnabled())
        QTest.mouseClick(view.start, Qt.MouseButton.LeftButton)
        assert not session.interview.history
        assert "プロジェクトBで新メンバーの教育" not in view.history.toPlainText()
        assert "挨拶・接続確認" in view.history.toPlainText()
        assert "音声を待機しています" in view.history.toPlainText()
        assert view.answer.toPlainText() == "" and view.sources.count() == 0
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_session_with_dialogue_analyzer_filters_backchannels_waits_and_merges_topic(session):
    from livedeck.dialogue import build_analyzer
    from livedeck.intent import IntentPlanner

    session, stt, capture = session
    requests = []
    topic_updates = []

    class DummyModel:
        def __init__(self, _prompt):
            pass

        async def stream(self, request):
            requests.append(request)
            yield AnswerDelta("一言: 案内専任を置いて列を分離した。")

    async def fallback_classify(_q, _h):
        from livedeck.intent import Intent, IntentPart
        return (IntentPart(Intent.EXPERIENCE, 0, len(_q)),)

    planner = IntentPlanner(fallback_classify, DummyModel)
    analyzer = build_analyzer('heuristic_offline')
    session.topics_changed.connect(lambda: topic_updates.append(len(session.dialogue.topics)))

    session.boot()
    session.start("monitor", "mic", InterviewSettings(), DocumentIndex(), planner,
                  auto_answer=True, analyzer=analyzer)

    # 1) Interviewer backchannel must not trigger auto cut (0ms Layer 0 filter).
    stt.turn("i", 0, 10, "なるほど。", pause=True)
    assert capture.cuts == []

    # 2) Premise / incomplete interviewer utterance triggers analysis -> WAIT (no answer generated, no forced STT flush).
    capture.frame = 30
    stt.turn("i", 15, 30, "学園祭の受付班のお話なんですけど、", pause=True)
    assert capture.cuts == []
    until(lambda: session.can_ask)
    assert requests == []
    assert "待機中" in session.status
    assert session.dialogue.topics == ()

    # 3) Applicant backchannel + interviewer actual question -> SHIFT with merged question & 2-hop answer (still no forced flush).
    stt.turn("u", 31, 35, "はい。")
    capture.frame = 60
    stt.turn("i", 40, 60, "具体的にどんな工夫をしましたか？", pause=True)
    assert capture.cuts == []
    until(lambda: session.can_ask)
    assert len(requests) == 1
    assert "受付班" in requests[0].cutoff.question and "工夫" in requests[0].cutoff.question
    assert len(session.dialogue.topics) == 1
    assert topic_updates[-1] == 1

    # 4) Manual ask(force=True) overrides WAIT and DOES force-flush STT capture before answer generation.
    capture.frame = 90
    stt.turn("i", 70, 90, "スーパーのアルバイトのお話なんですけど、", pause=False)
    session.ask(force=True)
    assert capture.cuts == [3]
    stt.ack(3, 90)
    until(lambda: session.can_ask)
    assert len(requests) == 2
