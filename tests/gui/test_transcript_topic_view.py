from pathlib import Path

from PySide6.QtWidgets import QApplication

from cheetsheet.conversations import ConversationStore
from cheetsheet.core import Speaker
from cheetsheet.gui import ReplayPage
from cheetsheet.transcript_layout import Fragment
from cheetsheet.transcript_topics import (
    TopicMeta,
    build_topic_rows,
    list_transcript_layouts,
    load_session_topic_map,
)
from cheetsheet.workspace import Workspace


def test_build_topic_rows_pairs_backchannels_beside_primary_speaker():
    frags = [
        Fragment(Speaker.INTERVIEWER, 0, 1, '学園祭の受付班のお話から少しお聞きしていいですか？'),
        Fragment(Speaker.USER, 1, 2, 'はい。'),
        Fragment(Speaker.INTERVIEWER, 2, 3, '具体的にどういう状況で気づいたんですか？'),
        Fragment(Speaker.USER, 3, 4, '大学2年生の秋の学園祭当日に気づきました。'),
        Fragment(Speaker.INTERVIEWER, 4, 5, 'なるほど。'),
        Fragment(Speaker.USER, 5, 6, '同期3人に相談して1人を案内専任にしました。'),
    ]
    tmap = {i: TopicMeta('festival', '学園祭受付の待機列分離', ('experience',), waiting=(i == 1)) for i in range(1, 7)}
    rows = build_topic_rows(frags, topic_map=tmap, answer_keys=frozenset({1, 3}))

    # 6 raw utterances collapse to 4 primary rows with 2 side backchannels paired at same height.
    assert len(rows) == 4
    assert rows[0].is_topic_start is True
    assert rows[0].waiting is True
    assert [(num, f.text) for num, f in rows[0].side_backchannels] == [(2, 'はい。')]
    assert rows[1].fragment.speaker == Speaker.INTERVIEWER
    assert rows[1].side_backchannels == ()
    assert [(num, f.text) for num, f in rows[2].side_backchannels] == [(5, 'なるほど。')]
    assert rows[-1].is_topic_end is True
    # Topic color matches the primary tag's color ('experience' -> #71ddc1)
    from cheetsheet.taxonomy import DEFAULT_TAG_REGISTRY
    assert rows[0].topic.color == DEFAULT_TAG_REGISTRY.style_for('experience')[1]


def test_topic_chat_a_answer_badge_and_click_outside_clears_selection():
    from cheetsheet.transcript_topics import NEUTRAL_TOPIC_COLOR
    from cheetsheet.transcript_view import TranscriptView

    app = QApplication.instance() or QApplication([])
    view = TranscriptView()
    view.set_mode('topic_chat_a')
    frags = [
        Fragment(Speaker.INTERVIEWER, 0, 100, 'こんにちは。', final=True),
        Fragment(Speaker.INTERVIEWER, 100, 200, '学生時代に力を入れたことを教えてください。', final=True),
        Fragment(Speaker.USER, 200, 300, '学園祭の受付班で活動しました。', final=True),
    ]
    tmap = {
        100: TopicMeta('topic-001', '挨拶', ('no_action',)),
        200: TopicMeta('topic-002', '学生時代の取り組み', ('experience',)),
        300: TopicMeta('topic-002', '学生時代の取り組み', ('experience',)),
    }
    rows = build_topic_rows(frags, topic_map=tmap, answer_keys=frozenset({200}))
    assert rows[0].topic.color == NEUTRAL_TOPIC_COLOR

    view.set_topic_map(tmap)
    view.set_turns(frags)
    view.set_answers({200}, None, {200: ('experience',)})
    app.processEvents()
    assert '回答 ↗' in view.toPlainText()
    assert '表示中' not in view.toPlainText()

    # Selecting answer key switches badge to 表示中
    view.set_answers({200}, 200, {200: ('experience',)})
    app.processEvents()
    assert '表示中' in view.toPlainText()

    # Activating a non-answer bubble (user row at end_ns=300) emits selection_cleared
    cleared = []
    view.selection_cleared.connect(lambda: cleared.append(True))
    user_cursor = view._turn_row_cursors[300]
    table = user_cursor.currentTable()
    assert table is not None
    assert table.format().borderCollapse() is False
    assert table.format().cellSpacing() == 0
    assert view._activate(user_cursor) is True
    assert cleared == [True]


def test_initial_topic_placeholder_and_first_interim_stream():
    from cheetsheet.transcript_view import TranscriptView

    app = QApplication.instance() or QApplication([])
    view = TranscriptView()
    view.set_mode('topic_chat_a')
    view.set_initial_topic_placeholder(True)
    app.processEvents()

    initial_txt = view.toPlainText()
    assert '挨拶・接続確認' in initial_txt
    assert 'オープニング' in initial_txt
    assert '音声を待機しています' in initial_txt

    # First interim STT chunk streams directly underneath the provisional opening topic
    view.set_turns([Fragment(Speaker.INTERVIEWER, 0, 0, '本日はよろしく', final=False)])
    app.processEvents()
    streamed_txt = view.toPlainText()
    assert '挨拶・接続確認' in streamed_txt
    assert '本日はよろしく' in streamed_txt
    assert '音声を待機しています' not in streamed_txt


def test_interim_fragment_never_hijacked_into_side_backchannel():
    # Even if an interim user fragment temporarily starts with "はい" (a backchannel token),
    # it must remain its own streaming bubble rather than collapsing into the interviewer's side chip.
    frags = [
        Fragment(Speaker.INTERVIEWER, 0, 100, '運転免許はお持ちですか？', final=True),
        Fragment(Speaker.USER, 100, 100, 'はい', final=False),
    ]
    tmap = {100: TopicMeta('topic-001', '運転免許の確認', ('logistics',))}
    rows = build_topic_rows(frags, topic_map=tmap)
    assert len(rows) == 2
    assert rows[0].side_backchannels == ()
    assert rows[1].fragment.speaker == Speaker.USER
    assert rows[1].fragment.final is False


def test_interim_interviewer_fragment_stays_in_previous_topic():
    frags = [
        Fragment(Speaker.INTERVIEWER, 0, 100, '自己紹介をお願いします。', final=True),
        Fragment(Speaker.USER, 100, 200, '水野遥と申します。', final=True),
        Fragment(Speaker.INTERVIEWER, 200, 300, '学園祭の受付班について教えてください。', final=True),
        # Unfinalized (interim) fragment whose dummy end_ns collides with an earlier topic's end_ns (200)
        Fragment(Speaker.USER, 200, 200, 'はい、大学2年生の秋の', final=False),
    ]
    tmap = {
        100: TopicMeta('topic-001', '自己紹介', ('self_intro',)),
        200: TopicMeta('topic-001', '自己紹介', ('self_intro',)),
        300: TopicMeta('topic-002', '学園祭エピソード', ('experience',)),
    }
    rows = build_topic_rows(frags, topic_map=tmap)
    assert len(rows) == 4
    assert rows[-1].topic.topic_id == 'topic-002'
    assert rows[-1].topic.label == '学園祭エピソード'
    assert rows[-1].is_topic_start is False
    assert rows[-1].is_topic_end is True


def test_replay_page_defaults_to_topic_chat_a_and_renders_live_session():
    app = QApplication.instance() or QApplication([])
    ws = Workspace(Path('examples/workspaces/niihama-beverage'))
    conv = ConversationStore(ws.root).load('2027-04-15_05-30-00-main1-live')
    tmap = load_session_topic_map(ws.root, conv)
    assert len(tmap) == len(conv.turns)

    page = ReplayPage(lambda: None, lambda *a, **k: None)
    page.load_conversation(ws, conv)
    layout_ids = [spec.id for spec in list_transcript_layouts()]
    assert 'timeline' in layout_ids and 'topic_chat_a' in layout_ids
    assert not hasattr(page, 'layout_picker')
    assert page.history._mode == 'topic_chat_a'
    app.processEvents()

    text = page.history.toPlainText()
    assert '学園祭受付の待機列分離' in text
    assert 'スーパー無糖飲料POP提案' in text
    assert '↳ 自分 #28 はい。' in text
    assert '↳ 面接官 #31 はい、なるほど。' in text


def test_dialogue_eval_page_side_by_side_comparison_and_report_roundtrip(tmp_path):
    from time import monotonic
    from PySide6.QtTest import QTest
    from cheetsheet.dialogue_eval import load_dialogue_report, save_dialogue_report
    from cheetsheet.dialogue_eval_view import DialogueEvalPage

    app = QApplication.instance() or QApplication([])
    ws = Workspace(Path('examples/workspaces/niihama-beverage'))
    page = DialogueEvalPage(lambda: None, repo_root=tmp_path, results_dir=tmp_path / 'results')
    page.set_workspace(ws)
    assert page.conversation is not None and page.conversation.id == '2027-04-15_05-30-00-main1-live'
    assert '学園祭受付の待機列分離' in page.gold_view.toPlainText()

    idx = page.analyzer_combo.findData('heuristic_offline')
    assert idx >= 0
    page.analyzer_combo.setCurrentIndex(idx)
    page.start_run()
    deadline = monotonic() + 10
    while page.worker is not None and monotonic() < deadline:
        QTest.qWait(20)
    app.processEvents()

    assert page.report is not None
    assert page.report.summary.total_turns_evaluated == 45
    assert 'Action一致' in page.summary_bar.text()
    assert page.predicted_view.toPlainText()
    assert '[差分]' in page.predicted_view.toPlainText()
    assert page.detail_view.toPlainText()

    # Roundtrip save/load JSON report into the side-by-side view.
    out = tmp_path / 'dialogue_report.json'
    save_dialogue_report(out, page.report)
    reloaded = load_dialogue_report(out)
    assert reloaded.summary == page.report.summary
    page.apply_report(reloaded)
    assert page.report.session_id == '2027-04-15_05-30-00-main1-live'
