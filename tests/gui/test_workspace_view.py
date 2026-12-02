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

        # 6 tabs in user workflow order: ドキュメント -> 引用レコード -> タグ設定 -> 固有名詞辞書 -> セッション履歴 -> 面接設定
        assert ws_page.subtabs.count() == 6
        assert ws_page.subtabs.tabText(0).startswith('ドキュメント')
        assert ws_page.subtabs.tabText(1).startswith('引用レコード')
        assert ws_page.subtabs.tabText(2).startswith('タグ設定')
        assert ws_page.subtabs.tabText(3).startswith('固有名詞辞書')
        assert ws_page.subtabs.tabText(4).startswith('セッション履歴')
        assert ws_page.subtabs.tabText(5) == '面接設定'
        assert ws_page.session_list.count() >= 1
        assert not hasattr(ws_page, 'conversations')

        # Loaded all 35 records and 9 documents, without the old in-app prepare button.
        assert '準備済み' in ws_page.status_badge.text()
        assert ws_page.record_list.count() == 35
        assert ws_page.doc_list.count() == 9
        assert ws_page.detail_title_edit.text().strip() != ''
        assert ws_page.detail_excerpt.toPlainText().strip() != ''
        assert not hasattr(ws_page, 'prepare')

        # Documents tab (index 0) shows ES.md and coverage view
        ws_page.subtabs.setCurrentIndex(0)
        qt_app.processEvents()
        es_row = next(
            i for i in range(ws_page.doc_list.count())
            if ws_page.doc_list.item(i).data(Qt.ItemDataRole.UserRole) == 'ES.md'
        )
        ws_page.doc_list.setCurrentRow(es_row)
        assert 'レコード 0件' in ws_page.cov_meta.text()
        assert '除外' in ws_page.cov_viewer.toPlainText()

        # Records tab (index 1): kind filter narrows to experience (9 records)
        ws_page.subtabs.setCurrentIndex(1)
        idx_exp = ws_page.kind_filter.findData('experience')
        assert idx_exp > 0
        ws_page.kind_filter.setCurrentIndex(idx_exp)
        assert ws_page.record_list.count() == 9

        # Search filter narrows further to POP record
        ws_page.search_input.setText('案内POP')
        assert ws_page.record_list.count() >= 1
        assert '案内POP' in ws_page.detail_title_edit.text() or '案内POP' in ws_page.detail_excerpt.toPlainText()

        # Settings tab (index 5) shows target_id and situation
        ws_page.subtabs.setCurrentIndex(5)
        qt_app.processEvents()
        assert ws_page.cfg_target_edit.text() == 'niihama-beverage'
        assert '新浜飲料' in ws_page.cfg_situation.toPlainText()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_workspace_in_app_editors_persist_documents_records_cues_settings_and_glossary(qt_app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox, QPlainTextEdit

    from cheetsheet.workspace import WorkspaceConfig
    from cheetsheet.workspace_view import LineNumberPlainTextEdit

    ws = Workspace.create(
        tmp_path / 'editable-ws',
        WorkspaceConfig(name='編集テストWS', target_id='acme', situation='一次面接', answer_policy='簡潔に'),
    )
    (ws.documents / 'メモ.md').write_text('# メモ\n初期本文', encoding='utf-8')

    session = Session(_DummySTT(), _DummyCapture())
    storage = QSettings(str(tmp_path / 'ws-edit.ini'), QSettings.Format.IniFormat)
    window = MainWindow(
        session,
        storage=storage,
        sources=lambda: [],
        playback_streams=lambda: [],
        workspace_path=ws.root,
    )
    window.show()
    try:
        ws_page = window.workspace_page
        # 1. Documents default to coverage link view; Preview toggle switches to Markdown preview; Edit switches to editor
        assert ws_page.doc_stack.currentWidget() is ws_page.cov_viewer
        assert not ws_page.doc_save_btn.isVisible()
        ws_page.doc_mode_preview_btn.setChecked(True)
        assert ws_page.doc_stack.currentWidget() is ws_page.doc_preview
        ws_page.doc_mode_preview_btn.setChecked(False)
        assert ws_page.doc_stack.currentWidget() is ws_page.cov_viewer
        assert isinstance(ws_page.doc_editor, LineNumberPlainTextEdit)
        assert ws_page.doc_editor.lineWrapMode() == QPlainTextEdit.LineWrapMode.WidgetWidth
        ws_page._set_doc_editing(True)
        assert ws_page.doc_stack.currentWidget() is ws_page.doc_editor
        ws_page.doc_editor.setPlainText('# メモ\n更新後の本文')
        ws_page._save_selected_doc()
        assert (ws.documents / 'メモ.md').read_text(encoding='utf-8') == '# メモ\n更新後の本文'
        assert ws_page.doc_stack.currentWidget() is ws_page.cov_viewer

        # 2. Add & edit & save manual reverse_question record (returns to read-only view mode after save)
        assert isinstance(ws_page.detail_excerpt, LineNumberPlainTextEdit)
        assert ws_page.detail_excerpt.lineWrapMode() == QPlainTextEdit.LineWrapMode.WidgetWidth
        assert ws_page.rec_del_btn.objectName() == 'wsDangerBtn'
        ws_page._add_record()
        assert not ws_page.detail_excerpt.isReadOnly()
        ws_page.detail_title_edit.setText('逆質問：配属後OJT')
        ws_page.detail_excerpt.setPlainText('配属後のOJT体制を教えてください。')
        ws_page._save_selected_record()
        assert ws_page.detail_excerpt.isReadOnly()
        assert not ws_page.rec_kind_combo.isEnabled()
        saved_recs = ws.records().records
        assert len(saved_recs) == 1
        assert saved_recs[0].kind == 'reverse_question'
        assert saved_recs[0].mode == 'fixed'
        assert saved_recs[0].title == '逆質問：配属後OJT'

        # Record delete requires confirmation modal (No cancels, Yes deletes)
        monkeypatch.setattr(QMessageBox, 'question', lambda *a, **kw: QMessageBox.StandardButton.No)
        ws_page._delete_selected_record()
        assert len(ws.records().records) == 1

        # 3. Fixed cue editor is embedded inside TagSettingsWidget; edit saves and returns to preview
        tag_ed = ws_page.tag_settings
        intro_row = next(
            i for i in range(tag_ed.tag_list.count())
            if tag_ed.tag_list.item(i).data(Qt.ItemDataRole.UserRole) == 'self_intro'
        )
        tag_ed.tag_list.setCurrentRow(intro_row)
        assert tag_ed.cue_stack.currentWidget() is tag_ed.cue_preview
        assert isinstance(tag_ed.cue_editor, LineNumberPlainTextEdit)
        tag_ed._set_cue_editing(True)
        assert tag_ed.cue_stack.currentWidget() is tag_ed.cue_editor
        tag_ed.cue_editor.setPlainText('# 自己紹介\nテスト太郎と申します。')
        tag_ed._save_current_cue()
        assert (ws.cues_dir / 'self_intro.md').is_file()
        assert tag_ed.cue_stack.currentWidget() is tag_ed.cue_preview

        # 4. Edit & save workspace settings
        ws_page.cfg_name_edit.setText('更新後WS')
        ws_page.cfg_situation.setPlainText('最終面接')
        ws_page._save_settings()
        assert ws.config().name == '更新後WS'
        assert ws.config().situation == '最終面接'

        # 5. Add & save standalone glossary.json
        ws_page._add_glossary_row()
        last = ws_page.glossary_table.rowCount() - 1
        ws_page.glossary_table.item(last, 0).setText('アクメ株式会社')
        ws_page.glossary_table.item(last, 1).setText('あくめかぶしきがいしゃ')
        ws_page._save_glossary()
        assert ws.glossary_path.is_file()
        assert any(e.term == 'アクメ株式会社' for e in ws.glossary())
        assert 'アクメ株式会社' in ws_page.glossary_prompt_view.toPlainText()
        assert 'アクメ株式会社' in ws_page.glossary_hints_view.toPlainText()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_bidirectional_links_drift_warnings_and_one_click_repairs(qt_app, tmp_path):
    from cheetsheet.workspace import Record, Records, WorkspaceConfig, evaluate_record_link

    ws = Workspace.create(tmp_path / 'drift-ws', WorkspaceConfig(name='乖離テストWS', target_id='acme'))
    doc_file = ws.documents / '実績.md'
    doc_file.write_text('# 実績\n受付の待機時間を短縮した。\n', encoding='utf-8')
    ws.save_records(Records(records=[
        Record(
            id='rec-1',
            kind='experience',
            title='受付改善',
            mode='searchable',
            path='実績.md',
            first_line=2,
            last_line=2,
            headings=['実績'],
            text='受付の待機時間を短縮した。',
        ),
    ]))

    # 1. Synced initially
    assert evaluate_record_link(ws.records().records[0], ws.originals()).kind == 'synced'

    # 2. Inserting lines above causes `shifted`
    doc_file.write_text('# 実績\n追記1\n追記2\n受付の待機時間を短縮した。\n', encoding='utf-8')
    st_shifted = evaluate_record_link(ws.records().records[0], ws.originals())
    assert st_shifted.kind == 'shifted' and st_shifted.matched_first_line == 4 and st_shifted.matched_last_line == 4

    session = Session(_DummySTT(), _DummyCapture())
    storage = QSettings(str(tmp_path / 'drift.ini'), QSettings.Format.IniFormat)
    window = MainWindow(
        session,
        storage=storage,
        sources=lambda: [],
        playback_streams=lambda: [],
        workspace_path=ws.root,
    )
    window.show()
    try:
        ws_page = window.workspace_page
        window.tabs.setCurrentWidget(ws_page)
        qt_app.processEvents()
        assert '乖離1件' in ws_page.status_badge.text()

        # Bidirectional jump: document -> record -> document
        ws_page.jump_to_record('rec-1')
        assert ws_page.subtabs.currentIndex() == 1
        assert ws_page.rec_drift_bar.isVisible()
        assert ws_page.rec_sync_lines_btn.isVisible()

        # One-click auto-sync fixes line numbers
        ws_page._repair_sync_lines()
        repaired = ws.records().records[0]
        assert (repaired.first_line, repaired.last_line) == (4, 4)
        assert not ws_page.rec_drift_bar.isVisible()

        # Modifying text in document causes `diverged` -> unlink converts to manual record
        doc_file.write_text('# 実績\n追記1\n追記2\n別内容に書き換えた。\n', encoding='utf-8')
        ws_page.reload_workspace()
        ws_page.jump_to_record('rec-1')
        assert ws_page.rec_drift_bar.isVisible()
        assert ws_page.rec_pull_doc_btn.isVisible()

        ws_page._jump_to_record_source()
        assert ws_page.subtabs.currentIndex() == 0

        ws_page.jump_to_record('rec-1')
        ws_page._repair_unlink_record()
        unlinked = ws.records().records[0]
        assert unlinked.path == ''
        assert not ws_page.rec_drift_bar.isVisible()
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_workspace_clone_discovery_create_dialog_and_switcher(qt_app, tmp_path):
    from cheetsheet.workspace import (
        WorkspaceConfig,
        discover_workspaces,
        slugify_workspace_dirname,
    )
    from cheetsheet.workspace_view import _CreateWorkspaceDialog

    assert slugify_workspace_dirname('新浜飲料 一次面接') == '新浜飲料-一次面接'
    assert slugify_workspace_dirname('Acme / Corp: 2027') == 'Acme-Corp-2027'

    # Create source workspace in a custom directory (simulating a user's personal AI folder)
    from cheetsheet.workspace import Record, Records
    custom_dir = tmp_path / 'personal-ai'
    ws_a = Workspace.create(
        custom_dir / 'acme-corp',
        WorkspaceConfig(name='アクメ株式会社', target_id='acme-corp', answer_policy='結論から話す'),
    )
    (ws_a.documents / 'プロフィール.md').write_text('# プロフィール\n水野 遥', encoding='utf-8')
    (ws_a.cues_dir / 'self_intro.md').write_text('# 自己紹介\nよろしくお願いします。', encoding='utf-8')
    ws_a.save_records(Records(records=[
        Record(id='rec-prof', path='プロフィール.md', first_line=1, last_line=2, kind='profile',
               title='プロフィール', summary='基本情報', text='# プロフィール\n水野 遥', mode='fixed'),
        Record(id='rec-comp', path='', first_line=1, last_line=1, kind='company', target_id='acme-corp',
               title='アクメ企業情報', summary='前社情報', text='アクメの企業研究メモ', mode='searchable'),
    ]))
    (ws_a.root / 'sessions').mkdir()
    (ws_a.root / 'sessions' / 'old.json').write_text('{}', encoding='utf-8')

    # Clone skips sessions/ and TARGET_KINDS (company/job/motivation) while inheriting shared records & answer_policy
    ws_b = Workspace.clone(ws_a, custom_dir / 'beta-corp', WorkspaceConfig(name='ベータ株式会社'))
    assert (ws_b.documents / 'プロフィール.md').is_file()
    assert (ws_b.cues_dir / 'self_intro.md').is_file()
    assert not (ws_b.root / 'sessions').exists()
    assert ws_b.config().name == 'ベータ株式会社'
    assert ws_b.config().answer_policy == '結論から話す'
    cloned_recs = ws_b.records()
    assert [r.id for r in cloned_recs.records] == ['rec-prof']
    ws_b.validate(cloned_recs)  # Must validate cleanly even with target_id=''

    found = discover_workspaces([ws_a.root, ws_b.root], base_dir=tmp_path / 'empty-default')
    assert [(p, n) for p, n in found] == [
        (ws_a.root, 'アクメ株式会社'),
        (ws_b.root, 'ベータ株式会社'),
    ]

    # Create dialog auto-fills folder name and supports custom parent + clone source
    dlg = _CreateWorkspaceDialog(known=found, default_parent=custom_dir)
    dlg.name_edit.setText('ガンマ株式会社 最終')
    assert dlg.folder_edit.text() == 'ガンマ株式会社-最終'
    assert dlg.target_path == custom_dir / 'ガンマ株式会社-最終'
    dlg.clone_combo.setCurrentIndex(1)
    assert dlg.clone_source == ws_a.root
    dlg.deleteLater()

    # MainWindow switcher dropdown switches between arbitrary-path workspaces
    session = Session(_DummySTT(), _DummyCapture())
    storage = QSettings(str(tmp_path / 'ws-switch.ini'), QSettings.Format.IniFormat)
    window = MainWindow(
        session,
        storage=storage,
        sources=lambda: [],
        playback_streams=lambda: [],
        workspace_path=ws_a.root,
    )
    try:
        ws_page = window.workspace_page
        ws_page.select(ws_b)
        ws_page.select(ws_a)
        switcher = window.workspace_switchers[0]
        assert switcher.currentData() == str(ws_a.root)
        idx_b = switcher.findData(str(ws_b.root))
        assert idx_b >= 0
        ws_page.handle_switcher_activated(switcher, idx_b)
        assert ws_page.workspace is not None and ws_page.workspace.root == ws_b.root
        assert switcher.currentData() == str(ws_b.root)
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
