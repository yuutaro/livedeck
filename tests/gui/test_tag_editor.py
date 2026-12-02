"""GUI tests for Workspace Tag Settings tab (`TagSettingsWidget`)."""

from PySide6.QtCore import QCoreApplication, QEvent

from cheetsheet.tag_editor import TagSettingsWidget, _ColorPaletteDialog
from cheetsheet.workspace import Workspace, WorkspaceConfig


def test_tag_settings_widget_edit_toggle_reset(tmp_path, qt_app):
    ws = Workspace.create(tmp_path / 'ws', WorkspaceConfig(name='タグUIテスト'))
    widget = TagSettingsWidget()
    widget.set_workspace(ws)
    qt_app.processEvents()

    assert widget.tab_badge_counts() == (11, 11)
    # Find 'knowledge' row and disable it
    knowledge_row = next(
        i for i in range(widget.tag_list.count())
        if widget.tag_list.item(i).data(256) == 'knowledge'
    )
    widget.tag_list.setCurrentRow(knowledge_row)
    assert widget.label_edit.text() == '専門質問'
    assert widget.enabled_check.text() == 'タグを有効化'
    assert widget.enabled_check.isChecked()
    assert widget.enabled_badge.text() == '有効'
    assert widget.isolate_check.isChecked()

    widget.enabled_check.setChecked(False)
    assert widget.enabled_badge.text() == '無効'

    dlg = _ColorPaletteDialog(widget.color_edit.text(), widget)
    dlg._choose('#5fd4e8')
    assert dlg.selected_color == '#5fd4e8'
    dlg.deleteLater()

    widget._pick_color('#5fd4e8')
    widget._save_current_tag()
    assert ws.tags_path.is_file()
    assert widget.tab_badge_counts() == (10, 11)
    assert not ws.tags().get('knowledge').enabled
    assert ws.tags().get('knowledge').color == '#5fd4e8'

    # Reset back to defaults
    widget._reset_defaults()
    assert not ws.tags_path.exists()
    assert widget.tab_badge_counts() == (11, 11)
    assert ws.tags().get('knowledge').enabled is True

    # fixed_script collapses LLM/RAG fallback by default and expands on toggle
    intro_row = next(
        i for i in range(widget.tag_list.count())
        if widget.tag_list.item(i).data(256) == 'self_intro'
    )
    widget.tag_list.setCurrentRow(intro_row)
    assert widget.mode_combo.currentData() == 'fixed_script'
    assert not hasattr(widget, 'phrase_edit')
    assert not widget.fallback_toggle.isHidden()
    assert widget.llm_box.isHidden()
    widget.fallback_toggle.setChecked(True)
    assert not widget.llm_box.isHidden()
    assert not widget.fallback_format_label.isHidden()
    assert 'strategy_card' in widget.fallback_format_label.text()

    # Inline fixed cue viewer/editor works for seeded opening.md as well
    opening_row = next(
        i for i in range(widget.tag_list.count())
        if widget.tag_list.item(i).data(256) == 'opening'
    )
    widget.tag_list.setCurrentRow(opening_row)
    assert widget.mode_combo.currentData() == 'fixed_script'
    assert widget.cue_stack.currentWidget() is widget.cue_preview
    assert 'よろしくお願いいたします' in widget.cue_editor.toPlainText()

    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
