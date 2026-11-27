"""GUI tests for Workspace Tag Settings tab (`TagSettingsWidget`)."""

from PySide6.QtCore import QCoreApplication, QEvent

from cheetsheet.tag_editor import TagSettingsWidget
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
    assert widget.enabled_check.isChecked()
    assert widget.isolate_check.isChecked()

    widget.enabled_check.setChecked(False)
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

    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
