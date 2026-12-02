"""Workspace Tag Settings tab widget (enable/disable, customize, add/delete, reset to defaults)."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .fixed_cues import CUES_DIRNAME, fixed_cue_specs_for
from .taxonomy import (
    DEFAULT_TAG_REGISTRY,
    HEX_COLOR_RE,
    NON_DISABLEABLE_TAG_IDS,
    RESPONSE_MODE_LABELS,
    TAG_COLOR_PALETTE,
    TAG_ID_RE,
    IntentTagSpec,
    ResponseMode,
    TagRegistry,
    default_tag_registry,
)
from .workspace import Workspace

_RAG_KINDS: tuple[tuple[str, str], ...] = (
    ('profile', 'プロフィール'),
    ('self_intro', '自己紹介'),
    ('experience', '経験・実績'),
    ('research', '研究・ゼミ'),
    ('es', 'ES固有'),
    ('motivation', '志望動機'),
    ('company', '企業情報'),
    ('job', '求人・職種'),
    ('reverse_question', '逆質問候補'),
    ('values', '価値観・強み'),
    ('constraints', '勤務条件'),
    ('knowledge', '専門知識'),
)

_DEFAULT_FIXED_KINDS = frozenset({'profile', 'self_intro', 'values', 'constraints', 'reverse_question'})


def _hex_to_rgba(color: str, alpha: float) -> str:
    h = color.lstrip('#')
    if len(h) != 6:
        return f'rgba(170, 183, 202, {alpha:.2f})'
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r}, {g}, {b}, {alpha:.2f})'


_ENABLED_BADGE_COLOR = '#71ddc1'
_DISABLED_BADGE_COLOR = '#7c8798'


def _status_badge_style(enabled: bool) -> str:
    color = _ENABLED_BADGE_COLOR if enabled else _DISABLED_BADGE_COLOR
    return (
        f'background: {_hex_to_rgba(color, 0.16)}; color: {color}; '
        f'border: 1px solid {_hex_to_rgba(color, 0.45)}; border-radius: 9px; '
        'padding: 1px 7px; font-size: 10px; font-weight: bold;'
    )


class _ColorPaletteDialog(QDialog):
    """Sub-window showing curated dark-theme tag color swatches plus optional custom color picker."""

    def __init__(self, current_color: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle('バッジ色を選択')
        self.selected_color: str = current_color if HEX_COLOR_RE.fullmatch(current_color) else '#aab7ca'

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        hint = QLabel('プリセット色をクリックして選択してください')
        hint.setStyleSheet('color: #aab3bf; font-size: 12px;')
        layout.addWidget(hint)

        grid = QGridLayout()
        grid.setSpacing(8)
        for idx, (cname, hex_col) in enumerate(TAG_COLOR_PALETTE):
            is_cur = hex_col.lower() == self.selected_color.lower()
            btn = QPushButton(f'● {cname}')
            btn.setToolTip(hex_col)
            border = f'2px solid {hex_col}' if is_cur else '1px solid #3b4658'
            btn.setStyleSheet(
                f'QPushButton {{ background: #1d242e; color: {hex_col}; border: {border}; '
                'border-radius: 6px; padding: 6px 10px; font-weight: bold; text-align: left; }'
                f'QPushButton:hover {{ background: #263040; border: 1px solid {hex_col}; }}'
            )
            btn.clicked.connect(lambda _=False, c=hex_col: self._choose(c))
            grid.addWidget(btn, idx // 3, idx % 3)
        layout.addLayout(grid)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        custom_btn = QPushButton('カスタム色…')
        custom_btn.clicked.connect(self._open_custom_color)
        cancel_btn = QPushButton('キャンセル')
        cancel_btn.clicked.connect(self.reject)
        bottom.addWidget(custom_btn)
        bottom.addStretch(1)
        bottom.addWidget(cancel_btn)
        layout.addLayout(bottom)

    def _choose(self, hex_color: str):
        self.selected_color = hex_color
        self.accept()

    def _open_custom_color(self):
        picked = QColorDialog.getColor(QColor(self.selected_color), self, 'カスタム色を選択')
        if picked.isValid():
            self._choose(picked.name())


def _tag_row_widget(spec: IntentTagSpec) -> QWidget:
    """Explorer row: white/bright for enabled tags, muted gray for disabled tags."""
    row = QWidget()
    row.setStyleSheet('background: transparent;')
    outer = QVBoxLayout(row)
    outer.setContentsMargins(8, 6, 8, 6)
    outer.setSpacing(3)

    top = QHBoxLayout()
    top.setSpacing(6)

    dot = QLabel('●')
    dot.setStyleSheet(
        f'background: transparent; color: {spec.color if spec.enabled else "#596475"}; font-size: 12px;'
    )
    dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(dot)

    name = QLabel(spec.label)
    name.setTextFormat(Qt.TextFormat.PlainText)
    name.setStyleSheet(
        'background: transparent; font-weight: bold; font-size: 13px; '
        + ('color: #f1f3f6;' if spec.enabled else 'color: #7c8798;')
    )
    name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(name, 1)

    badge = QLabel('有効' if spec.enabled else '無効')
    badge.setTextFormat(Qt.TextFormat.PlainText)
    badge.setStyleSheet(_status_badge_style(spec.enabled))
    badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(badge)
    outer.addLayout(top)

    mode_short = RESPONSE_MODE_LABELS.get(spec.response_mode, spec.response_mode).split('（', 1)[0]
    kind_mark = '' if spec.is_builtin else ' · 独自'
    sub = QLabel(f'{spec.id} · {mode_short}{kind_mark}')
    sub.setTextFormat(Qt.TextFormat.PlainText)
    sub.setStyleSheet(
        'background: transparent; font-size: 11px; '
        + ('color: #95a2b3;' if spec.enabled else 'color: #636e7e;')
    )
    sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    outer.addWidget(sub)
    return row


class TagSettingsWidget(QWidget):
    """Two-pane explorer & editor for workspace `<workspace>/tags.json`."""

    tags_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.workspace: Workspace | None = None
        self.registry: TagRegistry = default_tag_registry()
        self._current_tag_id: str | None = None
        self._loading_form = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        # --- Left pane: Explorer ---
        left = QWidget()
        l_layout = QVBoxLayout(left)
        l_layout.setContentsMargins(0, 0, 0, 0)
        l_layout.setSpacing(6)

        self.tag_list = QListWidget()
        self.tag_list.setObjectName('wsList')
        self.tag_list.currentRowChanged.connect(self._on_row_changed)
        l_layout.addWidget(self.tag_list, 1)

        l_btns = QHBoxLayout()
        l_btns.setSpacing(6)
        self.add_btn = QPushButton('＋ タグ追加')
        self.add_btn.clicked.connect(self._add_tag)
        self.delete_btn = QPushButton('削除')
        self.delete_btn.clicked.connect(self._delete_tag)
        self.reset_btn = QPushButton('デフォルトに戻す')
        self.reset_btn.clicked.connect(self._reset_defaults)
        l_btns.addWidget(self.add_btn)
        l_btns.addWidget(self.delete_btn)
        l_btns.addStretch(1)
        l_btns.addWidget(self.reset_btn)
        l_layout.addLayout(l_btns)
        splitter.addWidget(left)

        # --- Right pane: Editor inside scroll area ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        right = QFrame()
        right.setObjectName('wsCard')
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(14, 12, 14, 12)
        r_layout.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self.tag_title = QLabel('タグを選択してください')
        self.tag_title.setObjectName('wsDetailTitle')
        self.tag_title.setTextFormat(Qt.TextFormat.PlainText)
        hdr.addWidget(self.tag_title, 1)
        self.enabled_badge = QLabel('有効')
        self.enabled_badge.setTextFormat(Qt.TextFormat.PlainText)
        self.enabled_badge.setStyleSheet(_status_badge_style(True))
        hdr.addWidget(self.enabled_badge)
        self.enabled_check = QCheckBox('タグを有効化')
        self.enabled_check.toggled.connect(self._on_enabled_toggled)
        hdr.addWidget(self.enabled_check)
        r_layout.addLayout(hdr)

        self.tag_meta = QLabel('')
        self.tag_meta.setObjectName('wsMeta')
        self.tag_meta.setTextFormat(Qt.TextFormat.PlainText)
        r_layout.addWidget(self.tag_meta)

        # Label + Color row
        lbl_row = QHBoxLayout()
        lbl_row.setSpacing(10)
        lbl_col = QVBoxLayout()
        lbl_col.setSpacing(4)
        l1 = QLabel('表示名（ラベル）')
        l1.setObjectName('wsSectionLabel')
        lbl_col.addWidget(l1)
        self.label_edit = QLineEdit()
        self.label_edit.textEdited.connect(self._on_form_edited)
        lbl_col.addWidget(self.label_edit)
        lbl_row.addLayout(lbl_col, 2)

        color_col = QVBoxLayout()
        color_col.setSpacing(4)
        l2 = QLabel('バッジ色')
        l2.setObjectName('wsSectionLabel')
        color_col.addWidget(l2)
        c_input_row = QHBoxLayout()
        c_input_row.setSpacing(6)
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(28, 26)
        self.color_btn.setToolTip('クリックしてカラーパレットを開く')
        self.color_btn.clicked.connect(self._open_color_palette)
        c_input_row.addWidget(self.color_btn)
        self.color_edit = QLineEdit()
        self.color_edit.setMaximumWidth(96)
        self.color_edit.textEdited.connect(self._on_color_text_edited)
        c_input_row.addWidget(self.color_edit)
        c_input_row.addStretch(1)
        color_col.addLayout(c_input_row)
        lbl_row.addLayout(color_col, 1)
        r_layout.addLayout(lbl_row)

        # Classification rule description
        desc_lbl = QLabel('判定ルール説明（中段アナライザの分類基準）')
        desc_lbl.setObjectName('wsSectionLabel')
        r_layout.addWidget(desc_lbl)
        self.desc_edit = QPlainTextEdit()
        self.desc_edit.setObjectName('wsExcerpt')
        self.desc_edit.setMaximumHeight(76)
        self.desc_edit.textChanged.connect(self._on_form_edited)
        r_layout.addWidget(self.desc_edit)

        # Response mode selector
        mode_lbl = QLabel('回答方式')
        mode_lbl.setObjectName('wsSectionLabel')
        r_layout.addWidget(mode_lbl)
        self.mode_combo = QComboBox()
        for mode_id, mode_label in RESPONSE_MODE_LABELS.items():
            self.mode_combo.addItem(mode_label, mode_id)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        r_layout.addWidget(self.mode_combo)

        # Fixed phrase section
        self.phrase_box = QFrame()
        self.phrase_box.setObjectName('wsInnerCard')
        p_layout = QVBoxLayout(self.phrase_box)
        p_layout.setContentsMargins(10, 8, 10, 8)
        p_layout.setSpacing(4)
        p_lbl = QLabel('定型文テキスト（0ms 表示）')
        p_lbl.setObjectName('wsSectionLabel')
        p_layout.addWidget(p_lbl)
        self.phrase_edit = QLineEdit()
        self.phrase_edit.textEdited.connect(self._on_form_edited)
        p_layout.addWidget(self.phrase_edit)
        r_layout.addWidget(self.phrase_box)

        # Fixed script section
        self.script_box = QFrame()
        self.script_box.setObjectName('wsInnerCard')
        s_layout = QHBoxLayout(self.script_box)
        s_layout.setContentsMargins(10, 8, 10, 8)
        s_layout.setSpacing(8)
        self.script_label = QLabel('固定台本ファイル')
        self.script_label.setObjectName('wsMeta')
        s_layout.addWidget(self.script_label, 1)
        self.open_script_btn = QPushButton('固定台本を開く / 作成')
        self.open_script_btn.clicked.connect(self._open_fixed_script)
        s_layout.addWidget(self.open_script_btn)
        r_layout.addWidget(self.script_box)

        # LLM / RAG / Prompt section
        self.llm_box = QFrame()
        self.llm_box.setObjectName('wsInnerCard')
        m_layout = QVBoxLayout(self.llm_box)
        m_layout.setContentsMargins(10, 8, 10, 8)
        m_layout.setSpacing(8)

        rag_top = QHBoxLayout()
        rag_top.setSpacing(12)
        self.rag_enabled_check = QCheckBox('RAG を有効にする（ワークスペース資料を参照）')
        self.rag_enabled_check.toggled.connect(self._on_rag_toggled)
        rag_top.addWidget(self.rag_enabled_check)
        self.isolate_check = QCheckBox('個人設定・会話履歴を分離（専門質問向け）')
        self.isolate_check.toggled.connect(self._on_form_edited)
        rag_top.addWidget(self.isolate_check)
        rag_top.addStretch(1)
        m_layout.addLayout(rag_top)

        kind_lbl = QLabel('参照対象の資料種別')
        kind_lbl.setObjectName('wsSectionLabel')
        m_layout.addWidget(kind_lbl)

        self.kind_checks: dict[str, QCheckBox] = {}
        kind_grid = QGridLayout()
        kind_grid.setSpacing(6)
        for idx, (kind_id, kind_label) in enumerate(_RAG_KINDS):
            cb = QCheckBox(f'{kind_label} ({kind_id})')
            cb.toggled.connect(self._on_form_edited)
            kind_grid.addWidget(cb, idx // 3, idx % 3)
            self.kind_checks[kind_id] = cb
        m_layout.addLayout(kind_grid)

        inst_lbl = QLabel('プロンプト設定（回答生成時の指示）')
        inst_lbl.setObjectName('wsSectionLabel')
        m_layout.addWidget(inst_lbl)
        self.instruction_edit = QPlainTextEdit()
        self.instruction_edit.setObjectName('wsExcerpt')
        self.instruction_edit.setMaximumHeight(78)
        self.instruction_edit.textChanged.connect(self._on_form_edited)
        m_layout.addWidget(self.instruction_edit)
        r_layout.addWidget(self.llm_box)

        # Save bar
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.status_label = QLabel('')
        self.status_label.setObjectName('wsMeta')
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        footer.addWidget(self.status_label, 1)
        self.save_btn = QPushButton('変更を保存')
        self.save_btn.setProperty('primary', True)
        self.save_btn.clicked.connect(self._save_current_tag)
        footer.addWidget(self.save_btn)
        r_layout.addLayout(footer)
        r_layout.addStretch(1)

        scroll.setWidget(right)
        splitter.addWidget(scroll)
        splitter.setSizes([340, 840])
        layout.addWidget(splitter, 1)

        self._set_editor_enabled(False)

    # --- Public API ---

    def set_workspace(self, ws: Workspace | None):
        self.workspace = ws
        if ws is None:
            self.registry = default_tag_registry()
        else:
            try:
                self.registry = ws.tags()
            except (ValueError, OSError) as exc:
                self.registry = default_tag_registry()
                self.status_label.setText(f'tags.json 読込エラー（既定を表示）: {exc}')
        self._refresh_list(select_id=self._current_tag_id)

    def tab_badge_counts(self) -> tuple[int, int]:
        enabled = sum(1 for spec in self.registry if spec.enabled)
        return enabled, len(self.registry)

    # --- Internal helpers ---

    def _set_editor_enabled(self, enabled: bool):
        for w in (
            self.enabled_check, self.label_edit, self.color_btn, self.color_edit, self.desc_edit,
            self.mode_combo, self.phrase_edit, self.open_script_btn,
            self.rag_enabled_check, self.isolate_check, self.instruction_edit,
            self.save_btn,
        ):
            w.setEnabled(enabled)
        for cb in self.kind_checks.values():
            cb.setEnabled(enabled)

    def _refresh_list(self, select_id: str | None = None):
        has_ws = self.workspace is not None
        self.add_btn.setEnabled(has_ws)
        self.reset_btn.setEnabled(has_ws)

        self.tag_list.blockSignals(True)
        self.tag_list.clear()
        target_row = 0
        for idx, spec in enumerate(self.registry):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, spec.id)
            row_w = _tag_row_widget(spec)
            item.setSizeHint(QSize(0, row_w.sizeHint().height() + 4))
            self.tag_list.addItem(item)
            self.tag_list.setItemWidget(item, row_w)
            if select_id and spec.id == select_id:
                target_row = idx
        self.tag_list.blockSignals(False)

        if self.tag_list.count() > 0:
            self.tag_list.setCurrentRow(target_row)
            self._on_row_changed(target_row)
        else:
            self._current_tag_id = None
            self._set_editor_enabled(False)
            self.delete_btn.setEnabled(False)

    def _on_row_changed(self, row: int):
        item = self.tag_list.item(row) if row >= 0 else None
        tag_id = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not tag_id or not self.registry.has(tag_id):
            self._current_tag_id = None
            self._set_editor_enabled(False)
            self.delete_btn.setEnabled(False)
            return

        spec = self.registry.get(tag_id)
        self._current_tag_id = tag_id
        self._loading_form = True
        try:
            has_ws = self.workspace is not None
            self._set_editor_enabled(has_ws)
            self.tag_title.setText(f'{spec.label} ({spec.id})')
            kind_desc = '組み込みタグ' if spec.is_builtin else 'ユーザー独自タグ'
            self.tag_meta.setText(f'ID: {spec.id} · {kind_desc}')

            self.enabled_check.setChecked(spec.enabled)
            self._update_enabled_badge(spec.enabled)
            can_disable = spec.id not in NON_DISABLEABLE_TAG_IDS
            self.enabled_check.setEnabled(has_ws and can_disable)
            self.delete_btn.setEnabled(has_ws and not spec.is_builtin)

            self.label_edit.setText(spec.label)
            self.color_edit.setText(spec.color)
            self._update_color_preview(spec.color)
            self.desc_edit.setPlainText(spec.description)

            mode_idx = self.mode_combo.findData(spec.response_mode)
            self.mode_combo.setCurrentIndex(max(0, mode_idx))

            self.phrase_edit.setText(spec.fixed_response)
            self.script_label.setText(f'ファイル: {CUES_DIRNAME}/{spec.id}.md')

            selected_kinds = set(spec.fixed) | set(spec.searchable)
            self.rag_enabled_check.setChecked(bool(selected_kinds))
            self.isolate_check.setChecked(spec.isolate_context)
            for kind_id, cb in self.kind_checks.items():
                cb.setChecked(kind_id in selected_kinds)
            self.instruction_edit.setPlainText(spec.instruction)
            self._sync_mode_visibility()
            self._sync_rag_checkboxes()
            self.status_label.setText('')
        finally:
            self._loading_form = False

    def _update_enabled_badge(self, enabled: bool):
        self.enabled_badge.setText('有効' if enabled else '無効')
        self.enabled_badge.setStyleSheet(_status_badge_style(enabled))

    def _on_enabled_toggled(self, checked: bool):
        self._update_enabled_badge(checked)
        self._on_form_edited()

    def _update_color_preview(self, color: str):
        valid = color if HEX_COLOR_RE.fullmatch(color) else '#aab7ca'
        self.color_btn.setStyleSheet(
            f'QPushButton {{ background: {valid}; border: 1px solid #455065; border-radius: 5px; }}'
            'QPushButton:hover { border: 2px solid #ffffff; }'
        )

    def _open_color_palette(self):
        dlg = _ColorPaletteDialog(self.color_edit.text().strip(), self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._pick_color(dlg.selected_color)

    def _pick_color(self, hex_color: str):
        self.color_edit.setText(hex_color)
        self._update_color_preview(hex_color)
        self._on_form_edited()

    def _on_color_text_edited(self, text: str):
        self._update_color_preview(text.strip())
        self._on_form_edited()

    def _on_mode_changed(self, _index: int):
        self._sync_mode_visibility()
        self._on_form_edited()

    def _on_rag_toggled(self, _checked: bool):
        self._sync_rag_checkboxes()
        self._on_form_edited()

    def _sync_mode_visibility(self):
        mode = self.mode_combo.currentData()
        self.phrase_box.setVisible(mode == 'fixed_phrase')
        self.script_box.setVisible(mode == 'fixed_script')
        self.llm_box.setVisible(mode in ('fixed_script', 'strategy_card', 'cue_card', 'knowledge_card', 'choice_cards'))

    def _sync_rag_checkboxes(self):
        active = self.workspace is not None and self.rag_enabled_check.isChecked()
        for cb in self.kind_checks.values():
            cb.setEnabled(active)

    def _on_form_edited(self, *_):
        if self._loading_form:
            return
        self.status_label.setText('未保存の変更があります')

    def _save_current_tag(self):
        if self.workspace is None or not self._current_tag_id or not self.registry.has(self._current_tag_id):
            return
        prev = self.registry.get(self._current_tag_id)
        mode: ResponseMode = self.mode_combo.currentData() or 'strategy_card'

        llm_modes = ('fixed_script', 'strategy_card', 'cue_card', 'knowledge_card', 'choice_cards')
        fixed_kinds: list[str] = []
        searchable_kinds: list[str] = []
        if mode in llm_modes and self.rag_enabled_check.isChecked():
            prev_fixed = set(prev.fixed)
            for kind_id, cb in self.kind_checks.items():
                if not cb.isChecked():
                    continue
                if kind_id in prev_fixed or kind_id in _DEFAULT_FIXED_KINDS:
                    fixed_kinds.append(kind_id)
                    if kind_id in ('company', 'job', 'motivation'):
                        searchable_kinds.append(kind_id)
                else:
                    searchable_kinds.append(kind_id)

        try:
            updated = IntentTagSpec(
                id=prev.id,
                label=self.label_edit.text().strip(),
                description=self.desc_edit.toPlainText().strip(),
                color=self.color_edit.text().strip() or prev.color,
                enabled=True if prev.id in NON_DISABLEABLE_TAG_IDS else self.enabled_check.isChecked(),
                response_mode=mode,
                instruction=self.instruction_edit.toPlainText().strip() if mode in llm_modes else '',
                fixed=tuple(fixed_kinds),
                searchable=tuple(searchable_kinds),
                effort='detailed' if mode == 'knowledge_card' else prev.effort,
                web_policy=prev.web_policy,
                isolate_context=self.isolate_check.isChecked() if mode in llm_modes else False,
                fixed_response=self.phrase_edit.text().strip() if mode == 'fixed_phrase' else '',
            )
            self.registry.replace(updated)
            self.workspace.save_tags(self.registry)
        except (ValueError, OSError) as exc:
            self.status_label.setText(f'保存エラー: {exc}')
            return

        self._refresh_list(select_id=updated.id)
        self.status_label.setText('tags.json に保存しました')
        self.tags_changed.emit()

    def _add_tag(self):
        if self.workspace is None:
            return
        raw_id, ok = QInputDialog.getText(
            self,
            '独自タグを追加',
            'タグ ID（半角小文字英数字と _ のみ、例: connectivity_check）:',
        )
        if not ok or not raw_id.strip():
            return
        tag_id = raw_id.strip()
        if not TAG_ID_RE.fullmatch(tag_id):
            self.status_label.setText('タグ ID は半角小文字英数字とアンダースコアのみ使用できます。')
            return
        if self.registry.has(tag_id):
            self.status_label.setText(f'タグ ID「{tag_id}」は既に存在します。')
            return

        color = TAG_COLOR_PALETTE[len(self.registry) % len(TAG_COLOR_PALETTE)][1]
        new_spec = IntentTagSpec(
            id=tag_id,
            label=tag_id,
            description=f'{tag_id} に該当する発話。',
            color=color,
            enabled=True,
            response_mode='cue_card',
            instruction='簡潔に要点と話し方をまとめる。',
        )
        try:
            self.registry.register(new_spec)
            self.workspace.save_tags(self.registry)
        except (ValueError, OSError) as exc:
            self.status_label.setText(f'追加エラー: {exc}')
            return

        self._refresh_list(select_id=tag_id)
        self.status_label.setText(f'独自タグ「{tag_id}」を追加しました')
        self.tags_changed.emit()

    def _delete_tag(self):
        if self.workspace is None or not self._current_tag_id or not self.registry.has(self._current_tag_id):
            return
        spec = self.registry.get(self._current_tag_id)
        if spec.is_builtin:
            return
        self.registry.unregister(spec.id)
        try:
            self.workspace.save_tags(self.registry)
        except OSError as exc:
            self.status_label.setText(f'削除エラー: {exc}')
            return
        self._current_tag_id = None
        self._refresh_list()
        self.status_label.setText(f'独自タグ「{spec.id}」を削除しました')
        self.tags_changed.emit()

    def _reset_defaults(self):
        if self.workspace is None:
            return
        try:
            self.registry = self.workspace.reset_tags()
        except OSError as exc:
            self.status_label.setText(f'初期化エラー: {exc}')
            return
        self._refresh_list(select_id=self._current_tag_id)
        self.status_label.setText('デフォルトのタグ設定に戻しました')
        self.tags_changed.emit()

    def _open_fixed_script(self):
        if self.workspace is None or not self._current_tag_id:
            return
        specs = {s.id: s for s in fixed_cue_specs_for(self.registry)}
        spec = specs.get(self._current_tag_id)
        path = self.workspace.cues_dir / f'{self._current_tag_id}.md'
        if not path.is_file():
            try:
                self.workspace.cues_dir.mkdir(parents=True, exist_ok=True)
                template = spec.template if spec is not None else f'# {self.label_edit.text().strip() or self._current_tag_id}\n\nここに話す内容を入力してください。\n'
                path.write_text(template, encoding='utf-8')
            except OSError as exc:
                self.status_label.setText(f'固定台本を作成できませんでした: {exc}')
                return
            self.tags_changed.emit()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
