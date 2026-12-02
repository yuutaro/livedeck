"""Switchable visual layouts for the same chronological transcript."""

from bunkai import Bunkai
from PySide6.QtCore import QEvent, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPen, QTextBlockFormat, QTextCharFormat, QTextCursor,
    QTextFrameFormat, QTextLength, QTextTableFormat,
)
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QTextEdit, QWidget

from .core import Speaker
from .i18n import tr
from .intent_badges import intent_style
from .taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry
from .transcript_layout import display_runs, sentence_offsets
from .transcript_topics import (
    DEFAULT_TRANSCRIPT_LAYOUT,
    INITIAL_SETUP_TOPIC,
    TopicMeta,
    build_topic_rows,
    list_transcript_layouts,
    topic_accent_color,
)


LAYOUTS = tuple((spec.id, spec.label) for spec in list_transcript_layouts())
def _speaker_label(speaker: Speaker) -> str:
    return tr('transcript.speaker_interviewer') if speaker == Speaker.INTERVIEWER else tr('transcript.speaker_user')


_LABELS = {Speaker.INTERVIEWER: "面接官", Speaker.USER: "自分"}
_SPEAKER_COLORS = {Speaker.INTERVIEWER: "#b4a8ff", Speaker.USER: "#71ddc1"}
_RAIL_NEUTRAL = "#525f71"
_INTERIM_COLOR = "#b1bac7"
_TIMELINE_ROW = '#1b222c'
_TIMELINE_HOVER = '#262e38'
_TIMELINE_SELECTED = '#343266'
_TIMELINE_BORDER = '#303a48'
_CHAT_BG_INTERVIEWER = '#22283a'
_CHAT_BG_INTERVIEWER_WAIT = '#1b202b'
_CHAT_BG_USER = '#172c2a'
_CHAT_BG_BACKCHANNEL = '#191f28'
_CHAT_BG_HEADER = '#1d2432'
_CHAT_BORDER_INTERVIEWER = '#3c4666'
_CHAT_BORDER_USER = '#2c5952'
_CHAT_BORDER_WAIT = '#323a4a'
_CHAT_BORDER_BACKCHANNEL = '#2d3746'


def elapsed(start_ns):
    minutes, seconds = divmod(max(0, start_ns) // 1_000_000_000, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _ink(color, *, small=False, bold=False):
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(color))
    if small:
        fmt.setFontPointSize(9)
    if bold:
        fmt.setFontWeight(600)
    return fmt


class TimelineLegend(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        for speaker, key in (
            (Speaker.INTERVIEWER, 'transcript.speaker_interviewer'),
            (Speaker.USER, 'transcript.speaker_user'),
        ):
            marker = '●' if speaker == Speaker.INTERVIEWER else '○'
            entry = QLabel(f'{marker} {tr(key)}')
            entry.setStyleSheet(f'color: {_SPEAKER_COLORS[speaker]}; font-size: 12px;')
            layout.addWidget(entry)


class TranscriptView(QTextEdit):
    question_selected = Signal(object)
    selection_cleared = Signal()
    generate_requested = Signal(object)
    turn_clicked = Signal(object)

    def __init__(self, *, turn_numbers=False):
        super().__init__()
        self._turn_numbers = turn_numbers
        self.setObjectName("transcript")
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self._turns = ()
        self._topic_map: dict[int, TopicMeta] = {}
        self._answer_keys = frozenset()
        self._mismatch_keys = frozenset()
        self._intent_marks = {}
        self._inline_generate = False
        self._generate_enabled = True
        self._selected_key = None
        self._selected_turn_key = None
        self._row_keys = []
        self._row_turn_keys = []
        self._row_main_cols: list[int | None] = []
        self._turn_row_cursors: dict[int, QTextCursor] = {}
        self._mode = DEFAULT_TRANSCRIPT_LAYOUT
        self._splitter = Bunkai()
        self._markers = []
        self._topic_rail_nodes = []
        self._interim_ends = []
        self._caret_visible = True
        self._caret_timer = QTimer(self)
        self._caret_timer.timeout.connect(self._blink_caret)
        self._stream_animation = False
        self._reveal_counts: dict[tuple[str, int], int] = {}
        self._prev_stream_texts: dict[tuple[str, int], str] = {}
        self._last_interim_texts: dict[str, str] = {}
        self._stream_timer = QTimer(self)
        self._stream_timer.timeout.connect(self._tick_stream)
        self._timeline_table = None
        self._hover_enabled = True
        self._hover_row = None
        self._show_initial_topic_placeholder = False
        self.viewport().setMouseTracking(True)

    def _blink_caret(self):
        self._caret_visible = not self._caret_visible
        self.viewport().update()

    def _sync_caret_timer(self):
        period = QApplication.cursorFlashTime()
        if not self._interim_ends or period <= 0:
            self._caret_timer.stop()
            self._caret_visible = True
        elif not self._caret_timer.isActive():
            self._caret_timer.start(max(1, period // 2))

    def set_hover_enabled(self, enabled):
        self._hover_enabled = enabled
        if not enabled:
            self._set_hover_row(None)

    def _set_hover_row(self, row):
        if row == self._hover_row or self._timeline_table is None:
            return
        for target, active in ((self._hover_row, False), (row, True)):
            if target is None:
                continue
            self._style_timeline_row(self._timeline_table, target, hovered=active)
        self._hover_row = row
        self.viewport().update()

    def _row_color(self, row, hovered=False):
        if self._row_keys[row] is not None and self._row_keys[row] == self._selected_key:
            return _TIMELINE_SELECTED
        return _TIMELINE_HOVER if hovered else _TIMELINE_ROW

    def _style_timeline_row(self, table, row, *, hovered=False, borders=False):
        for col in range(table.columns()):
            cell = table.cellAt(row, col)
            fmt = cell.format().toTableCellFormat()
            fmt.setBackground(QColor(self._row_color(row, hovered)))
            if borders and row < table.rows() - 1:
                fmt.setBottomBorder(1)
                fmt.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
                fmt.setBottomBorderBrush(QColor(_TIMELINE_BORDER))
            cell.setFormat(fmt)

    def set_tags(self, tags: TagRegistry):
        self._tags = tags
        self._render()

    def set_answers(self, keys, selected, marks=None):
        keys, marks = frozenset(keys), marks or {}
        if (keys, selected, marks) != (self._answer_keys, self._selected_key, self._intent_marks):
            self._answer_keys, self._selected_key, self._intent_marks = keys, selected, marks
            self._render()

    def set_inline_generate(self, enabled, available=True):
        if (enabled, available) != (self._inline_generate, self._generate_enabled):
            self._inline_generate, self._generate_enabled = enabled, available
            self._render()

    def _actions(self, cursor, key, accent, *, painted_button=False):
        for intent in self._intent_marks.get(key, ()):
            name, color = intent_style(intent, getattr(self, '_tags', DEFAULT_TAG_REGISTRY))
            fmt = _ink(color, small=True)
            fmt.setToolTip(name)
            cursor.insertText('● ', fmt)
        if self._inline_generate:
            if painted_button:
                return
            fmt = _ink('#ffffff' if self._generate_enabled else '#aab3bf', small=True, bold=True)
            fmt.setBackground(QColor('#4b47b4' if self._generate_enabled else '#343d48'))
            if self._generate_enabled:
                fmt.setAnchor(True)
                fmt.setAnchorHref(f'generate:{key}')
                fmt.setToolTip(tr('transcript.btn_generate_tip'))
            cursor.insertText(f' {tr("transcript.btn_generate")} ', fmt)
        elif not self._intent_marks.get(key):
            cursor.insertText(' ↗', _ink(accent, small=True, bold=True))

    def _generate_button_rect(self, row):
        table = self._timeline_table
        first = self.cursorRect(table.cellAt(row, 1).firstCursorPosition())
        last = self.cursorRect(table.cellAt(row, 1).lastCursorPosition())
        center = (first.top() + last.bottom()) // 2
        x = self.cursorRect(table.cellAt(row, 4).firstCursorPosition()).x()
        return QRect(x + 3, center - 10, 42, 21)

    def _generate_at(self, point):
        if not (self._inline_generate and self._generate_enabled):
            return None
        if self._timeline_table is not None:
            cursor = self.cursorForPosition(point)
            cell = self._timeline_table.cellAt(cursor)
            if cell.isValid() and self._row_keys[cell.row()] is not None:
                if self._generate_button_rect(cell.row()).contains(point):
                    return self._row_keys[cell.row()]
            return None
        anchor = self.anchorAt(point)
        return int(anchor.split(':', 1)[1]) if anchor.startswith('generate:') else None

    def set_mismatch_keys(self, keys):
        normalized = frozenset(keys or ())
        if normalized != self._mismatch_keys:
            self._mismatch_keys = normalized
            if self._mode == 'topic_chat_a':
                self._render()

    def set_selected_turn(self, turn_key, *, scroll: bool = False):
        changed = turn_key != self._selected_turn_key
        self._selected_turn_key = turn_key
        if changed and self._mode == 'topic_chat_a':
            self._render()
        if scroll and turn_key is not None:
            self.scroll_to_turn(turn_key)

    def scroll_to_turn(self, turn_key) -> bool:
        anchor = self._turn_row_cursors.get(turn_key)
        if anchor is None:
            return False
        rect = self.cursorRect(anchor)
        bar = self.verticalScrollBar()
        target = bar.value() + rect.top() - self.viewport().height() // 3
        bar.setValue(max(bar.minimum(), min(bar.maximum(), target)))
        return True

    def _bubble_answer_badge(self, cursor, key, *, selected: bool):
        """Plan A: concise clickable answer badge on answer-bearing bubbles (tag colors live on TopicSegment)."""
        tags_reg = getattr(self, '_tags', DEFAULT_TAG_REGISTRY)
        intent_names = [intent_style(i, tags_reg)[0] for i in self._intent_marks.get(key, ())]
        if selected:
            fmt = _ink('#ffffff', small=True, bold=True)
            fmt.setBackground(QColor('#5b54d6'))
            tip = tr('transcript.badge_showing_tip')
            if intent_names:
                tip += f' · {", ".join(intent_names)}'
            fmt.setToolTip(tip)
            cursor.insertText(f" {tr('transcript.badge_showing')} ", fmt)
        else:
            fmt = _ink('#a8baff', small=True, bold=True)
            fmt.setBackground(QColor('#283347'))
            tip = tr('transcript.badge_has_answer_tip')
            if intent_names:
                tip += f' ({", ".join(intent_names)})'
            fmt.setToolTip(tip)
            cursor.insertText(f" {tr('transcript.badge_has_answer')} ", fmt)
        if self._inline_generate:
            cursor.insertText(' ', _ink('#8f9baa', small=True))
            gfmt = _ink('#ffffff' if self._generate_enabled else '#aab3bf', small=True, bold=True)
            gfmt.setBackground(QColor('#4b47b4' if self._generate_enabled else '#343d48'))
            if self._generate_enabled:
                gfmt.setAnchor(True)
                gfmt.setAnchorHref(f'generate:{key}')
                gfmt.setToolTip(tr('transcript.btn_generate_tip'))
            cursor.insertText(f" {tr('transcript.btn_generate')} ", gfmt)

    def _activate(self, cursor):
        row = cursor.block().userState()
        col = None
        table = cursor.currentTable()
        if table is not None:
            cell = table.cellAt(cursor)
            row, col = cell.row(), cell.column()
        emitted = False
        if 0 <= row < len(self._row_turn_keys) and self._row_turn_keys[row] is not None:
            self.turn_clicked.emit(self._row_turn_keys[row])
            emitted = True
        hit_answer = 0 <= row < len(self._row_keys) and self._row_keys[row] is not None
        if hit_answer and self._mode == 'topic_chat_a' and 0 <= row < len(self._row_main_cols):
            if col is not None and col != self._row_main_cols[row]:
                hit_answer = False
        if hit_answer:
            self.question_selected.emit(self._row_keys[row])
            return True
        if self._selected_key is not None:
            self.selection_cleared.emit()
            return True
        return emitted

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and not self.textCursor().hasSelection():
            pos = event.position().toPoint()
            key = self._generate_at(pos)
            if key is not None:
                self.generate_requested.emit(key)
            else:
                self._activate(self.cursorForPosition(pos))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._activate(self.textCursor()):
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self._inline_generate:
            action = self._generate_at(event.position().toPoint()) is not None
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor if action else Qt.CursorShape.IBeamCursor)
        if self._hover_enabled and self._timeline_table is not None:
            cursor = self.cursorForPosition(event.position().toPoint())
            cell = self._timeline_table.cellAt(cursor)
            self._set_hover_row(cell.row() if cell.isValid() else None)

    def viewportEvent(self, event):
        if event.type() == QEvent.Type.Leave:
            self._set_hover_row(None)
        return super().viewportEvent(event)

    def set_mode(self, mode):
        if mode != self._mode:
            self._mode = mode
            self._render()

    def set_initial_topic_placeholder(self, enabled: bool):
        enabled = bool(enabled)
        if enabled != self._show_initial_topic_placeholder:
            self._show_initial_topic_placeholder = enabled
            if self._mode == 'topic_chat_a' and not self._turns:
                self._render()

    def set_stream_animation(self, enabled: bool):
        self._stream_animation = bool(enabled)
        if not self._stream_animation:
            self._stream_timer.stop()
            self._reveal_counts.clear()
            self._prev_stream_texts.clear()
            self._last_interim_texts.clear()
            self._render()

    def _turn_stream_key(self, turn) -> tuple[str, int]:
        return (str(turn.speaker), int(turn.start_ns))

    def _tick_stream(self):
        advanced = False
        still_pending = False
        for turn in self._turns:
            stage = 'stt_interim' if not turn.final else getattr(turn, 'stage', 'refined')
            if stage not in ('stt_interim', 'stt_final'):
                continue
            key = self._turn_stream_key(turn)
            full_len = len(turn.text)
            cur = self._reveal_counts.get(key, full_len)
            if cur < full_len:
                remaining = full_len - cur
                # Smooth LLM-like streaming: 1-2 chars per 24ms tick for interim, slightly faster for large bursts.
                step = 1 if (not turn.final and remaining <= 16) else max(2, remaining // 10)
                self._reveal_counts[key] = min(full_len, cur + step)
                advanced = True
                if self._reveal_counts[key] < full_len:
                    still_pending = True
        if not still_pending:
            self._stream_timer.stop()
        if advanced:
            self._render()

    def set_turns(self, turns):
        if turns != self._turns:
            if self._stream_animation:
                if not turns:
                    self._reveal_counts.clear()
                    self._prev_stream_texts.clear()
                    self._last_interim_texts.clear()
                    self._stream_timer.stop()
                else:
                    active_keys = set()
                    need_timer = False
                    for turn in turns:
                        key = self._turn_stream_key(turn)
                        active_keys.add(key)
                        full_len = len(turn.text)
                        stage = 'stt_interim' if not turn.final else getattr(turn, 'stage', 'refined')
                        # Refiner updates apply immediately; STT interim & final chunks stream progressively.
                        if stage not in ('stt_interim', 'stt_final'):
                            self._reveal_counts[key] = full_len
                            self._prev_stream_texts[key] = turn.text
                            continue
                        prev_txt = self._prev_stream_texts.get(key)
                        if prev_txt is None and turn.final:
                            prev_txt = self._last_interim_texts.pop(str(turn.speaker), '')
                        if not turn.final:
                            self._last_interim_texts[str(turn.speaker)] = turn.text
                        if key not in self._reveal_counts:
                            # Keep already-shown length on interim->final transition even if earlier chars were revised.
                            prev_len = len(prev_txt or '')
                            start_reveal = prev_len if prev_len > 0 else min(full_len, 2)
                            self._reveal_counts[key] = min(full_len, start_reveal)
                        else:
                            # Never rewind reveal count on earlier-token revisions: revisions apply immediately,
                            # and only newly appended tail characters stream progressively.
                            if self._reveal_counts[key] > full_len:
                                self._reveal_counts[key] = full_len
                        self._prev_stream_texts[key] = turn.text
                        if self._reveal_counts[key] < full_len:
                            need_timer = True
                    for stale in list(self._reveal_counts):
                        if stale not in active_keys:
                            self._reveal_counts.pop(stale, None)
                            self._prev_stream_texts.pop(stale, None)
                    if need_timer and not self._stream_timer.isActive():
                        self._stream_timer.start(24)
                    elif not need_timer and self._stream_timer.isActive():
                        self._stream_timer.stop()
            self._turns = turns
            self._render()

    def set_topic_map(self, topic_map):
        normalized = dict(topic_map or {})
        if normalized != self._topic_map:
            self._topic_map = normalized
            if self._mode == 'topic_chat_a':
                self._render()

    def _display_text(self, turn) -> str:
        if not self._stream_animation:
            return turn.text
        stage = 'stt_interim' if not turn.final else getattr(turn, 'stage', 'refined')
        if stage not in ('stt_interim', 'stt_final'):
            return turn.text
        key = self._turn_stream_key(turn)
        limit = self._reveal_counts.get(key)
        if limit is None or limit >= len(turn.text):
            return turn.text
        return turn.text[:limit]

    def _body(self, cursor, run):
        # Compute sentence boundaries against the full finalized text so streaming
        # partial reveals never re-run morphological analysis per character.
        full_confirmed = ''.join(turn.text for turn in run if turn.final)
        breaks = set(sentence_offsets(full_confirmed, self._splitter)) if full_confirmed else set()
        position = 0
        for turn in run:
            txt = self._display_text(turn)
            fmt = _ink("#ffffff" if turn.final else _INTERIM_COLOR)
            fmt.setFontItalic(not turn.final)
            end = position + len(txt)
            left = position
            if turn.final and breaks:
                for boundary in sorted(b for b in breaks if position <= b < end):
                    cursor.insertText(txt[left - position:boundary - position], fmt)
                    cursor.insertBlock()
                    left = boundary
            cursor.insertText(txt[left - position:], fmt)
            if turn.final:
                position += len(turn.text)
        if not run[-1].final:
            anchor = QTextCursor(cursor)
            anchor.setKeepPositionOnInsert(True)
            self._interim_ends.append(anchor)

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._markers and not self._topic_rail_nodes and not self._interim_ends:
            return
        painter = QPainter(self.viewport())
        painter.setClipRegion(event.region())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._topic_rail_nodes:
            rail_pts = []
            for anchor, topic_id, color, is_header, speaker in self._topic_rail_nodes:
                rect = self.cursorRect(anchor)
                point = QPointF(rect.left() + 8, rect.center().y())
                rail_pts.append((point, topic_id, color, is_header, speaker))
                if point.y() > self.viewport().height() + 24:
                    break
            # Thick colored line connects nodes within the same topic; breaks between topics.
            for (p1, tid1, col1, _, _), (p2, tid2, _, _, _) in zip(rail_pts, rail_pts[1:]):
                if tid1 == tid2 and p2.y() >= -12:
                    painter.setPen(QPen(QColor(col1), 3.0))
                    painter.drawLine(p1, p2)
            for point, _tid, col, is_header, speaker in rail_pts:
                if point.y() >= -10:
                    qcol = QColor(col)
                    if is_header:
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(qcol)
                        painter.drawEllipse(point, 5.0, 5.0)
                    else:
                        filled = speaker == Speaker.INTERVIEWER
                        painter.setPen(Qt.PenStyle.NoPen if filled else QPen(qcol, 1.8))
                        painter.setBrush(qcol if filled else QColor('#191e24'))
                        painter.drawEllipse(point, 3.5, 3.5)
        points = []
        for anchor, speaker in self._markers:
            rect = self.cursorRect(anchor)
            point = QPointF(rect.left() + 6, rect.center().y())
            points.append((point, speaker))
            if point.y() > self.viewport().height() + 6:
                break
        for (start, speaker), (end, following) in zip(points, points[1:]):
            if end.y() >= 0:
                color = _SPEAKER_COLORS[speaker] if speaker == following else _RAIL_NEUTRAL
                painter.setPen(QPen(QColor(color), 1.5))
                painter.drawLine(start, end)
        for index, (point, speaker) in enumerate(points):
            if point.y() >= -6:
                color = QColor(_SPEAKER_COLORS[speaker])
                filled = speaker == Speaker.INTERVIEWER
                painter.setPen(Qt.PenStyle.NoPen if filled else QPen(color, 1.4))
                painter.setBrush(color if filled else QColor(self._row_color(index, index == self._hover_row)))
                painter.drawEllipse(point, 4, 4)
        if self._inline_generate and self._timeline_table is not None:
            for row, key in enumerate(self._row_keys):
                if key is None:
                    continue
                rect = self._generate_button_rect(row)
                if rect.top() > self.viewport().height():
                    break
                if rect.bottom() >= 0:
                    enabled = self._generate_enabled
                    painter.setPen(QColor('#827cf2' if enabled else '#505d70'))
                    painter.setBrush(QColor('#4b47b4' if enabled else '#343d48'))
                    painter.drawRoundedRect(rect, 6, 6)
                    painter.setPen(QColor('#ffffff' if enabled else '#aab3bf'))
                    font = painter.font()
                    font.setPointSize(9)
                    font.setBold(True)
                    painter.setFont(font)
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, tr('transcript.btn_generate'))
        # Paint instead of inserting a glyph: no extra wrapping or copied text.
        if self._caret_visible:
            for anchor in self._interim_ends:
                painter.fillRect(self.cursorRect(anchor), QColor(_INTERIM_COLOR))
        painter.end()

    def _render_initial_topic_placeholder(self, cursor, tags_reg: TagRegistry):
        """Render a provisional opening TopicSegment header before the first STT chunk arrives."""
        topic_color = topic_accent_color(INITIAL_SETUP_TOPIC.intents, tags_reg)
        table_format = QTextTableFormat()
        table_format.setBorder(0)
        table_format.setBorderCollapse(False)
        table_format.setCellSpacing(0)
        table_format.setCellPadding(6)
        table_format.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
        table_format.setColumnWidthConstraints([
            QTextLength(QTextLength.Type.FixedLength, 24),
            QTextLength(QTextLength.Type.PercentageLength, 48),
            QTextLength(QTextLength.Type.PercentageLength, 48),
        ])
        table = cursor.insertTable(2, 3, table_format)
        self._row_keys = [None, None]
        self._row_turn_keys = [None, None]
        self._row_main_cols = [None, None]
        self._turn_row_cursors = {}

        # Row 0: Provisional TopicSegment header
        rail0 = table.cellAt(0, 0)
        rf0 = rail0.format().toTableCellFormat()
        rf0.setBackground(QColor('#191e24'))
        rf0.setBorder(0)
        rail0.setFormat(rf0)
        self._topic_rail_nodes.append((rail0.firstCursorPosition(), INITIAL_SETUP_TOPIC.topic_id, topic_color, True, Speaker.INTERVIEWER))

        table.mergeCells(0, 1, 1, 2)
        hcell = table.cellAt(0, 1)
        hfmt = hcell.format().toTableCellFormat()
        hfmt.setBackground(QColor(_CHAT_BG_HEADER))
        border_col = QColor(topic_color)
        hfmt.setLeftBorder(0)
        hfmt.setRightBorder(0)
        hfmt.setTopBorder(2)
        hfmt.setTopBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
        hfmt.setTopBorderBrush(border_col)
        hfmt.setBottomBorder(2)
        hfmt.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
        hfmt.setBottomBorderBrush(border_col)
        hcell.setFormat(hfmt)
        hc = hcell.firstCursorPosition()
        hc.insertText(f"{tr('transcript.topic_prefix')}  ", _ink(topic_color, small=True, bold=True))
        hc.insertText(tr('transcript.initial_setup_topic'), _ink('#f1f3f6', bold=True))
        if INITIAL_SETUP_TOPIC.intents:
            hc.insertText('   ', _ink('#8f9baa', small=True))
            for intent in INITIAL_SETUP_TOPIC.intents:
                name, icol = intent_style(intent, tags_reg)
                hc.insertText(f'● {name}  ', _ink(icol, small=True, bold=True))

        # Row 1: Subtle waiting placeholder underneath the header
        rail1 = table.cellAt(1, 0)
        rf1 = rail1.format().toTableCellFormat()
        rf1.setBackground(QColor('#191e24'))
        rf1.setBorder(0)
        rail1.setFormat(rf1)

        table.mergeCells(1, 1, 1, 2)
        pcell = table.cellAt(1, 1)
        pfmt = pcell.format().toTableCellFormat()
        pfmt.setBackground(QColor('#191e24'))
        pfmt.setBorder(0)
        pcell.setFormat(pfmt)
        pc = pcell.firstCursorPosition()
        hint_fmt = _ink('#7d8a9c', small=True)
        hint_fmt.setFontItalic(True)
        pc.insertText(tr('transcript.waiting_placeholder'), hint_fmt)

    def _render_topic_chat_a(self, cursor):
        """Plan A: Left/right chat bubbles (utterances) + tag-colored left topic rail + same-height backchannel chips."""
        tags_reg = getattr(self, '_tags', DEFAULT_TAG_REGISTRY)
        paired = build_topic_rows(
            self._turns,
            topic_map=self._topic_map,
            answer_keys=self._answer_keys,
            tags=tags_reg,
        )
        if not paired:
            self._row_keys = []
            self._row_turn_keys = []
            self._row_main_cols = []
            if self._show_initial_topic_placeholder:
                self._render_initial_topic_placeholder(cursor, tags_reg)
            return

        # Pre-calculate table rows: 1 header row per topic start + 1 row per main utterance.
        row_specs: list[tuple[str, object]] = []
        for item in paired:
            if item.is_topic_start:
                row_specs.append(('header', item.topic))
            row_specs.append(('turn', item))

        table_format = QTextTableFormat()
        table_format.setBorder(0)
        table_format.setBorderCollapse(False)
        table_format.setCellSpacing(0)
        table_format.setCellPadding(6)
        table_format.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
        table_format.setColumnWidthConstraints([
            QTextLength(QTextLength.Type.FixedLength, 24),
            QTextLength(QTextLength.Type.PercentageLength, 48),
            QTextLength(QTextLength.Type.PercentageLength, 48),
        ])
        table = cursor.insertTable(len(row_specs), 3, table_format)
        self._row_keys = [None] * len(row_specs)
        self._row_turn_keys = [None] * len(row_specs)
        self._row_main_cols = [None] * len(row_specs)
        self._turn_row_cursors = {}

        for r_idx, (kind, payload) in enumerate(row_specs):
            rail_cell = table.cellAt(r_idx, 0)
            rail_fmt = rail_cell.format().toTableCellFormat()
            rail_fmt.setBackground(QColor('#191e24'))
            rail_fmt.setBorder(0)
            rail_cell.setFormat(rail_fmt)
            rail_anchor = rail_cell.firstCursorPosition()

            if kind == 'header':
                topic = payload
                self._topic_rail_nodes.append((rail_anchor, topic.topic_id, topic.color, True, Speaker.INTERVIEWER))
                table.mergeCells(r_idx, 1, 1, 2)
                hcell = table.cellAt(r_idx, 1)
                hfmt = hcell.format().toTableCellFormat()
                hfmt.setBackground(QColor(_CHAT_BG_HEADER))
                border_col = QColor(topic.color)
                hfmt.setLeftBorder(0)
                hfmt.setRightBorder(0)
                hfmt.setTopBorder(2)
                hfmt.setTopBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
                hfmt.setTopBorderBrush(border_col)
                hfmt.setBottomBorder(2)
                hfmt.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
                hfmt.setBottomBorderBrush(border_col)
                hcell.setFormat(hfmt)
                hc = hcell.firstCursorPosition()
                hc.insertText(f"{tr('transcript.topic_prefix')}  ", _ink(topic.color, small=True, bold=True))
                hc.insertText(topic.label, _ink('#f1f3f6', bold=True))
                if topic.intents:
                    hc.insertText('   ', _ink('#8f9baa', small=True))
                    for intent in topic.intents:
                        name, icol = intent_style(intent, tags_reg)
                        hc.insertText(f'● {name}  ', _ink(icol, small=True, bold=True))
                continue

            item = payload
            frag = item.fragment
            is_i = frag.speaker == Speaker.INTERVIEWER
            self._topic_rail_nodes.append((rail_anchor, item.topic.topic_id, item.topic.color, False, frag.speaker))
            self._row_keys[r_idx] = item.answer_key
            turn_key = item.turn_index if self._turn_numbers else frag.end_ns
            self._row_turn_keys[r_idx] = turn_key

            main_col = 1 if is_i else 2
            side_col = 2 if is_i else 1
            self._row_main_cols[r_idx] = main_col
            main_cell = table.cellAt(r_idx, main_col)
            side_cell = table.cellAt(r_idx, side_col)

            # Style main utterance bubble according to lifecycle stage:
            # - stt_interim: gray dashed frame
            # - stt_final: gray solid frame
            # - refining: role-colored dashed frame
            # - refined: role-colored solid frame
            stage = 'stt_interim' if not frag.final else getattr(frag, 'stage', 'refined')
            selected = (
                (item.answer_key is not None and item.answer_key == self._selected_key)
                or (self._selected_turn_key is not None and turn_key == self._selected_turn_key)
            )
            mismatch = turn_key in self._mismatch_keys
            role_color = _SPEAKER_COLORS[frag.speaker]
            border_style = QTextFrameFormat.BorderStyle.BorderStyle_Solid
            border_width = 1.5
            if selected:
                bg, border = _TIMELINE_SELECTED, '#ff627d' if mismatch else '#7d78f0'
                border_width = 2
            elif mismatch:
                bg, border = '#36202b', '#ff627d'
                border_width = 2
            elif stage == 'stt_interim':
                bg = '#1e232b'
                border = '#7d8a9c'
                border_style = QTextFrameFormat.BorderStyle.BorderStyle_Dashed
            elif stage == 'stt_final':
                bg = _CHAT_BG_INTERVIEWER_WAIT if (is_i and item.waiting) else '#212731'
                border = '#7d8a9c'
                border_style = QTextFrameFormat.BorderStyle.BorderStyle_Solid
            elif stage == 'refining':
                bg = _CHAT_BG_INTERVIEWER if is_i else _CHAT_BG_USER
                border = role_color
                border_style = QTextFrameFormat.BorderStyle.BorderStyle_Dashed
            else:
                if is_i:
                    bg = _CHAT_BG_INTERVIEWER_WAIT if item.waiting else _CHAT_BG_INTERVIEWER
                    border = _CHAT_BORDER_WAIT if item.waiting else role_color
                else:
                    bg, border = _CHAT_BG_USER, role_color

            mfmt = main_cell.format().toTableCellFormat()
            mfmt.setBackground(QColor(bg))
            mfmt.setBorder(border_width)
            mfmt.setBorderStyle(border_style)
            mfmt.setBorderBrush(QColor(border))
            main_cell.setFormat(mfmt)

            mc = main_cell.firstCursorPosition()
            self._turn_row_cursors[turn_key] = QTextCursor(mc)
            time_txt = f'#{item.turn_index:02d}' if self._turn_numbers else elapsed(frag.start_ns)
            accent = _SPEAKER_COLORS[frag.speaker]
            mc.insertText(f'{_speaker_label(frag.speaker)} ', _ink(accent, small=True, bold=True))
            mc.insertText(f'{time_txt} ', _ink('#8f9baa', small=True))
            if stage == 'stt_interim':
                mc.insertText(f'{tr("transcript.state_recognizing")} ', _ink('#8f9baa', small=True))
            elif stage == 'refining':
                mc.insertText(f'{tr("transcript.state_refining")} ', _ink(accent, small=True, bold=True))
            elif is_i and item.waiting:
                mc.insertText(f'{tr("transcript.state_waiting")} ', _ink('#8f9baa', small=True))
            if mismatch:
                mc.insertText(f'{tr("transcript.state_diff")} ', _ink('#ff627d', small=True, bold=True))
            if item.answer_key is not None:
                self._bubble_answer_badge(mc, item.answer_key, selected=(item.answer_key == self._selected_key))
            mc.insertBlock(QTextBlockFormat())
            start_blk = mc.block()
            self._body(mc, [frag])
            while start_blk.isValid() and start_blk.position() <= mc.block().position():
                start_blk.setUserState(r_idx)
                start_blk = start_blk.next()

            # Style opposite cell: compact backchannel chip pinned to bottom-inner corner (minimal padding)
            sfmt = side_cell.format().toTableCellFormat()
            sfmt.setBackground(QColor('#191e24'))
            sfmt.setBorder(0)
            sfmt.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignBottom)
            sfmt.setTopPadding(0)
            sfmt.setBottomPadding(0)
            sfmt.setLeftPadding(2)
            sfmt.setRightPadding(2)
            side_cell.setFormat(sfmt)
            if item.side_backchannels:
                sc = side_cell.firstCursorPosition()
                for bc_idx, (bc_num, bc_frag) in enumerate(item.side_backchannels):
                    if bc_idx:
                        sc.insertBlock(QTextBlockFormat())
                    bc_blk = QTextBlockFormat()
                    bc_blk.setTopMargin(0)
                    bc_blk.setBottomMargin(0)
                    bc_blk.setAlignment(Qt.AlignmentFlag.AlignRight if not is_i else Qt.AlignmentFlag.AlignLeft)
                    sc.setBlockFormat(bc_blk)
                    bc_accent = _SPEAKER_COLORS[bc_frag.speaker]
                    chip_bg = QColor('#202733')
                    lead_fmt = _ink(bc_accent, small=True, bold=True)
                    lead_fmt.setBackground(chip_bg)
                    sc.insertText(f' ↳ {_speaker_label(bc_frag.speaker)} ', lead_fmt)
                    if self._turn_numbers:
                        num_fmt = _ink('#8f9baa', small=True)
                        num_fmt.setBackground(chip_bg)
                        sc.insertText(f'#{bc_num:02d} ', num_fmt)
                    body_fmt = _ink('#d2dae6', small=True)
                    body_fmt.setBackground(chip_bg)
                    sc.insertText(f'{bc_frag.text} ', body_fmt)

    def _render(self):
        bar = self.verticalScrollBar()
        position, follow = bar.value(), bar.value() == bar.maximum()
        hovered = self._hover_row
        self._hover_row = None
        self._timeline_table = None
        self._markers.clear()
        self._topic_rail_nodes.clear()
        self._interim_ends.clear()
        timeline = self._mode == "timeline"
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.removeSelectedText()
        cursor.setBlockFormat(QTextBlockFormat())
        if self._mode == 'topic_chat_a':
            self._render_topic_chat_a(cursor)
            cursor.endEditBlock()
            self._sync_caret_timer()
            bar.setValue(bar.maximum() if follow else position)
            self.viewport().update()
            return
        runs = []
        for continuation, run in display_runs(self._turns):
            group = []
            for turn in run:
                group.append(turn)
                if turn.final and turn.speaker == Speaker.INTERVIEWER and turn.end_ns in self._answer_keys:
                    runs.append((continuation, group))
                    group, continuation = [], True
            if group:
                runs.append((continuation, group))
        self._row_keys = [run[-1].end_ns if run[-1].final and run[-1].speaker == Speaker.INTERVIEWER
                          and run[-1].end_ns in self._answer_keys else None for _, run in runs]
        if runs and self._mode in {"timeline", "log"}:
            table_format = QTextTableFormat()
            table_format.setBorder(0)
            table_format.setCellSpacing(0)
            table_format.setCellPadding(3)
            table_format.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
            if timeline:
                widths = (22, None, 68, 54) + ((52,) if self._inline_generate else ())
            else:
                widths = (56, 54, None)
            table_format.setColumnWidthConstraints([
                QTextLength() if w is None else QTextLength(QTextLength.Type.FixedLength, w) for w in widths
            ])
            table = cursor.insertTable(len(runs), len(widths), table_format)
        else:
            table = None
        turn_number = 1
        for row, (continuation, run) in enumerate(runs):
            first = run[0]
            accent = _SPEAKER_COLORS[first.speaker]
            role = _speaker_label(first.speaker)
            time = f'#{turn_number:02d}' if self._turn_numbers else elapsed(first.start_ns)
            turn_number += len(run)
            if timeline:
                line = QTextBlockFormat()
                line.setTopMargin(4)
                line.setBottomMargin(4)
                line.setAlignment(Qt.AlignmentFlag.AlignLeft)
                anchor = table.cellAt(row, 0).firstCursorPosition()
                anchor.setBlockFormat(line)
                self._markers.append((anchor, first.speaker))
                body = table.cellAt(row, 1).firstCursorPosition()
                body.setBlockFormat(line)
                marks = table.cellAt(row, 2).firstCursorPosition()
                marks.setBlockFormat(line)
                clock = table.cellAt(row, 3).firstCursorPosition()
                clock.setBlockFormat(line)
                clock.insertText(time, _ink("#aab3bf", small=True))
                button = table.cellAt(row, 4).firstCursorPosition() if self._inline_generate else None
                if button is not None:
                    button.setBlockFormat(line)
            elif self._mode == "log":
                table.cellAt(row, 0).firstCursorPosition().insertText(time, _ink("#aab3bf", small=True))
                table.cellAt(row, 1).firstCursorPosition().insertText(role, _ink(accent, small=True, bold=True))
                body = table.cellAt(row, 2).firstCursorPosition()
            else:
                body = cursor
                if row:
                    body.insertBlock()
                header = QTextBlockFormat()
                header.setTopMargin(0 if not row or continuation else 7)
                body.setBlockFormat(header)
                body.insertText(time + "  ", _ink("#aab3bf", small=True))
                body.insertText(role, _ink(accent, small=True, bold=True))
                body.insertBlock(QTextBlockFormat())
            start = body.block()
            self._body(body, run)
            while start.isValid() and start.position() <= body.block().position():
                start.setUserState(row)
                start = start.next()
            key = self._row_keys[row]
            if timeline:
                self._style_timeline_row(table, row, borders=True)
                if key is not None:
                    self._actions(marks, key, accent, painted_button=self._inline_generate)
            elif key is not None:
                if table is not None and key == self._selected_key:
                    for column in range(table.columns()):
                        cell = table.cellAt(row, column)
                        fmt = cell.format()
                        fmt.setBackground(QColor(_TIMELINE_SELECTED))
                        cell.setFormat(fmt)
                self._actions(body, key, accent)
        cursor.endEditBlock()
        self._sync_caret_timer()
        if timeline and table is not None:
            self._timeline_table = table
            if hovered is not None and hovered < len(runs):
                self._set_hover_row(hovered)
        bar.setValue(bar.maximum() if follow else position)
        self.viewport().update()
