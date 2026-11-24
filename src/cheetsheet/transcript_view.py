"""Switchable visual layouts for the same chronological transcript."""

from bunkai import Bunkai
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPen, QTextBlockFormat, QTextCharFormat, QTextCursor,
    QTextLength, QTextTableFormat,
)
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QTextEdit, QWidget

from .core import Speaker
from .transcript_layout import display_runs, sentence_offsets


LAYOUTS = (("timeline", "タイムライン"), ("log", "ログ"), ("blocks", "見出し付き"))
_LABELS = {Speaker.INTERVIEWER: "面接官", Speaker.USER: "自分"}
_SPEAKER_COLORS = {Speaker.INTERVIEWER: "#b4a8ff", Speaker.USER: "#71ddc1"}
_RAIL_NEUTRAL = "#525f71"
_INTERIM_COLOR = "#b1bac7"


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
        for speaker, role in _LABELS.items():
            marker = '●' if speaker == Speaker.INTERVIEWER else '○'
            entry = QLabel(f'{marker} {role}')
            entry.setStyleSheet(f'color: {_SPEAKER_COLORS[speaker]}; font-size: 12px;')
            layout.addWidget(entry)


class TranscriptView(QTextEdit):
    question_selected = Signal(object)

    def __init__(self, *, turn_numbers=False):
        super().__init__()
        self._turn_numbers = turn_numbers
        self.setObjectName("transcript")
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self._turns = ()
        self._answer_keys = frozenset()
        self._selected_key = None
        self._row_keys = []
        self._mode = LAYOUTS[0][0]
        self._splitter = Bunkai()
        self._markers = []
        self._interim_ends = []
        self._caret_visible = True
        self._caret_timer = QTimer(self)
        self._caret_timer.timeout.connect(self._blink_caret)
        self._timeline_table = None
        self._hover_enabled = True
        self._hover_row = None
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
            for column in range(3):
                cell = self._timeline_table.cellAt(target, column)
                fmt = cell.format()
                if self._row_keys[target] is not None and self._row_keys[target] == self._selected_key:
                    fmt.setBackground(QColor('#343266'))
                elif active:
                    fmt.setBackground(QColor('#262e38'))
                else:
                    fmt.clearBackground()
                cell.setFormat(fmt)
        self._hover_row = row
        self.viewport().update()

    def set_answers(self, keys, selected):
        keys = frozenset(keys)
        if (keys, selected) != (self._answer_keys, self._selected_key):
            self._answer_keys, self._selected_key = keys, selected
            self._render()

    def _activate(self, cursor):
        row = cursor.block().userState()
        table = cursor.currentTable()
        if table is not None:
            row = table.cellAt(cursor).row()
        if 0 <= row < len(self._row_keys) and self._row_keys[row] is not None:
            self.question_selected.emit(self._row_keys[row])
            return True
        return False

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and not self.textCursor().hasSelection():
            self._activate(self.cursorForPosition(event.position().toPoint()))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._activate(self.textCursor()):
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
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

    def set_turns(self, turns):
        if turns != self._turns:
            self._turns = turns
            self._render()

    def _body(self, cursor, run):
        confirmed = ''.join(turn.text for turn in run if turn.final)
        breaks = set(sentence_offsets(confirmed, self._splitter))
        position = 0
        for turn in run:
            fmt = _ink("#ffffff" if turn.final else _INTERIM_COLOR)
            fmt.setFontItalic(not turn.final)
            end = position + len(turn.text)
            left = position
            for boundary in sorted(b for b in breaks if position <= b < end):
                cursor.insertText(turn.text[left - position:boundary - position], fmt)
                cursor.insertBlock()
                left = boundary
            cursor.insertText(turn.text[left - position:], fmt)
            position = end
        if not run[-1].final:
            anchor = QTextCursor(cursor)
            anchor.setKeepPositionOnInsert(True)
            self._interim_ends.append(anchor)

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._markers and not self._interim_ends:
            return
        painter = QPainter(self.viewport())
        painter.setClipRegion(event.region())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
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
                painter.setBrush(color if filled else QColor('#262e38') if index == self._hover_row
                                 else self.palette().base())
                painter.drawEllipse(point, 4, 4)
        # Paint instead of inserting a glyph: no extra wrapping or copied text.
        if self._caret_visible:
            for anchor in self._interim_ends:
                painter.fillRect(self.cursorRect(anchor), QColor(_INTERIM_COLOR))
        painter.end()

    def _render(self):
        bar = self.verticalScrollBar()
        position, follow = bar.value(), bar.value() == bar.maximum()
        hovered = self._hover_row
        self._hover_row = None
        self._timeline_table = None
        self._markers.clear()
        self._interim_ends.clear()
        timeline = self._mode == "timeline"
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.removeSelectedText()
        cursor.setBlockFormat(QTextBlockFormat())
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
            widths = (22, None, 60) if timeline else (56, 54, None)
            table_format.setColumnWidthConstraints([
                QTextLength() if w is None else QTextLength(QTextLength.Type.FixedLength, w) for w in widths
            ])
            table = cursor.insertTable(len(runs), 3, table_format)
        else:
            table = None
        turn_number = 1
        for row, (continuation, run) in enumerate(runs):
            first = run[0]
            accent = _SPEAKER_COLORS[first.speaker]
            role = _LABELS[first.speaker]
            time = f'#{turn_number:02d}' if self._turn_numbers else elapsed(first.start_ns)
            turn_number += len(run)
            if timeline:
                line = QTextBlockFormat()
                line.setTopMargin(6 if row else 0)
                anchor = table.cellAt(row, 0).firstCursorPosition()
                anchor.setBlockFormat(line)
                self._markers.append((anchor, first.speaker))
                body = table.cellAt(row, 1).firstCursorPosition()
                body.setBlockFormat(line)
                clock = table.cellAt(row, 2).firstCursorPosition()
                line.setAlignment(Qt.AlignmentFlag.AlignRight)
                clock.setBlockFormat(line)
                clock.insertText(time, _ink("#aab3bf", small=True))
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
            if table is not None and key is not None:
                if key == self._selected_key:
                    for column in range(3):
                        cell = table.cellAt(row, column)
                        fmt = cell.format()
                        fmt.setBackground(QColor('#343266'))
                        cell.setFormat(fmt)
                if timeline:
                    clock.insertText(' ↗', _ink(accent, small=True, bold=True))
        cursor.endEditBlock()
        self._sync_caret_timer()
        if timeline and table is not None:
            self._timeline_table = table
            if hovered is not None and hovered < len(runs):
                self._set_hover_row(hovered)
        bar.setValue(bar.maximum() if follow else position)
        self.viewport().update()
