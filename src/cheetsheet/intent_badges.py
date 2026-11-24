"""Shared visual vocabulary for intent chips and timeline markers."""

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLayout, QSizePolicy, QVBoxLayout, QWidget

INTENT_STYLE = {
    'greeting': ('挨拶', '#81d4fa'), 'self_intro': ('自己紹介', '#a9baff'),
    'experience': ('経験・経歴', '#71ddc1'), 'motivation': ('志望動機', '#ffc477'),
    'knowledge': ('口頭試問', '#c9a7ff'), 'values': ('価値観', '#ffa9cb'),
    'reverse_question': ('逆質問', '#c2db89'), 'logistics': ('事務確認', '#f5df83'),
    'no_action': ('応答不要', '#aab7ca'), 'unknown': ('不明', '#ff9b91'),
}


class ChipFlow(QLayout):
    def __init__(self):
        super().__init__()
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(5)

    def addItem(self, item):
        self.items.append(item)
        self.invalidate()

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        if 0 <= index < len(self.items):
            return self.items.pop(index)
        return None

    def minimumSize(self):
        size = QSize(0, 0)
        for item in self.items:
            size = size.expandedTo(item.minimumSize())
        return size

    def sizeHint(self):
        return self.minimumSize()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), measure=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, measure=False)

    def _place(self, rect, *, measure):
        x = y = line_height = 0
        for item in self.items:
            size = item.sizeHint()
            if x and x + size.width() > rect.width():
                x = 0
                y += line_height + self.spacing()
                line_height = 0
            if not measure:
                item.setGeometry(QRect(rect.x() + x, rect.y() + y, size.width(), size.height()))
            x += size.width() + self.spacing()
            line_height = max(line_height, size.height())
        return y + line_height


def _card():
    card = QFrame()
    card.setObjectName('intentCard')
    layout = QVBoxLayout(card)
    layout.setContentsMargins(9, 7, 9, 7)
    layout.setSpacing(5)
    return card, layout


def _chips(flow, keys, *, muted=False):
    widgets = []
    for key in keys:
        name, color = INTENT_STYLE.get(key, (key, '#aab7ca'))
        chip = QLabel(name)
        chip.setTextFormat(Qt.TextFormat.PlainText)
        chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        chip.setStyleSheet(f'QLabel {{color:{color}; background:#252d39; border:1px solid '
                           f'{"#455065" if muted else color}; border-radius:8px; padding:2px 6px; font-size:11px;}}')
        flow.addWidget(chip)
        widgets.append(chip)
    return widgets


class IntentBadges(QWidget):
    def __init__(self, *, comparison=False, show_legend=False):
        super().__init__()
        self.comparison = comparison
        self.show_legend = show_legend or comparison
        self.stack = QHBoxLayout(self) if self.show_legend else QVBoxLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(6)
        if self.show_legend:
            card, layout = _card()
            layout.addWidget(QLabel('種別一覧'))
            self.legend = ChipFlow()
            _chips(self.legend, INTENT_STYLE, muted=True)
            layout.addLayout(self.legend)
            layout.addStretch()
            self.legend_card = card
            self.stack.addWidget(card, 3)
        self.result = None
        self.dynamic = []
        self._displayed = None
        self.show_intents()

    def _summary_card(self, title, keys):
        card, layout = _card()
        heading = QLabel(title)
        layout.addWidget(heading)
        flow = ChipFlow()
        widgets = _chips(flow, keys)
        layout.addLayout(flow)
        self.dynamic.extend([heading, *widgets])
        return card

    def _side(self, row, keys, empty, role):
        if not keys:
            placeholder = QLabel(empty)
            placeholder.setToolTip(f'{role}：{empty}')
            placeholder.setStyleSheet('color: #aab3bf; font-size: 11px;')
            row.addWidget(placeholder, alignment=Qt.AlignmentFlag.AlignTop)
            self.dynamic.append(placeholder)
            return
        flow = ChipFlow()
        for chip in _chips(flow, keys):
            chip.setToolTip(f'{role}：{chip.text()}')
            self.dynamic.append(chip)
        row.addLayout(flow, 1)

    def show_intents(self, predicted=(), expected=None):
        if (predicted, expected) == self._displayed:
            return
        self._displayed = predicted, expected
        if self.result is not None:
            self.stack.removeWidget(self.result)
            self.result.hide()
            self.result.deleteLater()
        self.dynamic = []
        if self.show_legend:
            self.result, layout = _card()
            layout.addWidget(QLabel('判定'))
            row = QHBoxLayout()
            row.setSpacing(5)
            row.addStretch()
            self._side(row, predicted, '未判定', '判定')
            if self.comparison:
                row.addWidget(QLabel('/'), alignment=Qt.AlignmentFlag.AlignTop)
                self._side(row, expected or (), 'なし', '正解')
            if self.comparison and predicted and expected:
                same = set(predicted) == set(expected)
                marker = QLabel('✓ 一致' if same else '! 不一致')
                marker.setStyleSheet(f'color: {"#71ddc1" if same else "#fcb700"}; font-size: 11px;')
                row.addWidget(marker, alignment=Qt.AlignmentFlag.AlignTop)
                self.dynamic.append(marker)
            layout.addLayout(row)
            layout.addStretch()
            self.stack.addWidget(self.result, 1)
        elif predicted:
            self.result = self._summary_card('質問種別', predicted)
            self.stack.addWidget(self.result)
        else:
            self.result = None
        self.setVisible(self.show_legend or bool(predicted))
