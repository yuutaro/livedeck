"""Shared visual vocabulary for intent chips and timeline markers driven by TagRegistry."""

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLayout, QSizePolicy, QVBoxLayout, QWidget

from .i18n import tr
from .taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry, localized_tag_label


def intent_style(tag_id: str, tags: TagRegistry = DEFAULT_TAG_REGISTRY) -> tuple[str, str]:
    """Return (localized_label, hex_color) for a tag ID from the active TagRegistry."""
    spec = tags.get(tag_id)
    if spec is not None:
        return localized_tag_label(spec), spec.color
    return tags.style_for(tag_id)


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

    def clear_widgets(self):
        while self.count():
            item = self.takeAt(0)
            if item is not None and item.widget() is not None:
                w = item.widget()
                w.hide()
                w.deleteLater()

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


def _chips(flow, keys, *, tags: TagRegistry = DEFAULT_TAG_REGISTRY, muted: bool = False):
    widgets = []
    for key in keys:
        name, color = intent_style(key, tags)
        chip = QLabel(name)
        chip.setTextFormat(Qt.TextFormat.PlainText)
        chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        chip.setStyleSheet(f'QLabel {{color:{color}; background:#252d39; border:1px solid '
                           f'{"#455065" if muted else color}; border-radius:8px; padding:2px 6px; font-size:11px;}}')
        flow.addWidget(chip)
        widgets.append(chip)
    return widgets


class IntentBadges(QWidget):
    def __init__(
        self,
        *,
        comparison=False,
        show_legend=False,
        compact=False,
        tags: TagRegistry = DEFAULT_TAG_REGISTRY,
    ):
        super().__init__()
        self.comparison = comparison
        self.compact = compact and not comparison
        self.show_legend = False if self.compact else (show_legend or comparison)
        self._tags = tags
        self.stack = QHBoxLayout(self) if (self.show_legend or self.compact) else QVBoxLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(6)
        self.legend = None
        self.legend_card = None
        if self.show_legend:
            card, layout = _card()
            layout.addWidget(QLabel('種別一覧'))
            self.legend = ChipFlow()
            _chips(self.legend, [spec.id for spec in self._tags.enabled_specs()], tags=self._tags, muted=True)
            layout.addLayout(self.legend)
            layout.addStretch()
            self.legend_card = card
            self.stack.addWidget(card, 3)
        self.result = None
        self.dynamic = []
        self._displayed = None
        self.show_intents()

    def set_tags(self, tags: TagRegistry):
        self._tags = tags
        if self.legend is not None:
            self.legend.clear_widgets()
            _chips(self.legend, [spec.id for spec in self._tags.enabled_specs()], tags=self._tags, muted=True)
        prev = self._displayed
        self._displayed = None
        if prev is not None:
            self.show_intents(*prev)
        else:
            self.show_intents()

    def _summary_card(self, title, keys):
        card, layout = _card()
        heading = QLabel(title)
        layout.addWidget(heading)
        flow = ChipFlow()
        widgets = _chips(flow, keys, tags=self._tags)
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
        for chip in _chips(flow, keys, tags=self._tags):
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
            layout.addWidget(QLabel(tr('badges.predicted')))
            row = QHBoxLayout()
            row.setSpacing(5)
            row.addStretch()
            self._side(row, predicted, tr('badges.unclassified'), tr('badges.predicted'))
            if self.comparison:
                row.addWidget(QLabel('/'), alignment=Qt.AlignmentFlag.AlignTop)
                self._side(row, expected or (), tr('badges.none'), tr('badges.gold'))
            if self.comparison and predicted and expected:
                same = set(predicted) == set(expected)
                marker = QLabel(tr('badges.match') if same else tr('badges.mismatch'))
                marker.setStyleSheet(f'color: {"#71ddc1" if same else "#fcb700"}; font-size: 11px;')
                row.addWidget(marker, alignment=Qt.AlignmentFlag.AlignTop)
                self.dynamic.append(marker)
            layout.addLayout(row)
            layout.addStretch()
            self.stack.addWidget(self.result, 1)
        elif self.compact and predicted:
            bar = QWidget()
            row = QHBoxLayout(bar)
            row.setContentsMargins(0, 0, 0, 2)
            row.setSpacing(5)
            row.addStretch()
            for key in predicted:
                name, color = intent_style(key, self._tags)
                chip = QLabel(name)
                chip.setTextFormat(Qt.TextFormat.PlainText)
                chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                chip.setStyleSheet(
                    f'QLabel {{color:{color}; background:#252d39; border:1px solid {color};'
                    ' border-radius:8px; padding:2px 7px; font-size:11px; font-weight:600;}'
                )
                chip.setToolTip(f"{tr('badges.predicted_colon')}{name}")
                row.addWidget(chip)
                self.dynamic.append(chip)
            self.result = bar
            self.stack.addWidget(bar, 1)
        elif predicted:
            self.result = self._summary_card(tr('badges.intent_label'), predicted)
            self.stack.addWidget(self.result)
        else:
            self.result = None
        self.setVisible(self.show_legend or bool(predicted))
