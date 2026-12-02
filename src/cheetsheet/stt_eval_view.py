"""Developer GUI tab for STT evaluation: 2-tab layout (Speech-bubble Conversation + Right Inspector, and Matplotlib Report)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .stt import (
    DEFAULT_ASR_BACKEND,
    DEFAULT_SEGMENTER,
    default_segmenter_for,
    is_segmenter_compatible,
    list_asr_backends,
    list_segmenters_for,
)
from .stt_charts import STTChartCanvas, filter_stt_records
from .stt_eval import (
    STTChunk,
    STTEvalReport,
    STTHallucination,
    STTTurnResult,
    compare_stt_reports,
    export_stt_conversation,
    format_stt_markdown,
    load_stt_report,
    run_stt_session_eval,
    save_stt_report,
)
from .stt_results import (
    STTLeaderboardRow,
    STTScoreRecord,
    default_results_dir,
    format_stt_leaderboard_markdown,
    load_all_stt_scores,
    upsert_stt_score,
)


def _fmt_ts(ns: int) -> str:
    total_ds = max(0, ns) // 100_000_000  # 0.1s resolution
    minutes, rem_ds = divmod(total_ds, 600)
    seconds = rem_ds / 10.0
    return f'{minutes:02d}:{seconds:04.1f}'


class _ChunkBubble(QFrame):
    clicked = Signal(object)  # emits ('turn', turn_id) or ('hallucination', key)

    def __init__(
        self,
        chunk: STTChunk,
        *,
        target_key: tuple[str, str],
        is_hallucination: bool = False,
        trigger_missed: bool = False,
        has_issue: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.chunk = chunk
        self.target_key = target_key
        self.is_hallucination = is_hallucination
        self.trigger_missed = trigger_missed
        self.has_issue = has_issue
        self._selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 9)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        num_lbl = QLabel(f'#{chunk.chunk_index}')
        num_lbl.setTextFormat(Qt.TextFormat.PlainText)
        num_lbl.setStyleSheet('color: #9aa5b5; font-size: 12px; font-weight: bold;')

        spk_text = '面接官' if chunk.speaker == 'i' else '自分'
        spk_color = '#b4a8ff' if chunk.speaker == 'i' else '#71ddc1'
        spk_lbl = QLabel(spk_text)
        spk_lbl.setTextFormat(Qt.TextFormat.PlainText)
        spk_lbl.setStyleSheet(f'color: {spk_color}; font-size: 12px; font-weight: bold;')

        time_lbl = QLabel(f'{_fmt_ts(chunk.start_ns)} – {_fmt_ts(chunk.end_ns)}')
        time_lbl.setTextFormat(Qt.TextFormat.PlainText)
        time_lbl.setStyleSheet('color: #8f9bad; font-size: 12px;')

        header.addWidget(num_lbl)
        header.addWidget(spk_lbl)
        header.addWidget(time_lbl)
        header.addStretch()

        badges: list[tuple[str, str, str]] = []
        if is_hallucination:
            badges.append(('幻聴', '#ff627d', '#3a1b24'))
        if trigger_missed:
            badges.append(('トリガー見逃し', '#ff627d', '#3a1b24'))
        if chunk.reason == 'cap':
            badges.append(('CAP', '#fcb700', '#332914'))
        elif chunk.reason == 'soft_pause':
            badges.append(('SOFT', '#7ec8ff', '#16293a'))
        if chunk.pause:
            badges.append(('PAUSE', '#9ea6ff', '#242546'))
        for text, fg, bg in badges:
            pill = QLabel(text)
            pill.setTextFormat(Qt.TextFormat.PlainText)
            pill.setStyleSheet(
                f'color: {fg}; background: {bg}; border-radius: 4px; '
                f'padding: 1px 6px; font-size: 11px; font-weight: bold;'
            )
            header.addWidget(pill)

        layout.addLayout(header)

        body = QLabel(chunk.text)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet('color: #f1f3f6; font-size: 14px;')
        layout.addWidget(body)

        self._apply_style()

    def set_selected(self, selected: bool):
        if self._selected != selected:
            self._selected = selected
            self._apply_style()

    def _apply_style(self):
        if self.is_hallucination or self.trigger_missed:
            bg = '#2c1b22'
            border = '#ff7b93' if self._selected else '#d84f69'
        elif self.chunk.speaker == 'i':
            bg = '#22283a'
            border = '#8f8dff' if self._selected else ('#6b5c34' if self.has_issue else '#3c4666')
        else:
            bg = '#172c2a'
            border = '#71ddc1' if self._selected else ('#6b5c34' if self.has_issue else '#2c5952')
        width = 2 if self._selected else 1
        self.setStyleSheet(
            f'QFrame {{ background: {bg}; border: {width}px solid {border}; border-radius: 10px; }}'
            f'QLabel {{ background: transparent; border: 0; }}'
        )

    def mousePressEvent(self, event):
        self.clicked.emit(self.target_key)
        super().mousePressEvent(event)


class _MissingTurnBubble(QFrame):
    clicked = Signal(object)  # emits ('turn', turn_id)

    def __init__(self, turn: STTTurnResult, *, parent=None):
        super().__init__(parent)
        self.turn = turn
        self.target_key = ('turn', turn.turn_id)
        self._selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 9)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        spk_text = '面接官' if turn.speaker == 'i' else '自分'
        id_lbl = QLabel(f'{turn.turn_id} ({spk_text})')
        id_lbl.setTextFormat(Qt.TextFormat.PlainText)
        id_lbl.setStyleSheet('color: #ff8ea1; font-size: 12px; font-weight: bold;')

        time_lbl = QLabel(f'{_fmt_ts(turn.start_ns)} – {_fmt_ts(turn.end_ns)}')
        time_lbl.setTextFormat(Qt.TextFormat.PlainText)
        time_lbl.setStyleSheet('color: #a98e96; font-size: 12px;')

        pill = QLabel('欠落')
        pill.setTextFormat(Qt.TextFormat.PlainText)
        pill.setStyleSheet(
            'color: #ff627d; background: #3a1b24; border-radius: 4px; '
            'padding: 1px 6px; font-size: 11px; font-weight: bold;'
        )

        header.addWidget(id_lbl)
        header.addWidget(time_lbl)
        header.addStretch()
        if turn.trigger_hit is False:
            t_pill = QLabel('トリガー見逃し')
            t_pill.setTextFormat(Qt.TextFormat.PlainText)
            t_pill.setStyleSheet(
                'color: #ff627d; background: #3a1b24; border-radius: 4px; '
                'padding: 1px 6px; font-size: 11px; font-weight: bold;'
            )
            header.addWidget(t_pill)
        header.addWidget(pill)
        layout.addLayout(header)

        body = QLabel(f'（STT 出力なし）正解: {turn.reference}')
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setStyleSheet('color: #e6c6cc; font-size: 13px;')
        layout.addWidget(body)
        self._apply_style()

    def set_selected(self, selected: bool):
        if self._selected != selected:
            self._selected = selected
            self._apply_style()

    def _apply_style(self):
        border = '#ff8ea1' if self._selected else '#b53f56'
        width = 2 if self._selected else 1
        self.setStyleSheet(
            f'QFrame {{ background: #2c1b22; border: {width}px dashed {border}; border-radius: 10px; }}'
            f'QLabel {{ background: transparent; border: 0; }}'
        )

    def mousePressEvent(self, event):
        self.clicked.emit(self.target_key)
        super().mousePressEvent(event)


class STTConversationView(QScrollArea):
    """Left/right speech-bubble timeline for raw STT output + missing-turn placeholders."""
    item_clicked = Signal(object)  # emits ('turn', turn_id) or ('hallucination', key)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet('QScrollArea { background: #171c24; border: 1px solid #343f50; border-radius: 8px; }')
        self._container = QWidget()
        self._container.setStyleSheet('background: #171c24;')
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(12, 10, 12, 12)
        self._layout.setSpacing(8)
        self._layout.addStretch()
        self.setWidget(self._container)
        self._widgets_by_key: dict[tuple[str, str], list[QFrame]] = {}
        self._selected_key: tuple[str, str] | None = None
        self._bubble_count = 0

    def clear_items(self):
        self._widgets_by_key.clear()
        self._selected_key = None
        self._bubble_count = 0
        while self._layout.count() > 0:
            item = self._layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())
        self._layout.addStretch()

    @staticmethod
    def _clear_layout(lay):
        while lay.count() > 0:
            child = lay.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
            elif child.layout() is not None:
                STTConversationView._clear_layout(child.layout())

    def set_report_items(
        self,
        report: STTEvalReport | None,
        *,
        filter_mode: str = 'all',
    ) -> list[tuple[str, str]]:
        """Populate bubbles ordered by timestamp and return ordered visible target keys."""
        self.clear_items()
        if report is None:
            return []

        turn_by_chunk: dict[int, STTTurnResult] = {}
        last_chunk_of_turn: dict[str, int] = {}
        for t in report.turns:
            for c in t.chunks:
                turn_by_chunk[c.chunk_index] = t
            if t.chunks:
                last_chunk_of_turn[t.turn_id] = t.chunks[-1].chunk_index
        hal_indices = {h.chunk_index for h in report.hallucinations}

        def _turn_matches(t: STTTurnResult) -> bool:
            if filter_mode == 'issues':
                return t.has_issue
            if filter_mode == 'split':
                return t.mid_utterance_cut
            if filter_mode == 'trigger_miss':
                return t.trigger_hit is False
            return True

        # Build time-sorted timeline items: (start_ns, tie_break, kind, payload)
        timeline_items: list[tuple[int, int, str, object]] = []
        for chunk in report.raw_chunks:
            if chunk.chunk_index in hal_indices:
                if filter_mode in ('all', 'issues'):
                    timeline_items.append((chunk.start_ns, chunk.chunk_index, 'hallucination', chunk))
                continue
            turn = turn_by_chunk.get(chunk.chunk_index)
            if turn is not None and not _turn_matches(turn):
                continue
            timeline_items.append((chunk.start_ns, chunk.chunk_index, 'chunk', (chunk, turn)))

        for t in report.turns:
            if t.chunk_count == 0 and _turn_matches(t):
                timeline_items.append((t.start_ns, 100_000 + t.turn_index, 'missing', t))

        timeline_items.sort(key=lambda item: (item[0], item[1]))

        if self._layout.count() > 0:
            self._layout.takeAt(self._layout.count() - 1)

        visible_keys: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()

        for _, _, kind, payload in timeline_items:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(0)
            if kind == 'missing':
                assert isinstance(payload, STTTurnResult)
                key = ('turn', payload.turn_id)
                bubble: QFrame = _MissingTurnBubble(payload)
                bubble.clicked.connect(self.item_clicked.emit)
                speaker = payload.speaker
            elif kind == 'hallucination':
                assert isinstance(payload, STTChunk)
                key = ('hallucination', f'hallucination-{payload.chunk_index}')
                bubble = _ChunkBubble(payload, target_key=key, is_hallucination=True, has_issue=True)
                bubble.clicked.connect(self.item_clicked.emit)
                speaker = payload.speaker
            else:
                chunk, turn = payload
                assert isinstance(chunk, STTChunk)
                key = ('turn', turn.turn_id) if turn is not None else ('hallucination', f'hallucination-{chunk.chunk_index}')
                trigger_missed = (
                    turn is not None
                    and turn.trigger_hit is False
                    and last_chunk_of_turn.get(turn.turn_id) == chunk.chunk_index
                )
                bubble = _ChunkBubble(
                    chunk,
                    target_key=key,
                    is_hallucination=False,
                    trigger_missed=trigger_missed,
                    has_issue=bool(turn.has_issue) if turn is not None else False,
                )
                bubble.clicked.connect(self.item_clicked.emit)
                speaker = chunk.speaker

            self._widgets_by_key.setdefault(key, []).append(bubble)
            self._bubble_count += 1
            if key not in seen_keys:
                seen_keys.add(key)
                visible_keys.append(key)

            if speaker == 'i':
                row.addWidget(bubble, 4)
                row.addStretch(1)
            else:
                row.addStretch(1)
                row.addWidget(bubble, 4)
            self._layout.addLayout(row)

        if self._bubble_count == 0:
            empty = QLabel('該当する発話チャンクがありません。')
            empty.setTextFormat(Qt.TextFormat.PlainText)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet('color: #8f9bad; padding: 32px;')
            self._layout.addWidget(empty)

        self._layout.addStretch()
        return visible_keys

    def select_key(self, key: tuple[str, str] | None, *, scroll_to_first: bool = True):
        if self._selected_key is not None:
            for w in self._widgets_by_key.get(self._selected_key, ()):
                w.set_selected(False)
        self._selected_key = key
        if key is None:
            return
        widgets = self._widgets_by_key.get(key, ())
        for w in widgets:
            w.set_selected(True)
        if scroll_to_first and widgets:
            self.ensureWidgetVisible(widgets[0], 20, 40)

    def bubble_count(self) -> int:
        return self._bubble_count


class STTEvalWorker(QThread):
    progress = Signal(int, int, str)
    completed = Signal(object, str)

    def __init__(
        self,
        audio_dir: Path,
        repo_root: Path,
        *,
        workspace_dir: Path | None,
        backend: str,
        segmenter: str,
        device: str,
        vad: str,
        silence_ms: int,
        interviewer_silence_ms: int,
        cap_sec: float,
        base_url: str = '',
        api_key: str = '',
        model: str = '',
        parent=None,
    ):
        super().__init__(parent)
        self.audio_dir = audio_dir
        self.repo_root = repo_root
        self.workspace_dir = workspace_dir
        self.backend = backend
        self.segmenter = segmenter
        self.device = device
        self.vad = vad
        self.silence_ms = silence_ms
        self.interviewer_silence_ms = interviewer_silence_ms
        self.cap_sec = cap_sec
        self.base_url = base_url
        self.api_key = api_key
        self.model = model

    def cancel(self):
        self.requestInterruption()

    def run(self):
        try:
            report = run_stt_session_eval(
                self.audio_dir,
                repo_root=self.repo_root,
                workspace_dir=self.workspace_dir,
                backend=self.backend,
                segmenter=self.segmenter,
                device=self.device,
                vad=self.vad,
                silence_ms=self.silence_ms,
                interviewer_silence_ms=self.interviewer_silence_ms,
                cap_sec=self.cap_sec,
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                on_progress=lambda done, total, msg: self.progress.emit(done, total, msg),
            )
            if not self.isInterruptionRequested():
                self.completed.emit(report, '')
        except Exception as exc:
            self.completed.emit(None, str(exc) or 'STT 評価の実行に失敗しました。')


class STTEvalPage(QWidget):
    busy_changed = Signal()

    def __init__(self, llm_config, *, repo_root: Path, results_dir: Path | None = None, parent=None):
        super().__init__(parent)
        self.llm_config = llm_config
        self.repo_root = repo_root
        self.results_dir = results_dir or default_results_dir(repo_root)
        self.workspace = None
        self.worker: STTEvalWorker | None = None
        self.audio_dir: Path | None = None
        self.report: STTEvalReport | None = None
        self.baseline: STTEvalReport | None = None
        self._turn_map: dict[str, STTTurnResult] = {}
        self._base_turn_map: dict[str, STTTurnResult] = {}
        self._hallucination_map: dict[str, STTHallucination] = {}
        self._visible_keys: list[tuple[str, str]] = []
        self._issue_keys: list[tuple[str, str]] = []
        self._selected_key: tuple[str, str] | None = None
        self._score_records: list[STTScoreRecord] = []
        self._leaderboard_rows: list[STTLeaderboardRow] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        # Row 1: audio source, interchangeable ASR backend & segmenter strategy
        top = QHBoxLayout()
        top.setSpacing(8)
        self.audio_label = QLabel('音声フォルダ未選択')
        self.audio_label.setTextFormat(Qt.TextFormat.PlainText)
        self.audio_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.audio_label.setMinimumWidth(80)
        self.pick_audio_btn = QPushButton('音声フォルダ選択')
        self.pick_audio_btn.clicked.connect(self._choose_audio_dir)

        self.backend_combo = QComboBox()
        self.backend_combo.setAccessibleName('ASR モデル / バックエンド')
        self.backend_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.backend_combo.setMinimumContentsLength(8)

        self.segmenter_combo = QComboBox()
        self.segmenter_combo.setAccessibleName('STT セグメンタ')
        self.segmenter_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.segmenter_combo.setMinimumContentsLength(8)

        self.show_all_segmenters_check = QCheckBox('全セグメンタ')
        self.show_all_segmenters_check.setToolTip('選択中の ASR モデル以外のセグメンタも比較用に表示する')
        self.show_all_segmenters_check.toggled.connect(lambda _checked: self.refresh_segmenters())

        self.refresh_backends()
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        self.refresh_segmenters(selected=default_segmenter_for(self.backend_combo.currentData() or DEFAULT_ASR_BACKEND))

        self.device_combo = QComboBox()
        self.device_combo.setAccessibleName('STT デバイス')
        self.device_combo.addItem('自動 (auto)', 'auto')
        self.device_combo.addItem('CPU', 'cpu')
        self.device_combo.addItem('CUDA', 'cuda')

        self.vad_combo = QComboBox()
        self.vad_combo.setAccessibleName('VAD 方式')
        self.vad_combo.addItem('VAD: 自動', 'auto')
        self.vad_combo.addItem('VAD: Silero', 'silero')
        self.vad_combo.addItem('VAD: RMS', 'rms')

        self.interviewer_silence_spin = QSpinBox()
        self.interviewer_silence_spin.setRange(200, 3000)
        self.interviewer_silence_spin.setSingleStep(50)
        self.interviewer_silence_spin.setValue(500)
        self.interviewer_silence_spin.setSuffix(' ms')
        self.interviewer_silence_spin.setToolTip('面接官側の無音区切りしきい値（既定: 500 ms · pause=True 発火タイミング）')

        self.cap_sec_spin = QDoubleSpinBox()
        self.cap_sec_spin.setRange(4.0, 60.0)
        self.cap_sec_spin.setSingleStep(2.0)
        self.cap_sec_spin.setValue(12.0)
        self.cap_sec_spin.setSuffix(' 秒')
        self.cap_sec_spin.setToolTip('連続発話の強制セグメント切断上限')
        self.segmenter_combo.currentIndexChanged.connect(self._sync_cap_for_segmenter)
        self._sync_cap_for_segmenter()

        for widget in (
            self.audio_label, self.pick_audio_btn,
            self.backend_combo, self.segmenter_combo, self.show_all_segmenters_check,
            self.device_combo, self.vad_combo,
            QLabel('無音'), self.interviewer_silence_spin,
            QLabel('上限'), self.cap_sec_spin,
        ):
            top.addWidget(widget)
        top.addStretch()
        root.addLayout(top)

        # Row 2: action buttons
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.run_button = QPushButton('STT 評価を実行')
        self.run_button.setProperty('primary', True)
        self.run_button.clicked.connect(self.start_run)
        self.stop_button = QPushButton('中断')
        self.stop_button.clicked.connect(self.stop_worker)
        self.open_report_btn = QPushButton('結果JSONを開く')
        self.open_report_btn.clicked.connect(self._open_report_dialog)
        self.compare_btn = QPushButton('ベースラインと比較')
        self.compare_btn.clicked.connect(self._open_baseline_dialog)
        self.clear_compare_btn = QPushButton('比較解除')
        self.clear_compare_btn.clicked.connect(self.clear_baseline)
        self.export_session_btn = QPushButton('-stt 会話書き出し')
        self.export_session_btn.clicked.connect(self._export_session)

        for widget in (
            self.run_button, self.stop_button, self.open_report_btn,
            self.compare_btn, self.clear_compare_btn, self.export_session_btn,
        ):
            actions.addWidget(widget)
        actions.addStretch()
        root.addLayout(actions)

        # Row 3: status & summary
        self.status = QLabel('2ch 音声フォルダ（timeline.json + WAV）を選ぶか、保存済み STT 評価 JSON を開いてください。')
        self.status.setObjectName('status')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.summary_bar = QLabel('')
        self.summary_bar.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_bar.setWordWrap(True)
        self.summary_bar.hide()
        root.addWidget(self.summary_bar)

        # Main 2-tab layout: Tab 1 = Conversation View + Right Inspector, Tab 2 = Matplotlib Report Dashboard
        self.main_tabs = QTabWidget()
        self.main_tabs.setStyleSheet('QTabBar::tab { padding: 6px 20px; }')
        self.main_tabs.currentChanged.connect(self._on_tab_changed)

        # --- Tab 1: Conversation View + Right Turn Detail Inspector ---
        conv_tab = QWidget()
        conv_root = QVBoxLayout(conv_tab)
        conv_root.setContentsMargins(0, 8, 0, 0)
        conv_root.setSpacing(8)

        conv_bar = QHBoxLayout()
        conv_bar.setSpacing(8)
        self.filter_combo = QComboBox()
        self.filter_combo.setAccessibleName('発話絞り込み')
        self.filter_combo.addItem('すべて表示', 'all')
        self.filter_combo.addItem('問題・幻聴のみ', 'issues')
        self.filter_combo.addItem('途中分割あり (2+チャンク)', 'split')
        self.filter_combo.addItem('トリガー見逃しのみ', 'trigger_miss')
        self.filter_combo.currentIndexChanged.connect(self._refresh_conversation)

        self.prev_issue_btn = QPushButton('前の問題')
        self.prev_issue_btn.clicked.connect(lambda: self._jump_issue(-1))
        self.next_issue_btn = QPushButton('次の問題')
        self.next_issue_btn.clicked.connect(lambda: self._jump_issue(1))
        self.issue_counter_label = QLabel('問題: 0 件')
        self.issue_counter_label.setTextFormat(Qt.TextFormat.PlainText)
        self.issue_counter_label.setStyleSheet('color: #9aa5b5;')

        conv_bar.addWidget(QLabel('絞り込み'))
        conv_bar.addWidget(self.filter_combo)
        conv_bar.addWidget(self.prev_issue_btn)
        conv_bar.addWidget(self.next_issue_btn)
        conv_bar.addWidget(self.issue_counter_label)
        conv_bar.addStretch()
        conv_root.addLayout(conv_bar)

        conv_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: speech-bubble conversation timeline
        self.conversation_view = STTConversationView()
        self.conversation_view.item_clicked.connect(self._select_key)
        conv_splitter.addWidget(self.conversation_view)

        # Right: focused turn detail inspector
        inspector = QWidget()
        insp_layout = QVBoxLayout(inspector)
        insp_layout.setContentsMargins(6, 0, 0, 0)
        insp_layout.setSpacing(6)

        insp_title = QLabel('選択ターン詳細')
        insp_title.setTextFormat(Qt.TextFormat.PlainText)
        insp_title.setStyleSheet('font-weight: bold; color: #dbe2ec; font-size: 13px;')
        insp_layout.addWidget(insp_title)

        self.turn_meta = QLabel('左の吹き出しをクリックすると、このターンの正解・認識差分とチャンク内訳を表示します。')
        self.turn_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.turn_meta.setWordWrap(True)
        self.turn_meta.setStyleSheet('color: #b8c2d0;')
        insp_layout.addWidget(self.turn_meta)

        def _panel(title: str) -> tuple[QGroupBox, QPlainTextEdit]:
            box = QGroupBox()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 8, 10, 8)
            lay.setSpacing(4)
            head = QLabel(title)
            head.setTextFormat(Qt.TextFormat.PlainText)
            head.setStyleSheet('font-weight: bold; color: #c5ccd6;')
            view = QPlainTextEdit()
            view.setReadOnly(True)
            lay.addWidget(head)
            lay.addWidget(view, 1)
            return box, view

        ref_box, self.ref_view = _panel('正解テキスト (conversation.jsonl)')
        hyp_box, self.hyp_view = _panel('STT 認識テキスト（結合）')
        chunks_box, self.chunks_view = _panel('STT 出力チャンク内訳（分割位置・pause・CAP）')
        insp_layout.addWidget(ref_box, 2)
        insp_layout.addWidget(hyp_box, 2)
        insp_layout.addWidget(chunks_box, 3)

        conv_splitter.addWidget(inspector)
        conv_splitter.setSizes([720, 440])
        conv_root.addWidget(conv_splitter, 1)

        self.main_tabs.addTab(conv_tab, '会話ビュー')

        # --- Tab 2: Report Dashboard (Auto-loaded JSON -> Matplotlib Charts + Compact Table) ---
        report_tab = QWidget()
        rep_root = QVBoxLayout(report_tab)
        rep_root.setContentsMargins(0, 8, 0, 0)
        rep_root.setSpacing(8)

        rep_bar = QHBoxLayout()
        rep_bar.setSpacing(8)
        self.session_filter_combo = QComboBox()
        self.session_filter_combo.setAccessibleName('セッション絞り込み')
        self.session_filter_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.session_filter_combo.setMinimumContentsLength(8)
        self.session_filter_combo.addItem('全セッション', '')
        self.session_filter_combo.currentIndexChanged.connect(self._render_report_widgets)

        self.situation_filter_combo = QComboBox()
        self.situation_filter_combo.setAccessibleName('シチュエーション絞り込み')
        self.situation_filter_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.situation_filter_combo.setMinimumContentsLength(8)
        self.situation_filter_combo.addItem('全シチュエーション', '')
        self.situation_filter_combo.currentIndexChanged.connect(self._render_report_widgets)

        self.common_only_check = QCheckBox('共通セッションのみ')
        self.common_only_check.toggled.connect(self._render_report_widgets)

        self.reload_report_btn = QPushButton('JSON 再読込')
        self.reload_report_btn.clicked.connect(self.refresh_report_dashboard)

        self.save_chart_btn = QPushButton('グラフを PNG 保存')
        self.save_chart_btn.clicked.connect(self._save_chart_png)

        self.copy_md_btn = QPushButton('Markdown コピー')
        self.copy_md_btn.clicked.connect(self._copy_report_markdown)

        for widget in (
            QLabel('セッション'), self.session_filter_combo,
            QLabel('状況'), self.situation_filter_combo,
            self.common_only_check,
            self.reload_report_btn,
            self.save_chart_btn,
            self.copy_md_btn,
        ):
            rep_bar.addWidget(widget)
        rep_bar.addStretch()
        rep_root.addLayout(rep_bar)

        rep_splitter = QSplitter(Qt.Orientation.Vertical)
        self.chart_canvas = STTChartCanvas()
        rep_splitter.addWidget(self.chart_canvas)

        self.leaderboard_table = QTableWidget(0, 11)
        self.leaderboard_table.setHorizontalHeaderLabels([
            '#', 'ASR × セグメンタ', '条件', 'セッション', 'CER ↓',
            '重要語 ↑', 'トリガー ↑', '途中分割 ↓', 'CAP ↓', '幻聴 ↓', '遅延 p50',
        ])
        self.leaderboard_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.leaderboard_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.leaderboard_table.verticalHeader().setVisible(False)
        header = self.leaderboard_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        rep_splitter.addWidget(self.leaderboard_table)
        rep_splitter.setSizes([520, 200])
        rep_root.addWidget(rep_splitter, 1)

        self.main_tabs.addTab(report_tab, 'レポート')
        root.addWidget(self.main_tabs, 1)

        self._discover_default_audio()
        self.refresh_report_dashboard()
        self._update_controls()

    def refresh_backends(self, selected: str | None = None):
        target = selected or self.backend_combo.currentData() or DEFAULT_ASR_BACKEND
        self.backend_combo.clear()
        for spec in list_asr_backends():
            self.backend_combo.addItem(spec.label, spec.id)
            self.backend_combo.setItemData(self.backend_combo.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
        self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData(target)))

    def _on_backend_changed(self):
        backend = self.backend_combo.currentData() or DEFAULT_ASR_BACKEND
        self.refresh_segmenters(selected=default_segmenter_for(backend))

    def refresh_segmenters(self, selected: str | None = None):
        backend = self.backend_combo.currentData() or DEFAULT_ASR_BACKEND
        include_all = self.show_all_segmenters_check.isChecked()
        model_default = default_segmenter_for(backend)
        target = selected or self.segmenter_combo.currentData() or model_default
        self.segmenter_combo.clear()
        for spec in list_segmenters_for(backend, include_incompatible=include_all):
            text = f'{spec.id}（既定）' if spec.id == model_default else spec.id
            self.segmenter_combo.addItem(text, spec.id)
            prefix = '' if is_segmenter_compatible(backend, spec.id) else '[他モデル向け] '
            self.segmenter_combo.setItemData(
                self.segmenter_combo.count() - 1,
                f'{prefix}{spec.description}',
                Qt.ItemDataRole.ToolTipRole,
            )
        idx = self.segmenter_combo.findData(target)
        if idx < 0:
            idx = self.segmenter_combo.findData(model_default)
        self.segmenter_combo.setCurrentIndex(max(0, idx))
        if hasattr(self, 'cap_sec_spin'):
            self._sync_cap_for_segmenter()

    def _sync_cap_for_segmenter(self):
        from .stt import get_segmenter_spec

        seg_id = self.segmenter_combo.currentData()
        if not seg_id:
            return
        try:
            spec = get_segmenter_spec(seg_id)
        except KeyError:
            return
        cap = 12.0 if spec.id == 'fixed_cap_v1' else float(spec.max_segment_sec)
        self.cap_sec_spin.setValue(cap)
        self.cap_sec_spin.setToolTip(
            f'連続発話の強制セグメント切断上限（{spec.id} の規定安全上限: {cap:g} 秒）'
        )

    def set_workspace(self, workspace):
        self.workspace = workspace
        self._discover_default_audio()
        self.refresh_report_dashboard()
        self._update_controls()

    def _discover_default_audio(self):
        if self.audio_dir is not None and (self.audio_dir / 'timeline.json').is_file():
            return
        audio_root = self.repo_root / 'artifacts' / 'audio'
        if not audio_root.is_dir():
            return
        for tl in sorted(audio_root.glob('*/*/timeline.json')):
            if (tl.parent / 'interviewer.wav').is_file() and (tl.parent / 'applicant.wav').is_file():
                self.set_audio_dir(tl.parent)
                return

    def set_audio_dir(self, path: Path):
        self.audio_dir = path
        self.audio_label.setText(f'音声: {path.parent.name}/{path.name}')
        self.audio_label.setToolTip(str(path))
        self._update_controls()

    def _choose_audio_dir(self):
        start_dir = str(self.repo_root / 'artifacts' / 'audio')
        if not Path(start_dir).is_dir():
            start_dir = str(self.repo_root)
        selected = QFileDialog.getExistingDirectory(self, '2ch 音声フォルダを選択 (timeline.json あり)', start_dir)
        if selected:
            path = Path(selected)
            if not (path / 'timeline.json').is_file():
                self.status.setText(f'timeline.json が見つかりません: {path}')
                return
            self.set_audio_dir(path)
            self.status.setText(f'音声フォルダを選択しました: {path.name}')

    def _update_controls(self):
        running = self.worker is not None
        has_audio = self.audio_dir is not None and (self.audio_dir / 'timeline.json').is_file()
        self.run_button.setEnabled(not running and has_audio)
        self.stop_button.setEnabled(running)
        self.pick_audio_btn.setEnabled(not running)
        self.backend_combo.setEnabled(not running)
        self.segmenter_combo.setEnabled(not running)
        self.show_all_segmenters_check.setEnabled(not running)
        self.device_combo.setEnabled(not running)
        self.vad_combo.setEnabled(not running)
        self.interviewer_silence_spin.setEnabled(not running)
        self.cap_sec_spin.setEnabled(not running)
        self.open_report_btn.setEnabled(not running)
        self.compare_btn.setEnabled(not running and self.report is not None)
        self.clear_compare_btn.setVisible(self.baseline is not None)
        self.clear_compare_btn.setEnabled(not running)
        self.export_session_btn.setEnabled(not running and self.report is not None and bool(self.report.raw_chunks))
        has_issues = bool(self._issue_keys)
        self.prev_issue_btn.setEnabled(has_issues)
        self.next_issue_btn.setEnabled(has_issues)
        self.save_chart_btn.setEnabled(bool(self._leaderboard_rows))

    def start_run(self):
        if self.worker is not None or self.audio_dir is None:
            return
        backend = self.backend_combo.currentData() or DEFAULT_ASR_BACKEND
        segmenter = self.segmenter_combo.currentData() or DEFAULT_SEGMENTER
        device = self.device_combo.currentData()
        vad = self.vad_combo.currentData()
        base_url = api_key = model = ''
        if backend == 'openai_api':
            try:
                cfg = self.llm_config()
                base_url = cfg.base_url
                api_key = cfg.api_key
                model = 'whisper-1'
            except ValueError as exc:
                self.status.setText(str(exc))
                return
        ws_dir = self.workspace.root if self.workspace is not None else None
        self.worker = STTEvalWorker(
            self.audio_dir,
            self.repo_root,
            workspace_dir=ws_dir,
            backend=backend,
            segmenter=segmenter,
            device=device,
            vad=vad,
            silence_ms=550,
            interviewer_silence_ms=self.interviewer_silence_spin.value(),
            cap_sec=self.cap_sec_spin.value(),
            base_url=base_url,
            api_key=api_key,
            model=model,
            parent=self,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_finished)
        self.status.setText(f'STT 評価を実行中 ({backend} × {segmenter} / {device})…')
        self._update_controls()
        self.busy_changed.emit()
        self.worker.start()

    def stop_worker(self):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait()

    def _on_progress(self, _done: int, _total: int, msg: str):
        self.status.setText(f'STT 実行中: {msg}')

    def _on_completed(self, report: STTEvalReport | None, error: str):
        if error or report is None:
            self.status.setText(error or 'STT 評価に失敗しました。')
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        out_path = (
            self.repo_root / 'artifacts' / 'eval' / 'stt'
            / f'{stamp}-{report.session_id}-{report.backend}-{report.segmenter}-{report.device}.json'
        )
        notes: list[str] = []
        try:
            save_stt_report(report, out_path)
            notes.append(f'詳細: {out_path.name}')
        except OSError:
            notes.append('詳細保存失敗')
        try:
            record, _ = upsert_stt_score(report, self.results_dir, repo_root=self.repo_root)
            notes.append(f'スコア記録: {record.record_id}.json')
        except OSError:
            notes.append('スコア記録失敗')
        self.load_report(report)
        saved_msg = f'（{" / ".join(notes)}）' if notes else ''
        self.status.setText(f'STT 評価完了: CER {report.summary.cer:.1%} / 分割倍率 {report.summary.fragmentation_ratio:.2f}{saved_msg}')

    def _on_finished(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._update_controls()
        self.busy_changed.emit()

    def _on_tab_changed(self, index: int):
        if index == 1:
            self.refresh_report_dashboard()

    def _open_report_dialog(self):
        start_dir = str(self.repo_root / 'artifacts' / 'eval' / 'stt')
        if not Path(start_dir).is_dir():
            start_dir = str(self.repo_root)
        selected, _ = QFileDialog.getOpenFileName(self, 'STT 評価結果 JSON を開く', start_dir, 'JSON (*.json)')
        if not selected:
            return
        try:
            report = load_stt_report(Path(selected))
        except (ValueError, OSError) as exc:
            self.status.setText(f'STT レポートを読み込めません: {exc}')
            return
        self.load_report(report)
        self.status.setText(f'読込完了: {Path(selected).name}')

    def _open_baseline_dialog(self):
        start_dir = str(self.repo_root / 'artifacts' / 'eval' / 'stt')
        if not Path(start_dir).is_dir():
            start_dir = str(self.repo_root)
        selected, _ = QFileDialog.getOpenFileName(self, '比較ベースライン STT JSON を選択', start_dir, 'JSON (*.json)')
        if not selected:
            return
        try:
            self.set_baseline(load_stt_report(Path(selected)))
        except (ValueError, OSError) as exc:
            self.status.setText(f'ベースラインを読み込めません: {exc}')

    def load_report(self, report: STTEvalReport):
        self.report = report
        self._turn_map = {t.turn_id: t for t in report.turns}
        self._hallucination_map = {f'hallucination-{h.chunk_index}': h for h in report.hallucinations}
        self._refresh_summary()
        self._refresh_conversation()
        self.refresh_report_dashboard()
        self._update_controls()

    def set_baseline(self, baseline: STTEvalReport):
        self.baseline = baseline
        self._base_turn_map = {t.turn_id: t for t in baseline.turns}
        self._refresh_summary()
        if self._selected_key is not None:
            self._show_key_detail(self._selected_key)
        self._update_controls()

    def clear_baseline(self):
        self.baseline = None
        self._base_turn_map = {}
        self._refresh_summary()
        if self._selected_key is not None:
            self._show_key_detail(self._selected_key)
        self._update_controls()

    def _export_session(self):
        if self.report is None:
            return
        ws_dir = (self.workspace.root if self.workspace is not None
                  else self.repo_root / 'examples' / 'workspaces' / self.report.workspace_name)
        if not ws_dir.is_dir():
            self.status.setText(f'書き出し先ワークスペースが見つかりません: {ws_dir}')
            return
        try:
            sid = export_stt_conversation(self.report, ws_dir)
            self.status.setText(f'STT 出力を会話セッションとして書き出しました: {sid}')
        except (ValueError, OSError) as exc:
            self.status.setText(f'書き出しに失敗しました: {exc}')

    def _refresh_summary(self):
        if self.report is None:
            self.summary_bar.setText('')
            self.summary_bar.hide()
            return
        s = self.report.summary
        parts = [
            f'[{self.report.backend} × {self.report.segmenter} · {self.report.device} · VAD:{self.report.vad}]',
            f'CER {s.cer:.1%} (面接官 {s.interviewer_cer:.1%} / 応募者 {s.applicant_cer:.1%})',
        ]
        if s.term_recall is not None:
            parts.append(f'重要語再現 {s.term_recall:.1%} ({s.key_term_hits}/{s.key_term_total})')
        if s.trigger_recall is not None:
            parts.append(
                f'トリガー再現 {s.trigger_recall:.1%} ({s.trigger_hit_count}/{s.expected_trigger_count}, '
                f'見逃し{s.trigger_miss_count}, 不要{s.spurious_pause_count})'
            )
        parts.append(f'分割倍率 {s.fragmentation_ratio:.2f} ({s.total_final_chunks}チャンク/{s.total_turns}ターン)')
        parts.append(f'途中分割 {s.mid_utterance_cut_rate:.1%} ({s.mid_utterance_cut_count}件)')
        parts.append(f'CAP切断 {s.cap_cut_count} · 幻聴 {s.hallucination_count}')
        if s.end_to_final_p50_ms is not None:
            parts.append(f'遅延 p50 {s.end_to_final_p50_ms}ms / p95 {s.end_to_final_p95_ms or 0}ms')

        if self.baseline is not None:
            diff = compare_stt_reports(self.baseline, self.report)
            deltas = []
            for key, label in (
                ('cer', 'CER'),
                ('term_recall', '重要語'),
                ('trigger_recall', 'トリガー'),
                ('fragmentation_ratio', '分割倍率'),
            ):
                _, _, dv = diff[key]
                if dv is not None:
                    deltas.append(f'{label} {dv:+.2%}' if key != 'fragmentation_ratio' else f'{label} {dv:+.2f}')
            if deltas:
                parts.append('比較差分: ' + ' / '.join(deltas))
        self.summary_bar.setText('   |   '.join(parts))
        self.summary_bar.show()

    def _is_issue_key(self, key: tuple[str, str]) -> bool:
        kind, key_id = key
        if kind == 'hallucination':
            return True
        turn = self._turn_map.get(key_id)
        return bool(turn and turn.has_issue)

    def _refresh_conversation(self):
        mode = self.filter_combo.currentData() or 'all'
        self._visible_keys = self.conversation_view.set_report_items(self.report, filter_mode=mode)
        self._issue_keys = [k for k in self._visible_keys if self._is_issue_key(k)]
        self.issue_counter_label.setText(f'問題: {len(self._issue_keys)} 件 / 表示: {len(self._visible_keys)} ターン')

        if self._selected_key in self._visible_keys:
            self._select_key(self._selected_key, scroll=False)
        elif self._issue_keys:
            self._select_key(self._issue_keys[0], scroll=False)
        elif self._visible_keys:
            self._select_key(self._visible_keys[0], scroll=False)
        else:
            self._clear_detail()
        self._update_controls()

    def _jump_issue(self, step: int):
        if not self._issue_keys:
            return
        if self._selected_key in self._issue_keys:
            cur = self._issue_keys.index(self._selected_key)
            nxt = (cur + step) % len(self._issue_keys)
        else:
            nxt = 0 if step >= 0 else len(self._issue_keys) - 1
        self._select_key(self._issue_keys[nxt], scroll=True)

    def _select_key(self, key: tuple[str, str], *, scroll: bool = False):
        self._selected_key = key
        self.conversation_view.select_key(key, scroll_to_first=scroll)
        self._show_key_detail(key)

    def _clear_detail(self):
        self._selected_key = None
        self.turn_meta.setText('左の吹き出しをクリックすると、このターンの正解・認識差分とチャンク内訳を表示します。')
        self.ref_view.clear()
        self.hyp_view.clear()
        self.chunks_view.clear()
        self.conversation_view.select_key(None, scroll_to_first=False)

    def _show_key_detail(self, key: tuple[str, str]):
        kind, key_id = key
        if kind == 'hallucination':
            h = self._hallucination_map.get(key_id)
            if h is None:
                return
            self.turn_meta.setText(
                f'無音区間での幻聴チャンク #{h.chunk_index} ({h.speaker})\n'
                f'時刻: {_fmt_ts(h.start_ns)} – {_fmt_ts(h.end_ns)} · 理由: {h.reason or "—"}'
            )
            self.ref_view.setPlainText('（対応する正解発話なし・無音区間）')
            self.hyp_view.setPlainText(h.text)
            self.chunks_view.setPlainText(f'#{h.chunk_index} [{_fmt_ts(h.start_ns)}–{_fmt_ts(h.end_ns)}] {h.text}')
            return

        t = self._turn_map.get(key_id)
        if t is None:
            return
        spk = '面接官' if t.speaker == 'i' else '自分'
        lines = [
            f'{t.turn_id} ({spk}) · {_fmt_ts(t.start_ns)}–{_fmt_ts(t.end_ns)} ({t.duration_ms} ms) · '
            f'CER: {t.cer:.1%} (距離 {t.edit_distance}/{t.reference_chars})',
            f'分割チャンク数: {t.chunk_count} · 強制CAP切断: {t.cap_cuts} · pause発火: {t.pause_triggers} · '
            f'終了→確定遅延: {f"{t.end_to_final_ms} ms" if t.end_to_final_ms is not None else "—"}',
        ]
        if t.expected_trigger is not None:
            if t.expected_trigger:
                trig_state = '的中 (HIT)' if t.trigger_hit else '見逃し (MISS)'
            else:
                trig_state = '不要 (wait)' + (f' · 発火{t.pause_triggers}回' if t.pause_triggers else '')
            lines.append(f'回答トリガー判定: {trig_state}')
        if t.key_terms:
            missed = ', '.join(t.missed_terms) if t.missed_terms else 'なし'
            lines.append(f'重要語: {", ".join(t.key_terms)}   ／   脱落: {missed}')
        base = self._base_turn_map.get(key_id)
        if base is not None:
            lines.append(
                f'ベースライン比較: CER {base.cer:.1%} -> {t.cer:.1%} · '
                f'チャンク数 {base.chunk_count} -> {t.chunk_count}'
            )
        self.turn_meta.setText('\n'.join(lines))
        self.ref_view.setPlainText(t.reference)
        self.hyp_view.setPlainText(t.hypothesis or '（認識なし）')

        if t.chunks:
            chunk_lines = []
            for idx, c in enumerate(t.chunks, 1):
                flags = []
                if c.pause:
                    flags.append('PAUSE発火')
                if c.reason:
                    flags.append(f'reason={c.reason}')
                if c.decode_ms:
                    flags.append(f'decode={c.decode_ms}ms')
                tag = f' [{" / ".join(flags)}]' if flags else ''
                chunk_lines.append(
                    f'({idx}) #{c.chunk_index}  {_fmt_ts(c.start_ns)}–{_fmt_ts(c.end_ns)} ({c.duration_ms}ms){tag}\n'
                    f'    {c.text}'
                )
            self.chunks_view.setPlainText('\n\n'.join(chunk_lines))
        else:
            self.chunks_view.setPlainText('（このターンに対応する STT final チャンクはありませんでした）')

    # --- Report dashboard (JSON auto-load + matplotlib charts + table) ---

    def refresh_report_dashboard(self):
        try:
            self._score_records = load_all_stt_scores(self.results_dir)
        except (ValueError, OSError):
            self._score_records = []

        # Refresh session & situation filter dropdowns preserving current selection
        prev_sess = self.session_filter_combo.currentData() or ''
        prev_sit = self.situation_filter_combo.currentData() or ''

        sessions = sorted({
            f'{r.dataset.workspace}/{r.dataset.session_id}' if r.dataset.workspace else r.dataset.session_id
            for r in self._score_records
        })
        situations = sorted({r.dataset.situation or 'unspecified' for r in self._score_records})

        self.session_filter_combo.blockSignals(True)
        self.session_filter_combo.clear()
        self.session_filter_combo.addItem('全セッション', '')
        for sess in sessions:
            self.session_filter_combo.addItem(sess, sess)
        self.session_filter_combo.setCurrentIndex(max(0, self.session_filter_combo.findData(prev_sess)))
        self.session_filter_combo.blockSignals(False)

        self.situation_filter_combo.blockSignals(True)
        self.situation_filter_combo.clear()
        self.situation_filter_combo.addItem('全シチュエーション', '')
        for sit in situations:
            self.situation_filter_combo.addItem(sit, sit)
        self.situation_filter_combo.setCurrentIndex(max(0, self.situation_filter_combo.findData(prev_sit)))
        self.situation_filter_combo.blockSignals(False)

        self._render_report_widgets()

    def _render_report_widgets(self):
        sess = self.session_filter_combo.currentData() or ''
        sit = self.situation_filter_combo.currentData() or ''
        common_only = self.common_only_check.isChecked()
        self._leaderboard_rows = self.chart_canvas.update_records(
            self._score_records,
            session_filter=sess,
            situation_filter=sit,
            common_sessions_only=common_only,
        )
        self._populate_leaderboard_table(self._leaderboard_rows)
        self._update_controls()

    def _populate_leaderboard_table(self, rows: list[STTLeaderboardRow]):
        self.leaderboard_table.setRowCount(len(rows))
        for idx, row in enumerate(rows):
            s = row.system
            prompt_tag = s.prompt_strategy if s.prompt_strategy not in ('', 'none') else 'no-prompt'
            values = [
                str(idx + 1),
                f'{s.backend} × {s.segmenter} ({s.device} / {s.vad})',
                f'cap={s.cap_sec:g}s, sil={s.interviewer_silence_ms}/{s.silence_ms}ms, {prompt_tag}',
                f'{row.session_count}/{row.total_sessions}',
                f'{row.avg_cer:.1%}',
                '—' if row.avg_term_recall is None else f'{row.avg_term_recall:.1%}',
                '—' if row.avg_trigger_recall is None else f'{row.avg_trigger_recall:.1%}',
                f'{row.avg_mid_utterance_cut_rate:.1%}',
                f'{row.avg_cap_cut_count:g}' if row.session_count > 1 else str(row.total_cap_cut_count),
                str(row.total_hallucination_count),
                '—' if row.avg_end_to_final_p50_ms is None else f'{row.avg_end_to_final_p50_ms} ms',
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.leaderboard_table.setItem(idx, col, item)

    def _save_chart_png(self):
        default_dir = self.repo_root / 'artifacts' / 'eval' / 'stt'
        default_dir.mkdir(parents=True, exist_ok=True)
        default_path = str(default_dir / 'stt_leaderboard.png')
        selected, _ = QFileDialog.getSaveFileName(self, 'STT 比較グラフを PNG 保存', default_path, 'PNG (*.png)')
        if not selected:
            return
        try:
            saved = self.chart_canvas.export_png(Path(selected))
            self.status.setText(f'グラフを保存しました: {saved.name}')
        except OSError as exc:
            self.status.setText(f'グラフ保存に失敗しました: {exc}')

    def _copy_report_markdown(self):
        sess = self.session_filter_combo.currentData() or ''
        sit = self.situation_filter_combo.currentData() or ''
        filtered = filter_stt_records(self._score_records, session_filter=sess, situation_filter=sit)
        parts: list[str] = []
        if self.report is not None:
            parts.append(format_stt_markdown(self.report).rstrip())
        parts.append(format_stt_leaderboard_markdown(filtered, common_sessions_only=self.common_only_check.isChecked()).rstrip())
        md = '\n\n---\n\n'.join(parts) + '\n'
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(md)
        self.status.setText('レポートの Markdown をクリップボードへコピーしました。')
