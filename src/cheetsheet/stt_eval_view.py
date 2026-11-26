"""Developer GUI tab for STT evaluation with speech-bubble conversation view and pluggable Segmenter x ASR controls."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .stt import DEFAULT_ASR_BACKEND, DEFAULT_SEGMENTER, list_asr_backends, list_segmenters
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
    clicked = Signal(int)

    def __init__(self, chunk: STTChunk, *, is_hallucination: bool = False, parent=None):
        super().__init__(parent)
        self.chunk = chunk
        self.is_hallucination = is_hallucination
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
        if self.is_hallucination:
            bg = '#2c1b22'
            border = '#ff627d'
        elif self.chunk.speaker == 'i':
            bg = '#22283a'
            border = '#8f8dff' if self._selected else '#3c4666'
        else:
            bg = '#172c2a'
            border = '#71ddc1' if self._selected else '#2c5952'
        width = 2 if self._selected else 1
        self.setStyleSheet(
            f'QFrame {{ background: {bg}; border: {width}px solid {border}; border-radius: 10px; }}'
            f'QLabel {{ background: transparent; border: 0; }}'
        )

    def mousePressEvent(self, event):
        self.clicked.emit(self.chunk.chunk_index)
        super().mousePressEvent(event)


class STTConversationView(QScrollArea):
    """Left/right speech-bubble timeline for raw STT output (no topics/tags/dots; # and start-end timestamps)."""
    chunk_clicked = Signal(int)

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
        self._bubbles: dict[int, _ChunkBubble] = {}
        self._selected_indices: set[int] = set()

    def clear_chunks(self):
        self._bubbles.clear()
        self._selected_indices.clear()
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

    def set_chunks(self, chunks: list[STTChunk], *, hallucination_indices: set[int] | None = None):
        self.clear_chunks()
        hal_set = hallucination_indices or set()
        # Remove trailing stretch before adding rows
        if self._layout.count() > 0:
            self._layout.takeAt(self._layout.count() - 1)
        for chunk in chunks:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(0)
            bubble = _ChunkBubble(chunk, is_hallucination=(chunk.chunk_index in hal_set))
            bubble.clicked.connect(self.chunk_clicked.emit)
            self._bubbles[chunk.chunk_index] = bubble
            if chunk.speaker == 'i':
                row.addWidget(bubble, 4)
                row.addStretch(1)
            else:
                row.addStretch(1)
                row.addWidget(bubble, 4)
            self._layout.addLayout(row)
        self._layout.addStretch()

    def highlight_chunks(self, indices: set[int], *, scroll_to_first: bool = True):
        for idx in self._selected_indices:
            if idx in self._bubbles:
                self._bubbles[idx].set_selected(False)
        self._selected_indices = set(indices)
        first_widget = None
        for idx in sorted(self._selected_indices):
            bubble = self._bubbles.get(idx)
            if bubble is not None:
                bubble.set_selected(True)
                if first_widget is None:
                    first_widget = bubble
        if scroll_to_first and first_widget is not None:
            self.ensureWidgetVisible(first_widget, 20, 40)

    def bubble_count(self) -> int:
        return len(self._bubbles)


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
        self._chunk_to_turn_key: dict[int, tuple[str, str]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        # Row 1: audio source, interchangeable ASR backend & segmenter strategy
        top = QHBoxLayout()
        top.setSpacing(8)
        self.audio_label = QLabel('音声フォルダ未選択')
        self.audio_label.setTextFormat(Qt.TextFormat.PlainText)
        self.pick_audio_btn = QPushButton('音声フォルダ選択')
        self.pick_audio_btn.clicked.connect(self._choose_audio_dir)

        self.backend_combo = QComboBox()
        self.backend_combo.setAccessibleName('ASR モデル / バックエンド')
        self.refresh_backends()

        self.segmenter_combo = QComboBox()
        self.segmenter_combo.setAccessibleName('STT セグメンタ')
        self.refresh_segmenters()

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
        self.interviewer_silence_spin.setSingleStep(100)
        self.interviewer_silence_spin.setValue(900)
        self.interviewer_silence_spin.setSuffix(' ms')
        self.interviewer_silence_spin.setToolTip('面接官側の無音区切りしきい値 (pause=True 発火タイミング)')

        self.cap_sec_spin = QDoubleSpinBox()
        self.cap_sec_spin.setRange(4.0, 60.0)
        self.cap_sec_spin.setSingleStep(2.0)
        self.cap_sec_spin.setValue(12.0)
        self.cap_sec_spin.setSuffix(' 秒')
        self.cap_sec_spin.setToolTip('連続発話の強制セグメント切断上限')

        for widget in (
            self.audio_label, self.pick_audio_btn,
            self.backend_combo, self.segmenter_combo,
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

        # Row 3: status + filter
        status_row = QHBoxLayout()
        self.status = QLabel('2ch 音声フォルダ（timeline.json + WAV）を選ぶか、保存済み STT 評価 JSON を開いてください。')
        self.status.setObjectName('status')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.filter_combo = QComboBox()
        self.filter_combo.setAccessibleName('ターン絞り込み')
        self.filter_combo.addItem('すべて表示', 'all')
        self.filter_combo.addItem('問題ターン・幻聴のみ', 'issues')
        self.filter_combo.addItem('途中分割あり (2+チャンク)', 'split')
        self.filter_combo.currentIndexChanged.connect(self._refresh_list)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.filter_combo)
        root.addLayout(status_row)

        self.summary_bar = QLabel('')
        self.summary_bar.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_bar.setWordWrap(True)
        self.summary_bar.hide()
        root.addWidget(self.summary_bar)

        # Main splitter: Left = Ground-truth turns list, Right = Speech-bubble conversation / Turn detail / Markdown
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.turn_list = QListWidget()
        self.turn_list.currentRowChanged.connect(self._show_selected)
        splitter.addWidget(self.turn_list)

        self.right_tabs = QTabWidget()
        self.right_tabs.setStyleSheet('QTabBar::tab { padding: 6px 18px; }')

        # Tab 1: Left/right speech-bubble conversation timeline (primary view)
        chat_tab = QWidget()
        chat_layout = QVBoxLayout(chat_tab)
        chat_layout.setContentsMargins(0, 6, 0, 0)
        chat_layout.setSpacing(6)
        self.conversation_view = STTConversationView()
        self.conversation_view.chunk_clicked.connect(self._on_bubble_clicked)
        chat_layout.addWidget(self.conversation_view, 1)
        self.right_tabs.addTab(chat_tab, '会話ビュー (STT 出力)')

        # Tab 2: Detailed single-turn text & chunk inspection
        detail_tab = QWidget()
        detail_layout = QVBoxLayout(detail_tab)
        detail_layout.setContentsMargins(0, 6, 0, 0)
        detail_layout.setSpacing(6)

        self.turn_meta = QLabel('')
        self.turn_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.turn_meta.setWordWrap(True)
        self.turn_meta.hide()
        detail_layout.addWidget(self.turn_meta)

        def _panel(title: str) -> tuple[QGroupBox, QPlainTextEdit]:
            box = QGroupBox()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 8, 10, 8)
            lay.setSpacing(6)
            head = QLabel(title)
            head.setTextFormat(Qt.TextFormat.PlainText)
            head.setStyleSheet('font-weight: bold; color: #c5ccd6;')
            view = QPlainTextEdit()
            view.setReadOnly(True)
            lay.addWidget(head)
            lay.addWidget(view, 1)
            return box, view

        compare_row = QHBoxLayout()
        compare_row.setSpacing(6)
        ref_box, self.ref_view = _panel('正解テキスト (conversation.jsonl)')
        hyp_box, self.hyp_view = _panel('STT 認識テキスト（結合）')

        compare_row.addWidget(ref_box, 1)
        compare_row.addWidget(hyp_box, 1)
        detail_layout.addLayout(compare_row, 1)

        chunks_box, self.chunks_view = _panel('STT 出力チャンク内訳（分割位置・pause 発火・強制切断）')
        detail_layout.addWidget(chunks_box, 1)

        self.right_tabs.addTab(detail_tab, 'ターン詳細')

        self.markdown_view = QPlainTextEdit()
        self.markdown_view.setReadOnly(True)
        self.right_tabs.addTab(self.markdown_view, 'レポート (Markdown)')

        splitter.addWidget(self.right_tabs)
        splitter.setSizes([380, 760])
        root.addWidget(splitter, 1)

        self._discover_default_audio()
        self._refresh_markdown()
        self._update_controls()

    def refresh_backends(self, selected: str | None = None):
        target = selected or self.backend_combo.currentData() or DEFAULT_ASR_BACKEND
        self.backend_combo.clear()
        for spec in list_asr_backends():
            self.backend_combo.addItem(spec.label, spec.id)
            self.backend_combo.setItemData(self.backend_combo.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
        self.backend_combo.setCurrentIndex(max(0, self.backend_combo.findData(target)))

    def refresh_segmenters(self, selected: str | None = None):
        target = selected or self.segmenter_combo.currentData() or DEFAULT_SEGMENTER
        self.segmenter_combo.clear()
        for spec in list_segmenters():
            self.segmenter_combo.addItem(spec.label, spec.id)
            self.segmenter_combo.setItemData(self.segmenter_combo.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
        self.segmenter_combo.setCurrentIndex(max(0, self.segmenter_combo.findData(target)))

    def set_workspace(self, workspace):
        self.workspace = workspace
        self._discover_default_audio()
        self._refresh_markdown()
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
        self.device_combo.setEnabled(not running)
        self.vad_combo.setEnabled(not running)
        self.interviewer_silence_spin.setEnabled(not running)
        self.cap_sec_spin.setEnabled(not running)
        self.open_report_btn.setEnabled(not running)
        self.compare_btn.setEnabled(not running and self.report is not None)
        self.clear_compare_btn.setVisible(self.baseline is not None)
        self.clear_compare_btn.setEnabled(not running)
        self.export_session_btn.setEnabled(not running and self.report is not None and bool(self.report.raw_chunks))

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
        self._chunk_to_turn_key = {}
        for t in report.turns:
            for c in t.chunks:
                self._chunk_to_turn_key[c.chunk_index] = ('turn', t.turn_id)
        for h in report.hallucinations:
            self._chunk_to_turn_key[h.chunk_index] = ('hallucination', f'hallucination-{h.chunk_index}')

        ordered_chunks = sorted(report.raw_chunks, key=lambda c: (c.start_ns, c.chunk_index))
        hal_indices = {h.chunk_index for h in report.hallucinations}
        self.conversation_view.set_chunks(ordered_chunks, hallucination_indices=hal_indices)

        self._refresh_summary()
        self._refresh_list()
        self._refresh_markdown()
        self._update_controls()

    def _refresh_markdown(self):
        parts: list[str] = []
        if self.report is not None:
            parts.append(format_stt_markdown(self.report).rstrip())
        try:
            records = load_all_stt_scores(self.results_dir)
        except (ValueError, OSError):
            records = []
        if records or self.report is None:
            parts.append(format_stt_leaderboard_markdown(records).rstrip())
        self.markdown_view.setPlainText('\n\n---\n\n'.join(parts) + '\n')

    def set_baseline(self, baseline: STTEvalReport):
        self.baseline = baseline
        self._base_turn_map = {t.turn_id: t for t in baseline.turns}
        self._refresh_summary()
        self._refresh_list()
        self._update_controls()

    def clear_baseline(self):
        self.baseline = None
        self._base_turn_map = {}
        self._refresh_summary()
        self._refresh_list()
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
        parts.append(f'分割倍率 {s.fragmentation_ratio:.2f} ({s.total_final_chunks}チャンク/{s.total_turns}ターン)')
        parts.append(f'途中分割 {s.mid_utterance_cut_rate:.1%} ({s.mid_utterance_cut_count}件)')
        parts.append(f'CAP切断 {s.cap_cut_count} · pause発火 {s.pause_trigger_count} · 幻聴 {s.hallucination_count}')
        if s.end_to_final_p50_ms is not None:
            parts.append(f'遅延 p50 {s.end_to_final_p50_ms}ms / p95 {s.end_to_final_p95_ms or 0}ms')

        if self.baseline is not None:
            diff = compare_stt_reports(self.baseline, self.report)
            deltas = []
            for key, label in (('cer', 'CER'), ('term_recall', '重要語'), ('fragmentation_ratio', '分割倍率')):
                _, _, dv = diff[key]
                if dv is not None:
                    deltas.append(f'{label} {dv:+.2%}' if key != 'fragmentation_ratio' else f'{label} {dv:+.2f}')
            if deltas:
                parts.append('比較差分: ' + ' / '.join(deltas))
        self.summary_bar.setText('   |   '.join(parts))
        self.summary_bar.show()

    def _refresh_list(self):
        self.turn_list.clear()
        if self.report is None:
            return
        mode = self.filter_combo.currentData()
        for t in self.report.turns:
            if mode == 'issues' and not t.has_issue:
                continue
            if mode == 'split' and not t.mid_utterance_cut:
                continue
            badges = []
            if t.chunk_count == 0:
                badges.append('欠落')
            elif t.mid_utterance_cut:
                badges.append(f'{t.chunk_count}分割')
            if t.cap_cuts:
                badges.append(f'CAP×{t.cap_cuts}')
            if t.missed_terms:
                badges.append('語脱落')
            if t.cer >= 0.20:
                badges.append(f'CER {t.cer:.0%}')
            tag = f'[{"/".join(badges)}]' if badges else '[OK]'
            spk = '面接官' if t.speaker == 'i' else '自分'
            snippet = t.reference.replace('\n', ' ')[:30]
            item = QListWidgetItem(f'{tag} {t.turn_id} ({spk})  {snippet}')
            item.setData(Qt.ItemDataRole.UserRole, ('turn', t.turn_id))
            self.turn_list.addItem(item)

        if mode != 'split':
            for h in self.report.hallucinations:
                spk = '面接官' if h.speaker == 'i' else '自分'
                item = QListWidgetItem(f'[幻聴] #{h.chunk_index} ({spk})  {h.text[:30]}')
                item.setData(Qt.ItemDataRole.UserRole, ('hallucination', f'hallucination-{h.chunk_index}'))
                self.turn_list.addItem(item)

        if self.turn_list.count() > 0:
            self.turn_list.setCurrentRow(0)
        else:
            self._clear_detail()

    def _clear_detail(self):
        self.turn_meta.setText('')
        self.turn_meta.hide()
        self.ref_view.clear()
        self.hyp_view.clear()
        self.chunks_view.clear()
        self.conversation_view.highlight_chunks(set(), scroll_to_first=False)

    def _on_bubble_clicked(self, chunk_index: int):
        target = self._chunk_to_turn_key.get(chunk_index)
        if target is None:
            return
        for row in range(self.turn_list.count()):
            item = self.turn_list.item(row)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == target:
                self.turn_list.setCurrentRow(row)
                return
        self.conversation_view.highlight_chunks({chunk_index}, scroll_to_first=False)

    def _show_selected(self, row: int):
        if row < 0 or self.report is None:
            self._clear_detail()
            return
        item = self.turn_list.item(row)
        if item is None:
            return
        kind, key = item.data(Qt.ItemDataRole.UserRole)
        if kind == 'hallucination':
            h = self._hallucination_map.get(key)
            if h is None:
                return
            self.conversation_view.highlight_chunks({h.chunk_index})
            self.turn_meta.setText(
                f'無音区間での幻聴チャンク #{h.chunk_index} ({h.speaker})\n'
                f'時刻: {_fmt_ts(h.start_ns)} – {_fmt_ts(h.end_ns)} · 理由: {h.reason or "—"}'
            )
            self.turn_meta.show()
            self.ref_view.setPlainText('（対応する正解発話なし・無音区間）')
            self.hyp_view.setPlainText(h.text)
            self.chunks_view.setPlainText(f'#{h.chunk_index} [{_fmt_ts(h.start_ns)}–{_fmt_ts(h.end_ns)}] {h.text}')
            return

        t = self._turn_map.get(key)
        if t is None:
            return
        self.conversation_view.highlight_chunks({c.chunk_index for c in t.chunks})
        spk = '面接官' if t.speaker == 'i' else '自分'
        lines = [
            f'{t.turn_id} ({spk}) · {_fmt_ts(t.start_ns)}–{_fmt_ts(t.end_ns)} ({t.duration_ms} ms) · '
            f'CER: {t.cer:.1%} (距離 {t.edit_distance}/{t.reference_chars})',
            f'分割チャンク数: {t.chunk_count} · 強制CAP切断: {t.cap_cuts} · pause発火: {t.pause_triggers} · '
            f'終了→確定遅延: {f"{t.end_to_final_ms} ms" if t.end_to_final_ms is not None else "—"}',
        ]
        if t.key_terms:
            missed = ', '.join(t.missed_terms) if t.missed_terms else 'なし'
            lines.append(f'重要語: {", ".join(t.key_terms)}   ／   脱落: {missed}')
        base = self._base_turn_map.get(key)
        if base is not None:
            lines.append(
                f'ベースライン比較: CER {base.cer:.1%} -> {t.cer:.1%} · '
                f'チャンク数 {base.chunk_count} -> {t.chunk_count}'
            )
        self.turn_meta.setText('\n'.join(lines))
        self.turn_meta.show()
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
