"""Scenario-independent single-turn analyzer boundary test GUI tab (overwrites one gitignored JSON)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import monotonic_ns

from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .analyzers import DEFAULT_ANALYZER, build_analyzer, invoke_analyzer
from .core import InterviewSettings, Speaker, Utterance
from .dialogue import DialogueState, TurnAnalysis
from .intent_badges import IntentBadges
from .taxonomy import TagRegistry, default_tag_registry
from .workspace import Workspace

DEFAULT_SINGLE_TURN_INTENT_CASES_PATH = Path('eval/datasets/single-turn/intent/cases.json')
DEFAULT_SINGLE_TURN_INTENT_SNAPSHOT_PATH = Path('eval/results/single-turn-intent-latest.json')


@dataclass(frozen=True, slots=True)
class IntentBoundarySample:
    id: str
    question: str
    expected_intents: tuple[str, ...]
    history: tuple[tuple[str, str], ...] = ()
    notes: str = ''


@dataclass(slots=True)
class IntentRunState:
    sample: IntentBoundarySample
    analyzer_id: str = ''
    system_prompt: str = ''
    analysis: TurnAnalysis | None = None
    exact_match: bool | None = None
    latency_ms: int = 0
    warnings: tuple[str, ...] = ()
    error: str = ''


def load_intent_boundary_samples(path: Path) -> list[IntentBoundarySample]:
    if not path.is_file():
        return []
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    out: list[IntentBoundarySample] = []
    for row in doc.get('cases') or ():
        if not isinstance(row, dict):
            continue
        cid = str(row.get('id') or '').strip()
        q = str(row.get('question') or '').strip()
        raw_intents = tuple(str(i).strip() for i in (row.get('intents') or ()) if str(i).strip())
        if not cid or not q:
            continue
        hist = tuple(
            (str(h.get('speaker') or 'i').strip(), str(h.get('text') or '').strip())
            for h in (row.get('history') or ())
            if isinstance(h, dict) and str(h.get('text') or '').strip()
        )
        out.append(IntentBoundarySample(
            id=cid,
            question=q,
            expected_intents=raw_intents,
            history=hist,
            notes=str(row.get('notes') or '').strip(),
        ))
    return out


class _IntentTestWorker(QThread):
    completed = Signal(object)

    def __init__(
        self,
        sample: IntentBoundarySample,
        analyzer_id: str,
        llm_config,
        tags: TagRegistry,
        parent=None,
    ):
        super().__init__(parent)
        self.sample = sample
        self.analyzer_id = analyzer_id
        self.llm_config = llm_config
        self.tags = tags
        self._loop = None
        self._task = None

    def cancel(self):
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    async def _run(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self.isInterruptionRequested():
            return
        state = DialogueState()
        seq = 0
        for spk, text in self.sample.history:
            seq += 1
            state.record(f't{seq:04d}', Utterance(Speaker(spk), seq - 1, seq, text))
        seq += 1
        state.record(f't{seq:04d}', Utterance(Speaker.INTERVIEWER, seq - 1, seq, self.sample.question))

        analyzer = build_analyzer(self.analyzer_id, self.llm_config, tags=self.tags.active_registry())
        sys_prompt = analyzer._instructions() if hasattr(analyzer, '_instructions') else ''
        started = monotonic_ns()
        try:
            analysis = await invoke_analyzer(analyzer, state, InterviewSettings())
            elapsed_ms = (monotonic_ns() - started) // 1_000_000
            pred = list(analysis.intents)
            exp = list(self.sample.expected_intents)
            exact = (set(pred) == set(exp)) if exp else None
            warnings: list[str] = []
            if exact is False:
                warnings.append(f'意図不一致: 予測={pred or ["(wait)"]} / 正解={exp}')
            if analysis.action.value == 'wait' and exp and exp != ['no_action']:
                warnings.append('実効質問に対して wait と判定されました')
            res = IntentRunState(
                sample=self.sample,
                analyzer_id=self.analyzer_id,
                system_prompt=sys_prompt,
                analysis=analysis,
                exact_match=exact,
                latency_ms=elapsed_ms,
                warnings=tuple(warnings),
            )
        except asyncio.CancelledError:
            res = IntentRunState(sample=self.sample, analyzer_id=self.analyzer_id, system_prompt=sys_prompt, error='中断しました。')
        except Exception as exc:
            elapsed_ms = (monotonic_ns() - started) // 1_000_000
            res = IntentRunState(
                sample=self.sample,
                analyzer_id=self.analyzer_id,
                system_prompt=sys_prompt,
                latency_ms=elapsed_ms,
                error=str(exc) or 'アナライザの解析に失敗しました。',
            )
        if not self.isInterruptionRequested():
            self.completed.emit(res)

    def run(self):
        try:
            asyncio.run(self._run())
        finally:
            self._task = self._loop = None


class SingleTurnIntentTestPage(QWidget):
    """Scenario-independent single-turn intent boundary test tab for mid-stage analyzers."""

    busy_changed = Signal()

    def __init__(
        self,
        llm_config_getter,
        analyzer_id_getter,
        *,
        repo_root: Path,
        snapshot_path: Path | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._llm_config = llm_config_getter
        self._analyzer_id = analyzer_id_getter
        self.repo_root = repo_root
        self.snapshot_path = (
            snapshot_path if snapshot_path is not None else (repo_root / DEFAULT_SINGLE_TURN_INTENT_SNAPSHOT_PATH)
        )
        self.workspace: Workspace | None = None
        self._tags: TagRegistry = default_tag_registry()
        self.samples: list[IntentBoundarySample] = load_intent_boundary_samples(
            repo_root / DEFAULT_SINGLE_TURN_INTENT_CASES_PATH
        )
        self._results: dict[str, IntentRunState] = {}
        self._last_model_name = ''
        self._last_analyzer_id = DEFAULT_ANALYZER
        self._queue: list[IntentBoundarySample] = []
        self.worker: _IntentTestWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 8, 0, 0)
        root.setSpacing(8)

        # Toolbar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.run_all_btn = QPushButton('境界ケース全件実行')
        self.run_all_btn.clicked.connect(self.start_batch)
        self.clear_btn = QPushButton('結果クリア')
        self.clear_btn.clicked.connect(self.clear_results)
        self.summary_label = QLabel(
            f'最新結果を自動上書き保存: {DEFAULT_SINGLE_TURN_INTENT_SNAPSHOT_PATH.as_posix()}（Git管理外）'
        )
        self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_label.setStyleSheet('color: #95a2b3; font-size: 12px;')
        top.addWidget(self.run_all_btn)
        top.addWidget(self.clear_btn)
        top.addWidget(self.summary_label, 1)
        root.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        # Left pane: sample list
        self.sample_list = QListWidget()
        self.sample_list.setStyleSheet(
            'QListWidget { background: #151a21; border: 1px solid #343f50; border-radius: 8px; padding: 4px; outline: 0; }'
            'QListWidget::item { border-radius: 6px; margin: 2px 0; }'
            'QListWidget::item:selected { background: #31316b; }'
            'QListWidget::item:hover:!selected { background: #222a36; }'
        )
        self.sample_list.currentRowChanged.connect(self._on_sample_selected)
        splitter.addWidget(self.sample_list)

        # Right pane: input + comparison badges + analysis detail
        right = QWidget()
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(8)

        in_card = QFrame()
        in_card.setStyleSheet('QFrame { background: #171c24; border: 1px solid #343f50; border-radius: 8px; }')
        i_layout = QVBoxLayout(in_card)
        i_layout.setContentsMargins(10, 8, 10, 8)
        i_layout.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self.case_title = QLabel('自由入力または左の一覧から選択')
        self.case_title.setTextFormat(Qt.TextFormat.PlainText)
        self.case_title.setStyleSheet('color: #f1f3f6; font-weight: bold; border: 0;')
        self.run_one_btn = QPushButton('単発解析')
        self.run_one_btn.setProperty('primary', True)
        self.run_one_btn.clicked.connect(self.run_custom)
        hdr.addWidget(self.case_title, 1)
        hdr.addWidget(self.run_one_btn)
        i_layout.addLayout(hdr)

        self.history_label = QLabel('')
        self.history_label.setTextFormat(Qt.TextFormat.PlainText)
        self.history_label.setWordWrap(True)
        self.history_label.setStyleSheet('color: #95a2b3; font-size: 12px; border: 0;')
        self.history_label.hide()
        i_layout.addWidget(self.history_label)

        self.question_edit = QPlainTextEdit()
        self.question_edit.setPlaceholderText('テストしたい面接官の発話を入力してください…')
        self.question_edit.setMaximumHeight(76)
        self.question_edit.setStyleSheet(
            'QPlainTextEdit { background: #151a21; border: 1px solid #343f50; border-radius: 6px; padding: 6px; color: #f1f3f6; }'
        )
        i_layout.addWidget(self.question_edit)
        r_layout.addWidget(in_card)

        self.intent_badges = IntentBadges(comparison=True, show_legend=True, tags=self._tags)
        r_layout.addWidget(self.intent_badges)

        out_card = QFrame()
        out_card.setStyleSheet('QFrame { background: #171c24; border: 1px solid #343f50; border-radius: 8px; }')
        o_layout = QVBoxLayout(out_card)
        o_layout.setContentsMargins(10, 10, 10, 10)
        o_layout.setSpacing(6)
        self.result_view = QPlainTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setStyleSheet(
            'QPlainTextEdit { background: #151a21; border: 1px solid #343f50; border-radius: 6px; padding: 8px; color: #e6ebf2; }'
        )
        o_layout.addWidget(self.result_view, 1)
        r_layout.addWidget(out_card, 1)

        splitter.addWidget(right)
        splitter.setSizes([340, 800])
        root.addWidget(splitter, 1)

        self._refresh_sample_list()
        if self.samples:
            self.sample_list.setCurrentRow(0)

    def set_workspace(self, ws: Workspace | None, tags: TagRegistry | None = None):
        self.workspace = ws
        if tags is not None:
            self._tags = tags
        elif ws is not None:
            try:
                self._tags = ws.tags()
            except (ValueError, OSError):
                self._tags = default_tag_registry()
        else:
            self._tags = default_tag_registry()
        self.intent_badges.set_tags(self._tags)
        self._refresh_sample_list()

    def _sample_row_widget(self, sample: IntentBoundarySample) -> QWidget:
        row = QWidget()
        row.setStyleSheet('background: transparent;')
        layout = QVBoxLayout(row)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)

        top = QHBoxLayout()
        top.setSpacing(6)
        primary = sample.expected_intents[0] if sample.expected_intents else 'no_action'
        _, color = self._tags.style_for(primary)
        dot = QLabel('●')
        dot.setStyleSheet(f'color: {color}; font-size: 11px; background: transparent;')
        dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        title = QLabel(f'{sample.id}: {sample.notes or sample.question[:24]}')
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setStyleSheet('color: #f1f3f6; font-weight: bold; font-size: 12px; background: transparent;')
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        top.addWidget(dot)
        top.addWidget(title, 1)

        st = self._results.get(sample.id)
        if st is not None:
            if st.error:
                st_txt, st_col = '失敗', '#ff627d'
            elif st.exact_match is False:
                st_txt, st_col = '不一致', '#fcb700'
            else:
                st_txt, st_col = f'一致 {st.latency_ms}ms', '#71ddc1'
            badge = QLabel(st_txt)
            badge.setTextFormat(Qt.TextFormat.PlainText)
            badge.setStyleSheet(f'color: {st_col}; font-size: 10px; font-weight: bold; background: transparent;')
            badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            top.addWidget(badge)
        layout.addLayout(top)

        labels = ', '.join(self._tags.style_for(i)[0] for i in sample.expected_intents)
        sub = QLabel(f'正解: {labels}')
        sub.setTextFormat(Qt.TextFormat.PlainText)
        sub.setStyleSheet('color: #8f9baa; font-size: 10px; background: transparent;')
        sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(sub)
        return row

    def _refresh_sample_list(self):
        cur = self.sample_list.currentRow()
        self.sample_list.blockSignals(True)
        self.sample_list.clear()
        for sample in self.samples:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, sample.id)
            w = self._sample_row_widget(sample)
            item.setSizeHint(QSize(0, w.sizeHint().height() + 4))
            self.sample_list.addItem(item)
            self.sample_list.setItemWidget(item, w)
        if 0 <= cur < self.sample_list.count():
            self.sample_list.setCurrentRow(cur)
        self.sample_list.blockSignals(False)
        self._refresh_summary()

    def _refresh_summary(self):
        ran = [self._results[s.id] for s in self.samples if s.id in self._results]
        if not ran:
            self.summary_label.setText(
                f'最新結果を自動上書き保存: {DEFAULT_SINGLE_TURN_INTENT_SNAPSHOT_PATH.as_posix()}（Git管理外）'
            )
            return
        scored = [r for r in ran if r.exact_match is not None]
        acc = mean(int(bool(r.exact_match)) for r in scored) if scored else 0.0
        mismatches = sum(1 for r in scored if not r.exact_match)
        avg_ms = mean(r.latency_ms for r in ran) if ran else 0.0
        self.summary_label.setText(
            f'実行 {len(ran)}/{len(self.samples)}件 · 一致率 {acc:.1%}（不一致 {mismatches}件） · '
            f'平均 {avg_ms:.0f}ms → {self.snapshot_path.name}'
        )

    def _on_sample_selected(self, row: int):
        if not 0 <= row < len(self.samples):
            return
        sample = self.samples[row]
        self.case_title.setText(f'{sample.id} · {sample.notes}' if sample.notes else sample.id)
        if sample.history:
            hist_txt = '\n'.join(f'{"面接官" if spk == "i" else "応募者"}: {txt}' for spk, txt in sample.history)
            self.history_label.setText(f'直前履歴:\n{hist_txt}')
            self.history_label.show()
        else:
            self.history_label.hide()
        self.question_edit.setPlainText(sample.question)

        st = self._results.get(sample.id)
        if st is not None:
            self._display_state(st)
        else:
            self.intent_badges.show_intents((), sample.expected_intents)
            self.result_view.setPlainText('未実行（「単発解析」または「境界ケース全件実行」を押してください）')

    def clear_results(self):
        if self.worker is not None:
            return
        self._results.clear()
        self.result_view.clear()
        self._refresh_sample_list()

    def run_custom(self):
        if self.worker is not None:
            return
        question = self.question_edit.toPlainText().strip()
        if not question:
            self.result_view.setPlainText('発話テキストを入力してください。')
            return
        cur = self.sample_list.currentRow()
        if 0 <= cur < len(self.samples) and self.samples[cur].question.strip() == question:
            self._queue = [self.samples[cur]]
        else:
            self._queue = [IntentBoundarySample(id='__custom__', question=question, expected_intents=(), notes='自由入力')]
        self._run_next()

    def start_batch(self):
        if self.worker is not None or not self.samples:
            return
        self._queue = list(self.samples)
        self._run_next()

    def _run_next(self):
        if not self._queue:
            self._set_busy(False)
            self._refresh_sample_list()
            return
        sample = self._queue.pop(0)
        self._set_busy(True)
        analyzer_id = self._analyzer_id() or DEFAULT_ANALYZER
        llm_cfg = self._llm_config()
        self._last_analyzer_id = analyzer_id
        self._last_model_name = getattr(llm_cfg, 'model', '') or ''
        self.result_view.setPlainText(f'解析中：{sample.id} ({analyzer_id})…')

        self.worker = _IntentTestWorker(sample, analyzer_id, llm_cfg, self._tags, self)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()

    def _on_completed(self, res: IntentRunState):
        self._results[res.sample.id] = res
        self._write_snapshot()
        self._display_state(res)

    def _on_finished(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._refresh_sample_list()
        if self._queue:
            self._run_next()
        else:
            self._set_busy(False)

    def _display_state(self, res: IntentRunState):
        pred = res.analysis.intents if res.analysis is not None else ()
        self.intent_badges.show_intents(pred, res.sample.expected_intents or None)
        if res.error:
            self.result_view.setPlainText(f'エラー: {res.error}')
            return
        an = res.analysis
        lines = [
            f'アナライザ : {res.analyzer_id} ({res.latency_ms} ms)',
            f'action     : {an.action.value if an else "—"}',
            f'topic_label: {an.topic_label if an and an.topic_label else "—"}',
            f'予測意図   : {", ".join(pred) if pred else "(なし / wait)"}',
            f'正解意図   : {", ".join(res.sample.expected_intents) if res.sample.expected_intents else "（自由入力）"}',
            f'統合質問   : {an.resolved_question if an and an.resolved_question else "—"}',
        ]
        if res.warnings:
            lines.append('')
            lines.append('警告:')
            lines.extend(f'  - {w}' for w in res.warnings)
        self.result_view.setPlainText('\n'.join(lines))

    def _write_snapshot(self):
        try:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            ordered_ids = [s.id for s in self.samples if s.id in self._results]
            for extra_id in self._results:
                if extra_id not in ordered_ids:
                    ordered_ids.append(extra_id)

            cases_payload = []
            scored: list[IntentRunState] = []
            for cid in ordered_ids:
                st = self._results[cid]
                if st.exact_match is not None:
                    scored.append(st)
                an = st.analysis
                cases_payload.append({
                    'id': cid,
                    'notes': st.sample.notes,
                    'history': [{'speaker': spk, 'text': txt} for spk, txt in st.sample.history],
                    'question': st.sample.question,
                    'expected_intents': list(st.sample.expected_intents),
                    'predicted_intents': list(an.intents) if an is not None else [],
                    'exact_match': st.exact_match,
                    'predicted_action': an.action.value if an is not None else '',
                    'topic_label': an.topic_label if an is not None else '',
                    'resolved_question': an.resolved_question if an is not None else '',
                    'system_prompt': st.system_prompt,
                    'latency_ms': st.latency_ms,
                    'warnings': list(st.warnings),
                    'error': st.error,
                })

            doc = {
                'version': 1,
                'description': 'GUI「アナライザ評価 → 単発テスト」の最新実行スナップショット（常に上書き・Git 管理外）。入力・直前履歴・system_prompt・アナライザ出力・正解比較・警告を含む。',
                'generated_by': 'src/cheetsheet/single_turn_intent_view.py',
                'updated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'analyzer': self._last_analyzer_id,
                'model': self._last_model_name,
                'workspace': self.workspace.root.name if self.workspace is not None else '',
                'summary': {
                    'ran_cases': len(cases_payload),
                    'scored_cases': len(scored),
                    'exact_match_count': sum(1 for r in scored if r.exact_match),
                    'exact_match_rate': round(mean(int(bool(r.exact_match)) for r in scored), 4) if scored else None,
                    'mismatch_count': sum(1 for r in scored if not r.exact_match),
                    'avg_latency_ms': round(mean(st.latency_ms for st in self._results.values()), 1) if self._results else None,
                },
                'cases': cases_payload,
            }
            tmp = self.snapshot_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            tmp.replace(self.snapshot_path)
        except OSError:
            pass

    def _set_busy(self, busy: bool):
        self.run_one_btn.setEnabled(not busy)
        self.run_all_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(not busy)
        self.busy_changed.emit()

    def stop_worker(self):
        self._queue.clear()
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait()
            self.worker = None
