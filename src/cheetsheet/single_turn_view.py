"""In-memory single-turn playground and tag-by-tag answer evaluator GUI tab (never writes to Git)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import monotonic_ns

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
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

from .answer_view import AnswerViewHost
from .core import Cutoff, Interview, InterviewSettings, Proposal, Speaker, Utterance
from .cue_card_eval import CueCardQuality, evaluate_cue_card
from .generation import Timing, _StaticPlanner
from .intent import IntentPlanner
from .llm import OpenAIAnswerModel
from .responders import DEFAULT_RESPONDER, get_responder
from .search import DocumentIndex
from .session import AnswerGeneration
from .taxonomy import DEFAULT_TAG_REGISTRY, RESPONSE_MODE_LABELS, TagRegistry, default_tag_registry
from .workspace import Workspace

DEFAULT_SINGLE_TURN_CASES_PATH = Path('eval/datasets/single-turn/answer/cases.json')
DEFAULT_SINGLE_TURN_SNAPSHOT_PATH = Path('eval/results/single-turn-latest.json')


@dataclass(frozen=True, slots=True)
class SingleTurnSample:
    id: str
    tag: str
    title: str
    question: str
    expected_shape: str = ''
    expected_concepts: tuple[str, ...] = ()


@dataclass(slots=True)
class SingleTurnRunState:
    sample: SingleTurnSample | None = None
    response_mode: str = ''
    system_prompt: str = ''
    proposal: Proposal | None = None
    timing: Timing | None = None
    quality: CueCardQuality | None = None
    error: str = ''


def load_single_turn_samples(path: Path) -> list[SingleTurnSample]:
    if not path.is_file():
        return []
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    out: list[SingleTurnSample] = []
    for row in doc.get('cases') or ():
        if not isinstance(row, dict):
            continue
        cid = str(row.get('id') or '').strip()
        tag = str(row.get('tag') or '').strip()
        q = str(row.get('question') or '').strip()
        if not cid or not tag or not q:
            continue
        out.append(SingleTurnSample(
            id=cid,
            tag=tag,
            title=str(row.get('title') or q[:28]).strip(),
            question=q,
            expected_shape=str(row.get('expected_shape') or '').strip(),
            expected_concepts=tuple(str(c) for c in (row.get('expected_concepts') or ()) if str(c).strip()),
        ))
    return out


class SingleTurnTestPage(QWidget):
    """In-memory single-turn answer playground and tag-by-tag evaluator."""

    busy_changed = Signal()

    def __init__(self, llm_config_provider, *, repo_root: Path, snapshot_path: Path | None = None, parent=None):
        super().__init__(parent)
        self._llm_config = llm_config_provider
        self.repo_root = repo_root
        self.snapshot_path = snapshot_path if snapshot_path is not None else (repo_root / DEFAULT_SINGLE_TURN_SNAPSHOT_PATH)
        self.workspace: Workspace | None = None
        self._tags: TagRegistry = default_tag_registry()
        self.samples: list[SingleTurnSample] = load_single_turn_samples(repo_root / DEFAULT_SINGLE_TURN_CASES_PATH)
        self._results: dict[str, SingleTurnRunState] = {}
        self._last_model_name: str = ''
        self._queue: list[SingleTurnSample] = []
        self._active_sample: SingleTurnSample | None = None
        self.job: AnswerGeneration | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # Top toolbar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.run_all_btn = QPushButton('サンプル全件実行')
        self.run_all_btn.clicked.connect(self.start_batch)
        self.clear_btn = QPushButton('結果クリア')
        self.clear_btn.clicked.connect(self.clear_results)
        self.summary_label = QLabel(f'最新結果を自動上書き保存: {DEFAULT_SINGLE_TURN_SNAPSHOT_PATH.as_posix()}（Git管理外）')
        self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_label.setStyleSheet('color: #95a2b3; font-size: 12px;')
        top.addWidget(self.run_all_btn)
        top.addWidget(self.clear_btn)
        top.addWidget(self.summary_label, 1)
        root.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        # Left pane: Sample list
        self.sample_list = QListWidget()
        self.sample_list.setStyleSheet(
            'QListWidget { background: #151a21; border: 1px solid #343f50; border-radius: 8px; padding: 4px; outline: 0; }'
            'QListWidget::item { border-radius: 6px; margin: 2px 0; }'
            'QListWidget::item:selected { background: #31316b; }'
            'QListWidget::item:hover:!selected { background: #222a36; }'
        )
        self.sample_list.currentRowChanged.connect(self._on_sample_selected)
        splitter.addWidget(self.sample_list)

        # Right pane: Playground + AnswerViewHost + Metrics
        right = QWidget()
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(8)

        input_card = QFrame()
        input_card.setStyleSheet('QFrame { background: #171c24; border: 1px solid #343f50; border-radius: 8px; }')
        i_layout = QVBoxLayout(input_card)
        i_layout.setContentsMargins(10, 8, 10, 8)
        i_layout.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        tag_lbl = QLabel('タグ')
        tag_lbl.setStyleSheet('color: #9ba8b8; font-weight: bold; border: 0;')
        self.tag_combo = QComboBox()
        self.tag_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tag_combo.setMinimumContentsLength(18)
        self.run_one_btn = QPushButton('単発生成')
        self.run_one_btn.setProperty('primary', True)
        self.run_one_btn.clicked.connect(self.run_custom)
        row1.addWidget(tag_lbl)
        row1.addWidget(self.tag_combo, 1)
        row1.addWidget(self.run_one_btn)
        i_layout.addLayout(row1)

        self.question_edit = QPlainTextEdit()
        self.question_edit.setPlaceholderText('テストしたい面接官の質問を入力するか、左の一覧からサンプルを選択してください…')
        self.question_edit.setMaximumHeight(68)
        self.question_edit.setStyleSheet(
            'QPlainTextEdit { background: #151a21; border: 1px solid #343f50; border-radius: 6px; padding: 6px; color: #f1f3f6; }'
        )
        i_layout.addWidget(self.question_edit)
        r_layout.addWidget(input_card)

        # Answer display
        ans_card = QFrame()
        ans_card.setStyleSheet('QFrame { background: #1d242e; border: 1px solid #343f50; border-radius: 8px; }')
        a_layout = QVBoxLayout(ans_card)
        a_layout.setContentsMargins(8, 8, 8, 8)
        self.answer_view = AnswerViewHost(tags=self._tags)
        a_layout.addWidget(self.answer_view)
        r_layout.addWidget(ans_card, 1)

        # Quantitative metrics box
        metrics_card = QFrame()
        metrics_card.setStyleSheet('QFrame { background: #171c24; border: 1px solid #343f50; border-radius: 8px; }')
        m_layout = QVBoxLayout(metrics_card)
        m_layout.setContentsMargins(10, 8, 10, 8)
        m_layout.setSpacing(4)
        self.metrics_label = QLabel('定量評価スコア：未実行')
        self.metrics_label.setTextFormat(Qt.TextFormat.PlainText)
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setStyleSheet('color: #d8e0eb; font-size: 12px; border: 0;')
        self.warnings_label = QLabel('')
        self.warnings_label.setTextFormat(Qt.TextFormat.PlainText)
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setStyleSheet('color: #fcb700; font-size: 12px; border: 0;')
        self.warnings_label.hide()
        m_layout.addWidget(self.metrics_label)
        m_layout.addWidget(self.warnings_label)
        r_layout.addWidget(metrics_card)

        splitter.addWidget(right)
        splitter.setSizes([340, 800])
        root.addWidget(splitter, 1)

        self._refresh_tag_combo()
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
        self.answer_view.set_tags(self._tags)
        self._refresh_tag_combo()
        self._refresh_sample_list()

    def _refresh_tag_combo(self):
        prev = self.tag_combo.currentData()
        self.tag_combo.blockSignals(True)
        self.tag_combo.clear()
        for spec in self._tags:
            mode_short = RESPONSE_MODE_LABELS.get(spec.response_mode, spec.response_mode).split('（', 1)[0]
            self.tag_combo.addItem(f'{spec.label} ({spec.id}) · {mode_short}', spec.id)
        idx = self.tag_combo.findData(prev) if prev else self.tag_combo.findData('knowledge')
        self.tag_combo.setCurrentIndex(max(0, idx))
        self.tag_combo.blockSignals(False)

    def _sample_row_widget(self, sample: SingleTurnSample) -> QWidget:
        row = QWidget()
        row.setStyleSheet('background: transparent;')
        layout = QVBoxLayout(row)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)

        top = QHBoxLayout()
        top.setSpacing(6)
        label, color = self._tags.style_for(sample.tag)
        dot = QLabel('●')
        dot.setStyleSheet(f'color: {color}; font-size: 11px; background: transparent;')
        dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        title = QLabel(sample.title)
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setStyleSheet('color: #f1f3f6; font-weight: bold; font-size: 12px; background: transparent;')
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        top.addWidget(dot)
        top.addWidget(title, 1)

        state = self._results.get(sample.id)
        if state is not None:
            if state.error:
                st_txt, st_col = '失敗', '#ff627d'
            elif state.quality is not None and state.quality.applicable and state.quality.has_warning:
                st_txt, st_col = '警告', '#fcb700'
            else:
                ms = f'{state.timing.completion_ms}ms' if state.timing is not None else '0ms'
                st_txt, st_col = f'OK {ms}', '#71ddc1'
            badge = QLabel(st_txt)
            badge.setTextFormat(Qt.TextFormat.PlainText)
            badge.setStyleSheet(f'color: {st_col}; font-size: 10px; font-weight: bold; background: transparent;')
            badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            top.addWidget(badge)
        layout.addLayout(top)

        sub = QLabel(f'{label} · {sample.id}')
        sub.setTextFormat(Qt.TextFormat.PlainText)
        sub.setStyleSheet('color: #8f9baa; font-size: 10px; background: transparent;')
        sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(sub)
        return row

    def _refresh_sample_list(self):
        cur_row = self.sample_list.currentRow()
        self.sample_list.blockSignals(True)
        self.sample_list.clear()
        for sample in self.samples:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, sample.id)
            w = self._sample_row_widget(sample)
            item.setSizeHint(QSize(0, w.sizeHint().height() + 4))
            self.sample_list.addItem(item)
            self.sample_list.setItemWidget(item, w)
        if 0 <= cur_row < self.sample_list.count():
            self.sample_list.setCurrentRow(cur_row)
        self.sample_list.blockSignals(False)
        self._refresh_summary()

    def _refresh_summary(self):
        ran = [self._results[s.id] for s in self.samples if s.id in self._results]
        if not ran:
            self.summary_label.setText(f'最新結果を自動上書き保存: {DEFAULT_SINGLE_TURN_SNAPSHOT_PATH.as_posix()}（Git管理外）')
            return
        app_q = [r.quality for r in ran if r.quality is not None and r.quality.applicable]
        struct = mean(int(bool(q.structure_ok)) for q in app_q) if app_q else None
        glance = mean(int(bool(q.glanceable_ok)) for q in app_q) if app_q else None
        shapes = [q.shape_match for q in app_q if q.shape_match is not None]
        concepts = [q.concept_recall for q in app_q if q.concept_recall is not None]
        parts = [f'実行 {len(ran)}/{len(self.samples)}件']
        if struct is not None:
            parts.append(f'構造 {struct:.0%}')
        if glance is not None:
            parts.append(f'一瞥 {glance:.0%}')
        if shapes:
            parts.append(f'図解形状 {mean(int(x) for x in shapes):.0%}')
        if concepts:
            parts.append(f'概念網羅 {mean(concepts):.0%}')
        self.summary_label.setText(' · '.join(parts) + f' → {self.snapshot_path.name}')

    def _on_sample_selected(self, row: int):
        if not 0 <= row < len(self.samples):
            return
        sample = self.samples[row]
        idx = self.tag_combo.findData(sample.tag)
        if idx >= 0:
            self.tag_combo.setCurrentIndex(idx)
        self.question_edit.setPlainText(sample.question)
        state = self._results.get(sample.id)
        if state is not None:
            self._display_state(state)
        else:
            self.answer_view.clear()
            self.metrics_label.setText('定量評価スコア：未実行（「単発生成」または「サンプル全件実行」を押してください）')
            self.warnings_label.hide()

    def clear_results(self):
        if self.job is not None:
            return
        self._results.clear()
        self.answer_view.clear()
        self.metrics_label.setText('定量評価スコア：未実行')
        self.warnings_label.hide()
        self._refresh_sample_list()

    def run_custom(self):
        if self.job is not None:
            return
        tag_id = str(self.tag_combo.currentData() or 'knowledge')
        question = self.question_edit.toPlainText().strip()
        if not question:
            self.metrics_label.setText('質問テキストを入力してください。')
            return
        # Match selected sample if question & tag match, otherwise treat as ad-hoc custom sample
        cur_row = self.sample_list.currentRow()
        if 0 <= cur_row < len(self.samples):
            s = self.samples[cur_row]
            if s.tag == tag_id and s.question.strip() == question:
                self._queue = [s]
                self._run_next()
                return
        self._queue = [SingleTurnSample(id='__custom__', tag=tag_id, title='自由入力', question=question)]
        self._run_next()

    def start_batch(self):
        if self.job is not None or not self.samples:
            return
        self._queue = list(self.samples)
        self._run_next()

    def _build_runtime_inputs(self):
        settings = InterviewSettings()
        search: DocumentIndex = DocumentIndex()
        if self.workspace is not None:
            try:
                cfg = self.workspace.config()
                settings = cfg.settings()
                if self.workspace.record_path.is_file():
                    search = self.workspace.validate(self.workspace.records(), config=cfg)
            except (ValueError, OSError):
                pass
        return settings, search

    def _run_next(self):
        if not self._queue:
            self._set_busy(False)
            self._refresh_sample_list()
            return
        sample = self._queue.pop(0)
        self._active_sample = sample
        self._set_busy(True)

        llm_cfg = self._llm_config()
        self._last_model_name = getattr(llm_cfg, 'model', '') or ''
        settings, search = self._build_runtime_inputs()
        captured_prompts: list[str] = []

        def _model_for_prompt(prompt: str):
            captured_prompts.append(prompt)
            return OpenAIAnswerModel(llm_cfg, prompt=prompt)

        planner = IntentPlanner(
            None,
            _model_for_prompt,
            responder=get_responder(DEFAULT_RESPONDER),
            tags=self._tags,
        )
        utt = Utterance(Speaker.INTERVIEWER, 0, 1, sample.question)
        cutoff = Cutoff(1, (utt,), sample.question)
        routed, intents = planner._route_parts(cutoff, ((sample.tag, sample.question),), settings, search)
        plan = planner.build_plan(routed, intents)
        static_model = _StaticPlanner(plan, planner.responder)

        tag_spec = self._tags.get(sample.tag) if self._tags.has(sample.tag) else None
        self._active_state = SingleTurnRunState(
            sample=sample,
            response_mode=tag_spec.response_mode if tag_spec is not None else '',
            system_prompt='\n\n---\n\n'.join(captured_prompts),
        )
        self.answer_view.clear()
        self.metrics_label.setText(f'生成中：{sample.title} ({sample.tag})…')
        self.warnings_label.hide()

        self.job = AnswerGeneration(Interview(), cutoff, settings, search, static_model, monotonic_ns(), self)
        self.job.update.connect(self._on_update)
        self.job.outcome.connect(self._on_outcome)
        self.job.finished.connect(self._on_finished)
        self.job.start()

    def _on_update(self, proposal: Proposal):
        self._active_state.proposal = proposal
        self.answer_view.set_proposal(proposal)

    def _on_outcome(self, timing: Timing | None, error: str):
        sample = self._active_sample
        state = self._active_state
        state.timing = timing
        state.error = error
        prop = state.proposal
        if sample is not None:
            state.quality = evaluate_cue_card(
                prop.text if prop else '',
                intents=prop.intents if prop else (sample.tag,),
                expected_shape=sample.expected_shape,
                expected_concepts=sample.expected_concepts,
                format_id=prop.format_id if prop else 'cue_card',
                error=error,
            )
            self._results[sample.id] = state
            self._write_snapshot()
        self._display_state(state)

    def _write_snapshot(self):
        """Overwrite a single gitignored JSON snapshot containing prompts, inputs, outputs, and warnings."""
        try:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            ordered_ids = [s.id for s in self.samples if s.id in self._results]
            for extra_id in self._results:
                if extra_id not in ordered_ids:
                    ordered_ids.append(extra_id)

            cases_payload = []
            app_q: list[CueCardQuality] = []
            for cid in ordered_ids:
                st = self._results[cid]
                smp = st.sample
                prop = st.proposal
                q = st.quality
                if q is not None and q.applicable:
                    app_q.append(q)
                cases_payload.append({
                    'id': cid,
                    'title': smp.title if smp else cid,
                    'tag': smp.tag if smp else '',
                    'response_mode': st.response_mode,
                    'format_id': prop.format_id if prop else '',
                    'question': smp.question if smp else '',
                    'expected_shape': smp.expected_shape if smp else '',
                    'expected_concepts': list(smp.expected_concepts) if smp else [],
                    'system_prompt': st.system_prompt,
                    'answer': prop.text if prop else '',
                    'parsed': prop.payload if prop else None,
                    'timing': {
                        'first_sentence_ms': st.timing.first_sentence_ms if st.timing else None,
                        'completion_ms': st.timing.completion_ms if st.timing else None,
                    },
                    'quality': q.model_dump(mode='json') if q is not None else None,
                    'warnings': list(q.warnings) if q is not None else [],
                    'error': st.error,
                })

            shapes = [q.shape_match for q in app_q if q.shape_match is not None]
            concepts = [q.concept_recall for q in app_q if q.concept_recall is not None]
            doc = {
                'version': 1,
                'description': 'GUI「回答案評価 → 単発テスト」の最新実行スナップショット（常に上書き・Git 管理外）。入力・system_prompt・生出力・パース結果・定量スコア・警告を含む。',
                'generated_by': 'src/cheetsheet/single_turn_view.py',
                'updated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'model': self._last_model_name,
                'workspace': self.workspace.root.name if self.workspace is not None else '',
                'summary': {
                    'ran_cases': len(cases_payload),
                    'applicable_cases': len(app_q),
                    'structure_rate': round(mean(int(bool(q.structure_ok)) for q in app_q), 4) if app_q else None,
                    'glanceable_rate': round(mean(int(bool(q.glanceable_ok)) for q in app_q), 4) if app_q else None,
                    'shape_match_rate': round(mean(int(bool(x)) for x in shapes), 4) if shapes else None,
                    'avg_concept_recall': round(mean(concepts), 4) if concepts else None,
                    'warning_count': sum(len(q.warnings) for q in app_q),
                },
                'cases': cases_payload,
            }
            tmp = self.snapshot_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            tmp.replace(self.snapshot_path)
        except OSError:
            pass

    def _on_finished(self):
        job, self.job = self.job, None
        if job is not None:
            job.deleteLater()
        self._refresh_sample_list()
        if self._queue:
            self._run_next()
        else:
            self._set_busy(False)

    def _display_state(self, state: SingleTurnRunState):
        if state.proposal is not None:
            self.answer_view.set_proposal(state.proposal)
        else:
            self.answer_view.clear()
        if state.error:
            self.metrics_label.setText(f'エラー: {state.error}')
            self.warnings_label.hide()
            return
        q = state.quality
        timing_str = ''
        if state.timing is not None:
            first = '—' if state.timing.first_sentence_ms is None else f'{state.timing.first_sentence_ms}ms'
            timing_str = f'初速 {first} / 完了 {state.timing.completion_ms}ms'
        if q is None or not q.applicable:
            self.metrics_label.setText(f'0ms 非LLM応答 · {timing_str}'.strip(' ·'))
            self.warnings_label.hide()
            return
        bits = [
            f'構造 {"OK" if q.structure_ok else "NG"}',
            f'一瞥 {"OK" if q.glanceable_ok else "NG"} ({q.total_chars}字)',
            f'ID清潔 {"OK" if q.citation_clean else "NG"}',
        ]
        if q.shape_match is not None:
            bits.append(f'図解形状 {"OK" if q.shape_match else "NG"}')
        if q.concept_recall is not None:
            bits.append(f'概念網羅 {q.concept_recall:.0%}')
        if timing_str:
            bits.append(timing_str)
        self.metrics_label.setText(' · '.join(bits))
        if q.warnings:
            self.warnings_label.setText('警告: ' + ' / '.join(q.warnings))
            self.warnings_label.show()
        else:
            self.warnings_label.hide()

    def _set_busy(self, busy: bool):
        self.run_one_btn.setEnabled(not busy)
        self.run_all_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(not busy)
        self.tag_combo.setEnabled(not busy)
        self.busy_changed.emit()

    def stop_worker(self):
        self._queue.clear()
        if self.job is not None:
            self.job.cancel()
            self.job.wait()
            self.job = None
