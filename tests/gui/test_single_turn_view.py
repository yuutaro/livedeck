"""Tests for strengthened Stage 4 metrics and in-memory SingleTurnTestPage GUI."""

from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer

from cheetsheet.cue_card_eval import evaluate_cue_card
from cheetsheet.llm import LLMConfig
from cheetsheet.single_turn_view import SingleTurnTestPage

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_strict_caution_coverage_and_gold_citation_recall_and_concepts():
    # Unrelated caution fails strict caution_coverage
    q_bad = evaluate_cue_card(
        '一言: 案内POPを設置しました\n順1: 無糖飲料の棚に案内を出した\n注意: 笑顔で元気に答える',
        intents=['experience'],
        expected_cautions=['売上への効果は未計測のため断定しない'],
        gold_record_ids=['exp-pop'],
        cited_record_ids=[],
    )
    assert q_bad.caution_required is True
    assert q_bad.caution_covered is False
    assert q_bad.gold_citation_recall == 0.0

    # Matching boundary caution & gold citation passes
    q_good = evaluate_cue_card(
        '一言: 案内POPを設置しました\n順1: 無糖飲料の棚に案内を出した\n注意: 売上は未計測なので断定しない',
        intents=['experience'],
        expected_cautions=['売上への効果は未計測のため断定しない'],
        gold_record_ids=['exp-pop'],
        cited_record_ids=['exp-pop'],
    )
    assert q_good.caution_covered is True
    assert q_good.gold_citation_recall == 1.0

    # knowledge_card shape_match & concept_recall
    q_know = evaluate_cue_card(
        '結論: URL入力から描画までの流れ\n'
        '流れ: DNS解決(IP取得) -> TCP接続 -> HTTP通信 -> レンダリング',
        intents=['knowledge'],
        expected_shape='flow',
        expected_concepts=['DNS|名前解決', 'TCP', 'HTTP|HTTPS', '描画|レンダリング'],
        format_id='knowledge_card',
    )
    assert q_know.shape_match is True
    assert q_know.concept_recall == 1.0

    # choice_cards missing aim fails structure_ok
    q_choice_no_aim = evaluate_cue_card(
        '候補1: チームの雰囲気を教えてください',
        intents=['reverse_question'],
        format_id='choice_cards',
    )
    assert q_choice_no_aim.structure_ok is False


def test_single_turn_test_page_loads_samples_and_writes_single_snapshot(tmp_path, qt_app):
    import json

    snap = tmp_path / 'single-turn-latest.json'
    page = SingleTurnTestPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock-model'),
        repo_root=REPO_ROOT,
        snapshot_path=snap,
    )
    assert len(page.samples) == 12
    # Select 0ms opening sample and run (writes single overwritten snapshot JSON)
    opening_idx = next(i for i, s in enumerate(page.samples) if s.id == 'fp-opening')
    page.sample_list.setCurrentRow(opening_idx)
    page.run_custom()
    if page.job is not None:
        loop = QEventLoop()
        page.job.finished.connect(loop.quit)
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
    qt_app.processEvents()
    assert page.job is None
    assert 'fp-opening' in page._results
    assert '定型フレーズ' in page.answer_view.rich_view.toHtml()
    assert snap.is_file()
    doc = json.loads(snap.read_text(encoding='utf-8'))
    assert doc['generated_by'] == 'src/cheetsheet/single_turn_view.py'
    assert '単発テスト' in doc['description']
    assert doc['model'] == 'mock-model'
    assert len(doc['cases']) == 1
    case = doc['cases'][0]
    assert case['id'] == 'fp-opening'
    assert case['question'] and case['answer'] == 'よろしくお願いいたします。'
    assert 'system_prompt' in case and 'warnings' in case and 'quality' in case

    page.clear_results()
    assert page._results == {}

    page.close()
    page.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_single_turn_intent_test_page_runs_offline_and_writes_snapshot(tmp_path, qt_app):
    import json
    from cheetsheet.single_turn_intent_view import SingleTurnIntentTestPage

    snap = tmp_path / 'single-turn-intent-latest.json'
    page = SingleTurnIntentTestPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock-model'),
        lambda: 'heuristic_offline',
        repo_root=REPO_ROOT,
        snapshot_path=snap,
    )
    assert len(page.samples) == 26
    # Run 'si01' ("まずは1分程度で自己紹介をお願いできますでしょうか。") with heuristic_offline
    si_idx = next(i for i, s in enumerate(page.samples) if s.id == 'si01')
    page.sample_list.setCurrentRow(si_idx)
    page.run_custom()
    if page.worker is not None:
        loop = QEventLoop()
        page.worker.finished.connect(loop.quit)
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
    qt_app.processEvents()
    assert page.worker is None
    assert 'si01' in page._results
    assert page._results['si01'].exact_match is True
    assert snap.is_file()
    doc = json.loads(snap.read_text(encoding='utf-8'))
    assert doc['generated_by'] == 'src/cheetsheet/single_turn_intent_view.py'
    assert doc['analyzer'] == 'heuristic_offline'
    assert doc['summary']['exact_match_rate'] == 1.0
    assert doc['cases'][0]['predicted_intents'] == ['self_intro']

    page.close()
    page.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
