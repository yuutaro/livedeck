"""Unit tests for rule-based glossary extraction, cautions payload, and hybrid routing."""

import json
from pathlib import Path

from cheetsheet.core import AnswerRequest, Cutoff, InterviewSettings, Source
from cheetsheet.glossary import (
    build_stt_initial_prompt,
    extract_glossary_candidates,
    format_glossary_hints,
)
from cheetsheet.llm import _payload
from cheetsheet.stt_eval import load_workspace_glossary, load_workspace_initial_prompt
from cheetsheet.taxonomy import DEFAULT_TAG_REGISTRY
from cheetsheet.workspace import Workspace


def test_extract_glossary_candidates_deterministic_and_clean():
    texts = [
        '水野 遥（みずの はるか）は新浜国立大学の学生。',
        '新浜飲料株式会社の主力商品『澄み茶（すみちゃ）』と『浜むぎ茶』、PBやPOP、クロスMDを扱う。',
        '競合は峰川ビバレッジ。若緒市のマルダイ若緒駅前店でアルバイト。',
    ]
    entries = extract_glossary_candidates(texts)
    terms = [e['term'] for e in entries]
    by_term = {e['term']: e for e in entries}

    assert '新浜飲料株式会社' in terms
    assert '峰川ビバレッジ' in terms
    assert '水野遥' in terms
    assert by_term['水野遥']['reading'] == 'みずのはるか'
    assert '澄み茶' in terms
    assert by_term['澄み茶']['reading'] == 'すみちゃ'
    assert '浜むぎ茶' in terms
    assert 'PB' in terms and 'POP' in terms and 'クロスMD' in terms
    # Ensure middle-dot composite noise is excluded
    assert not any('・' in t for t in terms)

    prompt = build_stt_initial_prompt(entries, max_chars=80)
    assert prompt and len(prompt) <= 80
    assert '新浜飲料株式会社' in prompt or '峰川ビバレッジ' in prompt

    hints = format_glossary_hints(entries)
    assert any('水野遥（みずのはるか）' == h for h in hints)


def test_niihama_workspace_hybrid_routing_and_full_catalog():
    ws = Workspace(Path('examples/workspaces/niihama-beverage'))
    config = ws.config()
    records = ws.records()
    index = ws.validate(records, config=config)

    # Catalog must cover all 35 records without dropping later documents
    catalog = index.catalog()
    assert len(catalog) == 35
    assert any('新浜飲料・営業販促職への志望動機' in c for c in catalog)
    assert any('競合他社' in c for c in catalog)

    # Glossary & STT initial_prompt
    assert len(records.glossary) >= 20
    prompt = index.stt_initial_prompt()
    assert '新浜飲料' in prompt
    assert '澄み茶' in prompt
    assert len(prompt) <= 220

    # Hybrid motivation route: small fixed backbone + targeted searchable hits
    mot_spec = DEFAULT_TAG_REGISTRY.get('motivation')
    cutoff = Cutoff(1, (), '競合の峰川ビバレッジと比べて新浜飲料のどこに魅力を感じますか？')
    fixed, ranked = index.route_sources(cutoff, mot_spec.fixed, mot_spec.searchable, config.target_id)
    assert len(fixed) <= 4
    assert sum(len(s.text) for s in fixed) < 1200
    assert any('競合他社' in s.title for s in ranked)

    # Logistics route searches constraints, profile, and job records with relative-score cutoff
    log_spec = DEFAULT_TAG_REGISTRY.get('logistics')
    log_cutoff = Cutoff(2, (), '地方配属になった場合の社宅制度や転勤についてはどう考えていますか？')
    log_fixed, log_ranked = index.route_sources(log_cutoff, log_spec.fixed, log_spec.searchable, config.target_id)
    assert len(log_fixed) == 0
    assert any('社宅制度' in s.title for s in log_ranked)
    assert any('転勤' in s.title or '地方' in s.title for s in log_ranked)
    assert not any('他社選考' in s.title for s in log_ranked)

    # Other-company logistics question drops low-scoring relocation/license noise via relative cutoff
    other_cutoff = Cutoff(3, (), '今、他にどんな業界や企業を受けられていますか？他社と比べて見ている軸は？')
    _, other_ranked = index.route_sources(other_cutoff, log_spec.fixed, log_spec.searchable, config.target_id)
    assert any('他社選考' in s.title for s in other_ranked)
    assert not any('転勤' in s.title for s in other_ranked)

    # Choice cards parser tolerates missing "候補1:" prefix and strips leaked char-count metadata
    from cheetsheet.responders.choice_cards import parse_choice_cards
    parsed_choices = parse_choice_cards(
        'PB商品が強い地域スーパーで価格以外の提案ポイントを教えてください。 | 提案の具体性（22文字）\n'
        'ペーパードライバー向けの研修体制を具体的に教えてください。 | 研修への期待 (18字)\n'
    )
    assert parsed_choices is not None
    assert len(parsed_choices['choices']) == 2
    assert parsed_choices['choices'][0]['aim'] == '提案の具体性'
    assert parsed_choices['choices'][1]['aim'] == '研修への期待'

    # STT eval glossary loader prioritizes records/index.json glossary
    stt_terms = load_workspace_glossary(ws.root)
    assert '新浜飲料' in stt_terms
    assert '澄み茶' in stt_terms
    assert '差し支えなければ' not in stt_terms
    assert '新浜飲料' in load_workspace_initial_prompt(ws.root)


def test_llm_payload_includes_title_and_cautions():
    src_with = Source(
        'S1', 'exp.md', 1, 3, '案内POPを設置した。',
        title='無糖飲料の案内POP提案',
        cautions=('売上への影響は未測定', '棚割り変更ではない'),
    )
    src_plain = Source('S2', 'other.md', 1, 2, '一般情報。')
    req = AnswerRequest(Cutoff(1, (), 'POPの効果は？'), InterviewSettings(), (src_with, src_plain))
    body = json.loads(_payload(req))
    ev = body['evidence']
    assert ev[0]['title'] == '無糖飲料の案内POP提案'
    assert ev[0]['cautions'] == ['売上への影響は未測定', '棚割り変更ではない']
    assert 'cautions' not in ev[1]


def test_standalone_glossary_json_and_manual_reverse_question_record(tmp_path):
    from cheetsheet.stt_client import LocalSTT
    from cheetsheet.workspace import GlossaryEntry, Record, Records, WorkspaceConfig

    ws = Workspace.create(tmp_path / 'ws', WorkspaceConfig(name='テストWS', target_id='acme'))
    ws.save_glossary([
        GlossaryEntry(term='アクメ株式会社', reading='あくめかぶしきがいしゃ', category='company'),
        GlossaryEntry(term='澄み茶', reading='すみちゃ', category='product'),
    ])
    assert ws.glossary_path.is_file()
    assert [e.term for e in ws.glossary()] == ['アクメ株式会社', '澄み茶']
    assert 'アクメ株式会社' in ws.stt_initial_prompt()
    assert 'アクメ株式会社' in load_workspace_glossary(ws.root)
    assert 'アクメ株式会社' in load_workspace_initial_prompt(ws.root)

    # Independent manually added reverse_question record (no original document link)
    manual = Record(
        id='rv-stock-1',
        kind='reverse_question',
        title='逆質問ストック（オンボーディング）',
        summary='配属後3か月の育成体制を確認する候補',
        mode='fixed',
        text='配属後3か月で新人に最初に期待される成果やOJTの進め方を教えてください。',
    )
    ws.save_records(Records(records=[manual]))
    index = ws.load_index()
    assert any('アクメ株式会社（あくめかぶしきがいしゃ）' == h for h in index.glossary_hints())

    rv_spec = DEFAULT_TAG_REGISTRY.get('reverse_question')
    assert rv_spec.include_full_history is True
    assert 'reverse_question' in rv_spec.fixed
    fixed, _ = index.route_sources(Cutoff(1, (), '何か質問はありますか？'), rv_spec.fixed, rv_spec.searchable, 'acme')
    assert [s.document_id for s in fixed] == ['rv-stock-1']

    stt = LocalSTT(tmp_path)
    stt.set_initial_prompt(ws.stt_initial_prompt())
    assert '--initial-prompt' in stt.command
    assert 'アクメ株式会社' in stt.command[stt.command.index('--initial-prompt') + 1]


def test_reverse_question_receives_cross_topic_history():
    from cheetsheet.core import Speaker, Utterance
    from cheetsheet.dialogue import AnalyzedPart, DialogueState, TurnAction, TurnAnalysis

    state = DialogueState()
    state.record('t1', Utterance(Speaker.INTERVIEWER, 1, 2, '弊社の営業は1日4〜5店舗を巡回します。志望動機を教えてください。'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='志望動機',
        resolved_question='志望動機を教えてください。',
        parts=(AnalyzedPart('motivation', '志望動機を教えてください。'),),
        utterance_ids=state.pending_interviewer_ids,
    ))
    state.record('t2', Utterance(Speaker.USER, 3, 4, '店頭の工夫に魅力を感じました。'))
    state.record('t3', Utterance(Speaker.INTERVIEWER, 5, 6, '最後に何か聞いておきたいことはありますか？'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='逆質問',
        resolved_question='最後に何か聞いておきたいことはありますか？',
        parts=(AnalyzedPart('reverse_question', '最後に何か聞いておきたいことはありますか？'),),
        utterance_ids=state.pending_interviewer_ids,
    ))

    scoped = state.cutoff_for_active_topic(include_full_history=False)
    full = state.cutoff_for_active_topic(include_full_history=True)
    assert scoped is not None and len(scoped.history) == 1
    assert full is not None and len(full.history) == 3
    assert any('1日4〜5店舗' in u.text for u in full.history)
