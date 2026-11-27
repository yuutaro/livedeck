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

    # Logistics route now searches job records (e.g., 社宅制度) in addition to fixed constraints
    log_spec = DEFAULT_TAG_REGISTRY.get('logistics')
    log_cutoff = Cutoff(2, (), '地方配属になった場合の社宅制度はご存じですか？')
    log_fixed, log_ranked = index.route_sources(log_cutoff, log_spec.fixed, log_spec.searchable, config.target_id)
    assert len(log_fixed) == 3
    assert any('社宅制度' in s.title for s in log_ranked)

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
    ev = body['参照資料']
    assert ev[0]['見出し'] == '無糖飲料の案内POP提案'
    assert ev[0]['注意・事実境界'] == ['売上への影響は未測定', '棚割り変更ではない']
    assert '注意・事実境界' not in ev[1]
