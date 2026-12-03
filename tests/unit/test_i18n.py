"""Unit tests for YAML-backed i18n, language-specific prompts, cue seeds, and STT language plumbing."""

from __future__ import annotations

from pathlib import Path
import string

import pytest

from cheetsheet.dialogue import is_backchannel
from cheetsheet.fixed_cues import seed_default_cues
from cheetsheet.i18n import (
    LOCALES_DIR,
    detect_system_language,
    get_language,
    list_available_languages,
    load_catalog,
    load_cue_seed,
    load_prompt,
    resolve_language,
    set_language,
    tr,
)
from cheetsheet.responders.choice_cards import parse_choice_cards
from cheetsheet.responders.cue_card import parse_cue_card
from cheetsheet.responders.knowledge_card import parse_knowledge_card
from cheetsheet.responders.strategy_card import parse_strategy_card
from cheetsheet.stt import get_asr_spec
from cheetsheet.stt_client import LocalSTT
from cheetsheet.taxonomy import DEFAULT_TAG_REGISTRY, IntentTagSpec, localized_tag_label

_FORMATTER = string.Formatter()

REQUIRED_PROMPTS = (
    'answer_default_v1',
    'spoken_points_v1',
    'preparation_v1',
    'product_fidelity_v1',
    'refiner_v1',
    'analyzer_v1',
    'responder_strategy_card',
    'responder_cue_card',
    'responder_knowledge_card',
    'responder_choice_cards',
)


def _placeholders(template: str) -> set[str]:
    return {fname for _, fname, _, _ in _FORMATTER.parse(template) if fname is not None}


def test_yaml_catalogs_have_matching_keys_and_placeholders():
    langs = list_available_languages()
    assert 'en' in langs and 'ja' in langs

    en = load_catalog('en')
    ja = load_catalog('ja')
    assert en and ja
    assert set(en.keys()) == set(ja.keys())

    for key in en:
        assert _placeholders(en[key]) == _placeholders(ja[key]), f'Placeholder mismatch for {key}'


def test_system_language_detection_and_resolution(monkeypatch):
    for var in ('LDC_UI_LANGUAGE', 'LC_ALL', 'LC_MESSAGES', 'LANG'):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv('LANG', 'ja_JP.UTF-8')
    assert detect_system_language() == 'ja'
    assert resolve_language('auto') == 'ja'

    monkeypatch.setenv('LANG', 'en_US.UTF-8')
    assert detect_system_language() == 'en'
    assert resolve_language('auto') == 'en'

    # Unknown system locale falls back to English
    monkeypatch.setenv('LANG', 'fr_FR.UTF-8')
    assert detect_system_language() == 'en'

    # Explicit setting overrides OS locale
    assert resolve_language('ja') == 'ja'
    assert resolve_language('en') == 'en'
    assert resolve_language('ko') == 'ko'


def test_tr_fallback_and_formatting():
    prev = get_language()
    try:
        set_language('en')
        assert tr('settings.ui_language_label') == 'Display Language'
        assert tr('cues.generic.description', label='Custom') == "Fixed script displayed immediately (No LLM) when the 'Custom' tag is detected."
        assert tr('nonexistent.key') == 'nonexistent.key'
        # Missing format kwarg does not crash
        assert '{label}' in tr('cues.generic.description')

        set_language('ja')
        assert tr('settings.ui_language_label') == '表示言語'
    finally:
        set_language(prev)


def test_prompt_directories_match_between_en_and_ja():
    en_files = {p.name for p in (LOCALES_DIR / 'en' / 'prompts').glob('*.md')}
    ja_files = {p.name for p in (LOCALES_DIR / 'ja' / 'prompts').glob('*.md')}
    assert en_files == ja_files
    assert {f'{name}.md' for name in REQUIRED_PROMPTS} <= en_files


@pytest.mark.parametrize('name', REQUIRED_PROMPTS)
def test_prompts_exist_for_ja_and_en_and_fallback_for_other_languages(name):
    assert (LOCALES_DIR / 'ja' / 'prompts' / f'{name}.md').is_file()
    assert (LOCALES_DIR / 'en' / 'prompts' / f'{name}.md').is_file()

    ja_p = load_prompt(name, lang='ja')
    en_p = load_prompt(name, lang='en')
    assert ja_p and en_p
    assert 'IMPORTANT: Write all natural-language text values' not in ja_p
    assert 'IMPORTANT: Write all natural-language text values' not in en_p

    # Third language falls back to English prompt + explicit output-language instruction
    ko_p = load_prompt(name, lang='ko')
    assert ko_p.startswith(en_p)
    assert 'Korean' in ko_p and 'ISO language code: ko' in ko_p


def test_cue_seeds_respect_language(tmp_path):
    assert 'Opening' in (load_cue_seed('opening', lang='en') or '')
    assert 'オープニング' in (load_cue_seed('opening', lang='ja') or '')

    ws_en = tmp_path / 'ws_en'
    seed_default_cues(ws_en, lang='en')
    assert '# Opening' in (ws_en / 'cues' / 'opening.md').read_text(encoding='utf-8')
    assert '# Closing' in (ws_en / 'cues' / 'closing.md').read_text(encoding='utf-8')

    ws_ja = tmp_path / 'ws_ja'
    seed_default_cues(ws_ja, lang='ja')
    assert '# オープニング' in (ws_ja / 'cues' / 'opening.md').read_text(encoding='utf-8')


def test_responders_parse_english_card_outputs():
    sc = parse_strategy_card(
        'Strategy: Highlight ownership -> measurable reliability gain\n'
        'Point 1: Migrated queue to Redis Streams [[S1]]\n'
        'Point 2: Cut p99 latency by 40%\n'
        'Caution: Do not claim sole ownership of infra\n'
    )
    assert sc is not None
    assert 'Highlight ownership' in sc['strategy']
    assert len(sc['points']) == 2
    assert 'sole ownership' in sc['caution']

    cc = parse_cue_card(
        'Hook: Yes, I led the migration with two backend engineers.\n'
        'Step 1: Identified lock contention in worker pool\n'
        'Caution: Keep latency figure approximate\n'
    )
    assert cc is not None
    assert cc['hook'].startswith('Yes, I led')
    assert len(cc['steps']) == 1
    assert 'latency' in cc['caution']

    kc = parse_knowledge_card(
        'Conclusion: Raft guarantees consensus via leader election and log replication.\n'
        'Flow: Election (quorum) -> AppendEntries (log) -> Commit (majority)\n'
        'Caution: Split-brain prevented by odd node count\n'
    )
    assert kc is not None
    assert 'Raft' in kc['conclusion']
    assert len(kc['flow']) == 3
    assert 'Split-brain' in kc['caution']

    ch = parse_choice_cards(
        'Option 1: What does success look like in the first 90 days? | Clarify expectations\n'
        'Option 2: How does the team handle on-call handoffs? | Understand engineering culture\n'
    )
    assert ch is not None
    assert len(ch['choices']) == 2
    assert '90 days' in ch['choices'][0]['question']


def test_stt_language_option_and_english_backchannels(qt_app, tmp_path):
    assert get_asr_spec('kotoba').supported_languages == ('ja',)
    assert get_asr_spec('qwen3_asr').supported_languages == ()

    stt = LocalSTT(tmp_path)
    assert '--language' in stt.command
    assert stt.set_stt_options(backend='qwen3_asr', segmenter='auto', language='en') is True
    idx = stt.command.index('--language')
    assert stt.command[idx + 1] == 'en'

    assert is_backchannel('Uh-huh.') is True
    assert is_backchannel('Got it!') is True
    assert is_backchannel('Can you tell me about your internship?') is False


def test_localized_tag_label_preserves_custom_labels():
    exp = DEFAULT_TAG_REGISTRY.get('experience')
    assert exp is not None
    assert localized_tag_label(exp, lang='en') == 'Experience'
    assert localized_tag_label(exp, lang='ja') == '経験・実績・研究'

    custom = IntentTagSpec(id='experience', label='My Custom Label', description=exp.description)
    assert localized_tag_label(custom, lang='en') == 'My Custom Label'
