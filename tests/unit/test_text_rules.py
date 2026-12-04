"""Unit tests for centralized LanguageTextProfile registry and deterministic text rules."""

from __future__ import annotations

import re

from livedeck.text_rules import (
    EN_TEXT_PROFILE,
    JA_TEXT_PROFILE,
    LanguageTextProfile,
    contains_sentence_boundary,
    detect_text_language,
    get_text_profile,
    has_question_cue,
    has_sentence_end,
    is_backchannel,
    is_incomplete_clause,
    join_fragments,
    list_text_profiles,
    register_text_profile,
    split_sentences,
    strip_lead_fillers,
    truncate_spoken_point,
)


def test_profile_detection_and_registry_extensibility():
    assert 'ja' in list_text_profiles()
    assert 'en' in list_text_profiles()
    assert detect_text_language('新居浜飲料を志望します。') == 'ja'
    assert detect_text_language('I worked at a supermarket.') == 'en'
    assert get_text_profile(text='本日はよろしくお願いします。') is JA_TEXT_PROFILE
    assert get_text_profile(text='Nice to meet you.') is EN_TEXT_PROFILE
    assert get_text_profile('ja') is JA_TEXT_PROFILE
    assert get_text_profile('en') is EN_TEXT_PROFILE
    # Unknown language falls back cleanly to English profile.
    assert get_text_profile('fr') is EN_TEXT_PROFILE

    # Custom profile registration works without touching downstream modules.
    custom = LanguageTextProfile(
        lang='de_test',
        backchannel_re=re.compile(r'^(?:ja|genau)[.!?\s]*$', re.IGNORECASE),
        lead_filler_re=re.compile(r'^(?:also)[,\s]+', re.IGNORECASE),
        sentence_end_re=re.compile(r'[.!?]\s*$'),
        sentence_split_re=EN_TEXT_PROFILE.sentence_split_re,
        sentence_split_keep_re=EN_TEXT_PROFILE.sentence_split_keep_re,
        question_end_re=re.compile(r'\?$'),
    )
    register_text_profile(custom)
    try:
        assert is_backchannel('Genau.', lang='de_test') is True
        assert is_backchannel('Genau.') is True
    finally:
        from livedeck.text_rules import _PROFILES
        _PROFILES.pop('de_test', None)


def test_backchannel_and_sentence_rules_across_ja_and_en():
    assert is_backchannel('あ、なるほどですね。') is True
    assert is_backchannel('Ah, I see.') is True
    assert is_backchannel('Right, makes sense.') is True
    assert is_backchannel('By the way, you commute from Wakao City, don\'t you?') is False

    assert has_sentence_end('志望動機を教えてください。') is True
    assert has_sentence_end('That makes total sense.') is True
    assert has_sentence_end('It dropped to 1.5') is False
    assert contains_sentence_boundary('First sentence. Second sentence') is True
    assert contains_sentence_boundary('Value is 1.5 today') is False

    assert split_sentences('I worked 1.5 years. I made POP signs.') == [
        'I worked 1.5 years',
        'I made POP signs',
    ]
    assert split_sentences('You noticed congestion. What did you do?', keep_punctuation=True) == [
        'You noticed congestion.',
        'What did you do?',
    ]


def test_question_cue_fillers_truncation_and_join_fragments():
    assert has_question_cue('志望動機を教えていただけますか？') is True
    assert has_question_cue('Could you tell me about your internship.') is True
    assert has_question_cue('Thank you for sharing that.') is False

    assert is_incomplete_clause('アルバイトの経験なんですけど。') is True
    assert is_incomplete_clause('Could you tell me more about') is True
    assert is_incomplete_clause('I worked at a supermarket.') is False

    assert strip_lead_fillers('えーと、実はスーパーで働いていました。') == '実はスーパーで働いていました。'
    assert strip_lead_fillers('Sure, honestly, I worked at a supermarket.') == 'I worked at a supermarket.'

    en_long = 'Researched student choices of PET bottled beverages at our campus co-op store during junior year fall semester'
    en_trunc = truncate_spoken_point(en_long, source='llm')
    assert len(en_trunc) <= 96
    assert en_trunc.endswith('semester') is False
    assert 'PET bottled beverages' in en_trunc

    ja_long = '大学のゼミで生協購買におけるペットボトル飲料の選択要因についてアンケート調査を実施した'
    assert len(truncate_spoken_point(ja_long, source='llm')) == 36
    assert truncate_spoken_point(ja_long, source='local').endswith('…')

    assert join_fragments('アルバイトなんですけど。', '品出しを担当しました。', strip_incomplete_period=True) == 'アルバイトなんですけど、品出しを担当しました。'
    assert join_fragments('Could you tell me about', 'your part-time job?') == 'Could you tell me about your part-time job?'
    assert join_fragments('Sumicha', 'について') == 'Sumichaについて'
