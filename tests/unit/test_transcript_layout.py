from bunkai import Bunkai

from livedeck.transcript_layout import Fragment, display_runs, layout, sentence_offsets


def turn(speaker, start, end, text, final=True):
    return Fragment(speaker, start * 1_000_000, end * 1_000_000, text, final)


def test_short_pause_joins_same_speaker_including_unconfirmed_tail():
    fragments = [turn('i', 0, 500, '研究で苦労したのは、'),
                 turn('i', 800, 1400, 'データ収集です。', False)]
    assert display_runs(fragments) == [(False, fragments)]
    assert not fragments[-1].final


def test_backchannel_keeps_chronology_but_does_not_end_unfinished_turn():
    first = turn('i', 0, 500, '実家に帰って')
    ack = turn('u', 530, 680, 'うんうん。')
    last = turn('i', 800, 1400, '家族と過ごしました。')
    assert list(layout([first, ack, last])) == [(first, False), (ack, False), (last, True)]
    assert display_runs([first, ack, last]) == [(False, [first]), (False, [ack]), (True, [last])]
    question = turn('u', 530, 680, '何を食べましたか？')
    assert list(layout([first, question, last]))[-1] == (last, False)


def test_sentence_breaks_do_not_correct_misrecognized_words():
    text = '前回冷房です。新住区です。'
    (boundary,) = sentence_offsets(text, Bunkai())
    assert (text[:boundary], text[boundary:]) == ('前回冷房です。', '新住区です。')
    assert sentence_offsets('原文', lambda _: ['改稿']) == ()


def test_sentence_offsets_caches_repeated_calls():
    calls = 0

    class FakeSplitter:
        def __call__(self, text):
            nonlocal calls
            calls += 1
            return ['一文目。', '二文目。'] if text == '一文目。二文目。' else [text]

    splitter = FakeSplitter()
    assert sentence_offsets('', splitter) == ()
    assert sentence_offsets('あ', splitter) == ()
    assert calls == 0
    assert sentence_offsets('一文目。二文目。', splitter) == (4,)
    assert sentence_offsets('一文目。二文目。', splitter) == (4,)
    assert calls == 1


def test_english_backchannel_and_period_sentence_boundary():
    first = turn('i', 0, 500, 'When I worked at the store')
    ack = turn('u', 530, 680, 'Ah, I see.')
    last = turn('i', 800, 1400, 'we noticed shoppers getting lost.')
    assert list(layout([first, ack, last])) == [(first, False), (ack, False), (last, True)]

    finished = turn('i', 0, 500, 'That makes total sense.')
    assert list(layout([finished, ack, last]))[-1] == (last, False)
