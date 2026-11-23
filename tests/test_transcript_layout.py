from bunkai import Bunkai

from cheetsheet.transcript_layout import Fragment, display_runs, layout, sentence_offsets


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
