from cheetsheet.core import Cutoff, Source, Speaker, Utterance
from cheetsheet.search import DocumentIndex


def _u(idx: int, speaker: Speaker, text: str) -> Utterance:
    return Utterance(speaker, idx, idx + 1, text)


def test_topic_shift_is_not_drowned_by_verbose_prior_turn():
    sources = [
        Source(
            'S1', 'parttime.md', 1, 10,
            'スーパーのアルバイトで夕方の特売エンド補充の引き継ぎを忘れた。ベテランのパートさんから注意され、メモ帳に手順を書いて確認する習慣を作った。',
            document_id='rec-parttime', kind='experience', title='パート担当者からの注意とメモ習慣',
            summary='引き継ぎ忘れを注意された後、メモ帳で手順を共有する仕組みを作った。',
        ),
        Source(
            'S2', 'seminar.md', 1, 10,
            'ゼミでは生協購買の出口で学生を対象に飲料選択アンケートを実施した。設問設計を見直し、価格だけでなく棚位置や表示の分かりやすさも尋ねた。',
            document_id='rec-seminar-design', kind='research', title='生協購買での飲料選択アンケート設計',
            summary='生協購買の飲料選択調査で設問設計を見直した。',
        ),
        Source(
            'S3', 'seminar.md', 11, 20,
            '生協購買出口で118件を集計した結果、価格に加えて棚位置と表示の分かりやすさが上位だった。回答者の偏りや自己申告の限界も整理して報告した。',
            document_id='rec-seminar-result', kind='research', title='118件の集計結果と調査の限界',
            summary='生協購買での飲料選択調査の集計結果と限界をまとめた。',
        ),
    ]
    index = DocumentIndex(sources)
    verbose_prev = (
        '働き始めて2ヶ月目の冬に、17時で帰られるベテランのパートさんから夕方の私に引き継ぐときに、'
        '特売エンドの補充指示を口頭で受けたのにメモを取らず、別の品出しを優先してしまって補充が抜けました。'
        '翌日にパートさんから注意を受けてハッとし、それ以降はポケットサイズのメモ帳に時刻と売場と数量を書き出し、'
        '夕方シフトの引き継ぎ確認を徹底するようにしました。'
    )
    question = (
        'なるほど、ちゃんとメモ帳で仕組みにして関係も立て直されたんですね。'
        'あとゼミのお話も少しお聞きしたいんですけど、生協購買でのペットボトル飲料の選択調査って、'
        'どういう調べ方をして、どんな発見があったんですか？'
    )
    history = (
        _u(1, Speaker.USER, verbose_prev),
        _u(2, Speaker.INTERVIEWER, question),
    )
    ranked = index.search(Cutoff(3, history, question), limit=2)
    assert [s.document_id for s in ranked] == ['rec-seminar-design', 'rec-seminar-result']


def test_short_elliptical_followup_still_uses_recent_history():
    sources = [
        Source(
            'S1', 'festival.md', 1, 5,
            '学園祭の受付班で待機列が混雑したため、パンフレット配布列と質問対応列を分けた。',
            document_id='rec-festival', kind='experience', title='学園祭受付の待機列分離',
        ),
        Source(
            'S2', 'parttime.md', 1, 5,
            'スーパーの品出しアルバイトで無糖飲料の案内POPを社員に提案して設置した。',
            document_id='rec-pop', kind='experience', title='無糖飲料の案内POP提案',
        ),
    ]
    index = DocumentIndex(sources)
    question = 'そのときどんな工夫をしましたか？'
    history = (
        _u(1, Speaker.USER, '学園祭の受付班で混雑対応をしました。'),
        _u(2, Speaker.INTERVIEWER, question),
    )
    ranked = index.search(Cutoff(3, history, question), limit=2)
    assert ranked[0].document_id == 'rec-festival'


def test_long_katakana_word_does_not_overwhelm_multi_term_match():
    sources = [
        Source(
            'S1', 'other.md', 1, 5,
            '高校の文化祭でペットボトルを大量に冷やして販売した。',
            document_id='rec-other', kind='experience', title='高校文化祭の模擬店',
        ),
        Source(
            'S2', 'seminar.md', 1, 5,
            '生協購買での飲料選択調査をゼミで行い、集計結果と傾向をまとめた。',
            document_id='rec-seminar', kind='research', title='生協購買の飲料選択調査',
        ),
    ]
    index = DocumentIndex(sources)
    question = 'ゼミの生協購買でのペットボトル飲料の選択調査について教えてください。'
    ranked = index.search(Cutoff(1, (_u(0, Speaker.INTERVIEWER, question),), question), limit=2)
    assert ranked[0].document_id == 'rec-seminar'
