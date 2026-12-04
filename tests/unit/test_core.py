import asyncio

from livedeck.core import AnswerDelta, Interview, InterviewSettings, Speaker, Utterance
from livedeck.search import DocumentIndex


def i(start, end, text):
    return Utterance(Speaker.INTERVIEWER, start, end, text)


def u(start, end, text):
    return Utterance(Speaker.USER, start, end, text)


def test_cutoff_uses_audio_order_and_excludes_late_speech():
    interview = Interview()
    for turn in [u(30, 45, "重なった発言"), i(25, 30, "何ですか？"),
                 i(15, 25, "研究で苦労した点は"), u(0, 10, "研究をしました")]:
        interview.record(turn)
    cutoff = interview.snapshot(30)
    assert cutoff.question == "研究で苦労した点は\n何ですか？"
    assert [turn.start_ns for turn in cutoff.history] == [0, 15, 25]
    interview.record(i(50, 55, "次の質問"))
    interview.record(u(1, 2, "後から受け取った確定結果"))
    assert [turn.start_ns for turn in cutoff.history] == [0, 15, 25]
    next_cutoff = interview.snapshot(55, after_ns=30)
    assert next_cutoff.history[-2].text == "重なった発言"
    assert next_cutoff.question == "次の質問"


def test_no_question_at_cutoff():
    interview = Interview()
    interview.record(u(0, 10, "もしもし"))
    interview.record(i(10, 20, "質問"))
    assert interview.snapshot(10) is None
    assert interview.snapshot(25, after_ns=20) is None


def test_proposal_is_not_history_and_does_not_remove_previous_evidence(tmp_path):
    (tmp_path / "a.md").write_text("# 実績\nプロジェクトAで研究用のUIを作るのに苦労しました。\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("プロジェクトBでは新メンバーの教育を担当し、演習と手順書を用意しました。\n", encoding="utf-8")
    index = DocumentIndex.load([tmp_path])
    interview = Interview()
    settings = InterviewSettings(situation="技術面接", answer_policy="短い日本語")
    requests = []
    searches = []

    class Search:
        def search(self, cutoff):
            searches.append(cutoff)
            return index.search(cutoff)

    class Model:
        async def stream(self, request):
            requests.append(request)
            yield AnswerDelta("難しかったのは" if len(requests) == 1 else "演習を")
            yield AnswerDelta("UIの実装です。" if len(requests) == 1 else "用意しました。")
            key = request.evidence[0].id
            yield AnswerDelta(citation_ids=(key, "unknown", key))

    async def run(cutoff):
        return [proposal async for proposal in interview.propose(cutoff, settings, Search(), Model())]

    interview.record(i(0, 10, "研究で苦労した点は何ですか？"))
    first = asyncio.run(run(interview.snapshot(10)))
    assert [item.text for item in first] == ["難しかったのは", "難しかったのはUIの実装です。", "難しかったのはUIの実装です。"]
    assert [(source.path, source.first_line, source.last_line) for source in first[-1].citations] == [
        (str(tmp_path / "a.md"), 1, 2)
    ]

    b = u(11, 20, "プロジェクトBで新メンバーに教えるのが大変でした。")
    interview.record(b)
    interview.record(i(21, 30, "その際にどんな工夫をしましたか？"))
    second = asyncio.run(run(interview.snapshot(30, after_ns=10)))
    assert len(searches) == len(requests) == 2
    assert requests[1].settings is settings
    assert requests[1].cutoff.history[1] == b
    assert all("UIの実装" not in turn.text for turn in requests[1].cutoff.history)
    assert second[-1].citations[0].path == str(tmp_path / "b.txt")
    assert interview.proposals == (first[-1], second[-1])
    assert len(interview.history) == 3

    interview.record(i(31, 40, "研究用UIの実装について聞かせてください。"))
    assert index.search(interview.snapshot(40))[0].path == str(tmp_path / "a.md")


def test_closing_proposal_closes_provider_and_does_not_commit_partial_result():
    interview = Interview()
    interview.record(i(1, 2, "質問"))
    closed = []

    class Model:
        async def stream(self, request):
            try:
                yield AnswerDelta("表示途中")
                yield AnswerDelta("完成")
            finally:
                closed.append(True)

    async def run():
        stream = interview.propose(interview.snapshot(2), InterviewSettings(), DocumentIndex(), Model())
        assert (await anext(stream)).text == "表示途中"
        await stream.aclose()

    asyncio.run(run())
    assert closed == [True]
    assert interview.proposals == ()
    assert [turn.text for turn in interview.history] == ["質問"]


def test_index_loads_only_text_documents_and_reports_useful_line_numbers(tmp_path):
    source = tmp_path / "portfolio.MD"
    source.write_text("\ufeff# 実績\n\n音声処理\n分離と認識\n\n" + "x" * 1201, encoding="utf-8")
    (tmp_path / "ignored.pdf").write_bytes(b"\xff")
    index = DocumentIndex.load([tmp_path, source])
    interview = Interview()
    interview.record(i(1, 2, "音声処理"))
    (match,) = index.search(interview.snapshot(2))
    assert match.text == "音声処理\n分離と認識"
    assert (match.first_line, match.last_line) == (3, 4)
