"""Check a configured endpoint using only synthetic interview material."""

import argparse
import asyncio
import os
import re
from time import perf_counter

from cheetsheet.core import Interview, InterviewSettings, Source, Speaker, Utterance
from cheetsheet.llm import LLMConfig, LLMError, OpenAIAnswerModel
from cheetsheet.search import DocumentIndex


async def smoke(config: LLMConfig) -> None:
    interview = Interview()
    interview.record(Utterance(Speaker.USER, 0, 1, "架空のプロジェクトBでは新メンバーの教育を担当しました。"))
    interview.record(Utterance(Speaker.INTERVIEWER, 1, 2, "プロジェクトBで人に教えるとき、どんな工夫をしましたか？"))
    docs = DocumentIndex([Source("S1", "fixture.txt", 1, 1,
                                 "プロジェクトBの新メンバーの教育では、短い演習と手順書を用意した。")])
    start = perf_counter()
    first_sentence = None
    answer = None
    async for answer in interview.propose(interview.snapshot(2), InterviewSettings(), docs, OpenAIAnswerModel(config)):
        if first_sentence is None and re.search(r"[。！？!?]", answer.text):
            first_sentence = perf_counter() - start
    elapsed = perf_counter() - start
    if not answer or first_sentence is None or not answer.citations:
        raise SystemExit("不合格: 一文または出典が返りませんでした。")
    print(f"{answer.text}\n出典: {', '.join(source.id for source in answer.citations)}")
    print(f"文末記号まで: {first_sentence:.2f}s / 完了: {elapsed:.2f}s (STTなし)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("--disable-qwen-thinking", action="store_true")
    options = parser.parse_args()
    try:
        asyncio.run(smoke(LLMConfig(options.base_url, options.model, os.environ.get("OPENAI_API_KEY", ""),
                                    disable_qwen_thinking=options.disable_qwen_thinking)))
    except LLMError as exc:
        raise SystemExit(str(exc)) from None
