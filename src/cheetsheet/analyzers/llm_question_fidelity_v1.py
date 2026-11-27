"""Experimental refinement preserving the requested kind of answer."""

from . import AnalyzerSpec, register_analyzer
from .llm_explicit_request_v1 import ExplicitRequestDialogueAnalyzer


_QUESTION_FIDELITY = '''

# 確定した質問の統合
continue / shift の質問を短く言い換えるときは、各問いで求められている答えの型を維持する。方法・経緯・理由・具体的な内容を尋ねる問いを、単に「したか」「あるか」の確認に置き換えない。もとの問いが有無の確認なら、逆に詳細を求める問いに広げない。これは統合質問の書き方であり、質問の確定条件や話題遷移・意図の判定は変えない。'''


class QuestionFidelityDialogueAnalyzer(ExplicitRequestDialogueAnalyzer):
    spec = AnalyzerSpec(
        id='llm_question_fidelity_v1',
        label='LLM 中段アナライザ (質問確定優先・問い方保持・実験)',
        description='質問確定優先版を親とし、統合時に要求された答えの型を保持する実験。',
        timeout_s=ExplicitRequestDialogueAnalyzer.spec.timeout_s,
    )

    def _instructions(self) -> str:
        return super()._instructions() + _QUESTION_FIDELITY


register_analyzer(QuestionFidelityDialogueAnalyzer.spec, QuestionFidelityDialogueAnalyzer)
