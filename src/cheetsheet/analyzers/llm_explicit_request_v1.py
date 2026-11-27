"""Experimental stateful analyzer with an explicit question-completion gate."""

from . import AnalyzerSpec, register_analyzer
from .llm_stateful_v1 import LLMDialogueAnalyzer


_REQUEST_GATE = '''

# 質問確定の優先判定
クロージング挨拶の例外を除き、まず最新の未確定面接官発話から、応募者がいま何に答えるかを示す具体的な質問・確認・依頼の文言を探す。該当する文言がなければ wait。前の発話は、明示された要求の指示先を解決するために使い、要求そのものを作るためには使わない。
「この話を聞いていいか」「この話も詳しく」のようにテーマだけを置いて問いの観点をまだ示していない導入は wait。面接官自身の説明や、応募者の逆質問に対する回答（説明中の引用を含む）も、新たに応募者へ問いかけていなければ wait。一方、直接の自己紹介依頼、具体的な事実の確認、応募者への逆質問の促しは、短くても要求が明示されている。既存の wait 条件は引き続き適用する。'''


class ExplicitRequestDialogueAnalyzer(LLMDialogueAnalyzer):
    spec = AnalyzerSpec(
        id='llm_explicit_request_v1',
        label='LLM 中段アナライザ (質問確定優先・実験)',
        description='最新発話に具体的な要求があることを優先して質問確定を判定する実験。',
        timeout_s=LLMDialogueAnalyzer.spec.timeout_s,
    )

    def _instructions(self) -> str:
        return super()._instructions() + _REQUEST_GATE


register_analyzer(ExplicitRequestDialogueAnalyzer.spec, ExplicitRequestDialogueAnalyzer)
