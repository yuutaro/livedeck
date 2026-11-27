"""Deterministic offline mid-stage analyzer for unit tests, CI smoke checks, and baselines."""

from __future__ import annotations

from collections.abc import Sequence
import re

from ..core import InterviewSettings
from ..dialogue import AnalyzedPart, DialogueState, TurnAction, TurnAnalysis
from ..taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry
from . import AnalyzerSpec, register_analyzer

_QUESTION_END_RE = re.compile(
    r'(?:[？?]|(?:ですか|ますか|でしょうか|ませんか|ください|教えて|聞かせて|お聞き|伺え|どうですか|ありますか|いかがですか|お願いします)[。！!\s]*)$'
)
_CONNECTIVITY_RE = re.compile(r'(?:音声|映像|カメラ|マイク|聞こえ|届いて|映って).*(?:問題なく|大丈夫|聞こえ|届いて|映って)')
_CLOSING_RE = re.compile(r'(?:本日は|お時間になりました|ありがとうございました|失礼いたします).*(?:ありがとう|ご案内|ご連絡|頑張ってください)')

HEURISTIC_ANALYZER_SPEC = AnalyzerSpec(
    id='heuristic_offline',
    label='オフライン簡易アナライザ (テスト・CI用)',
    description='LLM 不要で wait/continue/shift と pending 発話統合を簡易判定するオフラインベースライン。',
    requires_llm=False,
    timeout_s=2.0,
)


class HeuristicDialogueAnalyzer:
    """Deterministic offline analyzer for unit tests, CI smoke checks, and ablation baselines."""

    spec = HEURISTIC_ANALYZER_SPEC

    def __init__(self, tags: TagRegistry = DEFAULT_TAG_REGISTRY) -> None:
        self.tags = tags

    async def analyze(
        self,
        state: DialogueState,
        settings: InterviewSettings,
        *,
        catalog: Sequence[str] = (),
        glossary: Sequence[str] = (),
    ) -> TurnAnalysis:
        del settings, catalog, glossary
        pending = state.pending_interviewer_utterances()
        if not pending:
            return TurnAnalysis(action=TurnAction.WAIT)
        latest_text = pending[-1].utterance.text.strip()
        if pending[-1].backchannel:
            return TurnAnalysis(action=TurnAction.WAIT)
        if _CONNECTIVITY_RE.search(latest_text) and '自己紹介' not in latest_text:
            action = TurnAction.CONTINUE if state.active_topic is not None else TurnAction.SHIFT
            return TurnAnalysis(
                action=action,
                topic_label='' if action == TurnAction.CONTINUE else '挨拶・接続確認',
                resolved_question='',
                parts=(AnalyzedPart('no_action'),),
                utterance_ids=tuple(r.turn_id for r in pending),
            )
        if _CLOSING_RE.search(latest_text):
            return TurnAnalysis(
                action=TurnAction.SHIFT,
                topic_label='クロージング',
                resolved_question=latest_text,
                parts=(AnalyzedPart('greeting'),),
                utterance_ids=tuple(r.turn_id for r in pending),
            )
        if not _QUESTION_END_RE.search(latest_text):
            return TurnAnalysis(action=TurnAction.WAIT)

        combined = '\n'.join(r.utterance.text.strip() for r in pending)
        intent = 'experience'
        if '自己紹介' in combined:
            intent = 'self_intro'
        elif any(k in combined for k in ('聞いておきたいこと', '聞きたいこと', '質問はありますか')):
            intent = 'reverse_question'
        elif any(k in combined for k in ('通われて', '免許', '運転', '転勤', '一人暮らし', 'ほかにどんな業界')):
            intent = 'logistics'
        elif any(k in combined for k in ('志望', 'メーカーの営業', 'イメージされて')):
            intent = 'motivation'

        active = state.active_topic
        is_same_topic = active is not None and intent in active.intents and any(
            k in latest_text for k in ('ちなみに', 'あと', 'それ', 'その')
        )
        action = TurnAction.CONTINUE if is_same_topic else TurnAction.SHIFT
        return TurnAnalysis(
            action=action,
            topic_label=active.label if (action == TurnAction.CONTINUE and active is not None) else intent,
            resolved_question=combined,
            parts=(AnalyzedPart(intent),),
            utterance_ids=tuple(r.turn_id for r in pending),
        )


register_analyzer(HEURISTIC_ANALYZER_SPEC, lambda _config, tags: HeuristicDialogueAnalyzer(tags))
