"""0ms passthrough refiner: projects Layer 1 STT chunks 1:1 into Layer 2 SpeechUnits."""

from __future__ import annotations

from collections.abc import Sequence

from ..core import Speaker
from ..dialogue import DialogueState, RefinementResult
from . import RefinerSpec, register_refiner

PASSTHROUGH_REFINER_SPEC = RefinerSpec(
    id='passthrough',
    label='そのまま表示 (0ms / LLM不使用)',
    description='STT 確定チャンクを結合・改変せず 1:1 で吹き出し（SpeechUnit）へ投影する最速ベースライン。',
    requires_llm=False,
    timeout_s=1.0,
)


class PassthroughRefiner:
    spec = PASSTHROUGH_REFINER_SPEC

    def refine_sync(
        self,
        state: DialogueState,
        speaker: Speaker,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> RefinementResult:
        del state, speaker, glossary, target_unit_ids
        return RefinementResult(refiner_id=self.spec.id, changed=False, latency_ms=0)

    async def refine(
        self,
        state: DialogueState,
        speaker: Speaker,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> RefinementResult:
        return self.refine_sync(state, speaker, glossary=glossary, target_unit_ids=target_unit_ids)


register_refiner(PASSTHROUGH_REFINER_SPEC, lambda _config: PassthroughRefiner())
