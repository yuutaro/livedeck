"""Pluggable topic title semantic similarity evaluators (Embedding APIs, future local embeddings / LLM judges, lexical baseline)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
import unicodedata
from typing import Literal, Protocol, runtime_checkable

import httpx
from pydantic import Field

from .workspace import Strict

DEFAULT_TITLE_SIMILARITY_EVALUATORS: tuple[str, ...] = ('gemini_embedding_001', 'char_bigram')
GEMINI_EMBEDDING_MODEL = 'gemini-embedding-001'
_GEMINI_BATCH_EMBED_URL = (
    f'https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_EMBEDDING_MODEL}:batchEmbedContents'
)


@dataclass(frozen=True, slots=True)
class TitlePair:
    topic_group: str
    expected_title: str
    predicted_topic_id: str
    predicted_title: str


class TitlePairScore(Strict):
    topic_group: str
    expected_title: str
    predicted_topic_id: str = ''
    predicted_title: str = ''
    score: float = Field(ge=0.0, le=1.0)
    detail: str = ''


class TitleSimilarityEvaluation(Strict):
    evaluator_id: str
    kind: Literal['embedding', 'llm_judge', 'lexical']
    model: str = ''
    mean_score: float | None = Field(default=None, ge=0.0, le=1.0)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    pair_scores: list[TitlePairScore] = Field(default_factory=list)
    error: str = ''


@dataclass(frozen=True, slots=True)
class TitleSimilaritySpec:
    id: str
    label: str
    kind: Literal['embedding', 'llm_judge', 'lexical']
    model: str = ''
    description: str = ''
    requires_network: bool = False


@runtime_checkable
class TitleSimilarityEvaluator(Protocol):
    spec: TitleSimilaritySpec

    async def evaluate(self, pairs: Sequence[TitlePair]) -> TitleSimilarityEvaluation: ...


TitleSimilarityFactory = Callable[[dict[str, object]], TitleSimilarityEvaluator]
_EVALUATOR_REGISTRY: dict[str, tuple[TitleSimilaritySpec, TitleSimilarityFactory]] = {}


def register_title_similarity_evaluator(
    spec: TitleSimilaritySpec,
    factory: TitleSimilarityFactory,
    *,
    replace: bool = False,
) -> None:
    if not spec.id.strip():
        raise ValueError('タイトル類似度評価器 ID は空にできません。')
    if spec.id in _EVALUATOR_REGISTRY and not replace:
        raise ValueError(f'タイトル類似度評価器 ID が重複しています: {spec.id}')
    _EVALUATOR_REGISTRY[spec.id] = (spec, factory)


def unregister_title_similarity_evaluator(evaluator_id: str) -> None:
    _EVALUATOR_REGISTRY.pop(evaluator_id, None)


def list_title_similarity_evaluators() -> tuple[TitleSimilaritySpec, ...]:
    return tuple(spec for spec, _ in _EVALUATOR_REGISTRY.values())


def get_title_similarity_spec(evaluator_id: str) -> TitleSimilaritySpec:
    if evaluator_id not in _EVALUATOR_REGISTRY:
        available = ', '.join(_EVALUATOR_REGISTRY) or '(none)'
        raise ValueError(f'不明なタイトル類似度評価器です: {evaluator_id}（利用可能: {available}）')
    return _EVALUATOR_REGISTRY[evaluator_id][0]


def build_title_similarity_evaluator(
    evaluator_id: str,
    **options: object,
) -> TitleSimilarityEvaluator:
    spec, factory = _EVALUATOR_REGISTRY.get(evaluator_id, (None, None))
    if spec is None or factory is None:
        raise ValueError(f'不明なタイトル類似度評価器です: {evaluator_id}')
    return factory(dict(options))


def resolve_google_api_key(repo_root: Path | None = None) -> str:
    """Resolve GOOGLE_API_KEY / GEMINI_API_KEY from environment or project .env without printing secrets."""
    for env_name in ('GOOGLE_API_KEY', 'GEMINI_API_KEY'):
        val = os.getenv(env_name, '').strip()
        if val:
            return val
    candidates = [Path.cwd() / '.env']
    if repo_root is not None:
        candidates.insert(0, repo_root / '.env')
    else:
        candidates.append(Path(__file__).resolve().parents[2] / '.env')
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding='utf-8').splitlines():
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                for prefix in ('GOOGLE_API_KEY=', 'GEMINI_API_KEY='):
                    if line.startswith(prefix):
                        key = line[len(prefix):].strip().strip('"').strip("'")
                        if key:
                            return key
        except OSError:
            continue
    return ''


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    raw = dot / (na * nb)
    return max(0.0, min(1.0, raw))


def _normalize_title(text: str) -> str:
    norm = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(ch for ch in norm if not ch.isspace() and unicodedata.category(ch)[0] != 'P')


def _char_bigram_dice(a: str, b: str) -> float:
    na = _normalize_title(a)
    nb = _normalize_title(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ga = {na[i:i + 2] for i in range(len(na) - 1)} if len(na) >= 2 else {na}
    gb = {nb[i:i + 2] for i in range(len(nb) - 1)} if len(nb) >= 2 else {nb}
    overlap = len(ga & gb)
    return (2.0 * overlap) / (len(ga) + len(gb)) if (ga or gb) else 0.0


def _summarize_scores(
    spec: TitleSimilaritySpec,
    pair_scores: list[TitlePairScore],
    *,
    error: str = '',
) -> TitleSimilarityEvaluation:
    if error or not pair_scores:
        return TitleSimilarityEvaluation(
            evaluator_id=spec.id,
            kind=spec.kind,
            model=spec.model,
            mean_score=None,
            min_score=None,
            pair_scores=pair_scores,
            error=error,
        )
    vals = [p.score for p in pair_scores]
    return TitleSimilarityEvaluation(
        evaluator_id=spec.id,
        kind=spec.kind,
        model=spec.model,
        mean_score=round(sum(vals) / len(vals), 4),
        min_score=round(min(vals), 4),
        pair_scores=pair_scores,
    )


class CharBigramTitleEvaluator:
    spec = TitleSimilaritySpec(
        id='char_bigram',
        label='文字 2-gram (0ms オフライン)',
        kind='lexical',
        model='char_bigram_dice',
        description='正規化済み文字 2-gram の Dice 係数による決定論的ベースライン類似度。',
        requires_network=False,
    )

    async def evaluate(self, pairs: Sequence[TitlePair]) -> TitleSimilarityEvaluation:
        scored = [
            TitlePairScore(
                topic_group=p.topic_group,
                expected_title=p.expected_title,
                predicted_topic_id=p.predicted_topic_id,
                predicted_title=p.predicted_title,
                score=round(_char_bigram_dice(p.expected_title, p.predicted_title), 4),
                detail='' if p.predicted_title.strip() else '予測タイトルなし',
            )
            for p in pairs
        ]
        return _summarize_scores(self.spec, scored)


class GeminiEmbeddingTitleEvaluator:
    spec = TitleSimilaritySpec(
        id='gemini_embedding_001',
        label='Gemini Embedding (gemini-embedding-001)',
        kind='embedding',
        model=GEMINI_EMBEDDING_MODEL,
        description='Gemini Embedding API (batchEmbedContents / SEMANTIC_SIMILARITY) によるコサイン類似度。',
        requires_network=True,
    )

    def __init__(
        self,
        *,
        api_key: str = '',
        repo_root: Path | None = None,
        timeout_s: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._api_key = api_key.strip()
        self._repo_root = repo_root
        self._timeout_s = timeout_s
        self._transport = transport

    async def evaluate(self, pairs: Sequence[TitlePair]) -> TitleSimilarityEvaluation:
        if not pairs:
            return _summarize_scores(self.spec, [])

        api_key = self._api_key or resolve_google_api_key(self._repo_root)
        if not api_key:
            return _summarize_scores(
                self.spec,
                [],
                error='GOOGLE_API_KEY / GEMINI_API_KEY が未設定のためスキップしました。',
            )

        unique_texts: list[str] = []
        seen: set[str] = set()
        for p in pairs:
            for text in (p.expected_title.strip(), p.predicted_title.strip()):
                if text and text not in seen:
                    seen.add(text)
                    unique_texts.append(text)

        if not unique_texts:
            return _summarize_scores(self.spec, [])

        payload = {
            'requests': [
                {
                    'model': f'models/{GEMINI_EMBEDDING_MODEL}',
                    'content': {'parts': [{'text': text}]},
                    'taskType': 'SEMANTIC_SIMILARITY',
                }
                for text in unique_texts
            ]
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport) as client:
                resp = await client.post(
                    _GEMINI_BATCH_EMBED_URL,
                    headers={
                        'Content-Type': 'application/json',
                        'x-goog-api-key': api_key,
                    },
                    json=payload,
                )
            if resp.status_code != 200:
                return _summarize_scores(
                    self.spec,
                    [],
                    error=f'Gemini Embedding API HTTP {resp.status_code}',
                )
            data = resp.json()
            embeddings = data.get('embeddings')
            if not isinstance(embeddings, list) or len(embeddings) != len(unique_texts):
                return _summarize_scores(
                    self.spec,
                    [],
                    error='Gemini Embedding API の応答形式が不正です。',
                )
            vec_by_text: dict[str, list[float]] = {}
            for text, item in zip(unique_texts, embeddings):
                values = item.get('values') if isinstance(item, dict) else None
                if not isinstance(values, list):
                    return _summarize_scores(self.spec, [], error='Embedding ベクトルが欠損しています。')
                vec_by_text[text] = [float(v) for v in values]
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return _summarize_scores(self.spec, [], error=f'Gemini Embedding 呼び出し失敗: {type(exc).__name__}')

        scored: list[TitlePairScore] = []
        for p in pairs:
            exp = p.expected_title.strip()
            pred = p.predicted_title.strip()
            if not exp or not pred:
                scored.append(TitlePairScore(
                    topic_group=p.topic_group,
                    expected_title=p.expected_title,
                    predicted_topic_id=p.predicted_topic_id,
                    predicted_title=p.predicted_title,
                    score=0.0,
                    detail='予測タイトルなし' if not pred else '正解タイトルなし',
                ))
                continue
            sim = _cosine_similarity(vec_by_text[exp], vec_by_text[pred])
            scored.append(TitlePairScore(
                topic_group=p.topic_group,
                expected_title=p.expected_title,
                predicted_topic_id=p.predicted_topic_id,
                predicted_title=p.predicted_title,
                score=round(sim, 4),
            ))
        return _summarize_scores(self.spec, scored)


async def run_title_similarity_evaluators(
    evaluator_ids: Sequence[str],
    pairs: Sequence[TitlePair],
    *,
    repo_root: Path | None = None,
    options_by_id: dict[str, dict[str, object]] | None = None,
) -> dict[str, TitleSimilarityEvaluation]:
    """Run one or more registered title similarity evaluators and return keyed evaluations."""
    results: dict[str, TitleSimilarityEvaluation] = {}
    for eid in dict.fromkeys(e.strip() for e in evaluator_ids if e.strip()):
        opts = dict((options_by_id or {}).get(eid, {}))
        if repo_root is not None and 'repo_root' not in opts:
            opts['repo_root'] = repo_root
        evaluator = build_title_similarity_evaluator(eid, **opts)
        results[eid] = await evaluator.evaluate(pairs)
    return results


def primary_title_similarity_score(title_similarity: dict[str, float]) -> tuple[str, float] | None:
    """Select the highest-priority available title similarity metric (embedding > llm_judge > lexical)."""
    if not title_similarity:
        return None
    if 'gemini_embedding_001' in title_similarity:
        return ('gemini_embedding_001', title_similarity['gemini_embedding_001'])
    for kind in ('embedding', 'llm_judge', 'lexical'):
        for eid, val in title_similarity.items():
            spec = _EVALUATOR_REGISTRY.get(eid, (None, None))[0]
            if spec is not None and spec.kind == kind:
                return (eid, val)
    first_key = next(iter(title_similarity))
    return (first_key, title_similarity[first_key])


# Register built-in evaluators.
register_title_similarity_evaluator(
    GeminiEmbeddingTitleEvaluator.spec,
    lambda opts: GeminiEmbeddingTitleEvaluator(
        api_key=str(opts.get('api_key') or ''),
        repo_root=opts.get('repo_root') if isinstance(opts.get('repo_root'), Path) else None,
        timeout_s=float(opts.get('timeout_s') or 20.0),
        transport=opts.get('transport') if isinstance(opts.get('transport'), httpx.AsyncBaseTransport) else None,
    ),
)
register_title_similarity_evaluator(
    CharBigramTitleEvaluator.spec,
    lambda _opts: CharBigramTitleEvaluator(),
)
