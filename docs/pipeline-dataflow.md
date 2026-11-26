# 会話テキスト以後のデータ変換フロー・データ構造・評価指標

本ドキュメントは、LDC（LLM Dynamic Cheatsheet）において確定した会話テキスト（STT 出力または保存済み会話リプレイ）が最終的なカンペカード（`cue_card`）へ変換されるまでの 4 段階のデータ構造・変換処理・評価指標をまとめたものです。

関連ドキュメント:
- [docs/roadmap.md](roadmap.md) — 開発ロードマップ・本方針
- [docs/answer-ux-design.md](answer-ux-design.md) — カンペカード（`cue_card`）一本化の方針
- [docs/intent-routing-design.md](intent-routing-design.md) — 意図ルーティング・ローカルポリシー設計
- [docs/answer-evaluation.md](answer-evaluation.md) — 回答案評価の考え方

---

## 1. 全体フロー

```text
確定発話テキスト (STT / リプレイ)
  │
  ▼ [Stage 1] 発話記録 & 二層対話状態管理 (dialogue.py / session.py)
  │   Utterance ──▶ RecordedUtterance + DialogueState (Layer1: 生発話 / Layer2: TopicSegment)
  │                 └─ 応募者発話のみ spoken_points を抽出・蓄積 (重複防止 ON 時)
  │
  ▼ [Stage 2] 中段アナライザ (analyzers/ / generation.py)
  │   DialogueState + 資料カタログ ──▶ TurnAnalysis (action / topic_label / resolved_question / parts)
  │                 └─ WAIT なら停止 / CONTINUE・SHIFT なら TopicSegment 更新 ──▶ 話題スコープ付き Cutoff
  │
  ▼ [Stage 3] 意図ルーティング & 根拠検索 (intent.py / search.py / taxonomy.py)
  │   Cutoff + TurnAnalysis + spoken_points ──▶ AnswerPlan (AnswerJob / AnswerRequest / Source[])
  │                 └─ 意図ごとの固定資料注入 + 上位3件の語彙検索 (knowledge は個人情報・履歴を隔離)
  │
  ▼ [Stage 4] カンペカード生成 & パース (llm.py / responders/cue_card.py / cue_card_eval.py)
      AnswerRequest ──▶ AnswerDelta (stream) ──▶ Proposal (cue_card 構造 payload + citations)
```

---

## 2. 各段階のデータ構造・変換処理・評価指標

| 段階 | 主な入出力データ構造 | 変換処理 | 評価指標（評価エンジン） |
| --- | --- | --- | --- |
| **Stage 1**<br>発話記録・二層状態<br>(`core.py`, `dialogue.py`, `session.py`) | **入力**: `Utterance(speaker, start_ns, end_ns, text)`<br>**状態**: `DialogueState`<br>・Layer 1: `RecordedUtterance(turn_id, utterance, backchannel)`<br>・Layer 2: `TopicSegment(topic_id, label, status, utterance_ids, resolved_question, intents, spoken_points)` | ・0ms 正規表現で相づち判定（`is_backchannel()`）し、面接官の相づちによる誤発火を遮断<br>・応募者（`Speaker.USER`）の実発話から `spoken_points` を抽出（0ms `extract_spoken_points_local()` ＋ ライブ時は非同期 LLM `extract_spoken_points_llm()` で洗練） | ※単独ステージではなく Stage 2 / 4 の中で検証（相づち誤発火は Stage 2 の `Trigger Precision`、既出重複は Stage 4 の `spoken_overlap_ratio` に反映） |
| **Stage 2**<br>中段アナライザ<br>(`analyzers/`, `generation.py`) | **入力**: `DialogueState` ＋ 資料カタログ<br>**出力**: `TurnAnalysis(action, topic_label, resolved_question, parts: tuple[AnalyzedPart, ...], utterance_ids)`<br>→ 状態適用後に話題単位の `Cutoff(time_ns, history, question)` を生成 | ・`DialogueAnalyzer.analyze()`（既定 `llm_stateful_v1` / オフライン `heuristic_offline`）<br>・**行動判定**: `wait`（話し途中・相づち）/ `continue`（同話題の深掘り）/ `shift`（話題転換）<br>・**正規化**: 代名詞や省略を補完した検索用の `resolved_question` を作成<br>・**意図分類**: 10タグ（`experience`, `motivation`, `self_intro`, `knowledge`, `values`, `reverse_question`, `logistics`, `greeting`, `no_action`, `unknown`）を付与（複合質問は最大4分割） | **通し対話評価**（`dialogue_eval.py` / GUI「アナライザ評価」）:<br>・`Action Exact`（`wait`/`continue`/`shift` 一致率）<br>・`Trigger P / R / F1`（応答すべき場面での発火精度）<br>・`Intent Exact (on triggers)`<br>・`Live Recall@3`<br>・`Latency p50 / p95`<br>**単問意図評価**（`eval_engine.py` `--stage intent`）:<br>・`Intent Exact Match` / `Intent Macro-F1` / クラス別 P・R・F1 / `Unknown Fallback Rate` / 混同行列 |
| **Stage 3**<br>ルーティング & RAG 検索<br>(`intent.py`, `search.py`, `taxonomy.py`) | **入力**: `Cutoff` + `TurnAnalysis` + `InterviewSettings` + `spoken_points`<br>**出力**: `AnswerPlan(jobs: tuple[AnswerJob, ...], intents)`<br>各 `AnswerJob` に `AnswerRequest(cutoff, settings, evidence: tuple[Source, ...], spoken_points)` と `ranked` | ・`IntentPlanner.plan_from_analysis()` が `ROUTES`（`taxonomy.py`）のローカルポリシーで固定注入種別（`fixed`）と検索対象種別（`searchable`）を決定<br>・`DocumentIndex.route_sources()` で文字種別重み付き語彙検索（漢字・カタカナ・英数 1.0 / ひらがな 2-gram 0.2、話題継続度に応じた履歴減衰）を行い上位 3 件を取得<br>・`greeting` / `unknown` は LLM 不使用で定型文、`knowledge` は個人情報・会話履歴・`spoken_points` を隔離 | **検索評価**（`eval_engine.py` `--stage retrieval`）:<br>・`Recall@3`（正解資料が上位 3 件に入った割合）<br>・`Precision@3`（上位 3 件中の正解資料割合）<br>・`Unexpected Retrieval`（検索不要な質問で誤って検索した件数） |
| **Stage 4**<br>カンペカード生成 & 品質検証<br>(`llm.py`, `responders/cue_card.py`, `cue_card_eval.py`) | **入力**: `AnswerRequest`<br>**ストリーム**: `AnswerDelta(text, citation_ids)`<br>**最終出力**: `Proposal(cutoff, text, citations, intents, ranked_record_ids, format_id="cue_card", payload={"hook", "steps", "caution", "extras"})`<br>**品質評価**: `CueCardQuality` | ・`OpenAIAnswerModel.stream()` が JSON ペイロード（質問・履歴・根拠資料・設定・既出要点）と `CueCardResponder` のプロンプトを送信し、「`一言` / `順1〜3` / `注意`」形式でストリーミング生成<br>・行末の `[[S1]]` 引用 ID を抽出して `citations`（`Source`）へ解決し、本文からは除去<br>・`parse_cue_card()` でスロット構造へパースし、`AnswerViewHost` がカード UI を描画 | **通し E2E 評価**（`eval_engine.py` `--stage e2e` / GUI「評価ベンチマーク」）:<br>・`Cue Card Structure Rate`（必須スロット遵守率）<br>・`Cue Card Glanceable Rate`（話し出し≤35字・展開各≤45字・合計≤240字）<br>・`Citation Clean Rate`（本文への生 ID `S1` 漏れなし率）<br>・`Ungrounded Number Rate`（根拠外数値の出現率）<br>・`spoken_overlap_ratio`（既出要点との 2-gram 重複率 ≥ 0.65 で警告）<br>・`First Sentence p50 / p95`（一文目初速）、`Completion Latency p50 / p95`<br>・※Stage 2・3 の全指標も通しで同時記録 |

---

## 3. 設計上の原則（責務分離）

- **LLM に決めさせる範囲**: Stage 2 の状況解釈（応答タイミング・話題境界・質問正規化・意図）と、Stage 4 のカンペカード文章化のみ。
- **ローカルで決定論的に強制する範囲**: Stage 1 の相づちフィルタ・既出要点ローカル抽出、Stage 3 の固定資料注入・検索対象種別・個人情報隔離（`knowledge`）、Stage 4 の引用 ID 解決および品質ゲート判定。
- この分離により、各段階を独立して評価・改善（差し替え・A/B 比較）できる構造を保っています。
