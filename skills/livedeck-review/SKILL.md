---
name: livedeck-review
description: >-
  LiveDeck（面接チートシート）で記録された面接・練習セッション（<ws>/sessions/<session_id>/）をクリーンな YAML として抽出し、面接の振り返り・改善提案・次回面接向けの想定問答作成・documents/ や cues/ へのフィードバックを行うスキル。「面接を振り返って」「前回の面接ログを分析して」「一次面接の反省点から二次面接対策を作って」「セッション履歴を確認して」といった依頼で使用する。
---

# LiveDeck 面接セッション振り返り（livedeck-review）

ワークスペースの `sessions/<session_id>/` に保存されたエンティティ別 JSONL（`session.json`, `raw_chunks.jsonl`, `speech_units.jsonl`, `topics.jsonl`, `answers.jsonl`）から、システム内部ノイズ（時刻 ns・内部 ID・確度スパン等）を除いたクリーンな YAML を抽出し、面接の振り返りと次回対策を行う。

## 鉄則

1. **セッション正本（`sessions/`）を直接編集しない**：`sessions/<session_id>/` 配下の JSONL / JSON ファイルは読み取り専用として扱う。
2. **生の JSONL をそのまま読まない**：トークン浪費とノイズ混入を防ぐため、必ず同梱スクリプト `scripts/export_session_yaml.py` で YAML へ抽出してから読む。
3. **事実ベースの振り返り**：セッション記録に存在しない発言や評価を捏造しない。提案を `documents/` や `cues/` に反映する場合は、事前にユーザーへ差分方針を確認する。

---

## 手順

### 1. セッション一覧の確認

まず `list` サブコマンドでワークスペース内のセッションを確認する（`<SKILL_DIR>` はこの `SKILL.md` があるディレクトリ）。

```sh
python3 "<SKILL_DIR>/scripts/export_session_yaml.py" list .
# 本番面接のみ絞り込む場合
python3 "<SKILL_DIR>/scripts/export_session_yaml.py" list . --kind interview
```

### 2. 振り返り用 YAML の抽出

対象セッションを `export` で標準出力へ抽出する（`--session` を省略すると最新の `interview` / `practice` セッションを自動選択する）。

```sh
python3 "<SKILL_DIR>/scripts/export_session_yaml.py" export . --session "<session_id>"
```

- **出力構造**：
  - `session`: `name`, `kind` (`interview` / `practice` / `example`), `started_at`
  - `topics`: 各話題の `label`, `intents`, `spoken_points` 配下に `units`（`speaker`: `interviewer` / `applicant`, `text`, 必要に応じた `answer` 要点）をネスト
- **オプション**：
  - `--no-answers`: AI カンペの要約を省き、純粋な会話のみを抽出したい場合
  - `--full-answers`: カンペの全文も含めて検証したい場合
  - `--include-backchannels`: 相槌（`backchannel: true`）も含めたい場合

### 3. 面接振り返りレポートの作成

抽出した YAML を通読し、必要に応じてワークスペースの `documents/`（応募者の原本資料）や `cues/`（固定台本）と突き合わせて、以下の観点で振り返りをまとめる：

1. **良かった点（強み・噛み合った話題）**
   - 面接官の質問意図に対して的確に答えられた話題、具体的なエピソード・数値・根拠が活きた箇所
2. **改善ポイント（深掘りへの弱さ・説明のズレ・言い淀み）**
   - 面接官から追加で突っ込まれた箇所、結論が曖昧だった箇所、本来の原本資料（`documents/`）にある強みを出し切れなかった箇所
3. **次回面接（二次・最終）に向けた想定問答**
   - 今回の会話で出た話題（`topics`）と面接官の関心軸から、次回さらに深掘りされそうな質問 3〜5 問と回答方針

### 4. ワークスペースへのフィードバック（ユーザー承認後）

振り返りから得られた改善案のうち、ユーザーの承認を得たものについて以下へ反映する：

- **原本資料の補強（`documents/*.md`）**：新しい想定問答やエピソードの補足、次回面接向けの逆質問候補を追記する。
  - 追記後は `livedeck-prepare` スキル（`skills/livedeck-prepare/scripts/livedeck_records.py build . --spec - --keep-unchanged`）で `records/index.json` を再構築する。
- **固定台本のブラッシュアップ（`cues/<tag_id>.md`）**：`opening.md` / `self_intro.md` / `closing.md` の言い回しを調整する。
- **固有名詞辞書の補完（`glossary.json`）**：面接本番で STT の誤認識が目立った社名・商品名・専門用語があれば辞書への追加を提案する。
