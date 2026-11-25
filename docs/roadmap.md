# 開発ロードマップ・本方針（2026-11-25 確定）

本ドキュメントは、LDC（LLM Dynamic Cheatsheet）のコア機能完成に向けた本方針と、直近の検証用サブ作業・設計案を記録したものです。

関連ドキュメント・Issue:
- [REQUIREMENTS.md](../REQUIREMENTS.md) — LDC ランタイム要件
- [docs/answer-ux-design.md](answer-ux-design.md) — カンペカード（`cue_card`）一本化の方針
- [Issue #4](https://github.com/yuutaro/llm-dynamic-cheetsheet/issues/4) — 回答案生成機能の UX・情報設計要件
- [Issue #5](https://github.com/yuutaro/llm-dynamic-cheetsheet/issues/5) — 検索の話題転換引きずり・語彙ノイズ改善（完了）
- [Issue #6](https://github.com/yuutaro/llm-dynamic-cheetsheet/issues/6) — 発話・話題の二層データ構造と中段アナライザ設計
- [Issue #7](https://github.com/yuutaro/llm-dynamic-cheetsheet/issues/7) — 分類タグ体系と拡張可能なレジストリ設計

---

## 1. 本方針（コア機能の完成に向けた 4 ステップ）

部品単体（資料変換・検索・拡張タグ体系・中段アナライザ・カンペカード UI）が出揃ったため、以下の順でコア機能を統合・完成させる。

1. **パイプライン本統合（コア機能 ①）**
   - 中段アナライザ（`DialogueState`＋`llm_stateful_v1`）をアプリ本体（`generation.py` / `session.py` / `gui.py`）に統合し、相づち無視 → 話題統合 → 話題見出し表示 → 検索 → カンペカード生成を一気通貫で動かす。
   - `TopicSegment.spoken_points`（この話題で本人が既に話した要点）を裏で蓄積し、`cue_card` の重複回答を防止する。
2. **カンペカード（`cue_card`）の通し E2E 品質磨き込み（コア機能 ② / #4）**
   - 改善済み検索＋中段アナライザの上で全問通し実行し、事実整合性（ハルシネーション・未記録深掘りでの自爆防止）・スロット文字数・出典形式・初速をレビューし、E2E 自動評価指標を確定する。
3. **STT 耐性評価（`-live-stt` バリアント＋Whisper 固有名詞注入）**
   - 音声合成 → 実 Whisper 経由で本物の STT 誤変換データ（`<base>-live-stt`）を作成し、中段アナライザの文脈誤変換補正と STT 側 `initial_prompt` 注入の効果を独立評価する。
4. **ベンチマーク拡充 & 実機音声テスト**
   - 2 次面接（営業部長・牧野 剛）など別セッションを追加生成して過学習を防ぎ、実音声入力で体感レイテンシ・割り込みキャンセル・UI 視認性を検証する。

---

## 2. コア機能統合前の準備サブ作業（現在フェーズ）

生 JSON/JSONL ではなく **GUI から二層会話構造を確認できる環境** と、**実音声で聴いてライブ会話のリアリティを検証できる環境** を先に整える。

### サブ作業 ①：会話ウィンドウ UI の「文章・話題」二階層対応
- 複数の表示方式を並列登録し、GUI から選択・置き換え可能な構造（`LAYOUTS` / レンダラ切替）として実装する。
- **まず案 A を実装**し、以下の 3 案をロードマップ上の候補として保持する：

| 案 | レイアウト構成 | 特徴 |
| --- | --- | --- |
| **案 A（優先実装）** | **左右チャット型＋話題コンテナ＋相づち同高チップ** | 面接官＝左・自分＝右の吹き出しを文章単位とし、話題単位を左太線＋ヘッダー（`topic_label`・意図タグ）＋枠でまとめる。相づち（`はい`・`なるほど`等）は縦の独立行にせず相手の吹き出しと同じ高さのミニチップに逃がし、話題の結合性を優先する。 |
| **案 B（比較候補）** | **左揃え話題カード＋相づち右端チップ** | 発話はすべて左揃え統一（話者は丸バッジ識別）。相づちのみ右端の同高チップに配置。狭い 2 ペイン表示での視線移動が最小。 |
| **案 C（比較候補）** | **微オフセット＋話題枠＋`wait` 状態可視化** | 話題カード内で面接官＝左寄せ・自分＝軽い右インデント（各幅 82%）。相づちは同高チップ、`wait` 保留中の発話を点線枠で可視化。 |

### サブ作業 ②：Gemini TTS によるライブ会話音声データ作成
- `examples/workspaces/niihama-beverage/sessions/2027-04-15_05-30-00-main1-live/conversation.jsonl` から、Gemini TTS API（`.env` の `GOOGLE_API_KEY`）で 2 話者（楠木：男性声／遥：女性声）の音声データを合成する。
- **配置方針**：
  - 合成スクリプト：`scripts/synthesize_session_audio.py`（Git 管理）
  - 生成音声データ：`artifacts/audio/<workspace>/<session_id>/`（Git 非管理・`.gitignore` 対象）
    - `mixed.wav`（聴き比べ用ミックス音声）
    - `interviewer.wav` / `applicant.wav`（実機 2ch 分離入力テスト用の話者別トラック）
    - `timeline.json`（各 `turn_id` の正確な `start_ns` / `end_ns`）
- **目的**：① 実際に音声で聴いて会話リアリティを人間が判断する、② 続いて Whisper に通すことで本物の `-live-stt` 誤変換データセットを生成する。
