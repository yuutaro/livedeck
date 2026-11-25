# 開発引き継ぎドキュメント（2026-11-25）

本ドキュメントは、WSL（Whisper なし・テキスト会話データ `examples/workspaces/niihama-beverage` 中心）で実施した評価基盤・判定器・回答 UX 開発のまとめと、デスクトップ環境での再開手順を記録したものです。

関連ドキュメント・Issue:
- [docs/answer-ux-design.md](answer-ux-design.md) — 3 方式比較の所感とカンペカード一本化の方針
- [Issue #4](https://github.com/yuutaro/llm-dynamic-cheetsheet/issues/4) — 回答案生成機能の UX・情報設計要件

---

## 1. 今回のコミット履歴（`05e983c` 〜 `7ac48b8`）

| コミット | 内容 |
| --- | --- |
| `05e983c` | 統一 3 層 Eval エンジン（`retrieval` / `intent` / `e2e`）、ヘッドレス CLI、GUI「評価ベンチマーク」タブ、GitHub Actions CI ワークフローを追加 |
| `4996328` | 意図判定器の Protocol・レジストリ（`src/cheetsheet/classifiers/`）を新設し、開発者モード連動の判定器セレクタを GUI へ追加 |
| `593c302` | 課題分析に基づく改良分類器 `llm_v2` を実装（`baseline` 比で種別一致率 73.9% → 97.8%、`niihama-beverage` 64.3% → 100.0%） |
| `196487e` | 回答戦略プラグイン（`src/cheetsheet/responders/`）、独立回答欄コンポーネント（`answer_view.py`）、3 案並列同時ストリーミング比較 UI を実装 |
| `5a1f8cb` | 3 案並列比較の実地所感（`cue_card` 優位）を `docs/answer-ux-design.md` に記録 |
| `7ac48b8` | 標準回答形式を `cue_card` に一本化。他形式 UI を GUI からオミットし、呼び出し元をコメントアウト（処理ファイルは保持） |

---

## 2. 実装したアーキテクチャと主要ファイル

### 2.1 統一 3 層 Eval 基盤（GUI・CLI・CI 共通）
- **コアエンジン**: `src/cheetsheet/eval_engine.py`（Qt・音声非依存）
  - `--stage retrieval`: 正解意図を注入し、ルーティング＋検索のみ決定的に計測（LLM 不要・1 秒未満）
  - `--stage intent`: 意図分類器のみ並列実行し、完全一致率・種別別 P/R/F1・Macro-F1・混同行列・`unknown` フォールバック率・レイテンシ（p50/p95）を算出
  - `--stage e2e`: 分類 → 検索 → 回答生成を通し実行し、回答文・出典・速度を含めて `RunReport` JSON に保存
  - ベースライン比較（`compare_reports`）、ゲート判定（`check_gates`）、Markdown レポート生成（`format_markdown`）
- **スイート・データ**:
  - `eval/suites/default.json`: 通し面接（`examples/workspaces/aoba-demo`, `examples/workspaces/niihama-beverage` をコピーせずパス参照）＋単発境界ケース集を統合
  - `eval/datasets/single-turn/intent/cases.json`: 種別境界・複合質問・相づち等を網羅した単発ケース 26 問
- **CLI**: `eval/runners/run_eval.py`（`--stage`, `--suite`, `--group`, `--classifier`, `--responder`, `--compare`, `--gate`, `--markdown`, `--list-classifiers`, `--list-responders`）
- **GUI**: `src/cheetsheet/eval_view.py`（開発者モードで「評価ベンチマーク」タブを表示。GUI 実行・CLI の `RunReport` JSON 読込・ベースラインとの差分比較・不一致フィルタに対応）
- **CI ワークフロー**:
  - `.github/workflows/ci.yml`: push/PR で `pytest`＋LLM 不要の `--stage retrieval --gate` を実行
  - `.github/workflows/eval-llm.yml`: 手動トリガ用の LLM 評価雛形（将来セルフホストランナーや外部 API キーを接続して利用）

### 2.2 意図判定器のプラグイン化（`src/cheetsheet/classifiers/`）
- `src/cheetsheet/classifiers/__init__.py`: `IntentClassifier` Protocol・`ClassifierSpec`・名前付きレジストリ・スパンなしマルチラベル用 `full_span_parts` ヘルパー
- `src/cheetsheet/classifiers/baseline.py`: 現行の LLM JSON Schema 分類器（`id='baseline'`、既定）
- `src/cheetsheet/classifiers/llm_v2.py`: 改良分類器（`id='llm_v2'`）
  - 意図境界ルール（`motivation` vs `values`、`logistics` の範囲、`greeting` vs `no_action`）を一般化ルールとして明確化
  - 単一意図はスパン出力を省略、複数意図でもスパン照合失敗時に `unknown` へ落とさず有効ラベル列へフォールバック
  - 実効意図がある場合に混入した `greeting` / `no_action` を自動除去し、`cutoff.history` 末尾の最新発話重複送信も解消
- **GUI 連動**: 設定タブで「開発者モード」ON のときだけ「種別判定器」セレクタを表示し、設定・会話リプレイ・評価ベンチマークの 3 箇所で選択状態を自動同期（OFF 時は常に `baseline`）

### 2.3 回答戦略（`src/cheetsheet/responders/`）と独立回答欄（`src/cheetsheet/answer_view.py`）
- `src/cheetsheet/core.py`: `Proposal` に `format_id` と `payload` を追加（既存 `text` と後方互換）
- `src/cheetsheet/intent.py` / `src/cheetsheet/generation.py`: 共有ルーティング（`plan_routes`）＋戦略別ビルド（`build_plan`）＋並列ストリーミング（`generate_parallel_answers`）を実装
- 実装した 3 戦略のうち、実地比較の結果 **カンペカード（`cue_card`）** を既定（`DEFAULT_RESPONDER = 'cue_card'`）に一本化：
  - **有効**: `src/cheetsheet/responders/cue_card.py`（`一言:` / `順1〜3:` / `注意:` を行単位でストリーミング逐次パース）
  - **ファイル保持・呼び出し元コメントアウト**: `src/cheetsheet/responders/plain.py`, `src/cheetsheet/responders/keyword_flow.py`, `src/cheetsheet/answer_view.py` 内の `_render_keyword_flow_html` / `ParallelCompareDeck`
- `src/cheetsheet/answer_view.py`: `AnswerViewHost` が `cue_card` を Qt RichText テーブルでカード描画し、挨拶固定文などの非構造化テキストは自動でプレーン表示へフォールバック
- `src/cheetsheet/gui.py`: 会話リプレイのツールバーを 2 段構成に整理し、温度欄（`QDoubleSpinBox`）のダークテーマ配色を修正

---

## 3. 計測済みベースライン結果

- **自動テスト**: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q` → **66 passed**（Whisper なし）
- **オフライン検索単体（`--stage retrieval --gate`）**:
  - 全体 Recall@3: **92.9%**（`aoba-demo` 100.0% / `niihama-beverage` 90.0%）、Precision@3: **33.3%**、不要検索: **0/13**、ゲート **PASS**
  - 唯一の取りこぼし: `niihama-beverage/t0013`（ゼミ質問で直前のアルバイト話題の語彙が残り、正解 2 件中 1 件が Top-3 外）
- **種別判定単体（`--stage intent`, `nvidia/Qwen3.6-35B-A3B-NVFP4`, `--disable-qwen-thinking`, 全 46 問）**:

| 指標 | `baseline` | `llm_v2` | 差分 |
| --- | ---: | ---: | ---: |
| Intent Exact Match（全 46 問） | 73.9% | **97.8%** (45/46) | +23.9% |
| Intent Macro-F1 | 76.2% | **99.3%** | +23.1% |
| Unknown Fallback Rate | 4.3% | **0.0%** | -4.3% |
| `aoba-demo`（6 問） | 83.3% | **100.0%** | +16.7% |
| `niihama-beverage`（14 問） | 64.3% | **100.0%** | +35.7% |
| `single-turn-intent`（26 問） | 76.9% | **96.2%** (25/26) | +19.3% |
| Latency p50 / p95 | 1271 / 3351 ms | 1615 / 3406 ms | +344 / +55 ms |

※ `llm_v2` の残り不一致 1 件は `single-turn-intent/si02`（音声確認部分に `logistics` が付与されたケース）。

---

## 4. デスクトップ環境での再開手順

1. **最新コードを取得し、テストを確認**
   ```bash
   git pull
   QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
   ```
   ※ 仮想環境（`.venv`, Python 3.12）が未作成なら `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[test]'`。

2. **大学 LLM への接続（ポートフォワード）**
   ```bash
   ssh -N is-calc-server
   curl http://127.0.0.1:8000/v1/models
   ```
   - 重要: Qwen3.6（`nvidia/Qwen3.6-35B-A3B-NVFP4`）では **推論モード無効化（GUI のチェック / CLI の `--disable-qwen-thinking`）を必ずオン**にする（オフだと意図分類の JSON 応答が失敗し `unknown` に落ちる）。

3. **GUI 起動（`niihama-beverage`）**
   ```bash
   ./launch.sh --workspace examples/workspaces/niihama-beverage
   ```
   - 設定タブで **開発者モード** をオンにし、**種別判定器を `LLM v2`** に変更して確認する（既定は `baseline` のまま残してある）。

4. **よく使う CLI 評価コマンド**
   ```bash
   # 検索単体（LLM 不要）
   .venv/bin/python -m eval.runners.run_eval --stage retrieval --gate

   # 種別判定単体（llm_v2）
   .venv/bin/python -m eval.runners.run_eval --stage intent --classifier llm_v2 \
     --base-url http://127.0.0.1:8000/v1 --model nvidia/Qwen3.6-35B-A3B-NVFP4 \
     --disable-qwen-thinking

   # 通し E2E（niihama-beverage, llm_v2 + cue_card）
   .venv/bin/python -m eval.runners.run_eval --stage e2e --classifier llm_v2 --responder cue_card \
     --group niihama-beverage \
     --base-url http://127.0.0.1:8000/v1 --model nvidia/Qwen3.6-35B-A3B-NVFP4 \
     --disable-qwen-thinking
   ```

---

## 5. 残課題・次の開発候補

1. **カンペカード（`cue_card`）の品質磨き込みと通し評価指標の定義**
   - `niihama-beverage` の全 14 問を `llm_v2` + `cue_card` で通し実行し、種別ごと（`experience` / `motivation` / `logistics` / `reverse_question` 等）に「一言目の長さ」「話す順の粒度」「注意欄の有効性」「事実捏造や既出重複の有無」をレビューしてプロンプト・UI を調整する。
   - あわせて Issue #4 の要件を確定し、通し E2E 用の評価基準（文字数/スロット遵守・事実整合性・初速・人間レビュー項目）を定める。
2. **検索の話題転換引きずり改善**
   - `src/cheetsheet/search.py` が直近 6 発話の全語彙を重み付けしているため、話題転換直後の `niihama-beverage/t0013` で直前のアルバイト話題が上位に残る問題を改善する（`--stage retrieval` で即検証可能）。
3. **既定判定器の昇格判断**
   - 問題なければ `DEFAULT_CLASSIFIER` を `baseline` から `llm_v2` に切り替えるか検討する。
