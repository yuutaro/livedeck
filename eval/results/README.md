# Evaluation Results (`eval/results/`)

各ステージの評価結果ファイルの配置と役割です。

| パス | 対象ステージ | Git 管理 | 生成元 / 用途 |
| --- | --- | --- | --- |
| `stt/*.json` | Stage 2: STT 評価 | 管理対象 | `eval/runners/eval_stt_session.py` / GUI「STT 評価」。セッション単位の CER・固有名詞再現率・トリガー指標。 |
| `dialogue/*.json` | Stage 3: 中段アナライザ評価 | 管理対象 | `eval/runners/eval_dialogue.py` / GUI「アナライザ評価」。話題分割・トリガー F1・意図分類・リーク指標。 |
| `single-turn-intent-latest.json` | Stage 3: アナライザ単発境界テスト | **管理外（`.gitignore`）** | GUI「アナライザ評価 → 単発テスト」（`src/cheetsheet/single_turn_intent_view.py`）。`eval/datasets/single-turn/intent/cases.json` の最新実行結果（入力・履歴・`system_prompt`・出力・正解比較・警告）を常に上書き保存。 |
| `answer/*.json` | Stage 4: シナリオ付き回答案評価 | 管理対象 | `eval/runners/run_eval.py --stage answer`（話題分割・タグ正解済みの単体評価のみ記録。E2E は記録しない）。 |
| `single-turn-latest.json` | Stage 4: タグ別・単発回答案テスト | **管理外（`.gitignore`）** | GUI「回答案評価 → 単発テスト」（`src/cheetsheet/single_turn_view.py`）。実行のたびに上書きされ、1 ファイルに全実行ケースの入力・`system_prompt`・生出力・パース結果・定量スコア・警告が入る。 |
| `e2e-latest.json` | E2E: 音声リプレイ通し検証 | **管理外（`.gitignore`）** | GUI「面接 → 音声リプレイ（E2E）」（`src/cheetsheet/session.py`）。2ch WAV 入力からの STT 確定発話・中段アナライザ判定・回答案・初速/完了レイテンシ・定量警告の全タイムラインを常に上書き保存。 |
