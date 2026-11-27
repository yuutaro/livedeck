# Evaluation Results (`eval/results/`)

各ステージの評価結果ファイルの配置と役割です。

| パス | 対象ステージ | Git 管理 | 生成元 / 用途 |
| --- | --- | --- | --- |
| `stt/*.json` | Stage 2: STT 評価 | 管理対象 | `eval/runners/eval_stt_session.py` / GUI「STT 評価」。セッション単位の CER・固有名詞再現率・トリガー指標。 |
| `dialogue/*.json` | Stage 3: 中段アナライザ評価 | 管理対象 | `eval/runners/eval_dialogue.py` / GUI「アナライザ評価」。話題分割・トリガー F1・意図分類・リーク指標。 |
| `answer/*.json` | Stage 4: シナリオ付き回答案評価 | 管理対象 | `eval/runners/run_eval.py --stage answer`（話題分割・タグ正解済みの単体評価のみ記録。E2E は記録しない）。 |
| `single-turn-latest.json` | Stage 4: タグ別・単発テスト | **管理外（`.gitignore`）** | GUI「回答案評価 → 単発テスト」（`src/cheetsheet/single_turn_view.py`）。実行のたびに上書きされ、1 ファイルに全実行ケースの入力・`system_prompt`・生出力・パース結果・定量スコア・警告が入る。 |
