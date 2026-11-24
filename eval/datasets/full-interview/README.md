# 通し面接の評価データ

1ケースは通常のワークスペースとして置く。`workspace.json`、`documents/`、`records/`、`sessions/<session-id>/{session.json,conversation.jsonl}`、`checkpoints.json` で構成する。最小例は [`examples/workspaces/aoba-demo`](../../../examples/workspaces/aoba-demo)。

`checkpoints.json` の `checkpoints` 配列に `session_id`、面接官の `turn_id`、正解の `intents`、必要に応じて `relevant_record_ids` を指定する。レコード ID は `records/index.json` のものを使う。正解はモデルへの入力に含めず、各生成で対象発言までの実会話だけを参照する。

- **種別一致率**：タグ集合が完全一致した発言の割合。順序は問わない。
- **Recall@3 / Precision@3**：正解の検索レコードが1件以上ある設問でマクロ平均。Precision の分母は取得件数にかかわらず3。複合質問は質問内の順に検索結果を並べ、重複を除いた先頭3件を使う。
- `relevant_record_ids: []` は検索不要の正解で、不要な検索があったかを別集計。省略または `null` は検索の未採点。固定注入された資料と、モデルが実際に引用したレコードは検索順位には含めない。引用と回答文はリプレイで確認する。
- 生成失敗は別に集計する。取得結果が得られなかった正例は検索スコアを0とし、生成後半で失敗しても観測できたタグ・検索結果は採点する。

```sh
.venv/bin/python -m eval.runners.eval_full_interview \
  examples/workspaces/aoba-demo 2026-01-15_01-00-00-intro \
  --base-url http://127.0.0.1:8000/v1 --model YOUR_MODEL
```

CLI の出力は集計のみ。GUI と同様に `attempts.json` と `evaluations.json` をセッション内に作成・追記する。CLI 実行後にGUIで当該会話を開き直すと、評価履歴から個別の生成と採点結果を確認できる。GUI と CLI の同一セッションへの同時書き込みは避ける。
