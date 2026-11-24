# 資料変換（`documents/ → records/index.json`）の隔離評価

外部コーディングエージェント（`pi` + `skills/ldc-prepare`）に対して、リポジトリ内部のコード・裏設定（`*-meta-setting.md`）・既存の `records/index.json`・正解ラベルを一切見せない隔離環境で、利用者の自然言語指示から `records/index.json` を生成させて採点する。

## 隔離の仕組み

`eval.runners.eval_preparation`（実装：`cheetsheet.prep_eval`）はケースごとに一時ディレクトリ `/tmp/ldc-prep-<case>-xxxx/` を作り、以下のみを配置する。

- `workspace/workspace.json` と `workspace/documents/*` のみ（`*-meta-setting.md`、`README.md`、既存の `records/index.json`、`sessions/` はコピーしない）
- `skills/ldc-prepare/` のクリーンコピー（スキルパスからもリポジトリの場所を悟らせない）

実行時は `bwrap` でリポジトリルートと `~/.pi/agent/sessions` を空の `tmpfs` でマスクしたうえで、`pi --mode json --print --no-session --no-context-files --no-extensions --no-mcp --no-prompt-templates --no-skills --skill <staged_skill>` を起動する。さらに出力された JSON イベント列を監査し、禁止パスへの参照や原本（`documents/`・`workspace.json`）の書き換えがあればゲート不合格にする。

## 実行例

```sh
.venv/bin/python -m eval.runners.eval_preparation \
  --provider openai-codex --model gpt-6.2-sol \
  --case niihama-beverage
```

全ケース（`aoba-demo`・`niihama-beverage`）を実行する場合は `--case` を省略する。結果は `artifacts/eval/preparation/` に保存される。ゲートを通過した出力でサンプルワークスペースの `records/index.json` を更新したい場合のみ `--write-back-workspace` を付ける。

## 評価指標

1. **ゲート検査（`passed_gate`）**：`isolation_ok`（外部参照なし）、`originals_untouched`（原本・設定の不変性、余計な一時ファイルなし）、`workspace_valid`（`Workspace.load_index()` によるハッシュ・抜粋・見出し・`target_id` 完全一致検証）、`dedup_ok`（`deduplicated_paths` に指定された重複ES等から余計なレコードを作っていないか）。
2. **スパン分割精度**：`exact_span`（`(path, first_line, last_line)` 完全一致の Precision / Recall / F1）、`body_span`（見出し行と空行を除いた本文行集合一致の F1）、`iou_span`（同一ファイル内の行 IoU ≥ 0.5 マッチングでの F1 と平均 IoU）。
3. **属性分類精度**：IoU マッチしたスパンに対する `kind_accuracy`・`mode_accuracy`・`target_id_accuracy`。
