# LDC のディレクトリ構成とワークスペースの配置

ラベル: `document`

状態: 設計上の決定。移行・ワークスペース機能は未実装。

## 本番

Linux では `$XDG_DATA_HOME/LDC/workspaces/<id>/`（未設定なら `~/.local/share/LDC/workspaces/<id>/`）。1ワークスペースは1応募先・面接向けの準備セットで、同じ設定で複数回起動できる。ディレクトリのIDは不変とし、会社名や「最終面接」などの表示名とは分ける。

```text
workspaces/<id>/
├── workspace.json   # 表示名、応募先ID、面接設定、形式バージョン
├── documents/       # ユーザー管理の原本（志望動機.md、会社資料.md、実績.md、基本設定.md 等）
└── records/         # 引用・検索用の構造化JSON。準備時に生成し、ユーザーも確認・微調整できる
```

原本と手修正したレコードは再準備時に黙って上書きしない。原本が更新されたら古い行参照をそのまま使わず、該当レコードの再確認を促す。実資料・APIキー・実面接の会話はリポジトリに入れない。通常の会話履歴や回答案の永続化は、この配置の決定には含めない。

## リポジトリと開発環境

```text
src/cheetsheet/       # アプリ本体。既存の GUI・コア・STT アダプター等
docs/                 # 設計、データ形式、開発手順
examples/workspaces/  # 手動でGUIを確認する架空のワークスペース
tests/
  unit/               # 単体動作
  integration/        # コンポーネント間の接続
  gui/                # 画面操作・出典表示等
  fixtures/           # 最小限の固定データ
eval/
  datasets/
    single-turn/      # 単問・短い文脈
    preparation/      # documents → records
    full-interview/   # 会話全文と評価地点
  runners/            # 評価実行コード
tools/                # 開発補助、音声確認、データ変換
artifacts/            # Git管理外：評価結果・ログ・取得データ
```

開発時は本番と同形式のワークスペースをパス指定（例: `--workspace`）で使い、編集・再生成時は見本のコピーに書く。CIは本番のXDGデータを参照しない。既存 `eval/retrieval/` は単問検索評価へ移し、旧来の回答文自動採点とは分ける。ファイル移動と機能変更を切り分ける。
