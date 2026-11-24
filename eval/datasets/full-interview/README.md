# 通し面接の評価データ

ケースごとに `workspace.json`、`documents/`、`records/`、`sessions/<session-id>/{session.json,conversation.jsonl}`、評価地点と期待する資料・意図を持つ `checkpoints.json` を配置する。会話は `cheetsheet.conversations.ConversationStore` で読み込める。評価地点はセッション ID と発言 ID の組で指定する。通し面接のデータと評価ランナーは別作業。
