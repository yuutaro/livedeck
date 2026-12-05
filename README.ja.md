<div align="center">

# LiveDeck

**話者分離リアルタイム文字起こし × 事前資料に基づく根拠付き回答要点（Talking Points）を提示する、ローカルファースト面接支援デスクトップアプリ**

[English](README.md) | 日本語

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Python 3.12–3.15](https://img.shields.io/badge/Python-3.12--3.15-3776AB.svg)](pyproject.toml)
[![Platform: Linux | Windows](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-lightgrey.svg)](#クイックスタート)

<br>

![LiveDeck リアルタイムデモ](docs/assets/demo_ja_readme.gif)

**[90秒ハイライトデモを見る (YouTube)](https://youtu.be/KvjmXq5ZGlU)** · **[20分間ノーカット模擬面接フル版を見る (YouTube)](https://youtu.be/dFk1d3AikT0)**

</div>

---

## LiveDeck の特徴

一般的なリアルタイム面接支援 AI は、本人の実体験に基づかない汎用的な台本を長文で生成し、しかも「実際に話していない AI 案」が次の会話文脈に混ざってしまう課題があります。

**LiveDeck** は次の設計でこの課題を解決します：

- **事前資料に基づく出典付き要点（Talking Points）** — 履歴書・ES・プロジェクトメモ・企業研究資料を構造化レコード化し、長文台本ではなく**出典（ファイル名・行番号 `L12–L28`）付きの簡潔な回答要点**を提示します。
- **実際に話した会話だけを文脈に引き継ぐ** — AI が出した提案は会話履歴から厳格に分離され、**本人が実際に口にした内容だけ**が次の質問や深掘りの文脈に使われます。
- **ハードウェアレベルの話者分離** — 相手の音声（システム出力ループバック）と自分のマイクを 2 チャンネルで物理分離して取得します。**Linux (PipeWire / PulseAudio)** と **Windows (WASAPI)** の双方に対応しています。
- **柔軟な STT / LLM バックエンド** — 音声認識（STT）は完全オフラインのローカル実行（**Qwen3-ASR** / **Whisper Large V3 Turbo** / **Kotoba-Whisper v2.0**）と OpenAI 互換 API（例：**OpenRouter** `qwen/qwen3-asr-1.7b`）のどちらにも対応。LLM も任意の OpenAI 互換エンドポイント（OpenAI / OpenRouter / vLLM / Ollama / LM Studio 等）に接続できます。
- **安全な認証情報管理** — API キーは OS の資格情報ストア（Keyring）に暗号化保存するか、環境変数（`LIVEDECK_LLM_API_KEY` / `LIVEDECK_STT_API_KEY`）で指定できます。`config.toml` に平文保存することはありません。
- **日英バイリンガル UI & パイプライン** — 画面 UI・プロンプト・対話処理のすべてが**日本語・英語**の両方に対応しています。

---

## 動作の仕組み

LiveDeck は面接官の発話区切り（または手動トリガー）に応じて、3 段階のリアルタイムパイプラインを実行します：

```mermaid
flowchart LR
    A["2ch 話者分離音声<br/>(ループバック + マイク)"] --> B["STT<br/>(ローカル / API)"]
    B --> C["Refiner<br/>(誤字整形・統合・分割)"]
    C --> D["Analyzer<br/>(意図分類・トピック遷移)"]
    D --> E["Retrieval + Responder<br/>(出典付き回答要点の提示)"]
```

1. **Refiner（整形）** — 生の音声認識チャンクの誤字・途切れを整形し、細切れ発話の統合や複数トピックの分割を行います。
2. **Analyzer（分析・ルーティング）** — 質問・深掘り・事務確認・相づちなどの意図分類、話題の切り替わり（トピック自動分割）、および実会話に基づく質問文の統合を行います。
3. **Retrieval + Responder（検索・要点生成）** — ワークスペースのインデックス済みレコードから根拠を検索し、クリックで原文抜粋を確認できる出典付き回答要点をストリーミング表示します。

---

## クイックスタート

### 方法 A：ポータブルデスクトップ版（おすすめ）

1. [**GitHub Releases**](https://github.com/yuutaro/livedeck/releases) からお使いの OS 向けアーカイブをダウンロードします：
   - **Linux**: `LiveDeck-<version>-linux-x86_64.tar.gz`
   - **Windows**: `LiveDeck-<version>-windows-x86_64.zip`
2. 展開して `LiveDeck`（Windows は `LiveDeck.exe`）を起動します。
3. 初回起動時の **セットアップウィザード** に沿って、LLM 接続先・STT 方式（API / ローカル）・サンプルワークスペースを設定すれば完了です。

### 方法 B：`pip` / `uv`（PyPI）からインストール

**Python 3.12〜3.15**（推奨: 3.14）が必要です（Linux でリアルタイム音声取得を使う場合は `pactl` / `parecord` を使用します）。

```bash
# uv を使う場合（推奨・分離環境へ導入）
uv tool install livedeck
livedeck

# pip を使う場合
pip install livedeck
livedeck
```

> PyPI 版でもアプリ内からローカル STT ランタイム（`stt-venv`）とモデルの導入が可能です（`PATH` 上に `uv` が必要です）。

### 方法 C：ソースコードから起動

**Python 3.12〜3.15**（推奨: 3.14）と [`uv`](https://github.com/astral-sh/uv) が必要です（Linux でリアルタイム音声取得を使う場合は `pactl` / `parecord` を使用します）。

```bash
git clone https://github.com/yuutaro/livedeck.git
cd livedeck
uv sync
uv run livedeck
```

### マイク不要でライブデモを体験する

通話アプリやマイクを用意しなくても、同梱の模擬面接デモですぐに全パイプラインを体験できます：

1. **セットアップウィザード** または **ワークスペース** タブから、サンプルワークスペース（**新浜飲料 — 日本語** または **英語**）を導入します。
2. アプリ内から対応するデモ音声パックをダウンロードします。
3. **面接** タブを開いて **デモ音声でライブ再生** を開始すると、リアルタイム文字起こし・トピック自動分割・出典付き回答要点の生成をそのまま確認できます。

---

## STT・LLM の設定

### LLM エンドポイント

任意の OpenAI 互換 Chat Completions API に対応しています：

- **クラウド API**: OpenAI, OpenRouter, Together, Fireworks など
- **ローカルサーバー**: vLLM, Ollama, LM Studio, llama.cpp server など
- **設定**画面で Base URL（`/v1` まで）、モデル ID、および各ステージの temperature（**Refiner** / **Analyzer** / **Responder**）を設定できます。
- API キーは設定画面（OS Keyring に安全に保存）または環境変数 `LIVEDECK_LLM_API_KEY` で指定します。

### 音声認識（STT）

**設定 → 音声認識（STT）** から 2 つのモードを選べます：

| モード | おすすめの用途 | セットアップ |
| --- | --- | --- |
| **API** | ローカル GPU なしで手軽に始めたい場合 | OpenAI 互換 Audio Transcriptions エンドポイント（例：OpenRouter `https://openrouter.ai/api/v1` + `qwen/qwen3-asr-1.7b`）と API キー（`LIVEDECK_STT_API_KEY`）を設定します。 |
| **ローカル** | 音声を一切外部送信せずオフライン処理したい場合 | アプリ内の **STT ランタイム＆モデル管理** から専用の `stt-venv` 構築とモデル（**Qwen3-ASR 0.6B / 1.7B**、**Whisper Large V3 Turbo**、**Kotoba-Whisper v2.0**）のダウンロードを行えます。 |

---

## 自分の事前資料でワークスペースを作る

1. **ワークスペース** タブで応募先や用途ごとのワークスペースを作成します。
2. ワークスペース内の `documents/` フォルダに、UTF-8 の `.md` / `.txt` 形式の資料（経歴書・ガクチカ・プロジェクト数値・企業研究メモ等）を配置します。
3. 必要に応じて面接方針・ペルソナ設定を編集します。
4. **資料を準備** を押して引用レコードを生成します（同梱のエージェントスキル [`skills/livedeck-prepare`](skills/livedeck-prepare) を使うと、より高精度な引用レコードを作成できます）。

---

## プライバシーと利用上の注意

- **録音ファイルはディスクに保存されません**。ローカル STT を使用する場合、生音声データが外部へ送信されることはありません。
- **外部 API への送信について**: 回答生成時（および API STT 利用時）には、会話の文字起こしテキストや検索された資料抜粋が設定先の API エンドポイントへ送信されます。機密情報・秘密保持契約（NDA）・面接先の利用ルールや相手の同意を確認のうえご使用ください。
- **自動発話・自動送信は行いません**: LiveDeck は閲覧専用のパーソナルキュー表示ツールであり、音声注入やメッセージ送信は一切行いません。

---

## 開発・評価

テスト依存を導入し、単体テストおよびヘッドレス Qt GUI テストを実行できます：

```bash
uv sync --extra test
QT_QPA_PLATFORM=offscreen uv run pytest -q
```

設定で **開発者ウィンドウ表示** を有効にすると **会話リプレイ＆評価** 機能が解放され、保存済みセッションのリプレイ、プロンプト・モデルの横並び比較、オフライン検索・意図分類ベンチマークを実行できます。

コントリビュート手順は [CONTRIBUTING.md](CONTRIBUTING.md) をご覧ください。

---

## ライセンス

LiveDeck は **GNU Affero General Public License v3.0 (AGPL-3.0)** の下で公開されています（全文は [LICENSE](LICENSE) を参照）。

サードパーティライブラリのライセンス表記（**PySide6 / Qt 6** の LGPL-3.0 準拠表記を含む）は [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) に記載しています。
