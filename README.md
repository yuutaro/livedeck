# 面接チートシート

日本語の面接を聞き取り、相手が質問を終えたときにボタンを1回押すと、実際の会話と事前資料に基づく回答案を表示するデスクトップアプリです。AI の案は会話履歴とは別に扱います。次の質問には本人が実際に話した内容だけが引き継がれます。発話の種類ごとに参照資料と回答方針を切り替えます。面接前の資料準備・引用レコードの確認は [ワークスペースの使い方](docs/workspaces.md) を参照してください。意図ごとの処理は [発話意図ルーティング](docs/intent-routing-design.md) に記載しています。

[コア機能要件](docs/core-requirements.md) · [周辺機能要件](docs/peripheral-requirements.md)

## 初回準備

対象は CachyOS の PipeWire/PulseAudio 互換環境、NVIDIA GPU（検証機は RTX 4070 Ti SUPER）、Python 3.12。`uv`、`pactl`、`parecord`、CUDA 12.8 対応の NVIDIA ドライバーが必要です。以下はリポジトリのルートで実行します。パッケージは専用仮想環境に入り、システム Python は変更しません。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'
uv venv --python 3.12 .venv-stt
uv pip install --python .venv-stt/bin/python 'torch==2.9.1' -r stt/requirements.txt
.venv-stt/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

固定の Kotoba-Whisper v2.0（重み約 1.5 GiB）を手動で取得します。ワーカーはローカルの `safetensors` を読み、起動時にネットから取得しません。

```sh
.venv-stt/bin/hf download kotoba-tech/kotoba-whisper-v2.0 \
  --revision 7eb575277d18909a4af8a24e3ae8cce2e99794ae \
  --include '*.json' merges.txt model.safetensors \
  --local-dir models/kotoba-whisper-v2.0
```

## 起動して使う

```sh
./launch.sh
```

アプリメニューやデスクトップのショートカットから起動する場合は、実行コマンドにこの `launch.sh` の絶対パスを指定できます。ターミナルからは `.venv/bin/python -m cheetsheet` でも起動できます。

1. **設定**の「相手の音声」と「本人のマイク」は、どちらも **システムデフォルト** から始められます。「相手の音声」のデフォルトは既定のスピーカー／ヘッドホンで鳴る音全体です。Discord など特定のアプリに絞るには、アプリで音を再生して **音声一覧を更新** を押し、該当する再生ストリームを選びます。ウィンドウやタブを選ぶ方式ではなく、ブラウザーがタブを別の音声ストリームとして公開しない場合はタブ単位で選べません。再生ストリームの選択は起動ごとに行います。スピーカーからマイクへの回り込みを避けるには、ヘッドホンを使用してください。
2. 外部 LLM のベース URL（`/v1` まで）とモデル ID を確認します。検証した大学の接続先は `http://127.0.0.1:8000/v1`、モデルは `nvidia/Qwen3.6-35B-A3B-NVFP4`。アクセス経路はアプリ外で準備し、認証不要ならキーは空欄で構いません。API キーは設定画面で入力するか `OPENAI_API_KEY` を渡せますが、アプリは保存しません。この Qwen では対応する推論モード無効化をオンにします。他の API がこのオプションに非対応ならオフにしてください。
3. **ワークスペース**タブで応募先ごとのワークスペースを作成または選択します。面接画面の「ワークスペース管理」からも移動できます。`documents/` に UTF-8 の `.md` / `.txt` を置き、「面接設定を開く」で方針を編集します。「資料を準備」で引用レコードを作り、面接画面で準備済みになったことを確認します。ワークスペースを選ばずに面接することもできます。以前のバージョンで保存した用途別の資料・方針は、未選択時の設定として引き続き使われます。
4. **面接**タブで、文字起こしの準備完了後に **面接を開始**。既定では、相手の音声が約 0.9 秒途切れると回答案を自動生成します。待たずに生成したいときは **今すぐ回答案を生成** を1回押します。すでに確定待ち・生成中なら重複実行しません。発話途中の長い間や相づちでも発火し得るので、必要なら設定で自動生成をオフにしてください。確定発言、暫定発言、AI の案は別表示です。出典の行を選ぶと元のパスと抜粋を読めます。
5. 回答案は相手に自動送信・読み上げされません。自分で話した内容は操作なしで認識されます。**面接を終了**を押すと音声取得が止まり、その回の表示は残ります。次回の面接を開始すると表示と会話をリセットします。ウィンドウを閉じると文字起こしワーカーも完全に終了します。

音声はローカルで処理し、録音ファイルは作りません。回答生成時は実際の会話、設定、検索された資料の抜粋を設定先 API に送ります。送信してよい環境・資料か確認し、相手の同意や面接の利用ルールに従ってください。

## 保存済み会話のリプレイ（開発者モード）

設定で開発者モードを有効にすると **会話リプレイ** タブが表示されます。「保存済み会話」では面接と共通のワークスペースを使います。「ワークスペース管理」でワークスペースタブを開き、会話の取り込みやワークスペースの切り替えを行えます。リプレイに戻り、一覧から会話を選んで「会話を開く」を押します。

タイムラインの「生成」を押すと、その発言だけが新しい結果に切り替わります。回答欄の「試行」から、その発言の判定・回答案・出典を切り替えられます。会話を開き直すと、各発言の最新試行を表示します。

「温度」は回答生成だけに適用します。「API 既定」では temperature を送信せず、接続先の既定値を使います。個別生成でも一括生成でも同じ会話を使い、過去の AI 案は入力に加えません。

結果は `sessions/<session-id>/attempts.json` 1つに保存し、`attempts` 内の発言 ID ごとの配列に試行を追記します。一括生成した試行には共通の `batch_id` が付きます。元の `conversation.jsonl` と評価用の `checkpoints.json` は変更しません。旧 `runs/`・`replays/` は読み込みません。

### 通し面接の評価

会話リプレイで評価用の `checkpoints.json` がある会話を開き、**評価を実行**を押すと、ラベル付きの面接官発言だけを順に生成・採点します。タイムライン上部に集計が出ます。各発言を選ぶと、種別の判定と正解、正解レコード、検索上位3件、実際の引用と回答案を確認できます。回答文そのものは自動採点しません。

試行は `attempts.json` に、評価時点の正解・指標・試行 ID・モデル設定等は同じセッションの `evaluations.json` に保存します。履歴のセレクターで過去の評価や手動試行に切り替えられます。会話やラベルの原本は書き換えません。GUI と CLI は同じ生成・採点処理を使います。実行例と指標の定義は [通し面接の評価データ](eval/datasets/full-interview/README.md) を参照してください。

## 模擬面接と動作確認

本番前に、ヘッドホンを使って普段の通話アプリで模擬面接を行ってください。たとえば事前資料に「A: Rust で研究用 UI を設計」「B: Python 演習と手順書を作って新メンバーを教育」を用意し、相手に「研究で苦労したことは？」と聞いてもらいます。AI 案とは別に B の話をして、「どんな工夫をしましたか？」で自動生成を待ちます。手動操作も確認するなら、設定で自動生成をオフにして開始し、質問ごとに生成ボタンを押します。以下を確認します。

- 相手の声は「面接官」、自分の声は「自分」に出る。質問末尾、プロジェクト名、技術用語に問題がない。
- 前回の AI 案が会話に混ざらず、次の案が B の実発言を踏まえている。出典から B の該当箇所を読める。
- 画面下の「区切りから」の確定・一文・完了時間を確認する。「一文」は文末記号のある最初の文の目安で、内容を人が確認する。短い質問を複数回試す。
- ウィンドウ終了後に、今回の起動による `cheetsheet.stt_worker` が残らない（`pgrep -af '[c]heetsheet.stt_worker'`）。

結果を共有する場合、録音・文字起こし・資料そのものは不要です。以下だけで判定できます。

| 確認項目 | 記録すること |
| --- | --- |
| 話者分離 | 相手・本人が正しい欄に出たか、相手の声がマイク側にも出たか |
| 文字起こし | 3問の末尾が残ったか。誤認識があれば公開できる用語だけを記載 |
| 回答案 | 本人の B が次の案と出典に反映され、前回の AI 案が混ざらなかったか |
| 速度 | 3問分の確定・一文・完了時間。最初の一文が実際に使える内容だったか |
| 停止 | 「面接を終了」で聞き取りが止まるか。ウィンドウを閉じるとワーカーも終了したか |

開発用の再実行コマンド：

```sh
QT_QPA_PLATFORM=offscreen CHEETSHEET_SCREENSHOTS=artifacts .venv/bin/python -m pytest -q
.venv/bin/python tools/smoke_capture.py
.venv/bin/python tools/smoke_stt.py artifacts/jsut-sample.wav
```

`smoke_capture.py` は既定の物理マイクと出力モニターからサンプル数だけを確認し、音声を保存しません。`smoke_stt.py` は 16 kHz mono PCM16 WAV が必要です。検証に使った JSUT 公開サンプルは以下で用意できます。

```sh
mkdir -p artifacts
curl -fL https://huggingface.co/datasets/japanese-asr/ja_asr.jsut_basic5000/resolve/main/sample.flac -o artifacts/jsut-sample.flac
ffmpeg -i artifacts/jsut-sample.flac -ac 1 -ar 16000 artifacts/jsut-sample.wav
```

物理マイクを使わず、合成音声だけを送る結合テストも実行できます。`paplay` を使い、一時的な PipeWire 音源を作って終了時に削除します。下記では大学 API に架空の会話と資料だけを送信します。

```sh
uv venv --python 3.12 .venv-fixtures
uv pip install --python .venv-fixtures/bin/python pyopenjtalk-plus==0.4.1.post10
.venv-fixtures/bin/python tools/make_mock_audio.py artifacts/mock-interview
QT_QPA_PLATFORM=offscreen env -u OPENAI_API_KEY .venv/bin/python tools/smoke_desktop.py \
  artifacts/mock-interview http://127.0.0.1:8000/v1 nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --disable-qwen-thinking --screenshot artifacts/mock-interview.png
```

対象機での合成音声テストでは、質問終了から一文が画面に出るまで 0.33〜0.65 秒（3問）。質問末尾と B の実回答は認識され、B の出典付き回答が表示されました。一方、文字起こしで「パイソン」が「タイソン」になりました。合成音声による値であり、通話相手の声や物理マイクでの精度・速度を保証するものではありません。`--auto` を追加すると自動生成を検証し、再生終了から一文の表示まで（無音待ち込み）も計測します。画面の「区切りから」は自動トリガー後の時間なので、無音待ちを含みません。

### アノテーション付き音声で STT 評価

[IngCrowd Japanese Themed Casual Conversation Corpus](https://huggingface.co/datasets/IngCrowd/japanese-themed-dialogue)（CC BY-NC 4.0、非商用）を使います。人手で時刻付き文字起こしが付いた自然な二人の雑談であり、採用面接そのものではありません。データはコミットせずローカルで処理し、LLM API へ送りません。

```sh
mkdir -p artifacts/ingcrowd
session=japanese-themed-dialogue01
base=https://huggingface.co/datasets/IngCrowd/japanese-themed-dialogue/resolve/e2eed8769400269f20821deb0e47e68b40012e8b
for f in "$session.eaf" "${session}_individual_audio1.wav" "${session}_individual_audio2.wav"; do
  curl -fL "$base/$session/$f" -o "artifacts/ingcrowd/$f" || exit 1
done
.venv/bin/python -m eval.runners.eval_stt artifacts/ingcrowd/japanese-themed-dialogue01.eaf \
  --limit 12 --json artifacts/stt-eval.json --max-p95-ms 1000
```

注釈区間を一つずつ実時間の速度で GPU ワーカーへ送り、区間末尾で `flush` を要求します。CER（文字誤り率、空白・句読点・全角半角などを正規化）、末尾4文字の一致率、`flush` 要求から双方の確定が済んだ応答までの p50 / p95 / 最大値を出します。末尾一致は語尾を厳密に比較する目安で、違いのすべてが音切れではありません。`--max-p95-ms` を指定すると超過時に失敗します。既定の12区間は小規模な回帰試験であり、会話全体の重なりや自動区切り精度の評価ではありません。回答の使いやすさ、物理マイクの音漏れ、使い勝手は別途確認してください。

### 発話検出 (Silero VAD) の比較

既存環境では `uv pip install --python .venv-stt/bin/python -r stt/requirements.txt` で追加依存を入れて再起動してください。Silero VAD は STT ワーカー内で CPU 上で動作し、発話のない断片を除外します。文字列で特定の語を消す処理ではありません。

```sh
.venv/bin/python -m eval.runners.eval_vad_replay artifacts/ingcrowd/japanese-themed-dialogue01.eaf
```

同一の話者別音声で従来の音量判定と Silero を比較し、両方の認識イベントを `artifacts/ingcrowd/kotoba-{rms,silero}-events.jsonl` に保存します。約11分の会話1本では「ごめん」のある確定区間が 13→1、注釈記号を含む正規化済み文字誤り率が 26.79%→24.35% でした。このコマンドはバッチ処理であり、リアルタイム遅延は測定しません。

### GUI で IngCrowd の文字起こしを試す

上記の取得手順で話者別 WAV を `artifacts/ingcrowd/` に置き、アプリの面接タブで **テスト（IngCrowd）** を押します。話者1を面接官、話者2を自分として元の速度で入力し、通常と同じ会話欄に表示します。スピーカーには再生せず、物理マイクや LLM API も使いません。最後まで進めると末尾を確定し、途中でやめる場合は **停止** を押します。いずれも会話欄の結果は残ります。

### 文字起こし表示の区切り評価

文字起こしや LLM に渡す会話は変えず、表示時だけ短い間の同一話者の区間をつなぎます。相づちの後に同じ発話が続く場合は、相づちを時系列に残したまま、次の行を発言の続きとして表示します。既存の句読点をもとにした文の分割には Bunkai を使い、語句や句読点は足しません。

```sh
.venv/bin/python -m eval.runners.eval_transcript_layout \
  artifacts/ingcrowd/japanese-themed-dialogue01.eaf \
  artifacts/ingcrowd/display-block-boundaries.reviewed.jsonl \
  --json artifacts/ingcrowd/transcript-layout-eval.json
```

評価するのは、手元の確認済み JSONL にラベルがある89境界での「発言ブロックをつなぐ／分ける」判断です。EAF の注釈を固定入力とし、従来の「区間ごとに分ける」方式と比較します。ラベルのない区間や文内部の改行、実 STT の誤認識・暫定の上書きはこのスコアに含めません。データと採点レポートはローカルの `artifacts/` に保存します。
