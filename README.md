<div align="center">

# LiveDeck

**Local-first real-time interview cue deck with speaker-separated transcription and grounded talking points.**

English | [日本語](https://github.com/yuutaro/livedeck/blob/master/README.ja.md)

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://github.com/yuutaro/livedeck/blob/master/LICENSE)
[![Python 3.12–3.15](https://img.shields.io/badge/Python-3.12--3.15-3776AB.svg)](https://github.com/yuutaro/livedeck/blob/master/pyproject.toml)
[![Platform: Linux | Windows](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-lightgrey.svg)](#quick-start)

<br>

![LiveDeck real-time demo](https://raw.githubusercontent.com/yuutaro/livedeck/master/docs/assets/demo_en_readme.gif)

**[Watch 90s Highlight Demo (YouTube)](https://youtu.be/powx3Ib3SyU)** · **[Watch Full 20-min Uncut Mock Interview (YouTube)](https://youtu.be/yS8BnaSJNBU)**

</div>

---

## Why LiveDeck?

Most real-time AI interview assistants generate generic scripts that do not match your actual experience — and contaminate future suggestions with answers you never actually spoke.

**LiveDeck** takes a different approach:

- **Grounded in your own materials** — Indexes your resume, project notes, and preparation documents into structured records, returning concise **talking points with exact source citations** (`file:L12–L28`), not wall-of-text scripts.
- **Real conversation only** — AI cues are strictly isolated from conversation history. Only what you *actually say* carries forward into subsequent turns.
- **Hardware-level speaker separation** — Captures the interviewer's audio (system loopback) and your microphone on two separate channels on **Linux (PipeWire / PulseAudio)** and **Windows (WASAPI)**.
- **Flexible STT & LLM backends** — Run speech-to-text completely offline on your GPU/CPU (**Qwen3-ASR**, **Whisper Large V3 Turbo**, **Kotoba-Whisper v2.0**) *or* use any OpenAI-compatible transcription API (e.g., **OpenRouter** `qwen/qwen3-asr-1.7b`). Connect any OpenAI-compatible LLM endpoint (OpenAI, OpenRouter, vLLM, Ollama, LM Studio, etc.).
- **Secure credential storage** — API keys are stored in your OS credential store (Keyring) or read from environment variables (`LIVEDECK_LLM_API_KEY`, `LIVEDECK_STT_API_KEY`) — never saved in plaintext to `config.toml`.
- **Bilingual UI & pipeline** — Full **English** and **Japanese** interface and language-aware dialogue processing.

---

## How It Works

LiveDeck runs a 3-stage real-time pipeline triggered automatically on speech pauses (or manually on demand):

```mermaid
flowchart LR
    A["Dual-Channel Audio<br/>(Loopback + Mic)"] --> B["STT<br/>(Local or API)"]
    B --> C["Refiner<br/>(Clean, Merge, Split)"]
    C --> D["Analyzer<br/>(Intent & Topic Routing)"]
    D --> E["Retrieval + Responder<br/>(Talking Points & Citations)"]
```

1. **Refiner** — Cleans up raw ASR chunks, merges fragmented utterances, and splits multi-topic turns.
2. **Analyzer** — Classifies the interviewer's intent (question, follow-up, logistics, backchannel, etc.), tracks topic shifts, and resolves context from what was actually spoken.
3. **Retrieval + Responder** — Searches your workspace's indexed records for the relevant evidence and streams concise, grounded talking points with clickable source citations.

---

## Quick Start

### Option A: Portable Desktop App (Recommended)

1. Download the latest archive for your OS from [**GitHub Releases**](https://github.com/yuutaro/livedeck/releases):
   - **Linux**: `LiveDeck-<version>-linux-x86_64.tar.gz`
   - **Windows**: `LiveDeck-<version>-windows-x86_64.zip`
2. Extract the archive and launch `LiveDeck` (or `LiveDeck.exe` on Windows).
3. Follow the built-in **First-Run Setup Wizard** to configure your LLM endpoint, STT mode (API or Local), and sample workspace.

### Option B: Install via `pip` / `uv` (PyPI)

Requires **Python 3.12–3.15** (3.14 recommended). On Linux, `pactl` and `parecord` (PipeWire/PulseAudio) are used for live audio capture.

```bash
# With uv (recommended — isolated tool environment)
uv tool install livedeck
livedeck

# Or with pip
pip install livedeck
livedeck
```

> Local STT models and the isolated `stt-venv` can still be set up from inside the app (requires `uv` on `PATH` when installed via PyPI).

### Option C: Run from Source

Requires **Python 3.12–3.15** (3.14 recommended) and [`uv`](https://github.com/astral-sh/uv). On Linux, `pactl` and `parecord` (PipeWire/PulseAudio) are used for live audio capture.

```bash
git clone https://github.com/yuutaro/livedeck.git
cd livedeck
uv sync
uv run livedeck
```

### Try the Built-in Demo (No Microphone Needed)

You can experience the full live pipeline immediately without a call or microphone:

1. In the **Setup Wizard** or **Workspaces** tab, install the built-in sample workspace (**Niihama Beverage — EN** or **JA**).
2. Download the matching demo audio pack directly from inside the app.
3. Open the **Interview** tab and start **Live Demo Playback** to watch real-time transcription, topic tracking, and cited talking points run live.

---

## STT & LLM Configuration

### LLM Endpoint

LiveDeck works with any OpenAI-compatible Chat Completions API:

- **Cloud APIs**: OpenAI, OpenRouter, Together, Fireworks, etc.
- **Local servers**: vLLM, Ollama, LM Studio, llama.cpp server.
- Configure the Base URL (ending in `/v1`), Model ID, and optional per-stage temperatures (**Refiner**, **Analyzer**, **Responder**) in **Settings**.
- Supply the API key in Settings (stored in your OS Keyring) or via `LIVEDECK_LLM_API_KEY`.

### Speech-to-Text (STT)

Choose between two modes in **Settings → Speech-to-Text**:

| Mode | Best For | Setup |
| --- | --- | --- |
| **API** | Fast setup without a local GPU | Enter an OpenAI-compatible Audio Transcriptions endpoint (e.g., OpenRouter `https://openrouter.ai/api/v1` with `qwen/qwen3-asr-1.7b`) and API key (`LIVEDECK_STT_API_KEY`). |
| **Local** | Offline, zero-audio-upload privacy | Use the in-app **STT Runtime & Model Manager** to create an isolated `stt-venv` and download **Qwen3-ASR (0.6B / 1.7B)**, **Whisper Large V3 Turbo**, or **Kotoba-Whisper v2.0**. |

---

## Preparing Your Own Workspace

1. Open the **Workspaces** tab and create a new workspace (e.g., per company or role).
2. Drop your UTF-8 `.md` or `.txt` preparation notes (resume, STAR stories, project metrics, company research) into the workspace's `documents/` folder.
3. Edit the interview policy / persona settings if needed.
4. Click **Prepare Materials** to build the citation index — or use the bundled agent skill in [`skills/livedeck-prepare`](https://github.com/yuutaro/livedeck/tree/master/skills/livedeck-prepare) with your coding agent for curated, high-precision records.

---

## Privacy & Ethical Use

- **No audio recordings are saved to disk** during live sessions. When using Local STT, raw audio never leaves your machine.
- **External API transmission**: When generating talking points (or using API STT), conversation transcripts and retrieved document excerpts are sent to the API endpoints you configure. Verify that your documents and environment comply with applicable privacy rules, NDAs, and interview policies before use.
- **No automated speaking or messaging**: LiveDeck is a read-only personal cue display. It never injects audio or sends messages on your behalf.

---

## Development & Evaluation

Install test dependencies and run the unit + headless Qt GUI test suite:

```bash
uv sync --extra test
QT_QPA_PLATFORM=offscreen uv run pytest -q
```

Enabling **Developer Views** in Settings unlocks the **Conversation Replay & Evaluation** views for replaying recorded sessions, comparing prompts/models side-by-side, and running offline retrieval/intent benchmarks.

See [CONTRIBUTING.md](https://github.com/yuutaro/livedeck/blob/master/CONTRIBUTING.md) for contribution guidelines.

---

## License

LiveDeck is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](https://github.com/yuutaro/livedeck/blob/master/LICENSE) for the full text.

Third-party library attributions (including **PySide6 / Qt 6** LGPL-3.0 compliance notices) are listed in [THIRD_PARTY_LICENSES.md](https://github.com/yuutaro/livedeck/blob/master/THIRD_PARTY_LICENSES.md).
