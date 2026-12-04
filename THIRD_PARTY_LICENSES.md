# Third-Party Licenses

LiveDeck itself is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).

LiveDeck relies on the following open-source libraries, tools, and optional models. Their respective licenses and source repositories are listed below.

---

## Core Desktop Dependencies

| Package | License | Repository / Homepage |
| --- | --- | --- |
| **PySide6 (Qt for Python)** | LGPL-3.0-only (or GPL-2.0 / GPL-3.0) | https://pyside.org / https://code.qt.io/cgit/pyside/pyside-setup.git |
| **bunkai** | Apache-2.0 | https://github.com/megagonlabs/bunkai |
| **Janome** | Apache-2.0 | https://github.com/mocobeta/janome |
| **openai** | Apache-2.0 | https://github.com/openai/openai-python |
| **httpx** | BSD-3-Clause | https://github.com/encode/httpx |
| **pydantic** | MIT | https://github.com/pydantic/pydantic |
| **matplotlib** | PSF-based (Matplotlib License) | https://matplotlib.org |
| **PyYAML** | MIT | https://pyyaml.org |
| **huggingface-hub** | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| **keyring** | MIT | https://github.com/jaraco/keyring |
| **PyAudioWPatch** *(Windows only)* | MIT | https://github.com/s0d3s/PyAudioWPatch |

### Qt / PySide6 LGPL-3.0 Compliance Notice

LiveDeck uses **PySide6** and the **Qt 6** libraries under the terms of the **GNU Lesser General Public License version 3 (LGPL-3.0)**.

- Official portable desktop builds of LiveDeck are distributed in PyInstaller `onedir` mode, keeping Qt and PySide6 shared libraries dynamically linked as separate files inside the application directory so users can inspect or replace them with compatible versions.
- Complete corresponding source code for PySide6 and Qt is available from the Qt Project at https://download.qt.io/official_releases/qt/ and https://code.qt.io/cgit/pyside/pyside-setup.git.
- The full text of LGPL-3.0 is available at https://www.gnu.org/licenses/lgpl-3.0.txt.

---

## Bundled Tools (Portable Desktop Packages)

| Tool | License | Repository |
| --- | --- | --- |
| **uv** | Apache-2.0 OR MIT | https://github.com/astral-sh/uv |

The `uv` binary is bundled in portable desktop releases to optionally create an isolated local STT virtual environment (`stt-venv`) on demand.

---

## Optional Local STT Runtime Packages

The following packages are **not** bundled in the LiveDeck binary. They are installed on demand into a user-managed virtual environment (`stt-venv`) only when the user enables local speech-to-text:

| Package | License | Repository |
| --- | --- | --- |
| **PyTorch / torchaudio** | BSD-3-Clause | https://github.com/pytorch/pytorch |
| **qwen-asr** | Apache-2.0 | https://github.com/QwenLM/Qwen3-ASR |
| **faster-whisper** | MIT | https://github.com/SYSTRAN/faster-whisper |
| **silero-vad** | MIT | https://github.com/snakers4/silero-vad |
| **soundfile** | BSD-3-Clause | https://github.com/bastibe/python-soundfile |

---

## Optional Downloadable ASR Models

Pretrained model weights are downloaded directly from Hugging Face only when requested by the user:

| Model | License | Source |
| --- | --- | --- |
| **Qwen3-ASR (0.6B / 1.7B)** | Apache-2.0 | https://huggingface.co/Qwen |
| **Kotoba-Whisper v2.0** | Apache-2.0 | https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0 |
| **Whisper Large V3 Turbo** | MIT | https://huggingface.co/openai/whisper-large-v3-turbo |
