"""Cross-platform monitor audio playback for demo/replay interviews with live mute toggle."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QProcess, QUrl

LOG = logging.getLogger(__name__)


class MonitorAudioPlayer(QObject):
    """Plays a WAV file through system speakers on Linux and Windows with mute support.

    Prefers `PySide6.QtMultimedia.QMediaPlayer` (supports instant mute/unmute without
    restarting playback). Falls back to `paplay` on Linux or `winsound` on Windows
    when QtMultimedia is unavailable.
    """

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._muted = False
        self._playing = False
        self._player = None
        self._audio_output = None
        self._fallback_proc: QProcess | None = None
        self._using_winsound = False
        self._init_qt_multimedia()

    def _init_qt_multimedia(self) -> None:
        if os.getenv('QT_QPA_PLATFORM', '').strip().lower() == 'offscreen':
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            audio_output = QAudioOutput(self)
            audio_output.setVolume(1.0)
            audio_output.setMuted(self._muted)
            player = QMediaPlayer(self)
            player.setAudioOutput(audio_output)
            self._audio_output = audio_output
            self._player = player
        except Exception as exc:
            LOG.debug('QtMultimedia unavailable, will use OS fallback: %s', exc)
            self._audio_output = None
            self._player = None

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._audio_output is not None:
            self._audio_output.setMuted(self._muted)
            return
        if self._muted and self._playing:
            self.stop()

    def start(self, wav_path: Path) -> None:
        self.stop()
        if not wav_path.is_file():
            return
        if self._player is not None and self._audio_output is not None:
            self._audio_output.setMuted(self._muted)
            self._player.setSource(QUrl.fromLocalFile(str(wav_path.resolve())))
            self._player.play()
            self._playing = True
            return
        if self._muted:
            return
        if sys.platform == 'win32':
            try:
                import winsound

                winsound.PlaySound(str(wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
                self._using_winsound = True
                self._playing = True
            except Exception as exc:
                LOG.debug('winsound playback failed: %s', exc)
        else:
            if self._fallback_proc is None:
                self._fallback_proc = QProcess(self)
            self._fallback_proc.start('paplay', [str(wav_path)])
            self._playing = True

    def stop(self) -> None:
        self._playing = False
        if self._player is not None:
            try:
                self._player.stop()
                self._player.setSource(QUrl())
            except Exception:
                pass
        if self._fallback_proc is not None and self._fallback_proc.state() != QProcess.ProcessState.NotRunning:
            self._fallback_proc.terminate()
            if not self._fallback_proc.waitForFinished(300):
                self._fallback_proc.kill()
                self._fallback_proc.waitForFinished(300)
        if self._using_winsound and sys.platform == 'win32':
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
            self._using_winsound = False
