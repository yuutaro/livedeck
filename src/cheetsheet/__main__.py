"""Run the desktop app from its source checkout."""

import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .audio import PulseCapture
from .gui import MainWindow
from .session import Session
from .stt_client import LocalSTT


def main():
    logging.basicConfig(level=logging.INFO)
    root = Path(__file__).resolve().parents[2]
    app = QApplication(sys.argv)
    stt = LocalSTT(root)
    capture = PulseCapture(stt.audio, stt.flush)
    session = Session(stt, capture)
    window = MainWindow(session)
    app.aboutToQuit.connect(session.close)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
