"""Run the desktop app from its source checkout."""

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path)
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    stt = LocalSTT(root)
    capture = PulseCapture(stt.audio, stt.flush)
    session = Session(stt, capture)
    window = MainWindow(session, workspace_path=args.workspace)
    app.aboutToQuit.connect(session.close)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
