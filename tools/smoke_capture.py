"""Check live dual-source capture through the cutoff without saving/audio decoding."""

import argparse
import subprocess

from PySide6.QtCore import QCoreApplication, QTimer

from cheetsheet.audio import PulseCapture


def pactl(action: str) -> str:
    return subprocess.check_output(["pactl", action], text=True, timeout=2).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor")
    parser.add_argument("--microphone")
    args = parser.parse_args()
    monitor = args.monitor or pactl("get-default-sink") + ".monitor"
    microphone = args.microphone or pactl("get-default-source")
    app = QCoreApplication([])
    counts = {"i": 0, "u": 0}
    ends = {}
    cuts = []
    errors = []

    def send(speaker, start, pcm):
        count = len(pcm) // 2
        counts[speaker] += count
        ends[speaker] = start + count
        return True

    def flush(frame, request_id):
        cuts.append((frame, request_id))
        app.quit()
        return True

    capture = PulseCapture(send, flush)
    capture.ready.connect(lambda: QTimer.singleShot(300, lambda: capture.request_cut(1)))
    capture.failed.connect(lambda message: (errors.append(message), app.quit()))
    QTimer.singleShot(4000, app.quit)
    capture.start(monitor, microphone)
    try:
        app.exec()
    finally:
        capture.stop()
    if len(cuts) != 1 or min(counts.values()) <= 0 or errors or any(end != cuts[0][0] for end in ends.values()):
        raise SystemExit(f"Capture smoke failed: {counts}, {cuts}, {errors}")
    print(f"Frames through cutoff: i={counts['i']}, u={counts['u']}, cutoff={cuts[0][0]}")


if __name__ == "__main__":
    main()
