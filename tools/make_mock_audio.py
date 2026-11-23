"""Generate synthetic mock-interview audio with pyopenjtalk-plus (test only)."""

import argparse
from pathlib import Path
import wave

import numpy as np
import pyopenjtalk


LINES = {
    "question-a": "ラスターではなくラストを使った、プロジェクトエーの開発で、何が大変でしたか？",
    "answer-b": "実際には、プロジェクトビーで、パイソンを使って、新しいメンバーを教育することが大変でした。",
    "question-b": "その教育の際、どんな工夫をしましたか？",
    "question-b2": "新しいメンバーが学んだかどうか、どう確認しましたか？",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, text in LINES.items():
        samples, rate = pyopenjtalk.tts(text)
        with wave.open(str(args.output / f"{name}.wav"), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(np.clip(samples, -32768, 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
