#!/usr/bin/env python3
"""Build 1080p60 short highlight videos (1x real-time with audio) and optimized README GIFs.

Usage:
    QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/build_highlight_and_gif.py scripts/demo_highlight_en.json
    QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/build_highlight_and_gif.py scripts/demo_highlight_en.json --gif-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_demo_video import (  # noqa: E402
    BG_BEIGE,
    HEIGHT,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    RULE_HAIRLINE,
    RULE_STRONG,
    WIDTH,
    _font,
    _hline,
    render_outro_card,
)

# Dark-mode palette matching LiveDeck's native Qt UI (`src/livedeck/gui.py`)
DARK_BG = "#191e24"
DARK_INK_PRIMARY = "#f1f3f6"
DARK_INK_SECONDARY = "#aab3bf"
DARK_INK_WATERMARK = "#525d6b"
DARK_RULE = "#343d48"
DARK_ACCENT = "#605dff"
DARK_INDEX_TEXT = "#9b99ff"


def render_short_intro_card(cfg: dict, out_path: Path) -> None:
    sans = "Noto Sans CJK JP" if cfg.get("locale", "ja") == "ja" else "Noto Sans"
    intro = cfg["short_intro"]

    img = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    p.fillRect(0, 0, WIDTH, HEIGHT, QColor(BG_BEIGE))

    mx = 140
    content_w = WIDTH - 2 * mx

    p.setFont(_font(sans, 68, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(mx, 320, content_w, 120), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, cfg["app_name"])

    _hline(p, mx, WIDTH - mx, 464, RULE_STRONG, 2.0)

    p.setFont(_font(sans, 28, QFont.Weight.Normal))
    p.setPen(QColor(INK_SECONDARY))
    p.drawText(QRectF(mx, 500, content_w, 64), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, intro["tagline"])

    if intro.get("meta"):
        p.setFont(_font(sans, 18, QFont.Weight.Normal))
        p.setPen(QColor(INK_MUTED))
        p.drawText(QRectF(mx, 588, content_w, 44), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, intro["meta"])

    p.end()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))


def render_slate_card(
    cfg: dict,
    index_str: str,
    title: str,
    subtitle: str,
    out_path: Path,
    *,
    dark: bool = False,
) -> None:
    sans = "Noto Sans CJK JP" if cfg.get("locale", "ja") == "ja" else "Noto Sans"
    mono = "monospace"

    img = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    mx = 140
    content_w = WIDTH - 2 * mx

    if dark:
        p.fillRect(0, 0, WIDTH, HEIGHT, QColor(DARK_BG))

        # Subtle brand label top-right
        p.setFont(_font(sans, 18, QFont.Weight.DemiBold))
        p.setPen(QColor(DARK_INK_WATERMARK))
        p.drawText(
            QRectF(mx, 64, content_w, 36),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            cfg.get("app_name", "LiveDeck"),
        )

        # Index text (clean, no pill border)
        p.setFont(_font(mono, 24, QFont.Weight.DemiBold))
        p.setPen(QColor(DARK_INDEX_TEXT))
        p.drawText(
            QRectF(mx, 356, content_w, 44),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            index_str,
        )

        # Title
        p.setFont(_font(sans, 46, QFont.Weight.Bold))
        p.setPen(QColor(DARK_INK_PRIMARY))
        p.drawText(QRectF(mx, 412, content_w, 88), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

        # Hairline divider + brand accent bar
        _hline(p, mx, WIDTH - mx, 524, DARK_RULE, 1.5)
        _hline(p, mx, mx + 96, 524, DARK_ACCENT, 3.5)

        # Subtitle
        if subtitle:
            p.setFont(_font(sans, 24, QFont.Weight.Normal))
            p.setPen(QColor(DARK_INK_SECONDARY))
            p.drawText(
                QRectF(mx, 554, content_w, 64),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                subtitle,
            )
    else:
        p.fillRect(0, 0, WIDTH, HEIGHT, QColor(BG_BEIGE))

        p.setFont(_font(mono, 24, QFont.Weight.DemiBold))
        p.setPen(QColor(INK_MUTED))
        p.drawText(QRectF(mx, 360, content_w, 44), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, index_str)

        p.setFont(_font(sans, 44, QFont.Weight.Bold))
        p.setPen(QColor(INK_PRIMARY))
        p.drawText(QRectF(mx, 420, content_w, 84), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

        _hline(p, mx, WIDTH - mx, 526, RULE_HAIRLINE, 1.5)

        if subtitle:
            p.setFont(_font(sans, 23, QFont.Weight.Normal))
            p.setPen(QColor(INK_SECONDARY))
            p.drawText(QRectF(mx, 554, content_w, 56), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, subtitle)

    p.end()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))


def _run_ffmpeg(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def build_highlight_mp4(cfg: dict, out_dir: Path) -> Path:
    fps = int(cfg.get("fps", 60))
    pad_color = cfg.get("pad_color", "#191e24").lstrip("#")
    input_video = Path(cfg["input_video"]).resolve()
    cards_dir = out_dir / "cards"
    segs_dir = out_dir / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)

    intro_png = cards_dir / "short_intro.png"
    outro_png = cards_dir / "outro.png"
    render_short_intro_card(cfg, intro_png)
    render_outro_card(cfg, outro_png)

    segment_files: list[Path] = []
    fade = float(cfg.get("fade_s", 0.35))

    def _encode_still(png_path: Path, dur: float, out_seg: Path) -> None:
        vf = (
            f"fps={fps},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x{pad_color},format=yuv420p,"
            f"fade=t=in:st=0:d={fade:.2f},fade=t=out:st={max(0.0, dur - fade):.2f}:d={fade:.2f}"
        )
        _run_ffmpeg([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-loop", "1", "-t", f"{dur:.3f}", "-i", str(png_path),
            "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-shortest", str(out_seg),
        ])

    def _encode_clip(start_s: float, end_s: float, out_seg: Path) -> None:
        dur = end_s - start_s
        vf = (
            f"fps={fps},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x{pad_color},format=yuv420p,"
            f"fade=t=in:st=0:d={fade:.2f},fade=t=out:st={max(0.0, dur - fade):.2f}:d={fade:.2f}"
        )
        af = (
            f"afade=t=in:st=0:d={min(0.25, fade):.2f},"
            f"afade=t=out:st={max(0.0, dur - 0.35):.2f}:d=0.35"
        )
        _run_ffmpeg([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-ss", f"{start_s:.3f}", "-to", f"{end_s:.3f}", "-i", str(input_video),
            "-vf", vf, "-af", af,
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(out_seg),
        ])

    intro_seg = segs_dir / "00_intro.mp4"
    _encode_still(intro_png, float(cfg["short_intro"].get("duration_s", 4.0)), intro_seg)
    segment_files.append(intro_seg)

    slate_dur = float(cfg.get("slate_duration_s", 1.6))
    for i, scene in enumerate(cfg["highlight_scenes"], 1):
        slate_png = cards_dir / f"slate_{i:02d}.png"
        render_slate_card(cfg, scene["index"], scene["title"], scene.get("subtitle", ""), slate_png)
        slate_seg = segs_dir / f"{i:02d}a_slate.mp4"
        _encode_still(slate_png, slate_dur, slate_seg)
        segment_files.append(slate_seg)

        clip_seg = segs_dir / f"{i:02d}b_clip.mp4"
        _encode_clip(float(scene["start_s"]), float(scene["end_s"]), clip_seg)
        segment_files.append(clip_seg)

    outro_seg = segs_dir / "99_outro.mp4"
    _encode_still(outro_png, float(cfg.get("outro_duration_s", 6.0)), outro_seg)
    segment_files.append(outro_seg)

    concat_list = segs_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{seg.resolve()}'" for seg in segment_files) + "\n",
        encoding="utf-8",
    )
    out_mp4 = out_dir / cfg["highlight_filename"]
    _run_ffmpeg([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    return out_mp4


def build_readme_gif(cfg: dict, out_dir: Path) -> tuple[Path, Path]:
    gif_cfg = cfg["readme_gif"]
    width = int(gif_cfg.get("width", 1080))
    fps = int(gif_cfg.get("fps", 10))
    speed = float(gif_cfg.get("speed", 1.25))
    slate_dur = float(gif_cfg.get("slate_duration_s", 1.2))
    pad_color = cfg.get("pad_color", "#191e24").lstrip("#")
    input_video = Path(cfg["input_video"]).resolve()

    cards_dir = out_dir / "gif_cards"
    segs_dir = out_dir / "gif_segments"
    segs_dir.mkdir(parents=True, exist_ok=True)

    height = int(round(width * 9 / 16))
    if height % 2:
        height += 1

    seg_files: list[Path] = []
    for i, cut in enumerate(gif_cfg["cuts"], 1):
        slate_png = cards_dir / f"gif_slate_{i:02d}.png"
        render_slate_card(cfg, cut["index"], cut["title"], cut.get("subtitle", ""), slate_png, dark=True)
        s_seg = segs_dir / f"{i:02d}a_slate.mp4"
        _run_ffmpeg([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-loop", "1", "-t", f"{slate_dur:.3f}", "-i", str(slate_png),
            "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-an",
            str(s_seg),
        ])
        seg_files.append(s_seg)

        c_seg = segs_dir / f"{i:02d}b_cut.mp4"
        vf = (
            f"setpts=PTS/{speed:.4f},fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x{pad_color},format=yuv420p"
        )
        _run_ffmpeg([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-ss", f"{float(cut['start_s']):.3f}", "-to", f"{float(cut['end_s']):.3f}",
            "-i", str(input_video),
            "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-an",
            str(c_seg),
        ])
        seg_files.append(c_seg)

    concat_list = segs_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{seg.resolve()}'" for seg in seg_files) + "\n",
        encoding="utf-8",
    )
    out_mp4 = out_dir / gif_cfg["mp4_filename"]
    _run_ffmpeg([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-movflags", "+faststart",
        str(out_mp4),
    ])

    out_gif = out_dir / gif_cfg["gif_filename"]
    _run_ffmpeg([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", str(out_mp4),
        "-lavfi", (
            f"fps={fps},format=rgb24,split[s0][s1];"
            f"[s0]palettegen=max_colors=192:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
        ),
        "-loop", "0",
        str(out_gif),
    ])
    return out_gif, out_mp4


def main() -> int:
    parser = argparse.ArgumentParser(description="Build LiveDeck short highlight video and README GIF.")
    parser.add_argument("config", type=Path, help="Path to JSON highlight/GIF config")
    parser.add_argument("--highlight-only", action="store_true")
    parser.add_argument("--gif-only", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    _app = QGuiApplication(sys.argv)

    if not args.gif_only:
        mp4 = build_highlight_mp4(cfg, out_dir)
        print(f"Highlight MP4: {mp4} ({mp4.stat().st_size / 1024 / 1024:.1f} MB)")
    if not args.highlight_only:
        gif, gif_mp4 = build_readme_gif(cfg, out_dir)
        print(f"README GIF   : {gif} ({gif.stat().st_size / 1024 / 1024:.1f} MB)")
        print(f"README MP4   : {gif_mp4} ({gif_mp4.stat().st_size / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
