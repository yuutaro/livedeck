#!/usr/bin/env python3
"""Build 1080p60 YouTube demo videos (minimal editorial intro/outro cards + padded uncut recording + chapters).

Usage:
    # Preview intro/outro cards and YouTube description only (fast)
    .venv/bin/python scripts/build_demo_video.py scripts/demo_video_ja.json --cards-only

    # Render full 1080p60 MP4
    .venv/bin/python scripts/build_demo_video.py scripts/demo_video_ja.json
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
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QPainter,
    QPen,
)

WIDTH = 1920
HEIGHT = 1080

# Minimal warm off-white (beige-tinted paper) editorial palette — no rounded cards, no badges
BG_BEIGE = "#F5F2EA"
INK_PRIMARY = "#181816"
INK_SECONDARY = "#4A4741"
INK_MUTED = "#7D786E"
RULE_STRONG = "#181816"
RULE_HAIRLINE = "#D6D0C4"
SURFACE_SUBTLE = "#ECE7DC"


def _font(family: str, pt: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont(family, pt)
    f.setWeight(weight)
    f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return f


def _hline(p: QPainter, x1: float, x2: float, y: float, color: str = RULE_HAIRLINE, width: float = 1.0) -> None:
    p.setPen(QPen(QColor(color), width))
    p.drawLine(int(round(x1)), int(round(y)), int(round(x2)), int(round(y)))


def _vline(p: QPainter, x: float, y1: float, y2: float, color: str = RULE_HAIRLINE, width: float = 1.0) -> None:
    p.setPen(QPen(QColor(color), width))
    p.drawLine(int(round(x)), int(round(y1)), int(round(x)), int(round(y2)))


def _generate_qr(url: str, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "qrencode",
            "-t", "PNG",
            "-s", "14",
            "-m", "2",
            "--foreground", INK_PRIMARY.lstrip("#"),
            "--background", BG_BEIGE.lstrip("#"),
            "-o", str(out_png),
            url,
        ],
        check=True,
    )
    return out_png


def render_intro_card(cfg: dict, out_path: Path) -> None:
    app_name = cfg["app_name"]
    intro = cfg["intro"]
    sans = "Noto Sans CJK JP" if cfg.get("locale", "ja") == "ja" else "Noto Sans"
    mono = "monospace"

    img = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    p.fillRect(0, 0, WIDTH, HEIGHT, QColor(BG_BEIGE))

    mx = 104
    content_w = WIDTH - 2 * mx

    # Title block (no decorative top kicker)
    p.setFont(_font(sans, 54, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(mx, 88, content_w, 96), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, app_name)

    p.setFont(_font(sans, 22, QFont.Weight.Normal))
    p.setPen(QColor(INK_SECONDARY))
    p.drawText(QRectF(mx, 192, content_w, 44), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, intro["subtitle"])

    # Strong structural horizontal rule
    _hline(p, mx, WIDTH - mx, 268, RULE_STRONG, 2.0)

    # Two-column grid separated by a single vertical hairline
    col_top = 316
    col_bottom = 944
    gutter = 64
    col_w = (content_w - gutter) / 2
    left_x = mx
    mid_x = mx + col_w + gutter / 2
    right_x = mx + col_w + gutter

    _vline(p, mid_x, col_top, col_bottom, RULE_HAIRLINE, 1.0)

    # Left column: UI Overview
    p.setFont(_font(sans, 23, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(left_x, col_top, col_w, 42), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, intro["left_section_title"])

    y = col_top + 86
    for idx, item in enumerate(intro["left_items"]):
        if idx > 0:
            _hline(p, left_x, left_x + col_w, y - 24, RULE_HAIRLINE, 1.0)
            y += 18
        p.setFont(_font(mono, 15, QFont.Weight.Bold))
        p.setPen(QColor(INK_MUTED))
        p.drawText(QRectF(left_x, y, 48, 34), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, item["index"])

        p.setFont(_font(sans, 19, QFont.Weight.Bold))
        p.setPen(QColor(INK_PRIMARY))
        p.drawText(QRectF(left_x + 48, y, col_w - 48, 34), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, item["heading"])

        p.setFont(_font(sans, 16, QFont.Weight.Normal))
        p.setPen(QColor(INK_SECONDARY))
        p.drawText(
            QRectF(left_x + 48, y + 48, col_w - 48, 130),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            item["body"],
        )
        y += 238

    # Right column: Environment & Benchmark table
    p.setFont(_font(sans, 23, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(right_x, col_top, col_w, 42), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, intro["right_section_title"])

    sy = col_top + 84
    for idx, spec in enumerate(intro["specs"]):
        if idx > 0:
            _hline(p, right_x, right_x + col_w, sy - 18, RULE_HAIRLINE, 1.0)
            sy += 12
        p.setFont(_font(sans, 14, QFont.Weight.Bold))
        p.setPen(QColor(INK_MUTED))
        p.drawText(QRectF(right_x, sy, col_w, 26), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, spec["label"])

        p.setFont(_font(sans, 23, QFont.Weight.Bold))
        p.setPen(QColor(INK_PRIMARY))
        p.drawText(QRectF(right_x, sy + 32, col_w, 42), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, spec["value"])

        p.setFont(_font(sans, 15, QFont.Weight.Normal))
        p.setPen(QColor(INK_SECONDARY))
        p.drawText(QRectF(right_x, sy + 80, col_w, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, spec["detail"])
        sy += 164

    # Footer
    _hline(p, mx, WIDTH - mx, 976, RULE_HAIRLINE, 1.0)
    p.setFont(_font(sans, 14, QFont.Weight.Normal))
    p.setPen(QColor(INK_MUTED))
    p.drawText(QRectF(mx, 992, content_w, 36), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, intro["footnote"])

    p.end()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))


def render_outro_card(cfg: dict, out_path: Path) -> None:
    app_name = cfg["app_name"]
    outro = cfg["outro"]
    prof = outro["profile"]
    sans = "Noto Sans CJK JP" if cfg.get("locale", "ja") == "ja" else "Noto Sans"
    mono = "monospace"

    qr_png = _generate_qr(outro["repo_url"], out_path.parent / "repo_qr.png")
    qr_img = QImage(str(qr_png))

    img = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    p.fillRect(0, 0, WIDTH, HEIGHT, QColor(BG_BEIGE))

    mx = 104
    content_w = WIDTH - 2 * mx

    # Split layout: Left = GitHub-style profile, Right = Repository + QR (no decorative top kicker)
    body_top = 128
    body_bottom = 918
    left_w = 640
    divider_x = mx + left_w + 56
    right_x = divider_x + 72
    right_w = (WIDTH - mx) - right_x

    _vline(p, divider_x, body_top, body_bottom, RULE_HAIRLINE, 1.0)

    # --- LEFT: GitHub-style profile ---
    avatar_size = 260
    avatar_y = body_top + 16
    avatar_rect = QRectF(mx, avatar_y, avatar_size, avatar_size)
    avatar_path = Path(prof["avatar_path"])
    if avatar_path.exists():
        av = QImage(str(avatar_path))
        p.drawImage(avatar_rect, av)
    else:
        p.fillRect(avatar_rect, QColor(SURFACE_SUBTLE))
    p.setPen(QPen(QColor(RULE_HAIRLINE), 1.5))
    p.drawRect(avatar_rect)

    # Name & handle (GitHub sidebar hierarchy)
    name_y = avatar_y + avatar_size + 36
    p.setFont(_font(sans, 34, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(mx, name_y, left_w, 50), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, prof["name"])

    p.setFont(_font(mono, 22, QFont.Weight.Normal))
    p.setPen(QColor(INK_MUTED))
    p.drawText(QRectF(mx, name_y + 50, left_w, 38), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, prof["login"])

    # Bio (optional)
    bio_text = str(prof.get("bio") or "").strip()
    if bio_text:
        bio_y = name_y + 112
        p.setFont(_font(sans, 18, QFont.Weight.Normal))
        p.setPen(QColor(INK_SECONDARY))
        p.drawText(
            QRectF(mx, bio_y, left_w, 96),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            bio_text,
        )
        meta_y = bio_y + 108
    else:
        meta_y = name_y + 116

    # GitHub-style metadata lines
    _hline(p, mx, mx + left_w, meta_y, RULE_HAIRLINE, 1.0)
    p.setFont(_font(mono, 15, QFont.Weight.Normal))
    p.setPen(QColor(INK_SECONDARY))
    p.drawText(QRectF(mx, meta_y + 22, left_w, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"Location   {prof['location']}")
    p.drawText(QRectF(mx, meta_y + 60, left_w, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"GitHub     {prof['profile_url']}")

    # --- RIGHT: Repository Name + QR Code ---
    # Owner / Repo Name
    p.setFont(_font(mono, 22, QFont.Weight.Normal))
    p.setPen(QColor(INK_MUTED))
    p.drawText(QRectF(right_x, body_top + 16, right_w, 36), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{outro['repo_owner']} /")

    p.setFont(_font(mono, 38, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(right_x, body_top + 60, right_w, 64), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, outro["repo_name"])

    p.setFont(_font(mono, 17, QFont.Weight.Normal))
    p.setPen(QColor(INK_SECONDARY))
    p.drawText(QRectF(right_x, body_top + 136, right_w, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, outro["repo_url"])

    _hline(p, right_x, right_x + right_w, body_top + 202, RULE_HAIRLINE, 1.0)

    # QR code + plain typographic caption
    qr_size = 340
    qr_y = body_top + 258
    qr_rect = QRectF(right_x, qr_y, qr_size, qr_size)
    p.drawImage(qr_rect, qr_img)
    p.setPen(QPen(QColor(RULE_HAIRLINE), 1.0))
    p.drawRect(qr_rect)

    cap_x = right_x + qr_size + 48
    cap_w = right_w - qr_size - 48
    p.setFont(_font(sans, 21, QFont.Weight.Bold))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(
        QRectF(cap_x, qr_y + 24, cap_w, 72),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
        outro["qr_caption"],
    )

    p.setFont(_font(sans, 16, QFont.Weight.Normal))
    p.setPen(QColor(INK_SECONDARY))
    p.drawText(
        QRectF(cap_x, qr_y + 108, cap_w, 130),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
        outro["qr_subcaption"],
    )

    # Bottom footer
    _hline(p, mx, WIDTH - mx, 960, RULE_HAIRLINE, 1.0)
    p.setFont(_font(sans, 18, QFont.Weight.Medium))
    p.setPen(QColor(INK_PRIMARY))
    p.drawText(QRectF(mx, 982, content_w / 2, 38), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, outro["thanks"])

    p.setFont(_font(sans, 16, QFont.Weight.Normal))
    p.setPen(QColor(INK_MUTED))
    p.drawText(QRectF(mx + content_w / 2, 982, content_w / 2, 38), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, app_name)

    p.end()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))


def _fmt_ts(sec: float) -> str:
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def build_youtube_description(cfg: dict, out_path: Path) -> str:
    yd = cfg["youtube_description"]
    app_name = cfg["app_name"]
    intro_dur = float(cfg["intro_duration_s"])
    fade_dur = float(cfg["fade_duration_s"])
    trim_start = float(cfg["trim_start_s"])
    audio_start_src = float(cfg.get("audio_start_s_in_source", trim_start))

    session_zero_in_final = (intro_dur - fade_dur) + max(0.0, audio_start_src - trim_start)

    lines: list[str] = []
    lines.append(yd["header"].format(app_name=app_name))
    lines.append("")
    lines.append(yd["env_heading"])
    for spec in cfg["intro"]["specs"]:
        lines.append(f"- {spec['label']}: {spec['value']} ({spec['detail']})")
    lines.append("")
    lines.append(yd["chapters_heading"])
    lines.append("00:00 イントロ（画面の見方・実行環境）" if cfg.get("locale", "ja") == "ja" else "00:00 Intro (UI Overview & Environment)")

    session_dir = Path(cfg["session_dir"])
    if (session_dir / "topics.jsonl").exists() and (session_dir / "speech_units.jsonl").exists():
        units = {
            json.loads(line)["unit_id"]: json.loads(line)
            for line in (session_dir / "speech_units.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        highlights = set(yd.get("highlight_labels", []))
        seen_ts: set[str] = {"00:00"}
        label_counts: dict[str, int] = {}
        for line in (session_dir / "topics.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            topic = json.loads(line)
            uids = topic.get("unit_ids", [])
            starts = [units[u]["start_ns"] for u in uids if u in units and units[u].get("start_ns") is not None]
            if not starts:
                continue
            t_sec = min(starts) / 1_000_000_000.0
            final_sec = session_zero_in_final + t_sec
            ts = _fmt_ts(final_sec)
            if ts in seen_ts:
                continue
            seen_ts.add(ts)
            label = topic["label"]
            label_counts[label] = label_counts.get(label, 0) + 1
            suffix = f" ({label_counts[label]})" if label_counts[label] > 1 else ""
            prefix = "★ " if label in highlights else ""
            lines.append(f"{ts} {prefix}{label}{suffix}")

    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def render_video(cfg: dict, intro_png: Path, outro_png: Path, output_mp4: Path) -> None:
    input_video = Path(cfg["input_video"])
    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    trim_start = float(cfg["trim_start_s"])
    trim_end = float(cfg["trim_end_s"])
    main_dur = trim_end - trim_start
    intro_dur = float(cfg["intro_duration_s"])
    outro_dur = float(cfg["outro_duration_s"])
    fade_dur = float(cfg["fade_duration_s"])
    fps = int(cfg.get("fps", 60))
    pad_color = cfg.get("pad_color", "#191e24").lstrip("#")

    offset1 = intro_dur - fade_dur
    offset2 = offset1 + main_dur - fade_dur

    filter_complex = (
        f"[0:v]fps={fps},format=yuv420p,setsar=1[v_intro];"
        f"[1:v]trim=start={trim_start}:end={trim_end},setpts=PTS-STARTPTS,"
        f"fps={fps},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x{pad_color},"
        f"format=yuv420p,setsar=1[v_main];"
        f"[2:v]fps={fps},format=yuv420p,setsar=1[v_outro];"
        f"[v_intro][v_main]xfade=transition=fade:duration={fade_dur}:offset={offset1:.3f}[v01];"
        f"[v01][v_outro]xfade=transition=fade:duration={fade_dur}:offset={offset2:.3f},format=yuv420p[vout];"
        f"[3:a]atrim=0:{intro_dur},asetpts=PTS-STARTPTS[a_intro];"
        f"[1:a]atrim=start={trim_start}:end={trim_end},asetpts=PTS-STARTPTS,"
        f"afade=t=in:st=0:d={fade_dur},afade=t=out:st={max(0.0, main_dur - fade_dur):.3f}:d={fade_dur}[a_main];"
        f"[4:a]atrim=0:{outro_dur},asetpts=PTS-STARTPTS[a_outro];"
        f"[a_intro][a_main]acrossfade=d={fade_dur}:c1=tri:c2=tri[a01];"
        f"[a01][a_outro]acrossfade=d={fade_dur}:c1=tri:c2=tri[aout]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-loop", "1", "-t", str(intro_dur), "-i", str(intro_png),
        "-i", str(input_video),
        "-loop", "1", "-t", str(outro_dur), "-i", str(outro_png),
        "-f", "lavfi", "-t", str(intro_dur), "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-f", "lavfi", "-t", str(outro_dur), "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    print("Running ffmpeg:", " ".join(cmd[:12]), "...")
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 1080p60 demo video and intro/outro assets.")
    parser.add_argument("config", type=Path, help="Path to demo_video_*.json config file")
    parser.add_argument("--cards-only", action="store_true", help="Only render intro/outro PNG cards and YouTube description")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    _app = QGuiApplication.instance() or QGuiApplication(sys.argv)
    intro_png = out_dir / "intro.png"
    outro_png = out_dir / "outro.png"
    desc_txt = out_dir / "youtube_description.txt"

    render_intro_card(cfg, intro_png)
    render_outro_card(cfg, outro_png)
    build_youtube_description(cfg, desc_txt)

    print(f"Intro card : {intro_png}")
    print(f"Outro card : {outro_png}")
    print(f"Description: {desc_txt}")

    if args.cards_only:
        return 0

    output_mp4 = out_dir / cfg["output_filename"]
    render_video(cfg, intro_png, outro_png, output_mp4)
    print(f"Output MP4 : {output_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
