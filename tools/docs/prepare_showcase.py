#!/usr/bin/env python3
"""Fill docs/assets/showcase/ and docs/assets/og.png for a documentation build.

The landing page shows real output of the engine (see tools/docs/make_showcase.py and
.github/workflows/docs-showcase.yml). This script copies whatever a showcase run produced into the
docs tree and writes a grey placeholder PNG for every expected name that is missing, so a strict
build never fails on a missing image. The names of the placeholders are written to
placeholders.txt; the landing page leaves a placeholder out instead of showing it.

It also draws the 1200x630 social-sharing card (docs/assets/og.png): the orthomosaic behind the
title when one exists and Pillow is installed, otherwise a plain gradient card.

    python3 -I tools/docs/prepare_showcase.py [--from DIR]
"""

import argparse
import io
import pathlib
import shutil
import struct
import sys
import zlib

EXPECTED = ["ortho", "dem", "pointcloud", "mesh"]

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET = ROOT / "docs" / "assets" / "showcase"
OG = ROOT / "docs" / "assets" / "og.png"
TITLE = "alphashape"
SUBTITLE = "Free, open-source photogrammetry software"
TAGLINE = "Drone and camera photos to maps, 3D models and point clouds"


def _png(width, height, pixel_rows):
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + row for row in pixel_rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def placeholder_png(width=800, height=600, grey=0xD8):
    return _png(width, height, [bytes([grey]) * 3 * width] * height)


def gradient_png(width=1200, height=630):
    rows = []
    for y in range(height):
        t = y / (height - 1)
        rows.append(bytes([int(18 + 30 * t), int(60 + 50 * t), int(110 + 60 * t)]) * width)
    return _png(width, height, rows)


def draw_card(ortho):
    """The card with Pillow; returns False when Pillow is missing."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False
    card = Image.open(io.BytesIO(gradient_png())).convert("RGB")
    if ortho is not None and ortho.is_file():
        try:
            photo = Image.open(ortho).convert("RGB")
            scale = max(1200 / photo.width, 630 / photo.height)
            photo = photo.resize((int(photo.width * scale) + 1, int(photo.height * scale) + 1))
            left, top = (photo.width - 1200) // 2, (photo.height - 630) // 2
            photo = photo.crop((left, top, left + 1200, top + 630))
            card = Image.blend(card, photo, 0.35)
        except (OSError, ValueError):
            pass
    shade = Image.new("RGB", card.size, (10, 30, 60))
    card = Image.blend(card, shade, 0.45)
    draw = ImageDraw.Draw(card)
    for text, size, y, fill in ((TITLE, 120, 170, "white"), (SUBTITLE, 46, 320, "white"),
                                (TAGLINE, 32, 390, (205, 222, 240))):
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
        draw.text((80, y), text, font=font, fill=fill)
    card.save(OG, "PNG", optimize=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", type=pathlib.Path,
                        help="directory holding the PNGs produced by the showcase run")
    args = parser.parse_args()

    TARGET.mkdir(parents=True, exist_ok=True)
    placeholders = []
    for name in EXPECTED:
        out = TARGET / (name + ".png")
        captured = args.source / (name + ".png") if args.source else None
        if captured is not None and captured.is_file() and captured.stat().st_size > 0:
            shutil.copyfile(captured, out)
        else:
            out.write_bytes(placeholder_png())
            placeholders.append(name)
    (TARGET / "placeholders.txt").write_text("".join(n + "\n" for n in placeholders))
    live = len(EXPECTED) - len(placeholders)
    print(f"showcase: {live} real image(s), {len(placeholders)} placeholder(s)")
    for name in placeholders:
        print(f"  placeholder: {name}")

    OG.parent.mkdir(parents=True, exist_ok=True)
    ortho = TARGET / "ortho.png" if "ortho" not in placeholders else None
    if draw_card(ortho):
        print("social card: drawn with Pillow")
    else:
        OG.write_bytes(gradient_png())
        print("social card: plain gradient (Pillow is not installed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
