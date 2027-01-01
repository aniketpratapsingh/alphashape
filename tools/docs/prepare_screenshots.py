#!/usr/bin/env python3
"""Fill docs/assets/screenshots/ for a documentation build.

The pages embed a fixed set of screenshots. The GUI test `DocsScreenshots` renders them in CI
(see .github/workflows/build.yml); this script copies whatever that run produced into the docs
tree and writes a neutral grey placeholder PNG for every expected name that is missing, so a
strict build never fails on a missing image and a placeholder is never mistaken for a capture:
the names of the placeholders are printed and written to placeholders.txt.

    python3 -I tools/docs/prepare_screenshots.py [--from DIR]

Standard library only.
"""

import argparse
import pathlib
import shutil
import struct
import sys
import zlib

EXPECTED = [
    "start-screen-dark",
    "start-screen-light",
    "main-window-dark",
    "main-window-light",
    "workflow-menu",
]

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET = ROOT / "docs" / "assets" / "screenshots"


def placeholder_png(width=1200, height=750, grey=0xD8):
    """A solid grey PNG, written by hand so the script needs no imaging library."""

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    row = b"\x00" + bytes([grey]) * width
    raw = row * height
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", type=pathlib.Path,
                        help="directory holding the PNGs rendered by the GUI test")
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
    print(f"screenshots: {live} captured, {len(placeholders)} placeholder(s)")
    for name in placeholders:
        print(f"  placeholder: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
