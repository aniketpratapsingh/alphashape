#!/usr/bin/env python3
"""Summarise interleaved base/head fixture runs of MatchPhotos.

Reads the engine logs of runs named ``<label>-<n>`` under one directory (each a
``cli.log`` written with ALPHASHAPE_LOG_LEVEL=debug) and prints, per label, the
MatchPhotos wall time and the descriptor-matching and verification thread time,
then the head/base ratios of the medians. Both labels ran on the same runner, so
its speed cancels out of the ratio. The registered-camera line must be equal.

    python3 tools/bench/match_ab_summary.py build/ab
"""

from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

NUMBER = r"([0-9][0-9.]*(?:[eE][+-]?[0-9]+)?)"
STAGE = re.compile(r"MatchPhotos timing: stage match " + NUMBER + r" ms")
MATCH = re.compile(
    r"MatchPhotos timing: match (\d+) pair\(s\) descriptor-matched, (\d+) reached geometric "
    r"verification, thread-ms summed: descriptor matching " + NUMBER
    + r", geometric verification " + NUMBER
)
DETECT = re.compile(r"thread-ms summed: decode " + NUMBER + r", scale_space " + NUMBER)
REGISTERED = re.compile(r"AlignCameras: registered (\d+)/(\d+) cameras, RMS " + NUMBER + " px")


def read(log: Path) -> dict:
    text = log.read_text(errors="replace")
    out: dict = {}
    if m := MATCH.search(text):
        out["pairs"] = int(m.group(1))
        out["matching_s"] = float(m.group(3)) / 1000.0
        out["verify_s"] = float(m.group(4)) / 1000.0
    if m := DETECT.search(text):
        out["scale_space_s"] = float(re.search(r"scale_space " + NUMBER, text).group(1)) / 1000.0
    if m := REGISTERED.search(text):
        out["registered"] = f"{m.group(1)}/{m.group(2)} at {m.group(3)} px"
    return out


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "build/ab")
    runs: dict[str, list[dict]] = {}
    for log in sorted(root.glob("*/cli.log")):
        label = log.parent.name.rsplit("-", 1)[0]
        runs.setdefault(label, []).append(read(log))
    keys = ("matching_s", "verify_s", "scale_space_s")
    print("| run | descriptor matching (thread s) | geometric verification (thread s) "
          "| scale space (thread s) | registered |")
    print("|---|---:|---:|---:|---|")
    for label, items in runs.items():
        for i, item in enumerate(items, 1):
            cells = " | ".join(f"{item.get(k, float('nan')):.2f}" for k in keys)
            print(f"| {label}-{i} | {cells} | {item.get('registered', '?')} |")
    if "base" in runs and "head" in runs:
        print()
        for key in keys:
            base = [r[key] for r in runs["base"] if key in r]
            head = [r[key] for r in runs["head"] if key in r]
            if base and head:
                b, h = statistics.median(base), statistics.median(head)
                print(f"- {key}: base median {b:.2f} s, head median {h:.2f} s, head/base {h / b:.3f}")
        same = {r.get("registered") for items in runs.values() for r in items}
        print(f"- registration identical across all runs: {len(same) == 1} ({', '.join(sorted(map(str, same)))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
