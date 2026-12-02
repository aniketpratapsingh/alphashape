#!/usr/bin/env python3
"""Fold changelog.d/ fragments into the [Unreleased] section of CHANGELOG.md.

    python3 -I tools/release/assemble_changelog.py [--check] [--dry-run]
    python3 -I tools/release/assemble_changelog.py --self-test

A fragment is changelog.d/<slug>.md: first line is the Keep a Changelog section
(Added, Changed, Fixed, Removed, Security, Deprecated), the rest is the markdown
bullet(s). Standard library only.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

SECTIONS = ["Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"]
ROOT = Path(__file__).resolve().parents[2]


def fragment_files(frag_dir: Path) -> list[Path]:
    if not frag_dir.is_dir():
        return []
    return sorted(
        (p for p in frag_dir.iterdir()
         if p.is_file() and p.suffix == ".md" and p.name.lower() != "readme.md"),
        key=lambda p: p.name,
    )


def parse_fragment(path: Path) -> tuple[str, str]:
    """Return (section, body); raise ValueError naming the problem."""
    text = path.read_text(encoding="utf-8")
    first, _, rest = text.partition("\n")
    section = first.strip()
    if section not in SECTIONS:
        raise ValueError(
            f"{path.name}: first line must be one of {', '.join(SECTIONS)} (got {section!r})")
    body = rest.strip("\n")
    if not body.strip():
        raise ValueError(f"{path.name}: empty body")
    return section, body.rstrip()


def collect(frag_dir: Path) -> tuple[dict[str, list[str]], list[str]]:
    found: dict[str, list[str]] = {}
    errors: list[str] = []
    for path in fragment_files(frag_dir):
        try:
            section, body = parse_fragment(path)
        except ValueError as err:
            errors.append(str(err))
            continue
        found.setdefault(section, []).append(body)
    return found, errors


def merge(changelog: str, found: dict[str, list[str]]) -> str:
    lines = changelog.split("\n")
    try:
        start = next(i for i, l in enumerate(lines) if l.strip().lower() == "## [unreleased]")
    except StopIteration:
        raise ValueError("CHANGELOG.md has no '## [Unreleased]' heading") from None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))

    # Split the Unreleased body into a preamble and per-section blocks.
    head: list[str] = []
    blocks: dict[str, list[str]] = {}
    other: list[tuple[str, list[str]]] = []  # unknown headings keep their order
    current: list[str] | None = None
    for line in lines[start + 1:end]:
        if line.startswith("### "):
            name = line[4:].strip()
            current = blocks.setdefault(name, []) if name in SECTIONS else []
            if name not in SECTIONS:
                other.append((name, current))
        elif current is None:
            head.append(line)
        else:
            current.append(line)

    def clean(block: list[str]) -> list[str]:
        while block and not block[-1].strip():
            block.pop()
        while block and not block[0].strip():
            block.pop(0)
        return block

    out = [lines[start]]
    out += head if any(h.strip() for h in head) else [""]
    while out[-1].strip() == "" and len(out) > 1:
        out.pop()
    out.append("")
    for name in SECTIONS:
        existing = clean(blocks.get(name, []))
        new = found.get(name, [])
        if not existing and not new:
            continue
        out.append(f"### {name}")
        out.append("")
        # Existing entries stay as they are; new ones are appended after them.
        chunks = ["\n".join(existing)] if existing else []
        chunks += new
        out.append("\n\n".join(chunks))
        out.append("")
    for name, block in other:
        out += [f"### {name}", ""] + clean(block) + [""]
    return "\n".join(lines[:start] + out + lines[end:])


def run(root: Path, check: bool, dry_run: bool) -> int:
    frag_dir = root / "changelog.d"
    found, errors = collect(frag_dir)
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    if errors:
        return 1
    if check:
        print(f"{len(fragment_files(frag_dir))} changelog fragment(s) valid")
        return 0
    files = fragment_files(frag_dir)
    if not files:
        print("no fragments to assemble")
        return 0
    changelog_path = root / "CHANGELOG.md"
    try:
        result = merge(changelog_path.read_text(encoding="utf-8"), found)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if dry_run:
        sys.stdout.write(result)
        return 0
    changelog_path.write_text(result, encoding="utf-8")
    for path in files:
        path.unlink()
    print(f"folded {len(files)} fragment(s) into CHANGELOG.md")
    return 0


class SelfTest(unittest.TestCase):
    BASE = ("# Changelog\n\nintro\n\n## [Unreleased]\n\n### Added\n\n- old\n\n"
            "## [1.0.0] - 2026-01-01\n\n### Fixed\n\n- x\n")

    def make(self, files: dict[str, str], changelog: str | None = None) -> Path:
        tmp = Path(tempfile.mkdtemp())
        (tmp / "changelog.d").mkdir()
        (tmp / "CHANGELOG.md").write_text(changelog or self.BASE)
        for name, text in files.items():
            (tmp / "changelog.d" / name).write_text(text)
        return tmp

    def test_assemble_orders_sections_and_deletes(self):
        root = self.make({"README.md": "doc", "b.md": "Fixed\n\n- b\n", "a.md": "Added\n- a\n",
                          "c.md": "Security\n\n- c\n"})
        self.assertEqual(run(root, False, False), 0)
        text = (root / "CHANGELOG.md").read_text()
        self.assertLess(text.index("- old"), text.index("- a"))
        self.assertLess(text.index("### Added"), text.index("### Fixed"))
        self.assertLess(text.index("### Fixed"), text.index("### Security"))
        self.assertIn("## [1.0.0]", text)
        self.assertEqual(text.count("### Fixed"), 2)  # one new, one in 1.0.0
        self.assertEqual([p.name for p in (root / "changelog.d").iterdir()], ["README.md"])

    def test_sorted_by_filename(self):
        root = self.make({"z.md": "Added\n\n- z\n", "a.md": "Added\n\n- a\n"})
        run(root, False, False)
        text = (root / "CHANGELOG.md").read_text()
        self.assertLess(text.index("- a"), text.index("- z"))

    def test_check_rejects_bad_files(self):
        for name, text in (("bad.md", "Oops\n\n- x\n"), ("empty.md", "Added\n\n")):
            root = self.make({name: text})
            self.assertEqual(run(root, True, False), 1)
        self.assertEqual(run(self.make({"ok.md": "Added\n\n- x\n"}), True, False), 0)

    def test_dry_run_changes_nothing(self):
        root = self.make({"a.md": "Added\n\n- a\n"})
        self.assertEqual(run(root, False, True), 0)
        self.assertEqual((root / "CHANGELOG.md").read_text(), self.BASE)
        self.assertTrue((root / "changelog.d" / "a.md").exists())

    def test_creates_missing_section_heading(self):
        root = self.make({"a.md": "Changed\n\n- c\n"}, "# C\n\n## [Unreleased]\n\n## [1.0.0]\n")
        run(root, False, False)
        text = (root / "CHANGELOG.md").read_text()
        self.assertIn("## [Unreleased]\n\n### Changed\n\n- c\n\n## [1.0.0]", text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="validate fragments only")
    ap.add_argument("--dry-run", action="store_true", help="print the result, change nothing")
    ap.add_argument("--self-test", action="store_true", help="run the built-in tests")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest)
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    return run(args.root, args.check, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
