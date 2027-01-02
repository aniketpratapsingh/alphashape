#!/usr/bin/env python3
"""Tests for make_brighton_zip.py on a small synthetic tarball (no network, no dataset)."""

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_brighton_zip as mk  # noqa: E402

ROOT = "drone_dataset_brighton_beach-9506a9bf09c9678b7d0b80b014af5b606c8a7255"


def make_tarball(path, photos=18, licence=True, extra=()):
    with tarfile.open(path, "w:gz") as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for index in range(photos):
            add(f"{ROOT}/images/DJI_{index:04d}.JPG", bytes([index]) * 100)
        if licence:
            add(f"{ROOT}/LICENSE", b"BSD 2-Clause License\n")
        add(f"{ROOT}/odm_dem/dsm.tif", b"not a sample file")
        add(f"{ROOT}/images/sub/nested.jpg", b"nested is skipped")
        for name, data in extra:
            add(name, data)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pin(self, digest):
        return {"url": f"https://example.invalid/x/tar.gz/{'9506a9bf09c9678b7d0b80b014af5b606c8a7255'}",
                "sha256": digest}

    def test_layout(self):
        tarball = self.dir / "t.tar.gz"
        digest = make_tarball(tarball)
        out = self.dir / "s.zip"
        self.assertEqual(mk.build(tarball, out, self.pin(digest)), 18)
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
            self.assertEqual(zf.testzip(), None)
            self.assertEqual(len([n for n in names if n.startswith(f"{mk.FOLDER}/images/")]), 18)
            self.assertIn(f"{mk.FOLDER}/LICENSE.txt", names)
            self.assertIn(f"{mk.FOLDER}/README.txt", names)
            self.assertEqual(len(names), 20)
            self.assertTrue(all(n.startswith(f"{mk.FOLDER}/") for n in names))
            self.assertFalse(any("nested" in n or "dsm" in n for n in names))
            self.assertEqual(zf.read(f"{mk.FOLDER}/LICENSE.txt"), b"BSD 2-Clause License\n")
            readme = zf.read(f"{mk.FOLDER}/README.txt").decode()
            self.assertIn("OpenDroneMap", readme)
            self.assertIn("9506a9bf09c9678b7d0b80b014af5b606c8a7255", readme)
            self.assertIn("BSD 2-Clause", readme)
            self.assertIn("Align Cameras", readme)

    def test_deterministic(self):
        tarball = self.dir / "t.tar.gz"
        digest = make_tarball(tarball)
        a, b = self.dir / "a.zip", self.dir / "b.zip"
        mk.build(tarball, a, self.pin(digest))
        mk.build(tarball, b, self.pin(digest))
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_wrong_pin_is_refused(self):
        tarball = self.dir / "t.tar.gz"
        make_tarball(tarball)
        with self.assertRaises(mk.BuildError):
            mk.build(tarball, self.dir / "s.zip", self.pin("0" * 64))
        self.assertFalse((self.dir / "s.zip").exists())

    def test_wrong_photo_count_is_refused(self):
        tarball = self.dir / "t.tar.gz"
        digest = make_tarball(tarball, photos=17)
        with self.assertRaises(mk.BuildError):
            mk.build(tarball, self.dir / "s.zip", self.pin(digest))

    def test_missing_licence_is_refused(self):
        tarball = self.dir / "t.tar.gz"
        digest = make_tarball(tarball, licence=False)
        with self.assertRaises(mk.BuildError) as raised:
            mk.build(tarball, self.dir / "s.zip", self.pin(digest))
        self.assertIn("licence", str(raised.exception))

    def test_traversal_members_are_ignored(self):
        tarball = self.dir / "t.tar.gz"
        digest = make_tarball(tarball, extra=[(f"{ROOT}/images/../../evil.jpg", b"x")])
        out = self.dir / "s.zip"
        mk.build(tarball, out, self.pin(digest))
        with zipfile.ZipFile(out) as zf:
            self.assertFalse(any("evil" in n for n in zf.namelist()))

    def test_the_real_pin_is_readable(self):
        pin = mk.load_pin(Path(__file__).resolve().parents[1] / "bench" / "datasets.json")
        self.assertEqual(len(pin["sha256"]), 64)
        self.assertTrue(pin["url"].startswith("https://codeload.github.com/OpenDroneMap/"))
        self.assertEqual(mk.pinned_commit(pin["url"]), "9506a9bf09c9678b7d0b80b014af5b606c8a7255")
        json.dumps(pin)


if __name__ == "__main__":
    unittest.main()
