#!/usr/bin/env python3
"""The module reports its version as `alphashape.__version__`, the same
build-time string `alphashape.app.version` gives."""

import re
import unittest

import alphashape


class VersionTest(unittest.TestCase):
    def test_dunder_version_matches_app_version(self):
        self.assertIsInstance(alphashape.__version__, str)
        self.assertEqual(alphashape.__version__, alphashape.app.version)

    def test_dunder_version_is_a_semantic_version(self):
        self.assertRegex(alphashape.__version__, r"^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$")


if __name__ == "__main__":
    unittest.main()
