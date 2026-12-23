"""Unit tests for check_results.py (stdlib only)."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_results as cr  # noqa: E402

BUDGETS = {"align": 6144, "depth": 8192, "cloud": 8192, "mesh": 2048,
           "dem": 1536, "ortho": 2048, "overall": 12288}


def row(stage, peak=100, scratch=0, files=0, code=0, **counts):
    out = {"stage": stage, "seconds": "10", "peak_mb": str(peak),
           "scratch_bytes_after": str(scratch), "scratch_files": str(files),
           "exit_code": str(code)}
    out.update(counts)
    return out


def full(**overrides):
    rows = {s: row(s) for s in cr.STAGES}
    rows.update(overrides)
    return rows


class JudgeTest(unittest.TestCase):
    def test_all_within_budget_passes(self):
        _, problems = cr.judge(full(), BUDGETS)
        self.assertEqual(problems, [])

    def test_missing_stage_fails(self):
        rows = full()
        del rows["mesh"]
        _, problems = cr.judge(rows, BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("mesh", problems[0])

    def test_stage_over_budget_names_the_stage(self):
        _, problems = cr.judge(full(dem=row("dem", peak=1537)), BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("dem: peak 1537 MB over the 1536 MB budget", problems[0])

    def test_exactly_on_budget_passes(self):
        _, problems = cr.judge(full(dem=row("dem", peak=1536)), BUDGETS)
        self.assertEqual(problems, [])

    def test_overall_budget_applies_to_the_largest_peak(self):
        budgets = dict(BUDGETS, depth=20000, overall=9000)
        _, problems = cr.judge(full(depth=row("depth", peak=9500)), budgets)
        self.assertEqual(len(problems), 1)
        self.assertIn("overall", problems[0])

    def test_scratch_leftovers_fail_even_with_zero_bytes(self):
        _, problems = cr.judge(full(cloud=row("cloud", files=2)), BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("scratch not empty", problems[0])

    def test_nonzero_exit_fails(self):
        _, problems = cr.judge(full(ortho=row("ortho", code=1)), BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("exit code 1", problems[0])


class ChainedLinksTest(unittest.TestCase):
    COLUMNS = ["stage", "seconds", "peak_mb", "project_bytes", "scratch_bytes_after",
               "scratch_files", "points", "faces", "dem_cells", "cameras", "exit_code"]

    def write_rows(self, rows):
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
        writer = csv.DictWriter(handle, fieldnames=self.COLUMNS, restval="")
        writer.writeheader()
        for item in rows:
            writer.writerow(item)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return cr.read_rows(Path(handle.name))

    def link(self, seconds, peak, code, scratch=0):
        return {"stage": "depth", "seconds": str(seconds), "peak_mb": str(peak),
                "project_bytes": "100", "scratch_bytes_after": str(scratch),
                "scratch_files": "0", "points": "", "faces": "", "dem_cells": "",
                "cameras": "10", "exit_code": str(code)}

    def test_seconds_are_summed_and_peak_is_the_maximum(self):
        rows = self.write_rows([self.link(100, 5000, 3), self.link(200, 7000, 3),
                                self.link(50, 6000, 0)])
        depth = rows["depth"]
        self.assertEqual(float(depth["seconds"]), 350.0)
        self.assertEqual(float(depth["peak_mb"]), 7000.0)
        self.assertEqual(depth["exit_code"], "0")
        self.assertEqual(depth["cameras"], "10")
        self.assertEqual(depth["links"], "3")

    def test_partial_links_pass_when_the_last_link_completes(self):
        rows = full(depth=self.link(100, 5000, 3))
        rows["depth"] = self.write_rows([self.link(100, 5000, 3), self.link(200, 7000, 0)])["depth"]
        _, problems = cr.judge(rows, BUDGETS)
        self.assertEqual(problems, [])

    def test_a_chain_ending_partial_fails(self):
        rows = full(depth=self.link(100, 5000, 3))
        _, problems = cr.judge(rows, BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("exit code 3", problems[0])

    def test_an_earlier_link_over_budget_fails(self):
        rows = full()
        rows["depth"] = self.write_rows([self.link(100, 9000, 3), self.link(200, 7000, 0)])["depth"]
        _, problems = cr.judge(rows, BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("peak 9000 MB over the 8192 MB budget", problems[0])

    def test_an_earlier_link_scratch_leak_fails(self):
        rows = full()
        rows["depth"] = self.write_rows([self.link(100, 5000, 3, scratch=12),
                                         self.link(200, 7000, 0)])["depth"]
        _, problems = cr.judge(rows, BUDGETS)
        self.assertEqual(len(problems), 1)
        self.assertIn("scratch not empty", problems[0])


class CompareTest(unittest.TestCase):
    def test_equal_counts_pass(self):
        a = full(cloud=row("cloud", points="10"), mesh=row("mesh", faces="7"))
        b = full(cloud=row("cloud", points="10"), mesh=row("mesh", faces="7"))
        self.assertEqual(cr.compare(a, b), [])

    def test_a_different_point_count_is_reported(self):
        a = full(cloud=row("cloud", points="10"))
        b = full(cloud=row("cloud", points="11"))
        problems = cr.compare(a, b)
        self.assertEqual(len(problems), 1)
        self.assertIn("cloud: points differs", problems[0])


if __name__ == "__main__":
    unittest.main()
