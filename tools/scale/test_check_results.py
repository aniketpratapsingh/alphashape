"""Unit tests for check_results.py (stdlib only)."""
import sys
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
