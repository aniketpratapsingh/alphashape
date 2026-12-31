"""Tests for the small-fixture gate and the MatchPhotos timing parser."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fixture_report  # noqa: E402

LOG = """\
[info] MatchPhotos: 18 camera(s), keypoints per image min 1000, median 2000, max 3000
[debug] MatchPhotos timing: stage initialize 12.5 ms
[debug] MatchPhotos timing: stage detect 10000 ms
[debug] MatchPhotos timing: detect over 18 frame(s), thread-ms summed: decode 4000, scale_space 12000, extrema 6000, selection 2000, describe 16000
[info] MatchPhotos: preselection 153 candidate pair(s) before the generic prematch, 140 to match
[debug] MatchPhotos timing: stage preselect 40.25 ms
[debug] MatchPhotos timing: stage match 8000 ms
[debug] MatchPhotos timing: match 140 pair(s) descriptor-matched, 120 reached geometric verification, thread-ms summed: descriptor matching 6000, geometric verification 26000
[debug] MatchPhotos timing: stage match_post 3 ms
[info] AlignCameras: registered 16/18 cameras, RMS 0.61 px
"""


DEPTH_LOG = """\
[debug] BuildDepthMaps timing: stage select 12.5 ms
[debug] BuildDepthMaps timing: stage decode 800 ms
[debug] BuildDepthMaps timing: stage search 9000 ms
[debug] BuildDepthMaps timing: stage filter 1500 ms
[debug] BuildDepthMaps timing: stage repair 0 ms
[debug] BuildDepthMaps timing: stage commit 20 ms
[debug] BuildDepthMaps timing: stage total 11400 ms
[debug] BuildDepthMaps timing: cpu search wall: total 8900 ms, setup 300 ms, init 600 ms, sweeps 7900 ms, finalise 10 ms; candidates costed 1000, equal to the incumbent 200, repeated 50, kernel avx2
"""


def manifest(floor: int) -> dict:
    return {"datasets": {"d": {"gate": {"min_cameras_registered": floor}}}}


def metrics(aligned: int, engine: int | None = None) -> dict:
    cameras = {"cameras_aligned": aligned, "cameras_total": 18,
               "reprojection": {"rms_px": 0.7}}
    if engine is not None:
        cameras["engine_report"] = {"registered": engine, "rms_px": 0.61}
    return {"reference_free": {"cameras": cameras},
            "timing": {"stages_s": {"MatchPhotos": 20.0}, "total_s": 60.0,
                       "peak_rss_mb": 900.0, "stage_peak_rss_mb": {"MatchPhotos": 800.0}}}


class ParseTest(unittest.TestCase):
    def test_every_timing_line_is_read(self):
        parsed = fixture_report.parse_matching_log(LOG)
        self.assertEqual(parsed["stages_ms"]["detect"], 10000.0)
        self.assertEqual(parsed["stages_ms"]["preselect"], 40.25)
        self.assertEqual(parsed["detect"]["describe_ms"], 16000.0)
        self.assertEqual(parsed["match"]["pairs_verified"], 120)
        self.assertEqual(parsed["pairs_to_match"], 140)
        self.assertEqual(parsed["keypoints_per_image"]["median"], 2000)
        self.assertEqual((parsed["registered"], parsed["offered"]), (16, 18))

    def test_scientific_notation_is_read(self):
        parsed = fixture_report.parse_matching_log(
            "MatchPhotos timing: stage detect 1.5e+06 ms\n")
        self.assertEqual(parsed["stages_ms"]["detect"], 1.5e6)

    def test_a_log_without_the_timers_has_no_breakdown(self):
        parsed = fixture_report.parse_matching_log("[info] nothing here\n")
        self.assertEqual(fixture_report.breakdown(parsed, 4), [])

    def test_breakdown_apportions_the_stage_wall_time_by_thread_time(self):
        rows = {r["part"]: r for r in fixture_report.breakdown(
            fixture_report.parse_matching_log(LOG), 4)}
        # decode 4 s of 40 s thread time shares 10 s of wall time: 1 s.
        self.assertAlmostEqual(rows["image decode + luminance"]["wall_s"], 1.0)
        self.assertAlmostEqual(rows["description (MLDB)"]["wall_s"], 4.0)
        # matching 6 of 32 thread-seconds shares 8 s of wall time: 1.5 s.
        self.assertAlmostEqual(rows["descriptor matching"]["wall_s"], 1.5)
        self.assertAlmostEqual(rows["geometric verification (RANSAC)"]["wall_s"], 6.5)
        self.assertAlmostEqual(rows["pair selection"]["wall_s"], 0.04025)
        # A stage under 100 ms is not listed on its own.
        self.assertNotIn("after matching (re-verification, diagnostics)", rows)


class OrderTest(unittest.TestCase):
    def test_stages_are_listed_in_pipeline_order(self):
        stages = {"ExportDem": 1.0, "BuildDem": 2.0, "MatchPhotos": 3.0, "AddPhotos": 0.1,
                  "AlignCameras": 4.0, "Zeta": 5.0}
        self.assertEqual([name for name, _ in fixture_report.ordered_stages(stages)],
                         ["AddPhotos", "MatchPhotos", "AlignCameras", "BuildDem", "ExportDem", "Zeta"])


class GateTest(unittest.TestCase):
    def test_meeting_the_floor_passes(self):
        result = fixture_report.evaluate("d", manifest(16), metrics(16, 16), LOG, 4)
        self.assertTrue(result["gate_ok"], result["problems"])

    def test_above_the_floor_passes(self):
        self.assertTrue(fixture_report.evaluate("d", manifest(16), metrics(18, 18), LOG, 4)["gate_ok"])

    def test_below_the_floor_fails(self):
        result = fixture_report.evaluate("d", manifest(16), metrics(15, 15), LOG, 4)
        self.assertFalse(result["gate_ok"])
        self.assertIn("below the floor of 16", result["problems"][0])

    def test_the_engine_and_the_project_must_agree(self):
        result = fixture_report.evaluate("d", manifest(0), metrics(16, 17), LOG, 4)
        self.assertFalse(result["gate_ok"])

    def test_the_floor_cannot_be_lowered_below_the_default_branch(self):
        result = fixture_report.evaluate("d", manifest(15), metrics(18, 18), LOG, 4, manifest(16))
        self.assertFalse(result["gate_ok"])
        self.assertIn("never lowered", result["problems"][0])

    def test_the_floor_may_be_raised(self):
        self.assertTrue(
            fixture_report.evaluate("d", manifest(17), metrics(18, 18), LOG, 4, manifest(16))["gate_ok"])

    def test_a_dataset_new_to_the_default_branch_is_not_compared(self):
        self.assertTrue(
            fixture_report.evaluate("d", manifest(16), metrics(16, 16), LOG, 4, {"datasets": {}})["gate_ok"])

    def test_timing_and_rms_never_fail_the_gate(self):
        slow = metrics(16, 16)
        slow["timing"]["total_s"] = 1.0e6
        slow["reference_free"]["cameras"]["reprojection"]["rms_px"] = 99.0
        self.assertTrue(fixture_report.evaluate("d", manifest(16), slow, LOG, 4)["gate_ok"])

    def test_the_report_names_the_verdict_and_the_breakdown(self):
        text = fixture_report.render(fixture_report.evaluate("d", manifest(16), metrics(16, 16), LOG, 4))
        self.assertIn("Gate: PASS", text)
        self.assertIn("geometric verification (RANSAC)", text)


class DepthTimingTest(unittest.TestCase):
    def test_every_depth_line_is_read(self):
        depth = fixture_report.parse_depth_log(DEPTH_LOG)
        self.assertEqual(depth["stages_ms"]["search"], 9000.0)
        self.assertEqual(depth["stages_ms"]["total"], 11400.0)
        self.assertEqual(depth["search"]["sweeps_ms"], 7900.0)
        self.assertEqual(depth["search"]["skipped_repeat"], 50)
        self.assertEqual(depth["search"]["kernel"], "avx2")

    def test_a_log_without_the_timers_has_no_depth_section_data(self):
        self.assertEqual(fixture_report.parse_depth_log("[info] nothing\n"), {"stages_ms": {}})

    def test_the_report_has_the_depth_breakdown(self):
        result = fixture_report.evaluate("d", manifest(16), metrics(16, 16), LOG + DEPTH_LOG, 4)
        text = fixture_report.render(result)
        self.assertIn("### BuildDepthMaps breakdown", text)
        self.assertIn("red-black sweeps", text)
        self.assertIn("Kernel `avx2`", text)


class RepositoryManifestTest(unittest.TestCase):
    def test_the_fixture_has_a_floor_and_a_pinned_commit(self):
        manifest_path = Path(__file__).resolve().parent.parent / "datasets.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        fixtures = [n for n, d in data["datasets"].items() if d.get("fixture")]
        self.assertTrue(fixtures)
        for name in fixtures:
            dataset = data["datasets"][name]
            self.assertIsInstance(dataset["gate"]["min_cameras_registered"], int, name)
            self.assertRegex(dataset["images_archive"]["url"], r"/[0-9a-f]{40}$", name)
            self.assertEqual(fixture_report.check_floor(name, data, None), [], name)


if __name__ == "__main__":
    unittest.main()
