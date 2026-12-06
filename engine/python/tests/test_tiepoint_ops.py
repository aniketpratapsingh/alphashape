#!/usr/bin/env python3
"""Tie-point clean-up, thinning, filtering and gradual selection (Python surface).

The geometry is covered by the C++ tests (tests/test_tiepoint_ops.cpp), which can
build tie points with exact poses. These tests pin the binding: the task
shortcuts run and record their parameters, the Metashape-shaped
`TiePoints.Filter` is reachable under both names, and empty tie points are a
harmless no-op.

Plain unittest, no pytest.
"""

import os
import unittest

import alphashape

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
FIXTURE_A = os.path.join(DATA_DIR, "fixture_a.pgm")
FIXTURE_B = os.path.join(DATA_DIR, "fixture_b.pgm")


def document_with_photos():
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=[FIXTURE_A, FIXTURE_B])
    return doc, chunk


class TestTiePointOps(unittest.TestCase):
    def test_task_shortcuts_record_parameters_and_leave_empty_tie_points(self):
        _, chunk = document_with_photos()
        chunk.cleanTiePoints(max_reprojection_px=2.0, remove_duplicates=False)
        chunk.thinTiePoints(max_points_per_camera=10)
        chunk.filterTiePoints(count_min=3)
        self.assertEqual(float(chunk.meta["CleanTiePoints/max_reprojection_px"]), 2.0)
        self.assertEqual(int(chunk.meta["ThinTiePoints/max_points_per_camera"]), 10)
        self.assertEqual(int(chunk.meta["FilterTiePoints/count_min"]), 3)
        self.assertEqual(chunk.track_count, 0)

    def test_filter_is_metashape_shaped(self):
        self.assertIs(alphashape.TiePoints.Filter, alphashape.TiePointFilter)
        names = ("ReprojectionError", "ReconstructionUncertainty", "ImageCount",
                 "ProjectionAccuracy")
        for index, name in enumerate(names):
            self.assertEqual(getattr(alphashape.TiePoints.Filter, name), index)

        _, chunk = document_with_photos()
        for criterion in (0, 1, 2, 3, "ImageCount"):
            tie_filter = alphashape.TiePoints.Filter()
            tie_filter.init(chunk, criterion=criterion)
            self.assertEqual(tie_filter.values, [])
            self.assertEqual(tie_filter.selectPoints(1.0), 0)
            self.assertEqual(tie_filter.selected, [])
            self.assertEqual(tie_filter.removePoints(1.0), 0)
        with self.assertRaises(alphashape.ValueError):
            alphashape.TiePoints.Filter().init(chunk, criterion=17)
        with self.assertRaises(alphashape.ValueError):
            alphashape.TiePoints.Filter().selectPoints(1.0)

    def test_triangulate_accepts_metashape_spellings(self):
        _, chunk = document_with_photos()
        chunk.triangulateTiePoints(max_error=3.0, min_image=2)
        self.assertEqual(
            float(chunk.meta["TriangulateTiePoints/max_reprojection_error_px"]), 3.0)
        with self.assertRaises(alphashape.ValueError):
            chunk.triangulateTiePoints(max_error=3.0, max_reprojection_error_px=3.0)


if __name__ == "__main__":
    unittest.main()
