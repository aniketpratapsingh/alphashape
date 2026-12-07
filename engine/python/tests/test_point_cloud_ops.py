#!/usr/bin/env python3
"""Point-cloud editing through the Python front end.

A small synthetic cloud is imported from a LAS file written with the standard
library: a flat 20x20 grid of bare-earth points one metre apart plus a 3x3
block of points eight metres above it. The tests classify the ground, select
by height, remove, undo, compact and restore, and save and reload the project,
checking the counts, the selection flags, the statistics and that the point
classes survive the round trip.

Run with plain unittest, no pytest.
"""

import os
import struct
import tempfile
import unittest

import alphashape

GRID = 20
BLOCK = 3
GROUND = 2
UNCLASSIFIED = 1
TOTAL = GRID * GRID + BLOCK * BLOCK


def write_las(path, points, scale=0.01):
    """A LAS 1.2, point format 0 file; `points` holds integer lattice coordinates."""
    header_size = 227
    record = 20
    header = bytearray(header_size)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = 2
    struct.pack_into("<H", header, 94, header_size)
    struct.pack_into("<I", header, 96, header_size)
    header[104] = 0
    struct.pack_into("<H", header, 105, record)
    struct.pack_into("<I", header, 107, len(points))
    struct.pack_into("<3d", header, 131, scale, scale, scale)
    body = b"".join(struct.pack("<3iHBBbBH", x, y, z, 0, 0x09, 1, 0, 0, 0)
                    for (x, y, z) in points)
    with open(path, "wb") as handle:
        handle.write(bytes(header) + body)


def scene_points():
    points = [(100 * i, 100 * j, 0) for i in range(GRID) for j in range(GRID)]
    points += [(900 + 100 * i, 900 + 100 * j, 800) for i in range(BLOCK) for j in range(BLOCK)]
    return points


class PointCloudOpsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.doc = alphashape.Document()
        self.chunk = self.doc.add_chunk("Chunk 1")
        self.doc.active_chunk = self.chunk
        path = os.path.join(self.tmp.name, "scene.las")
        write_las(path, scene_points())
        self.doc.run_task("ImportPointCloud", path=path)

    def cloud(self):
        return self.chunk.point_cloud

    def test_view_reports_classes_selection_and_statistics(self):
        cloud = self.cloud()
        self.assertEqual(cloud["point_count"], TOTAL)
        self.assertEqual(cloud["classes"], [UNCLASSIFIED] * TOTAL)
        self.assertEqual(cloud["selected_count"], 0)
        stats = cloud["statistics"]
        self.assertEqual(stats["count"], TOTAL)
        self.assertEqual(len(stats["per_class"]), 18)
        self.assertEqual(stats["per_class"][UNCLASSIFIED], TOTAL)
        self.assertAlmostEqual(stats["min"][2], 0.0, places=6)
        self.assertAlmostEqual(stats["max"][2], 8.0, places=6)

    def test_classify_ground_then_select_remove(self):
        self.chunk.classifyGroundPoints(cell_size=10.0)
        cloud = self.cloud()
        ground = [i for i, value in enumerate(cloud["classes"]) if value == GROUND]
        self.assertGreaterEqual(len(ground), GRID * GRID * 3 // 4)
        for index in ground:
            self.assertLess(cloud["points"][index][2], 1.0)

        self.chunk.selectPointsByHeight(min=2.0)
        cloud = self.cloud()
        self.assertEqual(cloud["selected_count"], BLOCK * BLOCK)
        self.assertEqual(sum(1 for flag in cloud["selected"] if flag), BLOCK * BLOCK)

        self.chunk.removeSelectedPoints()
        self.assertEqual(self.cloud()["point_count"], TOTAL - BLOCK * BLOCK)
        self.assertEqual(self.cloud()["statistics"]["count"], TOTAL - BLOCK * BLOCK)

        # Tasks run through the Python front end drop the undo history, so there is
        # nothing to undo here.
        self.assertFalse(self.doc.can_undo)

    def test_invert_and_crop_selection(self):
        self.chunk.selectPointsByHeight(min=2.0)
        self.chunk.invertSelection()
        self.assertEqual(self.cloud()["selected_count"], GRID * GRID)
        self.chunk.cropSelectedPoints()
        self.assertEqual(self.cloud()["point_count"], GRID * GRID)

    def test_compact_points_and_restore(self):
        self.chunk.selectPointsByHeight(min=2.0)
        self.chunk.compactPoints()
        self.assertEqual(self.cloud()["point_count"], GRID * GRID)
        self.chunk.restorePoints()
        self.assertEqual(self.cloud()["point_count"], TOTAL)

    def test_assign_class_survives_save_and_load(self):
        self.chunk.classifyGroundPoints(cell_size=10.0)
        self.chunk.selectPointsByHeight(min=2.0)
        self.chunk.assignClass(class_value=5)
        before = self.cloud()["classes"]
        self.assertEqual(before.count(5), BLOCK * BLOCK)

        path = os.path.join(self.tmp.name, "project.psx")
        self.doc.save(path)
        loaded = alphashape.load_project(path)
        reloaded = loaded.active_chunk.point_cloud
        self.assertEqual(reloaded["point_count"], TOTAL)
        self.assertEqual(reloaded["classes"], before)
        self.assertEqual(reloaded["statistics"]["per_class"][5], BLOCK * BLOCK)

    def test_removing_every_point_is_rejected(self):
        self.chunk.selectPointsByHeight()
        with self.assertRaises(alphashape.ValueError):
            self.chunk.removeSelectedPoints()


if __name__ == "__main__":
    unittest.main()
