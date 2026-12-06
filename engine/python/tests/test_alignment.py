#!/usr/bin/env python3
"""Alignment through the Python front end: match -> align -> depth -> cloud.

What this file pins:

  * the three-view scene aligns through run_task and the numbers a user reads
    (registered cameras, tie points, camera centres) survive a save/load round
    trip bit-for-bit within 1e-6, i.e. the project file and the live chunk are
    two code paths that agree;
  * every task parameter added by the alignment work is declared under its
    Metashape-style name and is accepted by the binder;
  * the recorded parameters (reset_alignment, group_size, cameras) reach the
    chunk meta; a hierarchical run exposes Chunk.components;
  * Sensor.rolling_shutter / Chunk.set_sensor_rolling_shutter and
    Chunk.set_sensor_type ("spherical") round-trip through a saved project;
  * depth maps and a dense cloud build on the aligned scene.

Plain unittest, no pytest.
"""

import os
import tempfile
import unittest

import alphashape

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
SCENE = [os.path.join(DATA_DIR, name) for name in ("scene_0.jpg", "scene_1.jpg", "scene_2.jpg")]

TOL = 1e-6

# Parameters added by the alignment work, per task.
EXPECTED_PARAMS = {
    "AlignCameras": ["cameras", "by_reference", "reset_alignment", "group_size"],
    "OptimizeCameras": ["fit_rig", "fit_rolling_shutter", "frame_interval_s"],
    "MergeChunks": ["merge_tracks", "merge_tiepoint_tolerance", "optimize_after_merge"],
    "AlignChunks": ["method"],
}


def scene_document():
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(SCENE))
    return doc, chunk


def aligned_document(**align_kwargs):
    doc, chunk = scene_document()
    doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
    doc.run_task("AlignCameras", **align_kwargs)
    return doc, chunk


def summary(chunk):
    return {
        "registered": chunk.aligned_camera_count,
        "tie_points": chunk.tie_point_count,
        "centres": [list(camera.center) for camera in chunk.cameras],
    }


def reload(doc):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "project.psx")
        doc.save(path)
        loaded = alphashape.load_project(path)
    return loaded, loaded.chunk(loaded.active_chunk.id)


class TestPipeline(unittest.TestCase):
    def test_match_align_roundtrip_numbers_agree(self):
        doc, chunk = aligned_document()
        before = summary(chunk)
        self.assertEqual(before["registered"], 3)
        self.assertGreater(before["tie_points"], 50)

        _, loaded = reload(doc)
        after = summary(loaded)
        self.assertEqual(after["registered"], before["registered"])
        self.assertEqual(after["tie_points"], before["tie_points"])
        for a, b in zip(before["centres"], after["centres"]):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, delta=TOL)

    def test_depth_and_cloud_on_aligned_scene(self):
        doc, chunk = aligned_document()
        doc.run_task("BuildDepthMaps", downscale=4)
        self.assertEqual(len(chunk.depth_maps), 3)
        doc.run_task("BuildPointCloud")
        self.assertGreater(chunk.point_cloud["point_count"]
                           if isinstance(chunk.point_cloud, dict)
                           else chunk.point_cloud.point_count, 0)


class TestParameters(unittest.TestCase):
    def test_declared_names(self):
        for task, names in EXPECTED_PARAMS.items():
            declared = set(alphashape.task_params(task))
            for name in names:
                self.assertIn(name, declared, "{}.{} missing".format(task, name))

    def test_reset_alignment_is_recorded_and_realigns(self):
        doc, chunk = aligned_document()
        doc.run_task("AlignCameras", reset_alignment=True)
        self.assertEqual(chunk.aligned_camera_count, 3)
        self.assertIn(chunk.meta["AlignCameras/reset_alignment"].lower(), ("true", "1"))

    def test_camera_subset_is_accepted_and_recorded(self):
        doc, chunk = aligned_document()
        label = chunk.cameras[2].label
        doc.run_task("AlignCameras", cameras=[label])
        self.assertEqual(chunk.aligned_camera_count, 3)
        self.assertIn(label, chunk.meta["AlignCameras/cameras"])

    def test_hierarchical_group_size_exposes_components(self):
        doc, chunk = aligned_document(group_size=3)
        self.assertEqual(chunk.meta["AlignCameras/group_size"], "3")
        self.assertIsInstance(chunk.components, list)
        for component in chunk.components:
            self.assertEqual(
                sorted(component), sorted(["id", "label", "cameras", "placed"])
            )

    def test_group_size_below_three_is_refused(self):
        doc, _ = scene_document()
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        with self.assertRaises(alphashape.Error):
            doc.run_task("AlignCameras", group_size=2)

    def test_new_kwargs_pass_the_binder(self):
        # The binder must accept every new keyword; a task-level refusal (no
        # references, no rig, no rolling shutter) is a different error class.
        doc, chunk = aligned_document()
        for task, kwargs in (
            ("AlignCameras", {"by_reference": True}),
            ("OptimizeCameras", {"fit_rig": True}),
            ("OptimizeCameras", {"fit_rolling_shutter": True, "frame_interval_s": 0.1}),
            ("MergeChunks", {"merge_tracks": True, "merge_tiepoint_tolerance": 0.5,
                             "optimize_after_merge": False}),
            ("AlignChunks", {"method": "points"}),
        ):
            try:
                doc.run_task(task, **kwargs)
            except (alphashape.InvalidArgumentError, TypeError) as exc:
                self.fail("{} rejected {}: {}".format(task, kwargs, exc))
            except alphashape.Error:
                pass
            doc.active_chunk = chunk


class TestSensorModel(unittest.TestCase):
    def test_rolling_shutter_roundtrip(self):
        doc, chunk = scene_document()
        self.assertFalse(chunk.sensors[0].rolling_shutter["enabled"])
        chunk.set_sensor_rolling_shutter(0, True, readout_time_s=0.02, direction=-1)
        rs = chunk.sensors[0].rolling_shutter
        self.assertTrue(rs["enabled"])
        self.assertAlmostEqual(rs["readout_time_s"], 0.02, delta=TOL)
        self.assertEqual(rs["direction"], -1)

        _, loaded = reload(doc)
        rs = loaded.sensors[0].rolling_shutter
        self.assertTrue(rs["enabled"])
        self.assertAlmostEqual(rs["readout_time_s"], 0.02, delta=TOL)
        self.assertEqual(rs["direction"], -1)

    def test_rolling_shutter_validation(self):
        _, chunk = scene_document()
        with self.assertRaises(ValueError):
            chunk.set_sensor_rolling_shutter(0, True, readout_time_s=-1.0)
        with self.assertRaises(ValueError):
            chunk.set_sensor_rolling_shutter(0, True, direction=2)
        with self.assertRaises(ValueError):
            chunk.set_sensor_rolling_shutter(7, True)

    def test_spherical_type_roundtrip(self):
        doc, chunk = scene_document()
        self.assertEqual(chunk.sensors[0].type, "frame")
        chunk.set_sensor_type(0, "spherical")
        self.assertEqual(chunk.sensors[0].type, "spherical")
        self.assertEqual(chunk.sensors[0].calibration.type, "spherical")
        _, loaded = reload(doc)
        self.assertEqual(loaded.sensors[0].type, "spherical")
        with self.assertRaises(ValueError):
            chunk.set_sensor_type(0, "pinhole")


if __name__ == "__main__":
    unittest.main()
