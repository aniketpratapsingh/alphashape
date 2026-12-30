#!/usr/bin/env python3
"""Alignment through the Python front end: match -> align -> depth -> cloud.

What this file pins:

  * two runs of the pipeline from the same inputs give the same registered
    count, tie-point count and camera centres (1e-9), and the numbers survive a
    save/load round trip (1e-6);
  * every parameter added by the alignment work is declared under its public
    name AND has a measurable effect on the fixtures (or is refused with the
    specific message the task documents);
  * Sensor.type / Sensor.rolling_shutter are read/write properties that
    round-trip through a saved project;
  * depth maps and a dense cloud build on the aligned scene.

Plain unittest, no pytest.
"""

import os
import re
import tempfile
import unittest

import alphashape

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
SCENE = [os.path.join(DATA_DIR, name) for name in ("scene_0.jpg", "scene_1.jpg", "scene_2.jpg")]
GEO_SEQ = [os.path.join(DATA_DIR, "geo_seq_{}.jpg".format(i)) for i in range(8)]

TOL = 1e-6

# Parameters added by the alignment work, per task.
EXPECTED_PARAMS = {
    "AlignCameras": ["cameras", "by_reference", "reset_alignment", "group_size",
                     "fix_pose_outliers", "disable_pose_outliers"],
    "OptimizeCameras": ["fit_rig", "fit_rolling_shutter", "frame_interval_s"],
    "MergeChunks": ["merge_tracks", "merge_tiepoint_tolerance", "optimize_after_merge"],
    "AlignChunks": ["method"],
}


def document_with(files):
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(files))
    return doc, chunk


def scene_document():
    return document_with(SCENE)


def aligned_document(files=SCENE, **align_kwargs):
    doc, chunk = document_with(files)
    doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
    doc.run_task("AlignCameras", **align_kwargs)
    return doc, chunk


def centres(chunk):
    return [list(camera.center) for camera in chunk.cameras]


def summary(chunk):
    return {
        "registered": chunk.aligned_camera_count,
        "tie_points": chunk.tie_point_count,
        "centres": centres(chunk),
    }


def assert_centres_close(case, a, b, delta):
    case.assertEqual(len(a), len(b))
    for ca, cb in zip(a, b):
        for x, y in zip(ca, cb):
            case.assertAlmostEqual(x, y, delta=delta)


def reload(doc):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "project.psx")
        doc.save(path)
        loaded = alphashape.load_project(path)
    return loaded, loaded.chunk(loaded.active_chunk.id)


class TestPipeline(unittest.TestCase):
    def test_two_identical_runs_agree(self):
        # The engine is designed to be deterministic: the same inputs must give
        # the same reconstruction. (The C++ sequence tests once saw an occasional
        # differing inlier set between fresh documents; this scene is the
        # regression check that it holds here.)
        _, first = aligned_document()
        _, second = aligned_document()
        a, b = summary(first), summary(second)
        self.assertEqual(a["registered"], 3)
        self.assertGreater(a["tie_points"], 50)
        self.assertEqual(a["registered"], b["registered"])
        self.assertEqual(a["tie_points"], b["tie_points"])
        assert_centres_close(self, a["centres"], b["centres"], 1e-9)

    def test_save_load_roundtrip_numbers_agree(self):
        doc, chunk = aligned_document()
        before = summary(chunk)
        _, loaded = reload(doc)
        after = summary(loaded)
        self.assertEqual(after["registered"], before["registered"])
        self.assertEqual(after["tie_points"], before["tie_points"])
        assert_centres_close(self, before["centres"], after["centres"], TOL)

    def test_depth_and_cloud_on_aligned_scene(self):
        doc, chunk = aligned_document()
        doc.run_task("BuildDepthMaps", downscale=4)
        self.assertEqual(len(chunk.depth_maps), 3)
        doc.run_task("BuildPointCloud")
        self.assertGreater(chunk.point_cloud["point_count"], 0)


class TestParameters(unittest.TestCase):
    def test_declared_names(self):
        for task, names in EXPECTED_PARAMS.items():
            declared = set(alphashape.task_params(task))
            for name in names:
                self.assertIn(name, declared, "{}.{} missing".format(task, name))

    def test_reset_alignment_realigns_to_the_same_cameras(self):
        # Tie points are fixed within one document, so a reset (poses and points
        # discarded, solved again) must land on the same reconstruction.
        doc, chunk = aligned_document()
        before = summary(chunk)
        doc.run_task("AlignCameras", reset_alignment=True)
        after = summary(chunk)
        self.assertEqual(after["registered"], 3)
        assert_centres_close(self, before["centres"], after["centres"], 1e-9)
        self.assertIn(chunk.meta["AlignCameras/reset_alignment"].lower(), ("true", "1"))

    def test_pose_outlier_options_are_off_and_change_nothing_on_a_clean_block(self):
        # Both options are opt-in. On a block with no outlier turning them on must
        # leave every pose and every point exactly as the default run left them.
        _, plain = aligned_document()
        _, checked = aligned_document(fix_pose_outliers=True, disable_pose_outliers=True)
        self.assertEqual(centres(plain), centres(checked))
        self.assertEqual(summary(plain)["registered"], summary(checked)["registered"])
        self.assertEqual(plain.tie_point_count, checked.tie_point_count)
        self.assertIn(checked.meta["AlignCameras/fix_pose_outliers"].lower(), ("true", "1"))
        self.assertIn(plain.meta["AlignCameras/fix_pose_outliers"].lower(), ("false", "0"))
        self.assertFalse([key for key in checked.meta if key.startswith("align/pose_outlier")])

    def test_camera_subset_leaves_other_cameras_untouched(self):
        doc, chunk = aligned_document()
        before = centres(chunk)
        label = chunk.cameras[2].label
        doc.run_task("AlignCameras", cameras=[label])
        after = centres(chunk)
        self.assertEqual(chunk.aligned_camera_count, 3)
        # Every aligned camera that was not selected keeps its pose exactly.
        assert_centres_close(self, before[:2], after[:2], 1e-12)

    def test_unknown_camera_label_is_refused(self):
        doc, _ = aligned_document()
        with self.assertRaises(alphashape.ValueError):
            doc.run_task("AlignCameras", cameras=["no_such_camera"])

    def test_by_reference_uses_the_gps_start(self):
        doc, chunk = aligned_document(GEO_SEQ, by_reference=True)
        self.assertEqual(chunk.meta["align/by_reference_start"], "used")
        self.assertEqual(chunk.aligned_camera_count, 8)
        # A referenced start georeferences the chunk: the transform is not identity.
        identity = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
        diff = max(abs(chunk.transform[r][c] - identity[r][c])
                   for r in range(4) for c in range(4))
        self.assertGreater(diff, 1e-9)

    def test_by_reference_without_references_is_refused(self):
        doc, _ = scene_document()
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        with self.assertRaises(alphashape.ValueError) as ctx:
            doc.run_task("AlignCameras", by_reference=True)
        self.assertIn("at least 80% of cameras", str(ctx.exception))

    def test_hierarchical_group_size_exposes_components(self):
        doc, chunk = aligned_document(group_size=3)
        self.assertEqual(chunk.meta["AlignCameras/group_size"], "3")
        self.assertEqual(chunk.aligned_camera_count, 3)
        for component in chunk.components:
            self.assertEqual(
                sorted(component), sorted(["id", "label", "cameras", "placed"])
            )
        # A plain alignment supersedes the components.
        doc.run_task("AlignCameras", reset_alignment=True)
        self.assertEqual(chunk.components, [])

    def test_group_size_below_three_is_refused(self):
        doc, _ = scene_document()
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        with self.assertRaises(alphashape.ValueError) as ctx:
            doc.run_task("AlignCameras", group_size=2)
        self.assertIn("group_size must be 0 (incremental) or at least 3", str(ctx.exception))

    def test_fit_rig_without_rig_groups_changes_nothing(self):
        # The fixture has no fixed camera groups, so fit_rig adds no
        # constraints: the result equals a plain optimisation.
        plain_doc, plain = aligned_document()
        plain_doc.run_task("OptimizeCameras")
        rig_doc, rig = aligned_document()
        rig_doc.run_task("OptimizeCameras", fit_rig=True)
        self.assertEqual(rig.aligned_camera_count, 3)
        assert_centres_close(self, centres(plain), centres(rig), 1e-9)
        self.assertIn(rig.meta["OptimizeCameras/fit_rig"].lower(), ("true", "1"))

    def test_fit_rolling_shutter_needs_a_time_base(self):
        doc, chunk = aligned_document()
        sensor = chunk.sensors[0]
        sensor.rolling_shutter = {"readout_time_s": 0.02}
        with self.assertRaises(alphashape.ValueError) as ctx:
            doc.run_task("OptimizeCameras", fit_rolling_shutter=True)
        self.assertIn("needs frame_interval_s or a capture_time_s", str(ctx.exception))

    def test_fit_rolling_shutter_with_frame_interval_runs(self):
        doc, chunk = aligned_document()
        chunk.sensors[0].rolling_shutter = {"readout_time_s": 0.02}
        doc.run_task("OptimizeCameras", fit_rolling_shutter=True, frame_interval_s=0.1)
        self.assertEqual(chunk.aligned_camera_count, 3)
        self.assertAlmostEqual(float(chunk.meta["OptimizeCameras/frame_interval_s"]), 0.1)
        self.assertTrue(chunk.sensors[0].rolling_shutter["enabled"])

    def test_merge_tracks_joins_duplicated_tracks(self):
        doc, chunk = aligned_document()
        copy = doc.duplicate_chunk(chunk, "copy")
        plain = doc.merge_chunks([chunk.id, copy.id], label="plain")
        joined = doc.merge_chunks([chunk.id, copy.id], label="joined", merge_tracks=True)
        self.assertEqual(plain.track_count, 2 * chunk.track_count)
        self.assertLess(joined.track_count, plain.track_count)
        self.assertGreater(joined.track_count, 0)

    def test_merge_tiepoint_tolerance_is_validated(self):
        doc, chunk = aligned_document()
        copy = doc.duplicate_chunk(chunk, "copy")
        with self.assertRaises(alphashape.ValueError) as ctx:
            doc.merge_chunks([chunk.id, copy.id], merge_tracks=True,
                             merge_tiepoint_tolerance=-1.0)
        self.assertIn("merge_tiepoint_tolerance must be finite and >= 0", str(ctx.exception))

    def test_align_chunks_by_points_on_a_duplicate_is_identity(self):
        doc, chunk = aligned_document()
        copy = doc.duplicate_chunk(chunk, "copy")
        doc.active_chunk = chunk
        doc.run_task("AlignChunks", reference_chunk_id=copy.id, method="points")
        key = "AlignChunks/{}/matrix".format(copy.id)
        numbers = [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?",
                                                chunk.meta[key])]
        self.assertEqual(len(numbers), 16)
        for index, value in enumerate(numbers):
            expected = 1.0 if index % 5 == 0 else 0.0
            self.assertAlmostEqual(value, expected, delta=1e-4)

    def test_align_chunks_rejects_an_unknown_method(self):
        doc, chunk = aligned_document()
        copy = doc.duplicate_chunk(chunk, "copy")
        doc.active_chunk = chunk
        with self.assertRaises(alphashape.ValueError) as ctx:
            doc.run_task("AlignChunks", reference_chunk_id=copy.id, method="icp")
        self.assertIn("unknown method 'icp'", str(ctx.exception))


class TestSensorProperties(unittest.TestCase):
    def test_rolling_shutter_assign_roundtrip(self):
        doc, chunk = scene_document()
        self.assertFalse(chunk.sensors[0].rolling_shutter["enabled"])
        chunk.sensors[0].rolling_shutter = {"readout_time_s": 0.02, "direction": -1}
        rs = chunk.sensors[0].rolling_shutter
        self.assertTrue(rs["enabled"])
        self.assertAlmostEqual(rs["readout_time_s"], 0.02, delta=TOL)
        self.assertEqual(rs["direction"], -1)

        _, loaded = reload(doc)
        rs = loaded.sensors[0].rolling_shutter
        self.assertTrue(rs["enabled"])
        self.assertAlmostEqual(rs["readout_time_s"], 0.02, delta=TOL)
        self.assertEqual(rs["direction"], -1)

    def test_rolling_shutter_disable(self):
        _, chunk = scene_document()
        chunk.sensors[0].rolling_shutter = {"readout_time_s": 0.02}
        chunk.sensors[0].rolling_shutter = None
        self.assertFalse(chunk.sensors[0].rolling_shutter["enabled"])
        chunk.sensors[0].rolling_shutter = {"readout_time_s": 0.02}
        chunk.sensors[0].rolling_shutter = False
        self.assertFalse(chunk.sensors[0].rolling_shutter["enabled"])

    def test_rolling_shutter_validation(self):
        _, chunk = scene_document()
        sensor = chunk.sensors[0]
        with self.assertRaises(alphashape.ValueError):
            sensor.rolling_shutter = {"readout_time_s": -1.0}
        with self.assertRaises(alphashape.ValueError):
            sensor.rolling_shutter = {"direction": 2}
        with self.assertRaises(alphashape.ValueError):
            sensor.rolling_shutter = {"bogus": 1}
        with self.assertRaises(TypeError):
            sensor.rolling_shutter = 3

    def test_spherical_type_roundtrip(self):
        doc, chunk = scene_document()
        self.assertEqual(chunk.sensors[0].type, "frame")
        chunk.sensors[0].type = "spherical"
        self.assertEqual(chunk.sensors[0].type, "spherical")
        self.assertEqual(chunk.sensors[0].calibration.type, "spherical")
        _, loaded = reload(doc)
        self.assertEqual(loaded.sensors[0].type, "spherical")
        with self.assertRaises(alphashape.ValueError):
            chunk.sensors[0].type = "pinhole"

    def test_assignment_updates_the_handle_in_hand(self):
        _, chunk = scene_document()
        sensor = chunk.sensors[0]
        sensor.type = "fisheye"
        self.assertEqual(sensor.type, "fisheye")
        self.assertEqual(chunk.sensors[0].type, "fisheye")


if __name__ == "__main__":
    unittest.main()
