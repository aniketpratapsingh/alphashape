#!/usr/bin/env python3
"""The machine-learning surface through the Python front end (WP-15.16).

  * ModelManager / Application.models: index listing, status, the licence gate,
    download from a local file:// url_base (no network), integrity checks and
    removal. The download tests use a small index of their own, so none of them
    fetches the real u2net model.
  * Chunk.classifyPoints / assignClass / resetClassification on a fused point
    cloud, with a hand-written LightGBM text model (no ONNX Runtime involved).
  * GenerateMasks(masking_mode="ai"), which needs ONNX Runtime and the verified
    u2net model and skips with the reason when either is absent.
  * Chunk.locateReflectancePanels / calibrateReflectance wiring.

Nothing here touches the network. Run with plain unittest, no pytest.
"""

import hashlib
import os
import pathlib
import tempfile
import unittest

import alphashape

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
PHOTOS = [os.path.join(DATA_DIR, name) for name in ("cam_a1.jpg", "cam_a2.jpg")]
SCENE = [os.path.join(DATA_DIR, name) for name in ("scene_0.jpg", "scene_1.jpg", "scene_2.jpg")]

PAYLOAD = b"alphashape model payload\n" * 64


def entry_for(payload, name="tiny", url="file:///unused/tiny.bin"):
    return {
        "name": name,
        "task": "unit_test",
        "arch": "none",
        "file": "tiny.bin",
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "url": url,
        "licence": "MIT",
        "source_page": "https://example.invalid/tiny",
        "notes": "test entry",
    }


class ManagerFixture(unittest.TestCase):
    """A temporary store, a temporary 'mirror' directory and a manager over both."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = pathlib.Path(self._tmp.name)
        self.store = root / "store"
        self.licences = root / "licences"
        self.mirror = root / "mirror"
        self.mirror.mkdir()
        (self.mirror / "tiny.bin").write_bytes(PAYLOAD)
        self.manager = self.make_manager()

    def make_manager(self, index=None):
        return alphashape.ModelManager(
            model_dir=str(self.store),
            licence_dir=str(self.licences),
            url_base=self.mirror.as_uri(),
            index=[entry_for(PAYLOAD)] if index is None else index,
        )


class TestModelManager(ManagerFixture):
    def test_list_and_entry(self):
        entries = self.manager.list()
        self.assertEqual([e["name"] for e in entries], ["tiny"])
        entry = self.manager.entry("tiny")
        self.assertEqual(entry["task"], "unit_test")
        self.assertEqual(entry["bytes"], len(PAYLOAD))
        self.assertEqual(entry["sha256"], hashlib.sha256(PAYLOAD).hexdigest())
        self.assertTrue(entry["pinned"])
        self.assertEqual(entry["status"], "NotDownloaded")
        self.assertFalse(entry["licence_accepted"])
        self.assertEqual([e["name"] for e in self.manager.list("unit_test")], ["tiny"])
        self.assertEqual(self.manager.list("other_task"), [])
        self.assertEqual(self.manager.model_dir, str(self.store))
        self.assertEqual(os.path.basename(self.manager.model_path("tiny")), "tiny.bin")

    def test_unknown_model_is_a_value_error(self):
        with self.assertRaises(alphashape.ValueError):
            self.manager.status("nope")
        with self.assertRaises(alphashape.ValueError):
            self.manager.entry("nope")

    def test_download_needs_the_licence(self):
        with self.assertRaises(alphashape.Error) as caught:
            self.manager.download("tiny")
        self.assertIn("licence", str(caught.exception))
        self.assertEqual(self.manager.status("tiny"), "NotDownloaded")

    def test_download_verify_remove(self):
        self.assertFalse(self.manager.licence_accepted("tiny"))
        self.manager.accept_licence("tiny")
        self.assertTrue(self.manager.licence_accepted("tiny"))
        self.manager.download("tiny")
        self.assertEqual(self.manager.status("tiny"), "Ready")
        path = self.manager.model_path("tiny")
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), PAYLOAD)
        # A second download of a verified model is a no-op.
        self.manager.download("tiny")
        self.assertEqual(self.manager.status("tiny"), "Ready")
        self.assertTrue(self.manager.remove("tiny"))
        self.assertEqual(self.manager.status("tiny"), "NotDownloaded")
        self.assertFalse(os.path.exists(path))
        self.assertFalse(self.manager.remove("tiny"))

    def test_revoking_the_licence_closes_the_gate(self):
        self.manager.accept_licence("tiny")
        self.manager.revoke_licence("tiny")
        self.assertFalse(self.manager.licence_accepted("tiny"))
        with self.assertRaises(alphashape.Error):
            self.manager.download("tiny")

    def test_corrupt_file_is_reported(self):
        path = pathlib.Path(self.manager.model_path("tiny"))
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not the model")
        self.assertEqual(self.manager.status("tiny"), "Corrupt")

    def test_digest_mismatch_fails_and_leaves_nothing(self):
        (self.mirror / "tiny.bin").write_bytes(b"tampered" * 40)
        self.manager.accept_licence("tiny")
        with self.assertRaises(alphashape.Error) as caught:
            self.manager.download("tiny")
        self.assertIn("integrity", str(caught.exception))
        self.assertEqual(self.manager.status("tiny"), "NotDownloaded")

    def test_bad_index_is_a_value_error(self):
        bad = entry_for(PAYLOAD)
        bad["sha256"] = "xyz"
        with self.assertRaises(alphashape.ValueError):
            self.make_manager(index=[bad])

    def test_bundled_index_lists_u2net(self):
        manager = alphashape.ModelManager(
            model_dir=str(self.store), licence_dir=str(self.licences))
        entry = manager.entry("u2net")
        self.assertEqual(entry["task"], "background_masking")
        self.assertEqual(entry["licence"], "Apache-2.0")
        self.assertEqual(entry["status"], "NotDownloaded")
        self.assertTrue(entry["pinned"])

    def test_unpinned_entry_is_refused(self):
        unpinned = entry_for(PAYLOAD)
        unpinned["sha256"] = "0" * 64
        manager = self.make_manager(index=[unpinned])
        manager.accept_licence("tiny")
        with self.assertRaises(alphashape.Error) as caught:
            manager.download("tiny")
        self.assertIn("pinned", str(caught.exception))

    def test_application_models(self):
        previous = os.environ.get("ALPHASHAPE_MODEL_DIR")
        os.environ["ALPHASHAPE_MODEL_DIR"] = str(self.store)
        try:
            app = alphashape.application()
            for manager in (app.models, app.modelManager):
                self.assertEqual(manager.model_dir, str(self.store))
                self.assertIn("u2net", [e["name"] for e in manager.list()])
        finally:
            if previous is None:
                del os.environ["ALPHASHAPE_MODEL_DIR"]
            else:
                os.environ["ALPHASHAPE_MODEL_DIR"] = previous

    def test_download_models_task_rejects_unknown_names(self):
        doc = alphashape.Document()
        doc.active_chunk = doc.addChunk("Chunk 1")
        with self.assertRaises(alphashape.Error):
            doc.run_task("DownloadModels", models=["no_such_model"],
                         model_dir=str(self.store))
        # No models listed: nothing to do.
        doc.run_task("DownloadModels", model_dir=str(self.store))


class TestAiMasks(unittest.TestCase):
    def test_ai_mode_runs_or_skips_with_the_reason(self):
        doc = alphashape.Document()
        chunk = doc.addChunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(PHOTOS))
        try:
            chunk.generateMasks(masking_mode="ai", ai_model="u2net", ai_threshold=0.5)
        except alphashape.Error as error:
            message = str(error)
            self.assertTrue(message)
            self.skipTest("AI masking unavailable (ONNX Runtime, the verified u2net "
                          "model or its accepted licence is absent): " + message)
        self.assertEqual(len(chunk.masks), len(chunk.cameras))
        for view in chunk.masks:
            self.assertEqual(view.source, "ai:u2net")
            self.assertEqual(len(view.data), view.width * view.height)

    def test_unknown_ai_model_is_an_error(self):
        doc = alphashape.Document()
        chunk = doc.addChunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(PHOTOS))
        with self.assertRaises(alphashape.Error):
            chunk.generateMasks(masking_mode="ai", ai_model="no_such_model")


class TestReflectance(unittest.TestCase):
    def test_locate_and_calibrate_wiring(self):
        doc = alphashape.Document()
        chunk = doc.addChunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(PHOTOS))
        # Photos without a decodable tag are left untouched; cameras may be
        # given as Camera objects, labels or None.
        chunk.locateReflectancePanels(cameras=[chunk.cameras[0]], panel_name="panel")
        chunk.locateReflectancePanels(cameras=None, panel_name="panel")
        with self.assertRaises(alphashape.ValueError):
            chunk.calibrateReflectance()
        with self.assertRaises(alphashape.ValueError):
            chunk.calibrateReflectance(panels=["panel"], sun_sensor=True)


def lightgbm_constant_model(winner, margin):
    """A 24-feature, 18-class model whose class `winner` always scores `margin`."""
    text = ("tree\nversion=v4\nnum_class=18\nnum_tree_per_iteration=18\n"
            "max_feature_idx=23\nobjective=multiclass num_class:18\n\n")
    for cls in range(18):
        value = margin if cls == winner else 0.0
        text += "Tree=%d\nnum_leaves=1\nleaf_value=%r\n\n\n" % (cls, float(value))
    return text + "end of trees\n"


class TestClassification(unittest.TestCase):
    GROUND = 2
    CREATED = 0
    UNCLASSIFIED = 1

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.model_path = os.path.join(cls._tmp.name, "ground.txt")
        with open(cls.model_path, "w", newline="\n") as handle:
            handle.write(lightgbm_constant_model(cls.GROUND, 5.0))
        cls.doc = alphashape.Document()
        cls.chunk = cls.doc.addChunk("Chunk 1")
        cls.doc.active_chunk = cls.chunk
        cls.doc.run_task("AddPhotos", filenames=list(SCENE))
        cls.doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        cls.doc.run_task("AlignCameras")
        cls.doc.run_task("BuildDepthMaps", downscale=4)
        cls.doc.run_task("BuildPointCloud")
        cls.count = cls.chunk.point_cloud["point_count"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        if self.count < 4:
            self.skipTest("the fused cloud of the scene fixture is too small to classify")
        self.chunk.resetClassification()

    def classes(self):
        return self.chunk.point_cloud["classes"]

    def test_reset_sets_every_point_created(self):
        self.assertEqual(self.classes(), [self.CREATED] * self.count)

    def test_classify_points_assigns_the_winning_class(self):
        self.chunk.classifyPoints(model_path=self.model_path, min_confidence=0.5)
        self.assertEqual(self.classes(), [self.GROUND] * self.count)

    def test_confidence_gate_leaves_points_unclassified(self):
        # softmax of one class at +5 over 17 at 0 is about 0.90.
        self.chunk.classifyPoints(model_path=self.model_path, min_confidence=0.95)
        self.assertEqual(self.classes(), [self.UNCLASSIFIED] * self.count)

    def test_classify_points_task_form_respects_target(self):
        self.chunk.classifyPoints(path_to_model=self.model_path, target="Water")
        self.assertEqual(self.classes(), [7] * self.count)
        self.chunk.resetClassification()
        self.chunk.classifyPoints(path_to_model=self.model_path, source="Ground")
        self.assertEqual(self.classes(), [self.CREATED] * self.count)
        with self.assertRaises(alphashape.Error):
            self.chunk.classifyPoints(
                path_to_model=os.path.join(self._tmp.name, "missing.txt"))

    def test_classify_overlap_points_runs(self):
        self.chunk.classifyOverlapPoints()
        self.assertEqual(len(self.classes()), self.count)

    def test_assign_class_by_indices_and_mask(self):
        self.chunk.assignClass([0, 2], 5)
        classes = self.classes()
        self.assertEqual(classes[0], 5)
        self.assertEqual(classes[2], 5)
        self.assertEqual(classes[1], self.CREATED)

        mask = [False] * self.count
        mask[1] = True
        self.chunk.assignClass(mask, 7)
        self.assertEqual(self.classes()[1], 7)
        self.assertEqual(self.classes()[0], 5)

        self.chunk.assignClass(None, 3)
        self.assertEqual(self.classes(), [3] * self.count)

        self.chunk.resetClassification(points=[0])
        self.assertEqual(self.classes()[0], self.CREATED)
        self.assertEqual(self.classes()[1], 3)

    def test_empty_index_list_selects_nothing(self):
        self.chunk.assignClass([], 9)
        self.assertEqual(self.classes(), [self.CREATED] * self.count)

    def test_invalid_arguments(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.assignClass(None, 18)
        with self.assertRaises(alphashape.ValueError):
            self.chunk.assignClass(None, -1)
        with self.assertRaises(alphashape.ValueError):
            self.chunk.assignClass([self.count], 3)
        with self.assertRaises(alphashape.ValueError):
            self.chunk.assignClass([True, False], 3)
        with self.assertRaises(TypeError):
            self.chunk.assignClass(["a"], 3)

    def test_bad_model_files(self):
        with self.assertRaises(alphashape.Error):
            self.chunk.classifyPoints(
                model_path=os.path.join(self._tmp.name, "missing.txt"))
        wrong = os.path.join(self._tmp.name, "wrong.txt")
        with open(wrong, "w", newline="\n") as handle:
            handle.write("tree\nversion=v4\nnum_class=3\nnum_tree_per_iteration=3\n"
                         "max_feature_idx=1\nobjective=multiclass num_class:3\n\n"
                         "Tree=0\nnum_leaves=1\nleaf_value=0\n\n"
                         "Tree=1\nnum_leaves=1\nleaf_value=0\n\n"
                         "Tree=2\nnum_leaves=1\nleaf_value=0\n\nend of trees\n")
        with self.assertRaises(alphashape.ValueError):
            self.chunk.classifyPoints(model_path=wrong)


if __name__ == "__main__":
    unittest.main()
