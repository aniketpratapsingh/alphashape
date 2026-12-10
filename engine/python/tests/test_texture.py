#!/usr/bin/env python3
"""Python texture surface: multi-page UV, BuildTexture, export/import, UV stats.

Pins the Chunk views and shortcuts over the texture tasks:

  * build_uv(page_count=3) gives a multi-page layout; uv_stats() reports one
    entry per page;
  * build_texture(blending_mode="natural") bakes one page per UV page;
    texture_pages / texture_page_count / texture_maps expose them;
  * export_texture writes one image per page, import_texture reads them back;
  * resize_texture changes a page's size;
  * the pages survive a project save and re-open.

Runs on the three-view scene at the smallest page size (256) to stay well under the
three-minute budget. Run with plain unittest, no pytest.
"""

import glob
import os
import tempfile
import unittest

import alphashape


DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
SCENE = [os.path.join(DATA_DIR, name) for name in ("scene_0.jpg", "scene_1.jpg", "scene_2.jpg")]

DOWNSCALE = 4
VOLUME_RESOLUTION = 48
PAGE_SIZE = 256
PAGES_REQUESTED = 3


def build_scene():
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(SCENE))
    doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
    doc.run_task("AlignCameras")
    doc.run_task("BuildDepthMaps", downscale=DOWNSCALE)
    doc.run_task("BuildPointCloud")
    doc.run_task("BuildModel", volume_resolution=VOLUME_RESOLUTION, face_count="low")
    return doc, chunk


class TestTexturePython(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = build_scene()

    def test_pipeline(self):
        chunk = self.chunk
        doc = self.doc

        # Nothing is baked before the tasks run.
        self.assertEqual(chunk.texture_page_count, 0)
        self.assertEqual(chunk.texture_pages, [])
        self.assertEqual(chunk.texture_maps, [])

        chunk.build_uv(page_count=PAGES_REQUESTED, texture_size=PAGE_SIZE)
        stats = chunk.uv_stats(PAGE_SIZE)
        pages = len(stats["pages"])
        # The page count is min(requested, non-empty charts).
        self.assertGreaterEqual(pages, 2)
        self.assertLessEqual(pages, PAGES_REQUESTED)
        self.assertEqual(sum(p["face_count"] for p in stats["pages"]) + stats["degenerate_faces"],
                         chunk.model["face_count"])
        for page in stats["pages"]:
            self.assertGreater(page["fill_ratio"], 0.0)
            self.assertLessEqual(page["fill_ratio"], 1.0)
            self.assertLessEqual(page["density_min"], page["density_median"])
            self.assertLessEqual(page["density_median"], page["density_max"])
        with self.assertRaises(alphashape.ValueError):
            chunk.uv_stats(-1)

        # camelCase and snake_case shortcuts are the same task.
        chunk.buildTexture(blending_mode="natural", texture_size=PAGE_SIZE)
        self.assertEqual(chunk.texture_page_count, pages)
        self.assertEqual(len(chunk.texture_pages), pages)
        for page in chunk.texture_pages:
            self.assertEqual((page["width"], page["height"]), (PAGE_SIZE, PAGE_SIZE))
            self.assertEqual(len(page["data"]), PAGE_SIZE * PAGE_SIZE * page["channels"])
        self.assertEqual(chunk.texture_pages[0]["data"], chunk.model_texture["data"])
        self.assertEqual(chunk.texture_maps, [])

        # Export every page, import them back unchanged.
        before = [page["data"] for page in chunk.texture_pages]
        with tempfile.TemporaryDirectory() as tmp:
            chunk.export_texture(path=os.path.join(tmp, "tex.png"))
            files = sorted(glob.glob(os.path.join(tmp, "tex_*.png")))
            self.assertEqual(len(files), pages)
            chunk.import_texture(path=os.path.join(tmp, "tex_*.png"))
        self.assertEqual(chunk.texture_page_count, pages)
        after = [page["data"] for page in chunk.texture_pages]
        self.assertEqual(before, after)

        # UV statistics are unchanged by the texture round trip.
        self.assertEqual(chunk.uv_stats(PAGE_SIZE), stats)

        # Save, re-open, and check the pages again; then resize one page.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded = reloaded.chunk(reloaded.active_chunk.id)
        self.assertEqual(loaded.texture_page_count, pages)
        for page in loaded.texture_pages:
            self.assertEqual((page["width"], page["height"]), (PAGE_SIZE, PAGE_SIZE))
        self.assertEqual([page["data"] for page in loaded.texture_pages], before)
        self.assertEqual(loaded.uv_stats(PAGE_SIZE), stats)

        loaded.resize_texture(width=128, height=128, page=0)
        self.assertEqual((loaded.texture_pages[0]["width"], loaded.texture_pages[0]["height"]), (128, 128))
        self.assertEqual(loaded.texture_pages[1]["width"], PAGE_SIZE)

    def test_unknown_keyword_is_rejected(self):
        with self.assertRaises(alphashape.InvalidArgumentError):
            self.chunk.build_uv(no_such_parameter=1)

    def test_multispectral_band_count(self):
        # An ordinary texture records no bands, so the band count is 0.
        self.assertEqual(self.chunk.texture_band_count, 0)
        # The multispectral type needs texture_bands; without it the task
        # refuses before touching the chunk.
        with self.assertRaises(alphashape.ValueError):
            self.chunk.build_texture(texture_type="multispectral", texture_size=PAGE_SIZE)
        # texture_bands is rejected for every other texture_type.
        with self.assertRaises(alphashape.ValueError):
            self.chunk.build_texture(texture_type="diffuse", texture_bands=["b0", "b1"])


if __name__ == "__main__":
    unittest.main()
