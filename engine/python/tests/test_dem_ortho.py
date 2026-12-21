#!/usr/bin/env python3
"""DEM and orthomosaic views, tasks, exports, and project persistence (M9).

Milestone 9 added the BuildDem / BuildOrthomosaic tasks and their Export*
counterparts, plus the GeoTIFF side files that persist both products in the
project. What this file pins:

  * Chunk.elevation -> None, or {width, height, resolution, origin, epsg,
    nodata, source, heights() -> HxW floats, height_at(x, y) -> float|None,
    data -> raw float32 bytes}.
  * Chunk.orthomosaic -> None, or {width, height, resolution, origin, epsg,
    surface, pixels() -> HxWx4 ints, labels() -> HxW camera ids, data -> raw
    RGBA bytes}.
  * Chunk.buildDem / buildOrthomosaic / exportDem / exportOrthomosaic run the
    same tasks as doc.run_task.
  * a saved project reloads with the same grids, epsg and sampled heights.

The pipeline uses the synthetic 4x3 nadir block (data/aerial_r*c*.jpg) whose
EXIF carries exact GPS, so AlignCameras georeferences the chunk itself; the
DEM then lands in UTM zone 32N, exactly like the C++ milestone-9 tests. Depth
maps run at downscale 8 (60x45) to keep the whole file a few seconds.

Run with plain unittest, no pytest.
"""

import math
import os
import tempfile
import unittest

import alphashape


DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
AERIAL = [
    os.path.join(DATA_DIR, "aerial_r{}c{}.jpg".format(row, col))
    for row in range(3)
    for col in range(4)
]

# 480x360 fixtures; downscale 8 keeps BuildDepthMaps and the ortho quick.
DOWNSCALE = 8
UTM_ZONE_32N = 32632


def built_document(fill="enabled"):
    """A georeferenced chunk with a DEM and an orthomosaic, built via the
    Chunk convenience methods (so the shortcut path is exercised too).

    filter_mode="mild" is pinned because this file tests the DEM/ortho VIEWS,
    not the filter: at downscale 8 on these 60x45 maps the moderate default
    (2-support) keeps 14-34% of the pixels, which leaves the DEM centre a hole
    and makes the view assertions below about emptiness rather than shape.

    `fill` is the DEM's interpolation mode. "enabled" leaves no nodata inside
    this fixture's footprints, so the orthomosaic built on it is fully covered;
    the orthomosaic view tests that need an uncovered pixel build with
    "disabled" instead, which keeps the depth maps' own holes.
    """
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(AERIAL))
    doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
    doc.run_task("AlignCameras")
    doc.run_task("BuildDepthMaps", downscale=DOWNSCALE, filter_mode="mild")
    chunk.buildDem(interpolation=fill, smoothing="none")
    # This fixture pins the views/tasks, not colour, so stay on the uncorrected
    # product now that affine correction is the default.
    chunk.buildOrthomosaic(refine_seamlines=False, fill_holes=False,
                           color_correction="none")
    return doc, chunk


def built_store_document():
    """A georeferenced chunk whose DEM was built through the out-of-core path
    (`out_of_core="on"` with a 16-cell tile, so the grid spans several tiles).
    The heights live in the on-disk store and the in-memory raster is empty."""
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(AERIAL))
    doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
    doc.run_task("AlignCameras")
    doc.run_task("BuildDepthMaps", downscale=DOWNSCALE, filter_mode="mild")
    chunk.buildDem(interpolation="enabled", smoothing="none",
                   out_of_core="on", out_of_core_tile=16)
    return doc, chunk


def centre_of(view):
    """World (x, y) of the middle of a gridded product."""
    ox, oy = view.origin
    rx, ry = view.resolution
    return (ox + rx * view.width / 2.0, oy - ry * view.height / 2.0)


def linear_probe(dem):
    """A few interior cells, as (col, row) and their world centre."""
    points = []
    for col, row in ((dem.width // 2, dem.height // 2),
                     (dem.width // 3, dem.height // 4),
                     (dem.width // 4, dem.height // 3)):
        ox, oy = dem.origin
        rx, ry = dem.resolution
        points.append((ox + (col + 0.5) * rx, oy - (row + 0.5) * ry))
    return points


class TestEmptyViews(unittest.TestCase):
    """Before the tasks run both products are None, not empty dicts."""

    def test_fresh_chunk_has_no_products(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(AERIAL[:1]))

        self.assertIsNone(chunk.elevation)
        self.assertIsNone(chunk.orthomosaic)

    def test_export_before_build_is_an_error(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(AERIAL[:1]))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(alphashape.Error):
                chunk.exportDem(path=os.path.join(tmp, "none.tif"))
            with self.assertRaises(alphashape.Error):
                chunk.exportOrthomosaic(path=os.path.join(tmp, "none.tif"))


class TestElevationView(unittest.TestCase):
    """Chunk.elevation exposes the DEM with the declared shapes."""

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document()
        cls.dem = cls.chunk.elevation

    def test_metadata(self):
        dem = self.dem
        self.assertIsNotNone(dem)
        self.assertGreater(dem.width, 0)
        self.assertGreater(dem.height, 0)
        self.assertEqual(dem.epsg, UTM_ZONE_32N)
        self.assertEqual(dem.source, "depth_maps")
        rx, ry = dem.resolution
        self.assertGreater(rx, 0.0)
        self.assertGreater(ry, 0.0)
        ox, oy = dem.origin
        self.assertTrue(math.isfinite(ox) and math.isfinite(oy))

    def test_heights_shape_and_bytes(self):
        dem = self.dem
        heights = dem.heights()
        self.assertEqual(len(heights), dem.height)
        for row in heights:
            self.assertEqual(len(row), dem.width)
            for value in row:
                self.assertIsInstance(value, float)
        # The raw companion is width*height float32 values, row-major.
        self.assertIsInstance(dem.data, bytes)
        self.assertEqual(len(dem.data), dem.width * dem.height * 4)

    def test_height_at_centre_is_finite(self):
        dem = self.dem
        x, y = centre_of(dem)
        h = dem.height_at(x, y)
        self.assertIsNotNone(h)
        self.assertIsInstance(h, float)
        self.assertTrue(math.isfinite(h))
        # The scene sits ~300 m above the ellipsoid; a value near it proves the
        # UTM plane frame and the vertical path agree.
        self.assertGreater(h, 250.0)
        self.assertLess(h, 350.0)

    def test_height_at_off_grid_is_none(self):
        dem = self.dem
        ox, oy = dem.origin
        rx, ry = dem.resolution
        self.assertIsNone(dem.height_at(ox - 10.0 * rx, oy))
        self.assertIsNone(dem.height_at(ox, oy + 10.0 * ry))

    def test_queries(self):
        dem = self.dem
        x, y = centre_of(dem)
        rx, ry = dem.resolution
        sa = dem.slope_aspect(x, y)
        self.assertIsNotNone(sa)
        height, slope, aspect = sa
        self.assertTrue(math.isfinite(height))
        self.assertGreaterEqual(slope, 0.0)
        self.assertLess(slope, 90.0)
        self.assertTrue(aspect == -1.0 or 0.0 <= aspect < 360.0)
        self.assertIsNone(dem.slope_aspect(x + 1.0e6, y))

        picked = dem.pick_point(x, y)
        self.assertIsNotNone(picked)
        self.assertEqual(len(picked), 3)

        # Profile across the middle: sampled every cell, ending on the last vertex.
        half = 0.25 * dem.width * rx
        line = [(x - half, y), (x + half, y)]
        samples = dem.profile(line, rx)
        self.assertGreaterEqual(len(samples), 3)
        self.assertAlmostEqual(samples[0][2], 0.0)
        self.assertAlmostEqual(samples[-1][2], 2.0 * half, places=6)
        with self.assertRaises(alphashape.ValueError):
            dem.profile(line, 0.0)

        # Volume of the DEM above a plane far below it equals area * mean depth.
        box = [(x - half, y - half), (x + half, y - half),
               (x + half, y + half), (x - half, y + half)]
        stats = dem.statistics(box)
        self.assertGreater(stats["cells"], 0)
        floor = stats["min"] - 10.0
        vol = dem.volume(box, floor)
        self.assertAlmostEqual(vol["below"], 0.0)
        self.assertAlmostEqual(vol["above"], vol["area"] * (stats["mean"] - floor),
                               delta=1.0e-6 * vol["above"])
        self.assertEqual(vol["cells"], stats["cells"])
        with self.assertRaises(alphashape.ValueError):
            dem.volume(box, [1.0, 2.0])
        whole = dem.statistics()
        self.assertEqual(whole["cells"] + whole["nodata_cells"], dem.width * dem.height)

    def test_palette_rendering(self):
        dem = self.dem
        names = alphashape.dem_palettes()
        self.assertEqual(names, ["terrain", "grey", "viridis", "spectral", "elevation"])
        for name in names:
            rgba = dem.render_rgba(palette=name)
            self.assertEqual(len(rgba), dem.width * dem.height * 4)
        shaded = dem.render_rgba(palette="grey", hillshade=True)
        self.assertEqual(len(shaded), dem.width * dem.height * 4)
        with self.assertRaises(alphashape.ValueError):
            dem.render_rgba(palette="rainbow")

    def test_export_with_palette_is_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, "plain.tif")
            coloured = os.path.join(tmp, "coloured.tif")
            self.chunk.exportDem(path=plain)
            self.chunk.exportDem(path=coloured, palette="viridis", hillshade=True)
            self.assertGreater(os.path.getsize(plain), 0)
            self.assertGreater(os.path.getsize(coloured), 0)
            with open(plain, "rb") as a, open(coloured, "rb") as b:
                self.assertNotEqual(a.read(), b.read())

    def test_nodata_cells_report_the_sentinel(self):
        # interpolation="enabled" fills the whole of this fixture (the DEM grid is
        # inside the 4x3 block's footprints), so the sentinel is exercised on a
        # second chunk built with interpolation="disabled", where every hole must
        # keep it.
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(AERIAL))
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")
        doc.run_task("BuildDepthMaps", downscale=DOWNSCALE, filter_mode="mild")
        chunk.buildDem(interpolation="disabled", smoothing="none")
        dem = chunk.elevation
        nodata = dem.nodata
        heights = dem.heights()
        seen_nodata = any(value == nodata for row in heights for value in row)
        self.assertTrue(seen_nodata)
        has_value = any(value != nodata for row in heights for value in row)
        self.assertTrue(has_value)

    def test_enabled_leaves_no_nodata_inside_the_block(self):
        # The intended new semantics: the flight's footprint covers the DEM grid,
        # so interpolation="enabled" has no hole left to leave empty. (Before the
        # footprint region, the mode filled only enclosed holes and the grid kept
        # a nodata rim.)
        dem = self.dem
        nodata = dem.nodata
        heights = dem.heights()
        self.assertFalse(any(value == nodata for row in heights for value in row))


class TestOrthomosaicView(unittest.TestCase):
    """Chunk.orthomosaic exposes the RGBA mosaic and its seam labels.

    Built with interpolation="disabled" so the DEM keeps the depth maps' own
    holes: that is what makes an uncovered ortho pixel exist, which the tests
    below assert on. (With "enabled" the whole grid is filled and the mosaic
    would be fully opaque.)
    """

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document("disabled")
        cls.ortho = cls.chunk.orthomosaic

    def test_metadata(self):
        ortho = self.ortho
        self.assertIsNotNone(ortho)
        self.assertGreater(ortho.width, 0)
        self.assertGreater(ortho.height, 0)
        self.assertEqual(ortho.epsg, UTM_ZONE_32N)
        self.assertEqual(ortho.surface, "elevation")
        # The ortho shares the DEM's plane frame.
        self.assertEqual(ortho.origin[0], self.chunk.elevation.origin[0])
        self.assertEqual(ortho.origin[1], self.chunk.elevation.origin[1])

    def test_pixels_and_bytes(self):
        ortho = self.ortho
        pixels = ortho.pixels()
        self.assertEqual(len(pixels), ortho.height)
        for row in pixels:
            self.assertEqual(len(row), ortho.width)
            for rgba in row:
                self.assertEqual(len(rgba), 4)
                for channel in rgba:
                    self.assertIsInstance(channel, int)
                    self.assertGreaterEqual(channel, 0)
                    self.assertLessEqual(channel, 255)
        self.assertIsInstance(ortho.data, bytes)
        self.assertEqual(len(ortho.data), ortho.width * ortho.height * 4)

        # At least one observed cell is opaque and at least one is nodata
        # (the fixture's outer rim is seen by no camera).
        alphas = [rgba[3] for row in pixels for rgba in row]
        self.assertIn(255, alphas)
        self.assertIn(0, alphas)

    def test_labels_reference_cameras_or_minus_one(self):
        ortho = self.ortho
        labels = ortho.labels()
        self.assertEqual(len(labels), ortho.height)
        camera_ids = {camera.id for camera in self.chunk.cameras}
        flat = [label for row in labels for label in row]
        self.assertEqual(len(flat), ortho.width * ortho.height)
        self.assertIn(-1, flat)
        for label in flat:
            if label != -1:
                self.assertIn(label, camera_ids)


class TestBuildSeamlines(unittest.TestCase):
    """BuildSeamlines writes the orthomosaic's seams as polylines (layer
    "seamlines"); a second run replaces them instead of piling up."""

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document("disabled")

    def seam_shapes(self):
        return [shape for shape in self.chunk.shapes if shape["layer"] == "seamlines"]

    def test_polylines_name_the_cameras_on_each_side(self):
        self.chunk.buildSeamlines()
        camera_ids = {camera.id for camera in self.chunk.cameras}
        shapes = self.seam_shapes()
        labels = {label for row in self.chunk.orthomosaic.labels() for label in row}
        labels.discard(-1)
        if len(labels) > 1:
            self.assertGreater(len(shapes), 0)
        for shape in shapes:
            self.assertEqual(shape["type"], "polyline")
            self.assertGreaterEqual(len(shape["vertices"]), 2)
            attributes = shape["attributes"]
            self.assertEqual(attributes["generated"], "BuildSeamlines")
            self.assertIn(int(attributes["left_camera"]), camera_ids)
            self.assertIn(int(attributes["right_camera"]), camera_ids)
            self.assertNotEqual(attributes["left_camera"], attributes["right_camera"])

    def test_a_second_run_replaces_the_first(self):
        self.chunk.buildSeamlines()
        first = len(self.seam_shapes())
        self.chunk.buildSeamlines()
        self.assertEqual(len(self.seam_shapes()), first)

    def test_bad_refine_mode_is_a_value_error(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.buildSeamlines(refine_seamlines="sideways")

    def test_without_an_orthomosaic_it_is_an_error(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Empty")
        doc.active_chunk = chunk
        with self.assertRaises(alphashape.ValueError):
            chunk.buildSeamlines()


class TestArgumentValidation(unittest.TestCase):
    """The convenience methods bind against the shared task schema."""

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document()

    def test_unknown_keyword_is_an_invalid_argument(self):
        with self.assertRaises(alphashape.InvalidArgumentError):
            self.chunk.buildDem(no_such_key=1)

    def test_bad_interpolation_is_a_value_error(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.buildDem(interpolation="bogus")

    def test_bad_blending_mode_is_a_value_error(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.buildOrthomosaic(blending_mode="bogus")

    def test_export_without_path_is_a_value_error(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.exportDem(path="")


class TestExport(unittest.TestCase):
    """exportDem / exportOrthomosaic write GeoTIFFs through the binder."""

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document()

    def test_export_dem_writes_a_geotiff(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "dem.tif")
            self.chunk.exportDem(path=path)
            self.assertTrue(os.path.exists(path))
            self.assertGreater(os.path.getsize(path), 0)
            with open(path, "rb") as handle:
                magic = handle.read(2)
            self.assertIn(magic, (b"II", b"MM"))

    def test_export_orthomosaic_writes_alpha_and_world_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ortho.tif")
            self.chunk.exportOrthomosaic(path=path, world_file=True)
            self.assertTrue(os.path.exists(path))
            self.assertGreater(os.path.getsize(path), 0)
            self.assertTrue(os.path.exists(os.path.join(tmp, "ortho.tfw")))


class TestProjectPersistence(unittest.TestCase):
    """The DEM and orthomosaic survive save/load with their grids and values."""

    def test_products_round_trip(self):
        doc, chunk = built_document()
        dem = chunk.elevation
        ortho = chunk.orthomosaic
        probes = linear_probe(dem)
        heights_before = [dem.height_at(x, y) for x, y in probes]
        pixels_before = ortho.data
        labels_before = ortho.labels()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
            loaded = reloaded.chunk(reloaded.active_chunk.id)

            # The saved chunk has to be the one we loaded, not a fresh default.
            self.assertEqual(loaded.id, chunk.id)

            loaded_dem = loaded.elevation
            loaded_ortho = loaded.orthomosaic
            self.assertIsNotNone(loaded_dem)
            self.assertIsNotNone(loaded_ortho)

            self.assertEqual(loaded_dem.width, dem.width)
            self.assertEqual(loaded_dem.height, dem.height)
            self.assertEqual(loaded_dem.epsg, dem.epsg)
            self.assertEqual(loaded_dem.nodata, dem.nodata)
            self.assertEqual(loaded_dem.source, dem.source)
            self.assertEqual(loaded_dem.resolution, dem.resolution)
            self.assertEqual(loaded_dem.origin, dem.origin)
            # The labels sidecar and the raster were both written; compare the
            # whole byte image rather than a sample.
            self.assertEqual(loaded_ortho.data, pixels_before)
            self.assertEqual(loaded_ortho.labels(), labels_before)
            self.assertEqual(loaded_ortho.width, ortho.width)
            self.assertEqual(loaded_ortho.height, ortho.height)
            self.assertEqual(loaded_ortho.epsg, ortho.epsg)
            self.assertEqual(loaded_ortho.surface, ortho.surface)

            for (x, y), before in zip(probes, heights_before):
                after = loaded_dem.height_at(x, y)
                if before is None:
                    self.assertIsNone(after)
                else:
                    self.assertAlmostEqual(after, before, places=5)


class TestStoreBackedElevationView(unittest.TestCase):
    """A store-backed DEM (out_of_core="on") answers its Python views exactly
    like the same grid in memory.

    The project save streams the store to the DEM sidecar; reloading this small
    saved DEM puts it back in memory (the project stream threshold is 256 MiB),
    giving the exact reference values the store-backed views must match.
    """

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_store_document()
        cls.dem = cls.chunk.elevation
        cls.assert_metadata(cls.dem)
        cls.store_data = cls.dem.data
        cls.store_heights = cls.dem.heights()
        ox, oy = cls.dem.origin
        rx, ry = cls.dem.resolution
        cls.probes = []
        # Cell centres exercise the containing cell's own value; the fractional
        # points between centres exercise the bilinear weights.
        for row in range(0, cls.dem.height, max(1, cls.dem.height // 7)):
            for col in range(0, cls.dem.width, max(1, cls.dem.width // 9)):
                cls.probes.append((ox + (col + 0.5) * rx, oy - (row + 0.5) * ry))
        for col, row in ((cls.dem.width // 2, cls.dem.height // 2),
                         (cls.dem.width // 3, cls.dem.height // 4),
                         (cls.dem.width // 4, cls.dem.height // 3)):
            cls.probes.append((ox + (col + 0.65) * rx, oy - (row + 0.35) * ry))
        cls.store_height_values = [cls.dem.height_at(x, y) for x, y in cls.probes]

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            cls.doc.save(path)
            reloaded = alphashape.load_project(path)
            loaded = reloaded.chunk(reloaded.active_chunk.id)
            cls.memory_dem = loaded.elevation
        cls.memory_data = cls.memory_dem.data
        cls.memory_heights = cls.memory_dem.heights()
        cls.memory_height_values = [cls.memory_dem.height_at(x, y)
                                    for x, y in cls.probes]
        cls.far = (ox - 10.0 * rx, oy, ox, oy + 10.0 * ry)
        cls.store_far = (cls.dem.height_at(cls.far[0], cls.far[1]),
                         cls.dem.height_at(cls.far[2], cls.far[3]))
        cls.memory_far = (cls.memory_dem.height_at(cls.far[0], cls.far[1]),
                          cls.memory_dem.height_at(cls.far[2], cls.far[3]))

    @staticmethod
    def assert_metadata(dem):
        if dem is None:
            raise AssertionError("the out-of-core build left no active elevation")
        if dem.width <= 0 or dem.height <= 0:
            raise AssertionError("the store-backed DEM has an empty grid")

    def test_data_matches_the_in_memory_dem_exactly(self):
        dem = self.dem
        expected = dem.width * dem.height * 4
        self.assertEqual(len(self.memory_data), expected)
        self.assertEqual(len(self.store_data), expected)
        self.assertEqual(self.store_data, self.memory_data)

    def test_heights_matches_the_in_memory_dem_exactly(self):
        dem = self.dem
        self.assertEqual(len(self.memory_heights), dem.height)
        self.assertEqual(len(self.store_heights), dem.height)
        self.assertEqual(self.store_heights, self.memory_heights)

    def test_height_at_matches_the_in_memory_dem_exactly(self):
        self.assertEqual(len(self.store_height_values), len(self.probes))
        for stored, expected in zip(self.store_height_values, self.memory_height_values):
            self.assertEqual(stored, expected)
        self.assertEqual(self.store_far, self.memory_far)
        self.assertEqual(self.store_far, (None, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
