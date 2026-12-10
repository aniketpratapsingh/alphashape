#!/usr/bin/env python3
"""Raster tools on the Python surface: orthomosaic coverage, preview, camera
lookup, the elevation edit/palette views, and the DEM / ortho / raster task
shortcuts.

What this file pins:

  * Orthomosaic.coverage_area / coverageArea: the area of the cells a camera
    observed, positive and never larger than the grid's bounding box.
  * Orthomosaic.camera(x, y): a Camera at the ortho centre, None off the grid.
  * Orthomosaic.render_preview / renderPreview: (width, height, bytes) with the
    long side at most min(max_side, 512).
  * Elevation.edited / edited_cells / palette / palettes.
  * The Chunk shortcuts for the DEM edit, unified raster and seam tasks, each
    with a snake_case name and a camelCase twin.
  * A DEM -> contours -> TransformRaster -> ExportRaster GeoPackage round trip
    (a valid SQLite file), and an ortho -> BuildSeamlines -> move a seam vertex
    -> UpdateOrthomosaic -> ExportRaster KMZ round trip (a zip with doc.kml).

The pipeline uses the synthetic 4x3 nadir block (data/aerial_r*c*.jpg) whose
EXIF carries exact GPS, so AlignCameras georeferences the chunk itself; the
DEM then lands in UTM zone 32N, exactly like the C++ milestone-9 tests. Depth
maps run at downscale 8 (60x45) to keep the whole file a few seconds.

Run with plain unittest, no pytest.
"""

import os
import sqlite3
import tempfile
import unittest
import zipfile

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
    """A georeferenced chunk with a DEM and an orthomosaic, built through the
    snake_case shortcuts so that path is exercised too.

    filter_mode="mild" is pinned for the same reason as test_dem_ortho.py: at
    downscale 8 the moderate default keeps too few pixels and leaves the DEM
    centre a hole.
    """
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(AERIAL))
    doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
    doc.run_task("AlignCameras")
    doc.run_task("BuildDepthMaps", downscale=DOWNSCALE, filter_mode="mild")
    chunk.build_dem(interpolation=fill, smoothing="none")
    chunk.build_orthomosaic(refine_seamlines=False, fill_holes=False,
                            color_correction="none")
    return doc, chunk


def centre_of(view):
    """World (x, y) of the middle of a gridded product."""
    ox, oy = view.origin
    rx, ry = view.resolution
    return (ox + rx * view.width / 2.0, oy - ry * view.height / 2.0)


class TestOrthomosaicRasterTools(unittest.TestCase):
    """coverage_area, camera(x, y) and render_preview on a real ortho."""

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document()
        cls.ortho = cls.chunk.orthomosaic

    def test_coverage_area_is_positive_and_within_the_bbox(self):
        ortho = self.ortho
        self.assertIsNotNone(ortho)
        area = ortho.coverage_area
        self.assertGreater(area, 0.0)
        rx, ry = ortho.resolution
        bbox = rx * ry * ortho.width * ortho.height
        self.assertLessEqual(area, bbox * (1.0 + 1.0e-9))
        # The camelCase twin is the same value.
        self.assertEqual(ortho.coverageArea, area)

    def test_camera_at_the_centre_is_a_camera(self):
        ortho = self.ortho
        x, y = centre_of(ortho)
        camera = ortho.camera(x, y)
        self.assertIsNotNone(camera)
        camera_ids = {c.id for c in self.chunk.cameras}
        self.assertIn(camera.id, camera_ids)

    def test_camera_off_the_grid_is_none(self):
        ortho = self.ortho
        ox, oy = ortho.origin
        rx, ry = ortho.resolution
        self.assertIsNone(ortho.camera(ox - 10.0 * rx, oy))
        self.assertIsNone(ortho.camera(ox, oy + 10.0 * ry))

    def test_render_preview_caps_the_long_side(self):
        ortho = self.ortho
        for max_side in (64, 512, 4096):
            width, height, data = ortho.render_preview(max_side=max_side)
            self.assertLessEqual(max(width, height), min(max_side, 512))
            self.assertGreater(width, 0)
            self.assertGreater(height, 0)
            self.assertIsInstance(data, bytes)
            self.assertEqual(len(data), width * height * 4)
        # The camelCase twin returns the same shape.
        width, height, data = ortho.renderPreview(max_side=64)
        self.assertLessEqual(max(width, height), 64)
        self.assertEqual(len(data), width * height * 4)


class TestElevationRasterTools(unittest.TestCase):
    """The extended read-only Elevation views."""

    @classmethod
    def setUpClass(cls):
        cls.doc, cls.chunk = built_document()
        cls.dem = cls.chunk.elevation

    def test_edited_mask_is_empty_before_any_edit(self):
        dem = self.dem
        self.assertIsInstance(dem.edited, bytes)
        self.assertEqual(dem.edited_cells, 0)

    def test_palette_views(self):
        dem = self.dem
        # The elevation asset stores no palette; render_rgba takes it per call.
        self.assertEqual(dem.palette, "")
        self.assertEqual(dem.palettes, alphashape.dem_palettes())
        self.assertIn("terrain", dem.palettes)

    def test_edited_mask_grows_after_a_fill(self):
        # A patch fill marks its cells in the edited mask. This builds its own
        # document so the "empty before any edit" assertion above is order
        # independent.
        doc, chunk = built_document()
        dem = chunk.elevation
        x, y = centre_of(dem)
        rx, ry = dem.resolution
        half = 2.0 * rx
        polygon = "{},{};{},{};{},{};{},{}".format(
            x - half, y - half, x + half, y - half,
            x + half, y + half, x - half, y + half)
        chunk.dem_fill(polygon=polygon, fill="constant", value=300.0)
        edited = chunk.elevation
        self.assertGreater(edited.edited_cells, 0)
        self.assertEqual(len(edited.edited), edited.width * edited.height)


class TestTaskShortcuts(unittest.TestCase):
    """Every DEM / ortho / raster task has a snake_case and a camelCase twin."""

    PAIRS = (
        ("buildDem", "build_dem"),
        ("exportDem", "export_dem"),
        ("transformRaster", "transform_raster"),
        ("buildOrthomosaic", "build_orthomosaic"),
        ("exportOrthomosaic", "export_orthomosaic"),
        ("exportOrthophotos", "export_orthophotos"),
        ("buildSeamlines", "build_seamlines"),
        ("updateOrthomosaic", "update_orthomosaic"),
        ("resetOrthomosaic", "reset_orthomosaic"),
        ("demFill", "dem_fill"),
        ("demErase", "dem_erase"),
        ("demClipToPolygon", "dem_clip_to_polygon"),
        ("demUpdate", "dem_update"),
        ("demMerge", "dem_merge"),
        ("exportRaster", "export_raster"),
        ("importRaster", "import_raster"),
    )

    def test_every_shortcut_pair_exists(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        for camel, snake in self.PAIRS:
            self.assertTrue(callable(getattr(chunk, camel, None)), camel)
            self.assertTrue(callable(getattr(chunk, snake, None)), snake)

    def test_unknown_keyword_is_an_invalid_argument(self):
        doc, chunk = built_document()
        with self.assertRaises(alphashape.InvalidArgumentError):
            chunk.dem_fill(no_such_key=1)
        with self.assertRaises(alphashape.InvalidArgumentError):
            chunk.export_raster(no_such_key=1)


class TestRasterExports(unittest.TestCase):
    """The DEM -> contours -> TransformRaster -> GPKG and ortho -> seam edit ->
    UpdateOrthomosaic -> KMZ round trips.

    Each test builds its own document: TransformRaster appends a new elevation
    asset and makes it active, so a shared document would leave the seam test
    rebuilding the ortho on the transformed DEM's grid.
    """

    def test_dem_contours_transform_and_gpkg(self):
        doc, chunk = built_document()
        with tempfile.TemporaryDirectory() as tmp:
            # Contours straight from the DEM as GeoJSON.
            contours = os.path.join(tmp, "contours.geojson")
            chunk.export_raster(path=contours, raster_type="elevation",
                                format="contours", contour_interval=5.0)
            self.assertTrue(os.path.exists(contours))
            self.assertGreater(os.path.getsize(contours), 0)

            # A resampled copy of the DEM as a new elevation asset.
            before = len(chunk.elevations)
            chunk.transform_raster(raster_type="elevation", resolution_x=1.0,
                                   resolution_y=1.0, method="nearest")
            self.assertEqual(len(chunk.elevations), before + 1)

            # The transformed DEM as a GeoPackage: a valid SQLite database.
            gpkg = os.path.join(tmp, "dem.gpkg")
            chunk.export_raster(path=gpkg, raster_type="elevation",
                                format="gpkg", tile_levels=2)
            self.assertTrue(os.path.exists(gpkg))
            with open(gpkg, "rb") as handle:
                self.assertEqual(handle.read(16), b"SQLite format 3\x00")
            connection = sqlite3.connect(gpkg)
            try:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'")
                }
            finally:
                connection.close()
            self.assertIn("gpkg_contents", tables)

    def test_ortho_seam_edit_and_kmz(self):
        doc, chunk = built_document()
        chunk.build_seamlines()
        seams = [s for s in chunk.shapes if s["layer"] == "seamlines"]
        self.assertGreater(len(seams), 0)

        # Turn one generated seam into a hand-drawn constraint (a non-generated
        # polyline carrying the same left/right camera attributes), then move
        # one of its vertices. Only a non-generated shape is a constraint, so
        # this is what makes the edit reach the rebuild.
        seam = seams[0]
        attributes = dict(seam["attributes"])
        attributes.pop("generated", None)
        vertices = [tuple(v) for v in seam["vertices"]]
        shape_id = chunk.add_shape("polyline", vertices, layer="seamlines",
                                   attributes=attributes)
        moved = list(vertices)
        x, y, z = moved[0]
        moved[0] = (x + 0.5, y + 0.5, z)
        chunk.set_shape_vertices(shape_id, moved)
        updated = [s for s in chunk.shapes if s["id"] == shape_id][0]
        self.assertAlmostEqual(updated["vertices"][0][0], x + 0.5, places=6)

        before = len(chunk.orthomosaics)
        # The update rebuilds on the base's grid, so it must use the same
        # hole-fill and colour settings the base was built with; otherwise the
        # grid changes and the task refuses the base.
        chunk.update_orthomosaic(fill_holes=False, color_correction="none")
        self.assertEqual(len(chunk.orthomosaics), before + 1)

        with tempfile.TemporaryDirectory() as tmp:
            kmz = os.path.join(tmp, "ortho.kmz")
            chunk.export_raster(path=kmz, raster_type="orthomosaic",
                                format="kmz", tile_levels=2)
            self.assertTrue(os.path.exists(kmz))
            with zipfile.ZipFile(kmz) as bundle:
                names = bundle.namelist()
            self.assertIn("doc.kml", names)
            self.assertTrue(any(name.endswith(".png") for name in names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
