#!/usr/bin/env python3
"""Raster transforms, the primary channel and the NDVI pipeline on the Python
surface.

What this file pins:

  * NDVI through `raster_calculator` and `raster_index` on hand-built bands,
    checked against hand-computed numbers.
  * `Camera.primary_channel` / `primaryChannel`: a 4-band 16-bit TIFF imported
    with `AddPhotos(primary_channel=1)` reports channel 1; an ordinary import
    reports 0.
  * The `RasterTransform` value type: construction, repr, equality and the
    text round-trip the chunk meta stores.
  * `Chunk.raster_transform` / `rasterTransform`: the default is `none`, a set
    transform is undoable, and `ExportRaster` honours it when its own
    `transform` parameter is left empty.
  * An index + pseudocolour transform through `ExportRaster` and
    `TransformRaster` on an imported elevation (no DEM build), checking the
    output file exists and has the expected dimensions. Both tasks use the same
    band-transform parameter names (`expression`, `index_name`, `min_value`,
    `max_value`, ...).

The synthetic TIFFs are written with stdlib `struct` (a minimal stripped
TIFF), so the file needs no NumPy and no engine writer. Run with plain
unittest, no pytest.
"""

import os
import struct
import tempfile
import unittest

import alphashape


def _short_array(values):
    return struct.pack("<{}H".format(len(values)), *values)


def write_tiff(path, width, height, samples_per_pixel, bits, photometric,
               sample_format, pixels):
    """Write a minimal little-endian stripped TIFF.

    `pixels` is the raw row-major, chunky sample data as bytes. `sample_format`
    is 1 (unsigned int) or 3 (IEEE float). The tags are the subset the engine's
    readers require; no GeoKeys are written, so the grid is the local frame.
    """
    bits_data = _short_array([bits] * samples_per_pixel)
    fmt_data = _short_array([sample_format] * samples_per_pixel)

    num_entries = 11
    ifd_offset = 8
    ifd_size = 2 + 12 * num_entries + 4
    data_offset = ifd_offset + ifd_size

    # Out-of-line blobs (a value wider than 4 bytes), in tag order.
    blobs = []
    if len(bits_data) > 4:
        blobs.append((258, bits_data))
    if len(fmt_data) > 4:
        blobs.append((339, fmt_data))
    blob_offsets = {}
    cursor = data_offset
    for tag, data in blobs:
        blob_offsets[tag] = cursor
        cursor += len(data)
        if cursor % 2:
            cursor += 1
    pixel_offset = cursor

    def entry(tag, typ, count, value4):
        return struct.pack("<HHI", tag, typ, count) + value4

    def inline_short(value):
        return struct.pack("<H", value) + b"\x00\x00"

    def inline_long(value):
        return struct.pack("<I", value)

    entries = b""
    entries += entry(256, 4, 1, inline_long(width))
    entries += entry(257, 4, 1, inline_long(height))
    if len(bits_data) <= 4:
        entries += entry(258, 3, samples_per_pixel,
                         bits_data + b"\x00" * (4 - len(bits_data)))
    else:
        entries += entry(258, 3, samples_per_pixel, inline_long(blob_offsets[258]))
    entries += entry(259, 3, 1, inline_short(1))  # no compression
    entries += entry(262, 3, 1, inline_short(photometric))
    entries += entry(273, 4, 1, inline_long(pixel_offset))
    entries += entry(277, 3, 1, inline_short(samples_per_pixel))
    entries += entry(278, 4, 1, inline_long(height))
    entries += entry(279, 4, 1, inline_long(len(pixels)))
    entries += entry(284, 3, 1, inline_short(1))  # chunky
    if len(fmt_data) <= 4:
        entries += entry(339, 3, samples_per_pixel,
                         fmt_data + b"\x00" * (4 - len(fmt_data)))
    else:
        entries += entry(339, 3, samples_per_pixel, inline_long(blob_offsets[339]))

    out = b"II" + struct.pack("<H", 42) + struct.pack("<I", ifd_offset)
    out += struct.pack("<H", num_entries) + entries + struct.pack("<I", 0)
    assert len(out) == data_offset, (len(out), data_offset)
    for _, data in blobs:
        out += data
        if len(out) % 2:
            out += b"\x00"
    assert len(out) == pixel_offset, (len(out), pixel_offset)
    out += pixels
    with open(path, "wb") as handle:
        handle.write(out)


def write_rgba16_tiff(path, width, height, bands):
    """A 4-band 16-bit RGB (RGBA) TIFF from four row-major band lists."""
    values = []
    for row in range(height):
        for col in range(width):
            for band in range(4):
                values.append(bands[band][row][col])
    pixels = struct.pack("<{}H".format(len(values)), *values)
    write_tiff(path, width, height, 4, 16, 2, 1, pixels)


def write_float_tiff(path, width, height, values):
    """A single-band 32-bit float TIFF from a row-major list of heights."""
    pixels = struct.pack("<{}f".format(len(values)), *values)
    write_tiff(path, width, height, 1, 32, 1, 3, pixels)


def png_size(path):
    """(width, height) from a PNG's IHDR, or None if it is not a PNG."""
    with open(path, "rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", header[16:24])


class TestNDVIPipeline(unittest.TestCase):
    """NDVI through the calculator and the built-in index, on hand-built bands."""

    NIR = [[0.6, 0.4], [0.2, 0.8]]
    RED = [[0.2, 0.2], [0.1, 0.4]]
    # (NIR - Red) / (NIR + Red), computed by hand.
    EXPECTED = [[0.5, 1.0 / 3.0], [1.0 / 3.0, 1.0 / 3.0]]

    def test_calculator_ndvi_matches_hand_computation(self):
        result = alphashape.raster_calculator("(B1 - B2) / (B1 + B2)",
                                              [self.NIR, self.RED])
        self.assertEqual(len(result), 2)
        for row in range(2):
            for col in range(2):
                self.assertAlmostEqual(result[row][col], self.EXPECTED[row][col],
                                       places=5)

    def test_builtin_index_ndvi_matches(self):
        # raster_index("NDVI", ...) uses the built-in expression over NIR, Red.
        self.assertEqual(alphashape.raster_index_bands("NDVI"), ["NIR", "Red"])
        result = alphashape.raster_index("NDVI", [self.NIR, self.RED])
        for row in range(2):
            for col in range(2):
                self.assertAlmostEqual(result[row][col], self.EXPECTED[row][col],
                                       places=5)

    def test_ndvi_function_form(self):
        # The calculator's ndvi(a, b) function is the same ratio.
        result = alphashape.raster_calculator("ndvi(B1, B2)", [self.NIR, self.RED])
        for row in range(2):
            for col in range(2):
                self.assertAlmostEqual(result[row][col], self.EXPECTED[row][col],
                                       places=5)


class TestPrimaryChannel(unittest.TestCase):
    """Camera.primary_channel reads the stored channel AddPhotos records."""

    def test_multiband_import_records_the_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "stack.tif")
            # Four 16-bit bands; the values are irrelevant to the channel tag.
            bands = [[[100 * (b + 1) + 10 * r + c for c in range(4)] for r in range(3)]
                     for b in range(4)]
            write_rgba16_tiff(path, 4, 3, bands)

            doc = alphashape.Document()
            chunk = doc.add_chunk("Chunk 1")
            doc.active_chunk = chunk
            doc.run_task("AddPhotos", filenames=[path], primary_channel=1)

            self.assertEqual(len(chunk.cameras), 1)
            camera = chunk.cameras[0]
            self.assertEqual(camera.primary_channel, 1)
            self.assertEqual(camera.primaryChannel, 1)

    def test_ordinary_import_reports_zero(self):
        data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "data")
        photo = os.path.join(data_dir, "aerial_r0c0.jpg")
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=[photo])
        self.assertEqual(chunk.cameras[0].primary_channel, 0)


class TestRasterTransformValue(unittest.TestCase):
    """The RasterTransform value type: construction, repr, equality, text."""

    def test_default_is_none(self):
        transform = alphashape.RasterTransform()
        self.assertEqual(transform.type, "none")
        self.assertEqual(transform.to_text(), "")

    def test_construction_and_fields(self):
        transform = alphashape.RasterTransform(
            type="pseudocolour", expression="B1", palette="viridis",
            min_value=0.0, max_value=1.0)
        self.assertEqual(transform.type, "pseudocolour")
        self.assertEqual(transform.expression, "B1")
        self.assertEqual(transform.palette, "viridis")
        self.assertEqual(transform.range, (0.0, 1.0))

    def test_unknown_type_is_rejected(self):
        with self.assertRaises(alphashape.ValueError):
            alphashape.RasterTransform(type="rainbow")

    def test_equality_and_repr(self):
        a = alphashape.RasterTransform(type="index", expression="B1", min_value=0.0,
                                       max_value=10.0)
        b = alphashape.RasterTransform(type="index", expression="B1", min_value=0.0,
                                       max_value=10.0)
        c = alphashape.RasterTransform(type="index", expression="B2", min_value=0.0,
                                       max_value=10.0)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertIn("index", repr(a))

    def test_text_round_trip(self):
        original = alphashape.RasterTransform(
            type="falsecolour", nir_band=4, red_band=1, green_band=2,
            band_map=[4, 1, 2])
        text = original.to_text()
        self.assertIn("type=falsecolour", text)
        restored = alphashape.RasterTransform.from_text(text)
        self.assertEqual(restored, original)

    def test_range_setter(self):
        transform = alphashape.RasterTransform(type="index", expression="B1")
        transform.range = (-1.0, 1.0)
        self.assertEqual(transform.range, (-1.0, 1.0))


class TestChunkRasterTransform(unittest.TestCase):
    """Chunk.raster_transform: default, set, undo, and ExportRaster honouring it."""

    def _imported_elevation(self, tmp):
        """A chunk with a small imported elevation asset (no DEM build)."""
        path = os.path.join(tmp, "dem.tif")
        width, height = 4, 3
        values = [float(row * width + col) for row in range(height)
                  for col in range(width)]
        write_float_tiff(path, width, height, values)
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        chunk.import_raster(path=path, raster_type="elevation")
        return doc, chunk

    def test_default_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, chunk = self._imported_elevation(tmp)
            self.assertEqual(chunk.raster_transform.type, "none")
            self.assertEqual(chunk.rasterTransform.type, "none")

    def test_set_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = self._imported_elevation(tmp)
            transform = alphashape.RasterTransform(
                type="index", expression="B1", min_value=0.0, max_value=11.0)
            chunk.raster_transform = transform
            self.assertEqual(chunk.raster_transform, transform)
            doc.undo()
            self.assertEqual(chunk.raster_transform.type, "none")

    def test_export_uses_the_stored_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = self._imported_elevation(tmp)
            chunk.raster_transform = alphashape.RasterTransform(
                type="index", expression="B1", min_value=0.0, max_value=11.0)
            out = os.path.join(tmp, "indexed.png")
            # No `transform` argument: the export falls back to the chunk's.
            chunk.export_raster(path=out, raster_type="elevation", format="png")
            self.assertTrue(os.path.exists(out))
            self.assertEqual(png_size(out), (4, 3))


class TestExportRasterTransform(unittest.TestCase):
    """An index + pseudocolour transform through ExportRaster and TransformRaster."""

    def _imported_elevation(self, tmp):
        path = os.path.join(tmp, "dem.tif")
        width, height = 5, 4
        values = [float(row * width + col) for row in range(height)
                  for col in range(width)]
        write_float_tiff(path, width, height, values)
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        chunk.import_raster(path=path, raster_type="elevation")
        return doc, chunk

    def test_export_index_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, chunk = self._imported_elevation(tmp)
            out = os.path.join(tmp, "index.png")
            chunk.export_raster(
                path=out, raster_type="elevation", format="png",
                transform="index", transform_expression="B1",
                transform_min=0.0, transform_max=19.0)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(png_size(out), (5, 4))

    def test_export_pseudocolour_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, chunk = self._imported_elevation(tmp)
            out = os.path.join(tmp, "colour.png")
            chunk.export_raster(
                path=out, raster_type="elevation", format="png",
                transform="pseudocolour", transform_expression="B1",
                transform_palette="viridis", transform_min=0.0, transform_max=19.0)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(png_size(out), (5, 4))

    def test_transform_raster_writes_an_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, chunk = self._imported_elevation(tmp)
            # TransformRaster applies the band transform to the source, then
            # writes the result GeoTIFF.
            out = os.path.join(tmp, "transformed.tif")
            chunk.transform_raster(
                raster_type="elevation", path=out,
                transform="index", expression="B1",
                min_value=0.0, max_value=19.0)
            self.assertTrue(os.path.exists(out))
            with open(out, "rb") as handle:
                header = handle.read(4)
            self.assertIn(header[:2], (b"II", b"MM"))
            self.assertGreater(os.path.getsize(out), 0)

    def test_falsecolour_on_elevation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, chunk = self._imported_elevation(tmp)
            out = os.path.join(tmp, "bad.png")
            with self.assertRaises(alphashape.ValueError):
                chunk.export_raster(
                    path=out, raster_type="elevation", format="png",
                    transform="falsecolour")


if __name__ == "__main__":
    unittest.main(verbosity=2)
