#!/usr/bin/env python3
"""The mask surface through the Python front end (WP-15.5).

Chunk.masks / Camera.mask return MaskView snapshots (width, height, coverage,
source, data as bytes, image() as bytes or nested lists); Chunk.generateMasks,
invertMasks and resetMasks are the GenerateMasks / InvertMasks / ResetMasks
tasks. A mask is written through GenerateMasks in file mode, inverted twice,
saved and reloaded, and the byte digests are compared.

Run with plain unittest, no pytest.
"""

import hashlib
import os
import struct
import tempfile
import unittest
import zlib

import alphashape

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
PHOTOS = [os.path.join(DATA_DIR, name) for name in ("cam_a1.jpg", "cam_a2.jpg")]


def png_chunk(kind, body):
    payload = kind + body
    return (struct.pack(">I", len(body)) + payload +
            struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF))


def write_grey_png(path, width, height, rows):
    """A greyscale 8-bit PNG from a list of per-row byte strings."""
    raw = b"".join(b"\x00" + row for row in rows)
    data = (b"\x89PNG\r\n\x1a\n" +
            png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) +
            png_chunk(b"IDAT", zlib.compress(raw)) +
            png_chunk(b"IEND", b""))
    with open(path, "wb") as out:
        out.write(data)


def digest(view):
    return hashlib.sha256(view.data).hexdigest()


def masked_document(mask_dir):
    """A document whose two cameras each carry a file-mode mask (left half kept)."""
    doc = alphashape.Document()
    chunk = doc.addChunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(PHOTOS))
    width, height = 16, 12
    row = bytes([255] * (width // 2) + [0] * (width - width // 2))
    for photo in PHOTOS:
        stem = os.path.splitext(os.path.basename(photo))[0]
        write_grey_png(os.path.join(mask_dir, stem + "_mask.png"), width, height,
                       [row] * height)
    chunk.generateMasks(masking_mode="file", path=mask_dir, fix_coverage=False)
    return doc, chunk


class TestMaskViews(unittest.TestCase):
    def test_no_masks_by_default(self):
        doc = alphashape.Document()
        chunk = doc.addChunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(PHOTOS))
        self.assertEqual(chunk.masks, [])
        for camera in chunk.cameras:
            self.assertIsNone(camera.mask)

    def test_one_view_per_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            masks = chunk.masks
            self.assertEqual(len(masks), len(chunk.cameras))
            for camera, view in zip(chunk.cameras, masks):
                self.assertEqual(view.camera_id, camera.id)
                self.assertGreater(view.width, 0)
                self.assertGreater(view.height, 0)
                self.assertEqual(view.source, "file")
                self.assertAlmostEqual(view.coverage, 0.5, delta=0.2)
                self.assertIsInstance(view.data, bytes)
                self.assertEqual(len(view.data), view.width * view.height)
                self.assertEqual(view.image(), view.data)
                self.assertEqual(view["width"], view.width)
                self.assertEqual(camera.mask.data, view.data)
            with self.assertRaises(KeyError):
                masks[0]["nope"]

    def test_image_as_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            view = chunk.masks[0]
            rows = view.image(as_list=True)
            self.assertEqual(len(rows), view.height)
            self.assertTrue(all(len(row) == view.width for row in rows))
            flat = bytes(value for row in rows for value in row)
            self.assertEqual(flat, view.data)


class TestMaskEdits(unittest.TestCase):
    def test_invert_twice_round_trips_through_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            before = [digest(view) for view in chunk.masks]
            coverage = [view.coverage for view in chunk.masks]

            chunk.invertMasks()
            once = chunk.masks
            self.assertNotEqual([digest(view) for view in once], before)
            for view, original in zip(once, coverage):
                self.assertAlmostEqual(view.coverage, 1.0 - original, places=9)

            chunk.invertMasks(cameras=None)
            self.assertEqual([digest(view) for view in chunk.masks], before)

            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            loaded = alphashape.load_project(path)
            reloaded = loaded.active_chunk.masks
            self.assertEqual([digest(view) for view in reloaded], before)
            self.assertEqual([view.coverage for view in reloaded], coverage)
            self.assertEqual([view.source for view in reloaded], ["file", "file"])

    def test_invert_selected_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            before = [digest(view) for view in chunk.masks]
            chunk.invertMasks(cameras=[chunk.cameras[0]])
            after = [digest(view) for view in chunk.masks]
            self.assertNotEqual(after[0], before[0])
            self.assertEqual(after[1], before[1])

    def test_export_masks_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            out = os.path.join(tmp, "exported")
            chunk.exportMasks(path=out)
            names = sorted(os.listdir(out))
            self.assertEqual(
                names,
                [os.path.splitext(os.path.basename(p))[0] + "_mask.png" for p in PHOTOS])
            with self.assertRaises(Exception):
                chunk.exportMasks(path=out, image_format="jpg")

    def test_reset_removes_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            chunk.resetMasks(cameras=[chunk.cameras[0]])
            self.assertEqual(len(chunk.masks), 1)
            chunk.resetMasks()
            self.assertEqual(chunk.masks, [])

    def test_defocus_mode_writes_masks_with_its_source(self):
        doc = alphashape.Document()
        chunk = doc.addChunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(PHOTOS))
        chunk.generateMasks(masking_mode="defocus", blur_threshold=0.35,
                            cameras=[chunk.cameras[0]])
        self.assertEqual(len(chunk.masks), 1)
        view = chunk.cameras[0].mask
        self.assertIsNotNone(view)
        self.assertEqual(view.source, "defocus")
        self.assertEqual(len(view.data), view.width * view.height)
        self.assertGreaterEqual(view.coverage, 0.0)
        self.assertLessEqual(view.coverage, 1.0)
        self.assertIsNone(chunk.cameras[1].mask)

    def test_cameras_accept_ids_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            before = [digest(view) for view in chunk.masks]
            chunk.invertMasks(cameras=[chunk.cameras[1].label])
            chunk.invertMasks(cameras=[chunk.cameras[1].id])
            self.assertEqual([digest(view) for view in chunk.masks], before)
            with self.assertRaises(TypeError):
                chunk.invertMasks(cameras=[1.5])

    def test_unknown_keyword_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = masked_document(tmp)
            with self.assertRaises(Exception):
                chunk.invertMasks(bogus=1)


if __name__ == "__main__":
    unittest.main()
