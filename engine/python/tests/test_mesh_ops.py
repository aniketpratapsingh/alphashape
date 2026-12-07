#!/usr/bin/env python3
"""Model editing through the Python front end: decimate, smooth, hole closing,
selection edits, vertex transforms, the statistics view and the OBJ/PLY
import path (including the OBJ that carries texture coordinates).

A 12x12 vertex grid is imported from an OBJ file, so no photographs are needed.

Run with plain unittest, no pytest.
"""

import os
import struct
import tempfile
import unittest
import zlib

import alphashape

N = 12  # vertices per side


def write_grid_obj(path, textured=False, skip_face_pair=None):
    with open(path, "w") as handle:
        for j in range(N):
            for i in range(N):
                handle.write("v %g %g %g\n" % (i, j, 0.2 * ((i * 7 + j * 3) % 5)))
        if textured:
            for j in range(N):
                for i in range(N):
                    handle.write("vt %g %g\n" % (i / (N - 1.0), j / (N - 1.0)))
        quad = 0
        for j in range(N - 1):
            for i in range(N - 1):
                quad += 1
                if quad == skip_face_pair:
                    continue
                a = j * N + i + 1
                b, c, d = a + 1, a + N, a + N + 1
                if textured:
                    handle.write("f %d/%d %d/%d %d/%d\n" % (a, a, b, b, d, d))
                    handle.write("f %d/%d %d/%d %d/%d\n" % (a, a, d, d, c, c))
                else:
                    handle.write("f %d %d %d\nf %d %d %d\n" % (a, b, d, a, d, c))


def write_png(path, size=16):
    """A small RGB gradient PNG, standard library only."""
    rows = b"".join(
        b"\x00" + b"".join(bytes((x * 255 // (size - 1), y * 255 // (size - 1), 90))
                           for x in range(size))
        for y in range(size))

    def chunk(kind, data):
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows))
                     + chunk(b"IEND", b""))


def write_textured_obj(path, texture_name):
    """The grid with texture coordinates, a material library and a texture image."""
    base = os.path.splitext(path)[0]
    write_png(os.path.join(os.path.dirname(path), texture_name))
    with open(base + ".mtl", "w") as handle:
        handle.write("newmtl skin\nmap_Kd %s\n" % texture_name)
    write_grid_obj(path, textured=True)
    with open(path) as handle:
        lines = handle.read().splitlines()
    first_face = next(i for i, line in enumerate(lines) if line.startswith("f "))
    lines[first_face:first_face] = ["mtllib %s" % os.path.basename(base + ".mtl"), "usemtl skin"]
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


class MeshOpsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.doc = alphashape.Document()
        self.chunk = self.doc.add_chunk("Chunk 1")
        self.doc.active_chunk = self.chunk
        self.obj = os.path.join(self.tmp.name, "grid.obj")
        write_grid_obj(self.obj)
        self.chunk.importModel(path=self.obj)
        self.faces = 2 * (N - 1) * (N - 1)

    def test_import_and_statistics(self):
        model = self.chunk.model
        self.assertEqual(model["vertex_count"], N * N)
        self.assertEqual(model["face_count"], self.faces)
        stats = model["statistics"]
        self.assertGreater(stats["area"], 0.0)
        self.assertEqual(stats["components"], 1)
        self.assertFalse(stats["is_closed"])
        self.assertEqual(stats["boundary_edges"], 4 * (N - 1))
        self.assertEqual(self.chunk.modelStatistics()["face_count"], self.faces)

    def test_decimate_reduces_faces(self):
        self.chunk.decimateModel(face_count="custom", face_count_custom=60)
        faces = self.chunk.model["face_count"]
        self.assertLess(faces, self.faces)
        self.assertGreater(faces, 0)

    def test_smooth_keeps_topology_and_reduces_roughness(self):
        before = self.chunk.model
        self.chunk.smoothModel(strength=1.0, passes=3, anisotropic=False)
        after = self.chunk.model
        self.assertEqual(after["face_count"], before["face_count"])

        def z_spread(model):
            values = [v[2] for v in model["vertices"]]
            mean = sum(values) / len(values)
            return sum((value - mean) ** 2 for value in values)

        self.assertLess(z_spread(after), z_spread(before))

    def test_close_holes_fills_a_missing_face_pair(self):
        path = os.path.join(self.tmp.name, "holed.obj")
        write_grid_obj(path, skip_face_pair=(N - 1) * 5 + 5)
        self.chunk.importModel(path=path, replace_asset=True)
        self.assertEqual(self.chunk.model["face_count"], self.faces - 2)
        self.assertEqual(self.chunk.model["statistics"]["boundary_edges"], 4 * (N - 1) + 4)
        self.chunk.closeHoles(max_hole_size=100)
        model = self.chunk.model
        self.assertGreaterEqual(model["face_count"], self.faces - 2)
        self.assertEqual(model["statistics"]["boundary_edges"], 4 * (N - 1))

    def test_remove_and_crop_selection(self):
        half = list(range(self.faces // 2))
        self.chunk.cropSelection(half, selection_type="face")
        self.assertEqual(self.chunk.model["face_count"], self.faces // 2)
        self.doc.undo()
        self.chunk.removeSelection(half, selection_type="face")
        self.assertEqual(self.chunk.model["face_count"], self.faces - len(half))

    def test_invert_selection_is_the_complement(self):
        half = list(range(self.faces // 2))
        inverted = self.chunk.invertSelection(half, selection_type="face")
        self.assertEqual(len(inverted), self.faces)
        self.assertEqual(sum(1 for flag in inverted if flag), self.faces - len(half))
        self.assertFalse(any(inverted[:len(half)]))

    def test_transform_vertices_translates_and_undoes(self):
        before = self.chunk.model["vertices"][0]
        shift = [[1, 0, 0, 5], [0, 1, 0, -2], [0, 0, 1, 1], [0, 0, 0, 1]]
        self.chunk.transformVertices(matrix=shift)
        moved = self.chunk.model["vertices"][0]
        self.assertAlmostEqual(moved[0], before[0] + 5.0, places=6)
        self.assertAlmostEqual(moved[1], before[1] - 2.0, places=6)
        self.assertAlmostEqual(moved[2], before[2] + 1.0, places=6)
        self.doc.undo()
        self.assertEqual(self.chunk.model["vertices"][0], before)
        with self.assertRaises(alphashape.ValueError):
            self.chunk.transformVertices()

    def test_textured_obj_import_keeps_uvs(self):
        path = os.path.join(self.tmp.name, "textured.obj")
        write_grid_obj(path, textured=True)
        self.chunk.importModel(path=path, replace_asset=True)
        model = self.chunk.model
        self.assertEqual(model["face_count"], self.faces)
        self.assertIsNotNone(model["uvs"])
        self.assertEqual(len(model["uv_faces"]), self.faces)

    def test_texture_import_and_transfer_onto_existing_layout(self):
        path = os.path.join(self.tmp.name, "skin.obj")
        write_textured_obj(path, "skin.png")
        self.chunk.importModel(path=path, replace_asset=True)
        texture = self.chunk.model_texture
        self.assertIsNotNone(texture)
        self.assertEqual((texture["width"], texture["height"]), (16, 16))
        uvs = self.chunk.model["uvs"]
        # A second import of the same faces re-bakes the texture onto the layout the
        # chunk already has: the layout is kept and the page keeps its size.
        self.chunk.importModel(path=path, replace_asset=True)
        again = self.chunk.model_texture
        self.assertIsNotNone(again)
        self.assertEqual((again["width"], again["height"]), (16, 16))
        self.assertEqual(self.chunk.model["uvs"], uvs)

    def test_ply_round_trip_through_export_and_import(self):
        ply = os.path.join(self.tmp.name, "out.ply")
        self.doc.run_task("ExportModel", path=ply)
        other = alphashape.Document()
        chunk = other.add_chunk("Other")
        other.active_chunk = chunk
        chunk.importModel(path=ply)
        self.assertEqual(chunk.model["face_count"], self.faces)
        self.assertEqual(chunk.model["vertex_count"], N * N)

    def test_save_and_load_keep_the_edited_model(self):
        self.chunk.decimateModel(face_count="custom", face_count_custom=60)
        count = self.chunk.model["face_count"]
        path = os.path.join(self.tmp.name, "project.psx")
        self.doc.save(path)
        loaded = alphashape.load_project(path)
        self.assertEqual(loaded.active_chunk.model["face_count"], count)


if __name__ == "__main__":
    unittest.main()
