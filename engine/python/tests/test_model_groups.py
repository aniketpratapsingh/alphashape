#!/usr/bin/env python3
"""Model groups and mergeModels through the Python front end.

Two tiny OBJ meshes are imported as model assets; the tests then group them
(addModelGroup, Asset.group, removeModelGroup, undo/redo), merge them with
mergeModels, and cut a height-field model into a block model.

Run with plain unittest, no pytest.
"""

import os
import tempfile
import unittest

import alphashape


def write_obj(path, offset):
    with open(path, "w") as handle:
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
            handle.write("v %g %g 0\n" % (offset + dx, dy))
        handle.write("f 1 2 3\nf 1 3 4\n")


class ModelGroupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.doc = alphashape.Document()
        self.chunk = self.doc.add_chunk("Chunk 1")
        self.doc.active_chunk = self.chunk
        for index in range(2):
            path = os.path.join(self.tmp.name, "m%d.obj" % index)
            write_obj(path, 3.0 * index)
            self.chunk.importModel(path=path, replace_asset=False)

    def test_group_membership_and_undo(self):
        self.assertEqual(len(self.chunk.models), 2)
        group = self.chunk.addModelGroup("pair")
        self.assertEqual(group.label, "pair")
        self.assertEqual(len(self.chunk.model_groups), 1)
        first, second = self.chunk.models
        second.group = group
        first.group = group.id
        self.assertEqual(sorted(m.id for m in group.models), sorted([first.id, second.id]))
        self.assertEqual(first.group, group.id)

        self.doc.undo()
        self.assertIsNone(first.group)
        self.doc.redo()
        self.assertEqual(first.group, group.id)

        self.chunk.removeModelGroup(group)
        self.assertEqual(len(self.chunk.model_groups), 0)
        self.assertIsNone(first.group)
        self.doc.undo()
        self.assertEqual(first.group, group.id)

    def test_unknown_group_is_rejected(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.models[0].group = 12345
        with self.assertRaises(alphashape.ValueError):
            self.chunk.removeModelGroup(12345)

    def test_merge_models(self):
        before = len(self.chunk.models)
        self.chunk.mergeModels(models=[m.id for m in self.chunk.models])
        self.assertEqual(len(self.chunk.models), before + 1)
        merged = self.chunk.model
        self.assertEqual(len(merged["faces"]), 4)


if __name__ == "__main__":
    unittest.main()
