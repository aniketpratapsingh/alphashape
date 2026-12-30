#!/usr/bin/env python3
"""Parity ("drift") test: the Python front end and the project file agree.

The whole architecture rests on one claim: a task declares its parameters once,
and every front end binds against that same schema. The strongest way to test
that claim is to compare two things that were produced by *different* code paths:

  * the parameter names reachable through the Python binder, and
  * the parameter keys the engine writes into a saved project.

If a task ever gains a parameter that the binder does not route (or the writer
records a key the binder would reject), the two sets diverge and this test fails.

Run with plain unittest, no pytest.
"""

import gc
import os
import sys
import tempfile
import unittest
import zipfile

import alphashape


DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
)
FIXTURE_A = os.path.join(DATA_DIR, "fixture_a.pgm")
FIXTURE_B = os.path.join(DATA_DIR, "fixture_b.pgm")
CAM_A1 = os.path.join(DATA_DIR, "cam_a1.jpg")
CAM_A2 = os.path.join(DATA_DIR, "cam_a2.jpg")
CAM_B1 = os.path.join(DATA_DIR, "cam_b1.jpg")
# The rendered three-view scene used by the C++ matching tests.
SCENE = [os.path.join(DATA_DIR, name) for name in ("scene_0.jpg", "scene_1.jpg", "scene_2.jpg")]
# The synthetic 4x3 nadir block (EXIF GPS) used by the DEM/ortho tests. Its
# cameras look straight down, so the ortho products actually cover the surface;
# the three-view scene is a near-horizontal rig whose grazing views leave the
# orthomosaic empty.
AERIAL = [os.path.join(DATA_DIR, "aerial_r{}c{}.jpg".format(row, col))
          for row in range(3) for col in range(4)]
# Five renders of a 9x6 chessboard for CalibrateCamera: the generic two-image
# fixtures contain no calibration board, and the task refuses a sensor without
# three usable views.
CALBOARD = [os.path.join(DATA_DIR, "calboard_{}.png".format(i)) for i in range(5)]


# AprilTag 36h11 id 7 (published code) and its published bit layout, in the
# 8-cell border frame; a set bit is a white cell.
_TAG36H11_ID7 = 0x00000001106cba43
_TAG36H11_BITS = [
    (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (2, 2), (3, 2), (4, 2), (3, 3),
    (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (5, 2), (5, 3), (5, 4), (4, 3),
    (6, 6), (5, 6), (4, 6), (3, 6), (2, 6), (5, 5), (4, 5), (3, 5), (4, 4),
    (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (2, 5), (2, 4), (2, 3), (3, 4),
]


def write_minimal_las(path, points, scale=0.01):
    """Write a LAS 1.2, point format 0 file; `points` holds integer lattice coordinates."""
    import struct

    header_size = 227
    record = 20
    header = bytearray(header_size)
    header[0:4] = b"LASF"
    header[24] = 1
    header[25] = 2
    struct.pack_into("<H", header, 94, header_size)
    struct.pack_into("<I", header, 96, header_size)
    header[104] = 0
    struct.pack_into("<H", header, 105, record)
    struct.pack_into("<I", header, 107, len(points))
    struct.pack_into("<3d", header, 131, scale, scale, scale)
    body = b"".join(struct.pack("<3iHBBbBH", x, y, z, 0, 0x09, 1, 0, 0, 0)
                    for (x, y, z) in points)
    with open(path, "wb") as handle:
        handle.write(bytes(header) + body)


def write_reflectance_sheet(path):
    """A 300x420 P6 photo of a reflectance sheet: an upright tag36h11 (id 7,
    12 px cells, border square x 102..198, y 82..178) with a flat grey panel
    (DN 100/80/60, +-2 levels of fixed pattern) below it, past a 16 px white
    quiet zone. The same layout as the C++ reflectance tests."""
    width, height, cell, x0, y0 = 300, 420, 12, 90, 70
    white, black = 242, 13
    grid = [[white] * 10 for _ in range(10)]
    for i in range(1, 9):
        for j in (1, 8):
            grid[j][i] = black
            grid[i][j] = black
    for bit, (bx, by) in enumerate(_TAG36H11_BITS):
        on = (_TAG36H11_ID7 >> (35 - bit)) & 1
        grid[by + 1][bx + 1] = white if on else black
    data = bytearray()
    for y in range(height):
        for x in range(width):
            gx, gy = (x - x0) // cell, (y - y0) // cell
            if 102 <= x < 198 and 194 <= y < 290:
                jitter = (x * 7 + y * 13) % 5 - 2
                data += bytes((100 + jitter, 80 + jitter, 60 + jitter))
                continue
            level = grid[gy][gx] if 0 <= gx < 10 and 0 <= gy < 10 else white
            data += bytes((level, level, level))
    with open(path, "wb") as handle:
        handle.write("P6\n{} {}\n255\n".format(width, height).encode("ascii"))
        handle.write(bytes(data))


def write_multiband_tiff(path, width=32, height=24, bands=4):
    """A small multiband float32 TIFF written with the standard library only.

    The pansharpen and prescription tasks read a multiband GeoTIFF; the engine
    writes one, but the parity recipe must not depend on a prior task, so this
    writes a minimal little-endian float32 TIFF by hand. Band b of cell (c, r)
    is a smooth ramp so the index and the zones are well defined. Values that
    fit in four bytes go inline in the IFD entry; longer arrays follow the IFD.
    """
    import struct

    samples = []
    for row in range(height):
        for col in range(width):
            for band in range(bands):
                samples.append(0.1 + 0.2 * band + 0.01 * col + 0.005 * row)
    pixel_bytes = struct.pack("<{}f".format(len(samples)), *samples)
    bits = struct.pack("<{}H".format(bands), *([32] * bands))
    sample_format = struct.pack("<{}H".format(bands), *([3] * bands))

    # (tag, type, count, payload bytes). A payload of <= 4 bytes is inline.
    fields = [
        (256, 4, 1, struct.pack("<I", width)),          # ImageWidth
        (257, 4, 1, struct.pack("<I", height)),         # ImageLength
        (258, 3, bands, bits),                          # BitsPerSample
        (259, 3, 1, struct.pack("<H", 1)),              # Compression = none
        (262, 3, 1, struct.pack("<H", 1)),              # Photometric = min-is-black
        (273, 4, 1, None),                              # StripOffsets (patched)
        (277, 3, 1, struct.pack("<H", bands)),          # SamplesPerPixel
        (278, 4, 1, struct.pack("<I", height)),         # RowsPerStrip
        (279, 4, 1, struct.pack("<I", len(pixel_bytes))),  # StripByteCounts
        (339, 3, bands, sample_format),                 # SampleFormat = IEEE float
    ]
    fields.sort(key=lambda f: f[0])

    ifd_offset = 8
    ifd_size = 2 + len(fields) * 12 + 4
    blob_offset = ifd_offset + ifd_size
    blob = bytearray()
    entries = []
    for tag, typ, count, payload in fields:
        if tag == 273:
            entries.append((tag, typ, count, None))  # patched after the blob
            continue
        if len(payload) <= 4:
            entries.append((tag, typ, count, payload.ljust(4, b"\x00")))
        else:
            entries.append((tag, typ, count, struct.pack("<I", blob_offset + len(blob))))
            blob += payload
    pixel_offset = blob_offset + len(blob)
    entries = [(tag, typ, count,
                struct.pack("<I", pixel_offset) if tag == 273 else value)
               for tag, typ, count, value in entries]

    out = bytearray()
    out += b"II" + struct.pack("<HI", 42, ifd_offset)
    out += struct.pack("<H", len(entries))
    for tag, typ, count, value in entries:
        out += struct.pack("<HHI", tag, typ, count) + value
    out += struct.pack("<I", 0)
    out += blob
    out += pixel_bytes
    with open(path, "wb") as handle:
        handle.write(bytes(out))


def make_document_with_images(*paths):
    """A one-chunk document with each image imported through AddPhotos."""
    doc = alphashape.Document()
    chunk = doc.add_chunk("Chunk 1")
    doc.active_chunk = chunk
    doc.run_task("AddPhotos", filenames=list(paths))
    return doc, chunk


# The two drift-invariant tests run the SAME prepared pipeline for every task.
# Building it twice (once per test method) roughly doubles the class's runtime,
# because the dense + BuildModel + export pipelines dominate it. The prepared
# document is therefore built once per task and reused; neither test method
# mutates geometry, so sharing it cannot change any assertion.
_PREPARED_CACHE = {}

# The point selection / editing tasks all need the same dense cloud, so one prepared
# document serves them all (their recorded parameters do not overlap).
_CLOUD_EDIT_TASKS = (
    "SelectPointsByMask", "SelectPointsByColor", "SelectPointsByShapes",
    "SelectPointsByHeight", "SelectPointsByRegion", "InvertSelection",
    "CropSelectedPoints", "RemoveSelectedPoints", "AssignClass",
)


def _parameter_keys(meta, task):
    """The "<Task>/<param>" keys in `meta` that are PARAMETERS.

    A parameter key has exactly two segments. A task may also record other
    results under its own prefix with a deeper key -- AlignChunks writes the
    applied similarity to "AlignChunks/<chunk id>/matrix" (§4.8) -- and those
    are results, not declared parameters, so they are excluded here.
    """
    prefix = task + "/"
    return {
        key
        for key in meta
        if key.startswith(prefix) and key.count("/") == 1
    }


# The recipe is shared by TestDriftInvariant and TestFormatDrift and lives at
# module level: a TestCase instance must never be created at import time. The
# module-level `_PREPARED_CACHE` above keeps one prepared document per task, so
# the expensive dense pipeline is built once for both classes.
def _prepared_document(task):
    """A document with `task` run once, plus any prerequisites it needs.

    Most tasks run on the two generic fixtures. AlignCameras, OptimizeCameras
    and the dense tasks (BuildDepthMaps, BuildPointCloud, BuildModel) need tie
    points, which those fixtures do not produce, so they run on the matched
    three-view scene instead. BuildPointCloud additionally needs depth maps,
    and the DEM/ortho tasks need a DEM (and, for the ortho tasks, an
    orthomosaic) on top of the dense products,
    and BuildModel needs either depth maps or a point cloud, so BuildDepthMaps
    (and for BuildModel a point cloud too) is run first. The export tasks need
    the geometry they write plus a destination path.

    The chunk-planning tasks are the exception: DuplicateChunk and
    MergeChunks only restructure chunks, AppendProject needs a second project
    on disk, and SaveChunksSubset is a Document method, not a task.
    """
    if task in _PREPARED_CACHE:
        doc, chunk = _PREPARED_CACHE[task]
        # Return a fresh chunk handle onto the cached document; the tests
        # only read it (and save/load it), never mutate the geometry.
        return doc, chunk
    if task == "AppendProject":
        # Needs a second project on disk to append from; the incoming
        # chunks arrive with offset ids, and run_task records the
        # parameters into the destination chunk that was active first.
        with tempfile.TemporaryDirectory() as tmp:
            source = alphashape.Document()
            source_chunk = source.add_chunk("Source")
            source.active_chunk = source_chunk
            source.run_task("AddPhotos", filenames=[CAM_A1, CAM_B1])
            path = os.path.join(tmp, "source.psx")
            source.save(path)

            doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
            doc.run_task(task, path=path)
            # The task makes the appended chunk active; the drift checks
            # read the chunk run_task recorded its parameters into.
            doc.active_chunk = chunk
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task in ("ImportReference", "ExportReference", "ImportMarkers",
                "ExportMarkers"):
        # All four need a real path. The exports run on the imported
        # document (a header-only table is still a valid export), and the
        # imports read a one-row file that creates a marker, so the drift
        # checks exercise both the chunk mutation and the save/load path.
        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reference.csv")
            if task in ("ExportReference", "ExportMarkers"):
                doc.run_task(task, path=path)
            elif task == "ImportReference":
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("REF1,1,2,3\n")
                doc.run_task(task, path=path)
            else:
                # Camera labels come from the image file stems.
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("marker,camera,u,v\nMARK1,fixture_a,10,20\n")
                doc.run_task(task, path=path)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "ImportPointCloud":
        # Needs a real LAS file: a 1.2 / format 0 file with three points, written with
        # the standard library only.
        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "points.las")
            write_minimal_las(path, [(1, 2, 3), (4, 5, 6), (7, 8, 9)])
            doc.run_task(task, path=path)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "AlignChunks":
        # Marker-based alignment: two chunks of the same frames,
        # marker labels matching, both with estimated positions. The
        # parameters are recorded into the ACTIVE chunk, which must stay
        # active for the drift checks below.
        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        second = doc.add_chunk("Reference")
        points = [(0.0, 0.0, 0.0), (10.0, 0.0, 2.0), (0.0, 8.0, 4.0),
                  (6.0, 6.0, 1.0)]
        for i, (x, y, z) in enumerate(points):
            label = "M{}".format(i + 1)
            chunk.set_marker_position(label, x, y, z)
            second.set_marker_position(label, x + 1.0, y - 2.0, z + 0.5)
        doc.active_chunk = chunk
        doc.run_task(task, reference_chunk_id=second.id)
        doc.active_chunk = chunk
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task in ("DuplicateChunk", "MergeChunks"):
        # Chunk-planning tasks: they restructure chunks only, so the plain
        # imported document is all they need. MergeChunks needs two sources.
        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        if task == "MergeChunks":
            doc.add_chunk("Second")
            doc.active_chunk = chunk
        doc.run_task(task)
        doc.active_chunk = chunk
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "RunScript":
        # RunScript refuses an unsaved document and needs a real script.
        # The temp directory is gone afterwards, but the recorded meta and
        # the save/load checks below only need the parameter values.
        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        with tempfile.TemporaryDirectory() as tmp:
            doc.path = os.path.join(tmp, "project.psx")
            script = os.path.join(tmp, "script.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("print('runscript parity')\n")
            doc.run_task(task, path=script)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task in _CLOUD_EDIT_TASKS:
        doc, chunk = make_document_with_images(*SCENE)
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")
        doc.run_task("BuildDepthMaps", filter_mode="mild")
        doc.run_task("BuildPointCloud")
        # Unbounded height selects every point, so the crop keeps them all; the
        # inversion then leaves nothing selected and the remove is a no-op.
        doc.run_task("SelectPointsByHeight")
        doc.run_task("CropSelectedPoints")
        doc.run_task("InvertSelection")
        doc.run_task("RemoveSelectedPoints")
        doc.run_task("SelectPointsByMask")
        doc.run_task("SelectPointsByColor", colour="#808080", tolerance=255)
        doc.run_task("SelectPointsByShapes")
        doc.run_task("SelectPointsByRegion")
        doc.run_task("AssignClass")
        for name in _CLOUD_EDIT_TASKS:
            _PREPARED_CACHE[name] = (doc, chunk)
        return doc, chunk
    if task in ("AlignCameras", "OptimizeCameras", "BuildDepthMaps", "BuildPointCloud",
                "BuildModel", "BuildUV", "BuildTexture", "ExportModel", "ResizeTexture", "RemoveLighting", "CalibrateColors", "ExportTexture", "ImportTexture", "ExportPointCloud",
                "BuildDem", "BuildOrthomosaic", "ExportDem", "ExportOrthomosaic",
                "ExportOrthophotos", "ExportRaster", "ImportRaster",
                "DemFill", "DemErase", "DemClipToPolygon", "DemUpdate", "DemMerge",
                "TransformRaster", "BuildSeamlines",
                "PansharpenOrthomosaic", "GeneratePrescriptionMap",
                "UpdateOrthomosaic", "ResetOrthomosaic",
                "ReduceOverlap", "RenderImages", "SmoothModel", "DecimateModel", "RefineModel",
                "ImportModel",
                "ColorizeModel",
                "FilterPointCloud",
                "CalculatePointNormals", "SmoothPointCloud", "CleanPointCloud",
                "CompactPointCloud", "RestorePoints", "ClassifyGroundPoints", "ClassifyPoints",
                "ClassifyOverlapPoints", "MergeAssets", "SplitPointCloud", "DuplicateAsset",
                "BuildTiePoints", "BuildPointCloudFromCameras", "CleanModel", "CloseHoles",
                "FixTopology", "RemoveComponents", "ColorizePointCloud"):
        # ExportOrthophotos writes one image per camera and refuses a run where
        # no camera sees the surface. The three-view scene is a near-horizontal
        # rig whose grazing views leave the orthomosaic empty, so this task runs
        # on the nadir block, whose cameras look straight down at the ground.
        doc, chunk = make_document_with_images(*(AERIAL if task == "ExportOrthophotos"
                                                 else SCENE))
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")
        if task == "OptimizeCameras":
            doc.run_task("OptimizeCameras")
        elif task in ("ReduceOverlap", "BuildTiePoints"):
            # Needs the tracks MatchPhotos built; the cameras it may disable
            # are the ones AlignCameras enabled. BuildTiePoints exports the
            # triangulated ones.
            doc.run_task(task)
        elif task == "BuildPointCloudFromCameras":
            # Runs the depth maps and the fusion itself; the mild filter is
            # pinned for the same reason as below.
            doc.run_task(task, filter_mode="mild")
        elif task in ("BuildDepthMaps", "BuildPointCloud", "BuildModel", "BuildUV",
                      "BuildTexture", "ExportModel", "ResizeTexture", "RemoveLighting", "CalibrateColors", "ExportTexture", "ImportTexture", "ExportPointCloud",
                      "BuildDem", "BuildOrthomosaic", "ExportDem", "ExportOrthomosaic",
                      "ExportOrthophotos", "ExportRaster", "ImportRaster",
                      "DemFill", "DemErase", "DemClipToPolygon", "DemUpdate", "DemMerge",
                      "TransformRaster", "BuildSeamlines",
                      "PansharpenOrthomosaic", "GeneratePrescriptionMap",
                      "UpdateOrthomosaic", "ResetOrthomosaic",
                      "RenderImages", "SmoothModel", "DecimateModel", "RefineModel",
                      "FilterPointCloud", "CalculatePointNormals", "SmoothPointCloud",
                      "CleanPointCloud", "CompactPointCloud", "RestorePoints",
                      "ClassifyGroundPoints", "ClassifyPoints", "ClassifyOverlapPoints",
                      "MergeAssets", "SplitPointCloud", "DuplicateAsset", "ImportModel",
                      "CleanModel", "CloseHoles", "FixTopology", "RemoveComponents",
                      "ColorizePointCloud", "ColorizeModel"):
            # filter_mode="mild" is pinned: this file checks the parameter
            # contract (declared keys reach the meta and survive a save), not
            # the filter's strength. At the 120x90 working resolution of this
            # fixture the moderate default keeps well under half the pixels,
            # which starves the small BuildModel volume used below.
            doc.run_task("BuildDepthMaps", filter_mode="mild")
            if task in ("BuildPointCloud", "BuildModel", "BuildUV", "BuildTexture",
                        "ExportModel", "ResizeTexture", "RemoveLighting", "CalibrateColors", "ExportTexture", "ImportTexture", "ExportPointCloud", "RenderImages",
                        "SmoothModel", "DecimateModel", "RefineModel", "FilterPointCloud",
                        "ColorizeModel",
                        "CalculatePointNormals", "SmoothPointCloud", "CleanPointCloud",
                        "CompactPointCloud", "RestorePoints", "ClassifyGroundPoints",
                        "ClassifyPoints", "ClassifyOverlapPoints", "MergeAssets", "SplitPointCloud",
                        "DuplicateAsset", "ImportModel", "CleanModel", "CloseHoles", "FixTopology",
                        "RemoveComponents", "ColorizePointCloud"):
                doc.run_task("BuildPointCloud")
            if task == "MergeAssets":
                # A second cloud to merge with the first.
                doc.run_task("BuildPointCloud")
                doc.run_task(task)
            if task in ("SplitPointCloud", "DuplicateAsset"):
                doc.run_task(task)
            if task in ("BuildModel", "BuildUV", "BuildTexture", "ExportModel", "ResizeTexture", "RemoveLighting", "CalibrateColors", "ExportTexture",
                        "ImportTexture",
                        "RenderImages", "SmoothModel", "DecimateModel", "RefineModel",
                        "ColorizeModel",
                        "ImportModel", "CleanModel", "CloseHoles", "FixTopology",
                        "RemoveComponents"):
                # Small volume + face target keep the parity run quick;
                # ExportModel needs a mesh, ExportPointCloud only the cloud.
                doc.run_task("BuildModel", volume_resolution=32, face_count="custom",
                             face_count_custom=2000)
                if task == "BuildModel":
                    # The height-field path: params stay at their defaults except
                    # for a wide spread limit, so the small scene never trips the
                    # overhang guard.
                    doc.run_task("BuildModel", surface_type="height_field",
                                 source_data="point_cloud", max_height_spread=1e9)
                    # Block model: a 2x2 grid with a soft trim edge, every new
                    # param stated so each is recorded.
                    doc.run_task("BuildModel", surface_type="height_field",
                                 source_data="point_cloud", max_height_spread=1e9,
                                 split_in_blocks=True, blocks_width=2, blocks_height=2,
                                 block_size=50.0, block_overlap=0.0,
                                 clip_to_boundary=False, trimming_softness=0.5)
                    # The TGV functional on the fused depth-map field.
                    doc.run_task("BuildModel", volume_resolution=32, face_count="custom",
                                 face_count_custom=2000, ooc_functional="tgv",
                                 functional_lambda_data=1.0, functional_lambda_tv=0.1,
                                 functional_lambda_tgv=0.2, functional_sigma=1.0)
                    # Block-streamed marching cubes (opt-in extraction mode).
                    doc.run_task("BuildModel", volume_resolution=32, face_count="custom",
                                 face_count_custom=2000, ooc_tgv_mesh=True,
                                 ooc_tgv_level=0, ooc_block_voxels=16)
                    # Volumetric masks: no camera has a mask in this scene, so the
                    # stage logs and leaves the volume alone; the params are recorded.
                    doc.run_task("BuildModel", volume_resolution=32, face_count="custom",
                                 face_count_custom=2000, volumetric_masks=True,
                                 mask_carve_dilation=1, min_carve_votes=2)
                    # The graph-cuts path (opt-in): a small point budget keeps the
                    # Delaunay tetrahedralisation and the min-cut quick.
                    doc.run_task("BuildModel", algorithm="graph_cuts",
                                 source_data="point_cloud", graph_cuts_max_points=4000)
            if task in ("SmoothModel", "DecimateModel", "ColorizeModel", "CleanModel",
                        "CloseHoles", "FixTopology", "CalibrateColors"):
                doc.run_task(task)
            if task == "RemoveComponents":
                doc.run_task(task, min_component_faces=1)
            if task in ("CalculatePointNormals", "ColorizePointCloud", "SmoothPointCloud",
                        "CleanPointCloud", "CompactPointCloud", "RestorePoints",
                        "ClassifyGroundPoints"):
                # The defaults of the clean/compact/restore actions change nothing
                # on a cloud with no weak or selected points; they still record.
                doc.run_task(task)
            if task == "RefineModel":
                # Low quality keeps the parity run quick; the task needs the
                # aligned cameras and the model built above.
                doc.run_task(task, quality="low")
            if task == "FilterPointCloud":
                # A spacing far below the cloud's resolution keeps every point;
                # the parity check only needs the task to run and record.
                doc.run_task(task, point_spacing=1e-9)
            if task == "ClassifyOverlapPoints":
                doc.run_task(task)
            if task == "ClassifyPoints":
                # A constant 18-class model stands in for the bundled one.
                with tempfile.TemporaryDirectory() as tmp:
                    model = os.path.join(tmp, "model.txt")
                    text = ("tree\nversion=v4\nnum_class=18\nnum_tree_per_iteration=18\n"
                            "max_feature_idx=23\nobjective=multiclass num_class:18\n\n")
                    for cls in range(18):
                        text += "Tree=%d\nnum_leaves=1\nleaf_value=%r\n\n\n" % (
                            cls, 5.0 if cls == 2 else 0.0)
                    with open(model, "w", newline="\n") as handle:
                        handle.write(text + "end of trees\n")
                    doc.run_task(task, path_to_model=model)
            if task in ("BuildUV", "BuildTexture", "ResizeTexture", "RemoveLighting",
                        "ExportTexture", "ImportTexture"):
                # BuildTexture needs a UV layout, so BuildUV runs first.
                doc.run_task("BuildUV", texture_size=256)
            if task in ("BuildTexture", "ResizeTexture", "RemoveLighting", "ExportTexture",
                        "ImportTexture"):
                doc.run_task("BuildTexture", texture_size=256)
            if task == "RemoveLighting":
                # The shading model reads world normals derived from the mesh, so
                # no normal map has to be baked first; a baked one is harmless.
                doc.run_task("BuildTexture", texture_type="normal", texture_size=256)
                doc.run_task(task)
            if task == "ResizeTexture":
                doc.run_task(task, width=128, height=128)
            if task in ("ExportTexture", "ImportTexture"):
                with tempfile.TemporaryDirectory() as tmp:
                    tex = os.path.join(tmp, "tex.png")
                    doc.run_task("ExportTexture", path=tex)
                    if task == "ImportTexture":
                        doc.run_task(task, path=tex)
            # all four product tasks need a DEM (the ortho
            # tasks use it as their surface too).
            if task in ("BuildDem", "BuildOrthomosaic", "ExportDem",
                        "ExportOrthomosaic", "ExportOrthophotos", "ExportRaster",
                        "ImportRaster", "DemFill", "DemErase",
                        "DemClipToPolygon", "DemUpdate", "DemMerge", "TransformRaster",
                        "BuildSeamlines", "UpdateOrthomosaic", "ResetOrthomosaic"):
                doc.run_task("BuildDem")
            if task in ("DemFill", "DemErase", "DemClipToPolygon", "DemMerge"):
                # The defaults select no polygon (and, for DemMerge, no second
                # asset), so the task logs and returns without touching the
                # DEM; run_task still records every declared parameter, which
                # is what the drift checks below assert.
                doc.run_task(task)
            if task == "DemUpdate":
                # Rebuilds the surface from the DEM's own source over its
                # extent; the defaults keep the measured cells.
                doc.run_task(task)
            if task == "TransformRaster":
                doc.run_task(task)
            if task in ("PansharpenOrthomosaic", "GeneratePrescriptionMap"):
                # Both read a multiband GeoTIFF and write a GeoTIFF; the
                # multiband source is written by hand so the recipe does not
                # depend on a prior task. PansharpenOrthomosaic also needs a
                # pan band, written as a one-band float TIFF.
                with tempfile.TemporaryDirectory() as tmp:
                    source = os.path.join(tmp, "multispectral.tif")
                    write_multiband_tiff(source)
                    if task == "PansharpenOrthomosaic":
                        pan = os.path.join(tmp, "pan.tif")
                        write_multiband_tiff(pan, bands=1)
                        doc.run_task(task, multispectral=source, panchromatic=pan,
                                     path=os.path.join(tmp, "fused.tif"))
                    else:
                        doc.run_task(task, source=source,
                                     path=os.path.join(tmp, "zones.tif"))
            if task in ("BuildOrthomosaic", "ExportOrthomosaic", "ExportOrthophotos",
                        "BuildSeamlines", "UpdateOrthomosaic", "ResetOrthomosaic"):
                doc.run_task("BuildOrthomosaic", refine_seamlines=False,
                             color_correction="none")
            if task in ("ExportModel", "ExportPointCloud"):
                # The export tasks need a real destination path.
                with tempfile.TemporaryDirectory() as tmp:
                    doc.run_task(task, path=os.path.join(tmp, "export.ply"))
            if task == "ImportModel":
                # Round-trip the built model through a PLY file in the temp dir.
                with tempfile.TemporaryDirectory() as tmp:
                    ply = os.path.join(tmp, "model.ply")
                    doc.run_task("ExportModel", path=ply)
                    doc.run_task(task, path=ply)
            if task == "RenderImages":
                # Needs a destination directory; the renders are discarded.
                with tempfile.TemporaryDirectory() as tmp:
                    doc.run_task(task, path=os.path.join(tmp, "renders"),
                                 resolution=0.5)
            if task in ("ExportDem", "ExportOrthomosaic"):
                with tempfile.TemporaryDirectory() as tmp:
                    doc.run_task(task, path=os.path.join(tmp, "export.tif"))
            if task == "ExportOrthophotos":
                with tempfile.TemporaryDirectory() as tmp:
                    doc.run_task(task, path=os.path.join(tmp, "photos"))
            if task == "ExportRaster":
                # The unified export needs a destination path; the DEM built
                # above is the default raster_type.
                with tempfile.TemporaryDirectory() as tmp:
                    doc.run_task(task, path=os.path.join(tmp, "export.tif"))
            if task == "ImportRaster":
                # Round-trip the DEM through a GeoTIFF in the temp dir.
                with tempfile.TemporaryDirectory() as tmp:
                    tif = os.path.join(tmp, "import.tif")
                    doc.run_task("ExportRaster", path=tif)
                    doc.run_task(task, path=tif)
            if task == "BuildSeamlines":
                # Exports the seams of the orthomosaic built just above.
                doc.run_task(task)
            if task in ("UpdateOrthomosaic", "ResetOrthomosaic"):
                # No edits to apply or undo: both regenerate from the orthomosaic
                # built just above.
                doc.run_task(task)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "ExportSTMap":
        # Needs a sensor calibration and a real destination path.
        doc, chunk = make_document_with_images(*CALBOARD)
        doc.run_task("CalibrateCamera", board_cols=9, board_rows=6,
                     square_size=0.025)
        with tempfile.TemporaryDirectory() as tmp:
            doc.run_task(task, path=os.path.join(tmp, "stmap.tif"))
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "ConvertImages":
        # Needs a destination directory; the files are discarded afterwards.
        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        with tempfile.TemporaryDirectory() as tmp:
            doc.run_task(task, path=os.path.join(tmp, "converted"), undistort=False)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "EstimateVignetting":
        # Needs at least three photos of one sensor with a recoverable
        # falloff; write three radially vignetted grey frames (P5 PGM) at
        # different exposures. The temp files are gone afterwards; only the
        # recorded parameters matter to the checks below.
        with tempfile.TemporaryDirectory() as tmp:
            width, height = 80, 60
            paths = []
            for index, level in enumerate((140.0, 170.0, 200.0)):
                data = bytearray()
                for y in range(height):
                    for x in range(width):
                        dx = (x + 0.5 - width / 2.0) / 50.0
                        dy = (y + 0.5 - height / 2.0) / 50.0
                        r2 = dx * dx + dy * dy
                        data.append(int(round(level * (1.0 - 0.45 * r2))))
                path = os.path.join(tmp, "vignette_{}.pgm".format(index))
                with open(path, "wb") as handle:
                    handle.write("P5\n{} {}\n255\n".format(width, height).encode("ascii"))
                    handle.write(bytes(data))
                paths.append(path)
            doc, chunk = make_document_with_images(*paths)
            doc.run_task(task)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "CalibrateReflectance":
        # Needs a photo filed under a panel: render a tag-and-panel sheet,
        # locate the panel on it, then calibrate against a panel CSV.
        with tempfile.TemporaryDirectory() as tmp:
            sheet = os.path.join(tmp, "sheet.ppm")
            write_reflectance_sheet(sheet)
            csv = os.path.join(tmp, "panel.csv")
            with open(csv, "w", encoding="ascii") as handle:
                handle.write("wavelength_nm,reflectance\n450,0.3\n550,0.5\n650,0.7\n")
            doc, chunk = make_document_with_images(sheet)
            doc.run_task("LocateReflectancePanels", panel_name="panel")
            doc.run_task(task, panels=[csv])
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "ExportMasks":
        # Needs masks: write two small file-mode masks, import them, then export
        # into the temp dir so nothing lands next to the fixture photos.
        with tempfile.TemporaryDirectory() as tmp:
            doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
            row = bytes([255] * 8 + [0] * 8)
            for photo in (FIXTURE_A, FIXTURE_B):
                stem = os.path.splitext(os.path.basename(photo))[0]
                with open(os.path.join(tmp, stem + "_mask.pgm"), "wb") as handle:
                    handle.write(b"P5\n16 12\n255\n" + row * 12)
            doc.run_task("GenerateMasks", masking_mode="file", path=tmp,
                         filename_template="{filename}_mask.pgm", fix_coverage=False)
            doc.run_task(task, path=os.path.join(tmp, "out"))
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    if task == "CalibrateCamera":
        # Needs a detectable board in at least three views; the generic
        # fixtures are unrelated photographs. The task records the same
        # parameter keys as every other task through run_task.
        doc, chunk = make_document_with_images(*CALBOARD)
        doc.run_task(task, board_cols=9, board_rows=6, square_size=0.025)
        _PREPARED_CACHE[task] = (doc, chunk)
        return doc, chunk
    doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
    if task != "AddPhotos":  # already run once by the helper
        doc.run_task(task)
    _PREPARED_CACHE[task] = (doc, chunk)
    return doc, chunk


class TestDriftInvariant(unittest.TestCase):
    """Every parameter a task declares must reach the project meta, and back."""

    def test_declared_params_equal_recorded_meta_keys(self):
        for task in alphashape.list_tasks():
            params = alphashape.task_params(task)
            expected = {"{}/{}".format(task, name) for name in params}

            doc, chunk = _prepared_document(task)
            meta = chunk.meta
            recorded = _parameter_keys(meta, task)

            self.assertEqual(
                recorded,
                expected,
                "task {}: recorded meta keys {} != declared params {}".format(
                    task, sorted(recorded), sorted(expected)
                ),
            )

    def test_recorded_keys_survive_save_and_load(self):
        for task in alphashape.list_tasks():
            expected = {"{}/{}".format(task, name) for name in alphashape.task_params(task)}

            doc, chunk = _prepared_document(task)
            before = dict(chunk.meta)

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "project.psx")
                doc.save(path)
                reloaded = alphashape.load_project(path)

            loaded_chunk = reloaded.chunk(reloaded.active_chunk.id)
            self.assertIsNotNone(loaded_chunk)
            after = dict(loaded_chunk.meta)
            # The full meta must round-trip unchanged, not merely the task keys:
            # a save that dropped or reordered properties would be a real defect.
            self.assertEqual(before, after, "task {}: meta changed across save/load".format(task))
            recorded = _parameter_keys(after, task)
            self.assertEqual(recorded, expected)


def _doc_xml(project_path):
    """doc.xml text of a saved directory-form project (``name.psx``)."""
    base = os.path.splitext(project_path)[0]
    archive = os.path.join(base + ".files", "project.zip")
    with zipfile.ZipFile(archive) as bundle:
        return bundle.read("doc.xml").decode("utf-8")


class TestFormatDrift(unittest.TestCase):
    """Every registered task's parameters reach the saved doc.xml.

    TestDriftInvariant proves the binder/meta agreement in memory and that the
    meta survives a save/load. This test extends it to the file the user
    actually gets: doc.xml must carry a <property> for every declared
    "<Task>/<param>".

    No task is skipped. The shared preparation recipe above already supplies
    each task's prerequisites (destination paths, a second project to append,
    the calibration board, the matched scene), and run_task records parameters
    only after a successful run -- a task that could not run here would also
    fail TestDriftInvariant, so an allow-list would hide a real defect.
    list_tasks() does not expose the enabled flag, so a registered-but-disabled
    task is reported here with actionable guidance instead of the raw error.
    """

    def test_each_parameter_is_in_doc_xml(self):
        for task in alphashape.list_tasks():
            params = alphashape.task_params(task)
            try:
                doc, _ = _prepared_document(task)
            except alphashape.Error as exc:
                if "Task is disabled:" in str(exc):
                    self.fail(
                        "task {!r} is listed by list_tasks() but registered as "
                        "disabled; this drift test requires every listed task "
                        "to be enabled (list_tasks() does not expose the "
                        "flag)".format(task)
                    )
                raise
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "project.psx")
                doc.save(path)
                xml = _doc_xml(path)
            for name in params:
                key = "{}/{}".format(task, name)
                self.assertIn(
                    '<property name="{}"'.format(key),
                    xml,
                    "task {}: parameter {} was not written to doc.xml".format(task, name),
                )


class TestKeyboardBinder(unittest.TestCase):
    """The binder rejects what the schema does not declare, by name."""

    def test_unknown_kwarg_is_invalid_argument(self):
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(alphashape.InvalidArgumentError) as ctx:
            doc.run_task("DetectFeatures", no_such_param=5)
        self.assertIn("no_such_param", str(ctx.exception))

    def test_unknown_task_is_unsupported(self):
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(alphashape.UnsupportedTaskError):
            doc.run_task("NoSuchTask")

    def test_wrong_typed_kwarg_is_type_error(self):
        # Documented contract: a value whose Python type cannot satisfy the
        # declared type raises Python's TypeError (the module raises py::type_error).
        # It is NOT a ValueError: the request was well-formed, the value was not.
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(TypeError):
            doc.run_task("DetectFeatures", keypoint_limit="x")

    def test_bool_is_rejected_for_a_free_form_string_param(self):
        # The Bool-to-text compatibility hatch is scoped to `color_correction`
        # (a Bool in an older release). Every other String parameter must reject
        # a Bool, or `label=True` would silently become the label "true".
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(TypeError):
            doc.run_task("BuildOrthomosaic", label=True)


class TestStringListBinder(unittest.TestCase):
    """A StringList parameter binds a list or tuple of str and nothing else."""

    def test_bare_string_is_rejected(self):
        # The classic bug this guards against: a str IS iterable, so accepting
        # it would silently import the characters of a single file name.
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(TypeError):
            doc.run_task("AddPhotos", filenames=CAM_A1)

    def test_non_string_element_is_rejected(self):
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(TypeError):
            doc.run_task("AddPhotos", filenames=[CAM_A1, 5])

    def test_non_sequence_is_rejected(self):
        doc, _ = make_document_with_images(FIXTURE_A)
        with self.assertRaises(TypeError):
            doc.run_task("AddPhotos", filenames=42)

    def test_tuple_is_accepted(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=(CAM_A1, CAM_B1))
        self.assertEqual(chunk.camera_count, 2)


class TestSensorAndCameraViews(unittest.TestCase):
    """Chunk.sensors and Chunk.cameras expose the imported geometry."""

    def test_sensors_and_cameras_reflect_the_import(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2, CAM_B1)

        sensors = chunk.sensors
        self.assertEqual(len(sensors), 2)
        by_model = {}
        for sensor in sensors:
            self.assertEqual(sensor.type, "frame")
            self.assertEqual(sensor.width, 200)
            self.assertEqual(sensor.height, 150)
            self.assertEqual(sensor.calibration.type, "frame")
            self.assertEqual(sensor.calibration.width, sensor.width)
            self.assertEqual(sensor.calibration.height, sensor.height)
            # Every route (focal-plane, 35mm, fallback) yields a positive focal
            # length; the exact value differs per fixture and is asserted in the
            # C++ tests where read_exif is available.
            self.assertGreater(sensor.calibration.f, 0.0)
            self.assertEqual(sensor.calibration.cx, 0.0)
            self.assertEqual(sensor.calibration.cy, 0.0)
            by_model[sensor.model] = sensor
        # AO-100 has a focal-plane resolution, so the pixel pitch is known; the
        # BC-7 fixture deliberately has none, so it stays 0 (unknown).
        self.assertGreater(by_model["AO-100"].pixel_size_um, 0.0)
        self.assertEqual(by_model["BC-7"].pixel_size_um, 0.0)

        cameras = chunk.cameras
        self.assertEqual(len(cameras), 3)
        a1 = [c for c in cameras if c.label == "cam_a1"][0]
        a2 = [c for c in cameras if c.label == "cam_a2"][0]
        b1 = [c for c in cameras if c.label == "cam_b1"][0]
        self.assertEqual(a1.sensor_id, a2.sensor_id)
        self.assertNotEqual(a1.sensor_id, b1.sensor_id)
        self.assertEqual(a1.orientation, 1)
        self.assertFalse(a1.enabled)
        self.assertIsNone(b1.reference)
        self.assertIsNotNone(a2.reference)
        lon, lat, alt = a2.reference
        self.assertLess(lon, 0.0)
        self.assertLess(lat, 0.0)

        # The per-axis accuracy view mirrors the reference: None where there is
        # no location, and a default 10 m isotropic sigma where there is one
        # (these fixtures carry no per-axis accuracy, so the default applies).
        self.assertIsNone(b1.reference_accuracy)  # cam_b1 has no GPS
        self.assertIsNotNone(a1.reference_accuracy)
        self.assertEqual(a1.reference_accuracy, (10.0, 10.0, 10.0))
        self.assertEqual(a2.reference_accuracy, (10.0, 10.0, 10.0))

    def test_views_do_not_dangle_when_the_chunk_grows(self):
        doc, chunk = make_document_with_images(CAM_A1)
        cameras_before = chunk.cameras
        # Importing more photos reallocates the chunk's camera vector; the view
        # grabbed earlier must still be valid, because it is a copy.
        doc.run_task("AddPhotos", filenames=[CAM_B1])
        self.assertEqual(cameras_before[0].label, "cam_a1")
        self.assertEqual(len(chunk.cameras), 2)


class TestSemantics(unittest.TestCase):
    """A bound value must actually take effect, and be recorded verbatim."""

    def test_keypoint_limit_caps_every_camera(self):
        # First confirm the fixtures are rich enough that the cap is the binding
        # constraint; otherwise "<= 30" could pass on an image with 3 keypoints.
        uncapped_doc, uncapped_chunk = make_document_with_images(FIXTURE_A)
        uncapped_doc.run_task("DetectFeatures", keypoint_limit=0, keypoint_limit_per_mpx=0)
        self.assertGreater(
            uncapped_chunk.keypoint_count,
            30,
            "fixture too sparse: the cap test would pass without the cap binding",
        )

        doc, chunk = make_document_with_images(FIXTURE_A, FIXTURE_B)
        doc.run_task("DetectFeatures", keypoint_limit=30)

        self.assertGreater(chunk.camera_count, 0)
        for camera in range(chunk.camera_count):
            count = len(chunk.keypoints(camera))
            self.assertLessEqual(count, 30, "camera {} exceeded the cap".format(camera))
            # The cap must actually bind on this fixture, not merely not-exceed it.
            self.assertEqual(count, 30, "camera {} was not truncated to the cap".format(camera))
        self.assertEqual(chunk.meta["DetectFeatures/keypoint_limit"], "30")


class TestMatchAndTrackViews(unittest.TestCase):
    """Chunk.match_pair_count / matches() / track_count / tracks().

    Until the MatchPhotos task lands, a freshly imported chunk carries no
    matches or tracks, so these tests pin the empty and zero results and the
    argument normalisation of matches(); they deliberately do not exercise a
    populated chunk (that belongs with MatchPhotos parity).
    """

    def test_empty_counts_and_views(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2, CAM_B1)
        self.assertEqual(chunk.match_pair_count, 0)
        self.assertEqual(chunk.track_count, 0)
        self.assertEqual(chunk.tracks(), [])

    def test_unknown_pair_returns_empty_list(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2)
        # No matches have been computed, so any pair is unknown.
        self.assertEqual(chunk.matches(0, 1), [])
        # An argument order that is not ascending must not be treated as
        # "unknown" merely because the ids are swapped: it normalises first.
        self.assertEqual(chunk.matches(1, 0), [])

    def test_argument_order_is_normalised(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2, CAM_B1)
        # Both orders and both extremes (camera ids 0..2) must agree, and both
        # must be empty on an un-matched chunk. A normalisation bug that only
        # looked for camera_a < camera_b in the stored order would still return
        # [] here, so we also assert the two calls agree with each other.
        for a in range(chunk.camera_count):
            for b in range(chunk.camera_count):
                self.assertEqual(chunk.matches(a, b), chunk.matches(b, a))

    def test_tracks_view_is_a_list(self):
        doc, chunk = make_document_with_images(CAM_A1)
        self.assertIsInstance(chunk.tracks(), list)

    def test_matches_survive_a_grab_and_reload(self):
        # The empty views must still be empty after a save/load round-trip, so a
        # reader that fabricated records would be caught.
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded_chunk = reloaded.chunk(reloaded.active_chunk.id)
        self.assertEqual(loaded_chunk.match_pair_count, 0)
        self.assertEqual(loaded_chunk.track_count, 0)
        self.assertEqual(loaded_chunk.tracks(), [])
        self.assertEqual(loaded_chunk.matches(0, 1), [])


class TestMatchPhotosParity(unittest.TestCase):
    """MatchPhotos through the Python binder on the three-view scene."""

    def _matched_chunk(self, **kwargs):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(SCENE))
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000, **kwargs)
        return doc, chunk

    def test_three_pairs_and_tracks(self):
        _, chunk = self._matched_chunk()
        self.assertEqual(chunk.match_pair_count, 3)
        self.assertGreater(chunk.track_count, 0)

    def test_matches_argument_order_agrees(self):
        _, chunk = self._matched_chunk()
        for a in range(chunk.camera_count):
            for b in range(chunk.camera_count):
                # Both argument orders must agree, and the ascending pair must
                # be non-empty for the three real camera pairs.
                self.assertEqual(chunk.matches(a, b), chunk.matches(b, a))
        self.assertGreater(len(chunk.matches(1, 0)), 0)

    def test_drift_invariant_for_match_photos(self):
        # The keys reachable through the binder equal those recorded in meta,
        # before and after a save/load round-trip.
        expected = {"MatchPhotos/{}".format(name)
                    for name in alphashape.task_params("MatchPhotos")}
        doc, chunk = self._matched_chunk()
        recorded = {key for key in chunk.meta if key.startswith("MatchPhotos/")}
        self.assertEqual(recorded, expected)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded = reloaded.chunk(reloaded.active_chunk.id)
        recorded_after = {key for key in loaded.meta if key.startswith("MatchPhotos/")}
        self.assertEqual(recorded_after, expected)

    def test_reset_matches_is_deterministic(self):
        _, chunk = self._matched_chunk()
        first = (chunk.match_pair_count, chunk.track_count, chunk.matches(0, 1))

        doc2 = alphashape.Document()
        chunk2 = doc2.add_chunk("Chunk 1")
        doc2.active_chunk = chunk2
        doc2.run_task("AddPhotos", filenames=list(SCENE))
        doc2.run_task("MatchPhotos", keypoint_limit_per_mpx=10000, reset_matches=True)
        second = (chunk2.match_pair_count, chunk2.track_count, chunk2.matches(0, 1))
        self.assertEqual(first, second)


class TestSfMViews(unittest.TestCase):
    """Chunk.aligned_camera_count / tie_point_count / tie_points(), Camera.pose
    and Camera.center, on a freshly imported chunk.

    Until AlignCameras lands and populates points, an imported chunk has no
    aligned cameras and no tie points, so these tests pin the empty and zero
    results and the identity-pose centre of an unaligned camera.
    """

    def test_empty_sfm_counts_and_points(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2, CAM_B1)
        self.assertEqual(chunk.aligned_camera_count, 0)
        self.assertEqual(chunk.tie_point_count, 0)
        self.assertEqual(chunk.tie_points(), [])

    def test_enabled_is_exposed_and_unaligned_by_default(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2)
        for camera in chunk.cameras:
            # AddPhotos imports every camera unaligned.
            self.assertFalse(camera.enabled)

    def test_pose_and_center_of_an_unaligned_camera(self):
        doc, chunk = make_document_with_images(CAM_A1)
        camera = chunk.cameras[0]
        # The pose is the identity 4x4, so the centre C = -R^T t is (0, 0, 0).
        pose = camera.pose
        self.assertEqual(len(pose), 4)
        for r in range(4):
            self.assertEqual(len(pose[r]), 4)
            for c in range(4):
                self.assertEqual(pose[r][c], 1.0 if r == c else 0.0)
        center = camera.center
        self.assertEqual(len(center), 3)
        self.assertEqual(center, (0.0, 0.0, 0.0))

    def test_sfm_views_survive_a_grab_and_reload(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded = reloaded.chunk(reloaded.active_chunk.id)
        self.assertEqual(loaded.aligned_camera_count, 0)
        self.assertEqual(loaded.tie_point_count, 0)
        self.assertEqual(loaded.tie_points(), [])
        self.assertEqual(loaded.cameras[0].center, (0.0, 0.0, 0.0))


class TestTransformAndCrsViews(unittest.TestCase):
    """Chunk.transform and Chunk.crs_epsg on a scene with no GNSS references.

    The three-view scene carries no GPS, so georeferencing cannot run and the
    chunk must stay in its arbitrary frame: the transform is the identity 4x4
    and the EPSG code is 0.
    """

    def test_identity_transform_and_unset_crs_on_non_gps_scene(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(SCENE))
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")

        transform = chunk.transform
        self.assertEqual(len(transform), 4)
        for r in range(4):
            self.assertEqual(len(transform[r]), 4)
            for c in range(4):
                self.assertEqual(transform[r][c], 1.0 if r == c else 0.0)
        self.assertEqual(chunk.crs_epsg, 0)

    def test_transform_and_crs_survive_a_grab_and_reload(self):
        doc, chunk = make_document_with_images(CAM_A1, CAM_A2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded = reloaded.chunk(reloaded.active_chunk.id)
        self.assertEqual(loaded.crs_epsg, 0)
        self.assertEqual(loaded.transform[0], [1.0, 0.0, 0.0, 0.0])


class TestAlignCamerasParity(unittest.TestCase):
    """AlignCameras through the Python binder on the three-view scene."""

    def _aligned_chunk(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(SCENE))
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")
        return doc, chunk

    def test_alignment_produces_cameras_and_points(self):
        _, chunk = self._aligned_chunk()
        self.assertEqual(chunk.aligned_camera_count, 3)
        self.assertGreater(chunk.tie_point_count, 50)
        # A genuine reconstruction places the cameras apart, not all on top of
        # one another.
        centres = [camera.center for camera in chunk.cameras]
        self.assertGreater(len(centres), 1)
        self.assertNotEqual(centres[0], centres[1])

    def test_drift_invariant_for_align_cameras(self):
        # The keys reachable through the binder equal those recorded in meta,
        # before and after a save/load round-trip.
        expected = {"AlignCameras/{}".format(name)
                    for name in alphashape.task_params("AlignCameras")}
        doc, chunk = self._aligned_chunk()
        recorded = {key for key in chunk.meta if key.startswith("AlignCameras/")}
        self.assertEqual(recorded, expected)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded = reloaded.chunk(reloaded.active_chunk.id)
        recorded_after = {key for key in loaded.meta if key.startswith("AlignCameras/")}
        self.assertEqual(recorded_after, expected)


class TestAlignmentParamsDeclared(unittest.TestCase):
    """The alignment keywords reachable from Python by their public names."""

    EXPECTED = {
        "AlignCameras": ("cameras", "by_reference", "reset_alignment", "group_size",
                         "fix_pose_outliers", "disable_pose_outliers"),
        "OptimizeCameras": ("fit_rig", "fit_rolling_shutter", "frame_interval_s"),
        "MergeChunks": ("merge_tracks", "merge_tiepoint_tolerance", "optimize_after_merge"),
        "AlignChunks": ("method",),
    }

    def test_names_are_declared(self):
        for task, names in self.EXPECTED.items():
            declared = set(alphashape.task_params(task))
            for name in names:
                self.assertIn(name, declared)


class TestOptimizeCamerasParity(unittest.TestCase):
    """OptimizeCameras through the Python binder on the three-view scene."""

    def _optimized_chunk(self):
        doc = alphashape.Document()
        chunk = doc.add_chunk("Chunk 1")
        doc.active_chunk = chunk
        doc.run_task("AddPhotos", filenames=list(SCENE))
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")
        doc.run_task("OptimizeCameras")
        return doc, chunk

    def test_optimization_keeps_the_reconstruction(self):
        _, chunk = self._optimized_chunk()
        self.assertEqual(chunk.aligned_camera_count, 3)
        self.assertGreater(chunk.tie_point_count, 50)
        centres = [camera.center for camera in chunk.cameras]
        self.assertGreater(len(centres), 1)
        self.assertNotEqual(centres[0], centres[1])

    def test_drift_invariant_for_optimize_cameras(self):
        expected = {"OptimizeCameras/{}".format(name)
                    for name in alphashape.task_params("OptimizeCameras")}
        doc, chunk = self._optimized_chunk()
        recorded = {key for key in chunk.meta if key.startswith("OptimizeCameras/")}
        self.assertEqual(recorded, expected)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "project.psx")
            doc.save(path)
            reloaded = alphashape.load_project(path)
        loaded = reloaded.chunk(reloaded.active_chunk.id)
        recorded_after = {key for key in loaded.meta if key.startswith("OptimizeCameras/")}
        self.assertEqual(recorded_after, expected)


class TestRefineModelBinding(unittest.TestCase):
    """chunk.refineModel takes Metashape's `smoothness` for the task's `lambda`."""

    @classmethod
    def setUpClass(cls):
        doc, chunk = make_document_with_images(*SCENE)
        doc.run_task("MatchPhotos", keypoint_limit_per_mpx=10000)
        doc.run_task("AlignCameras")
        doc.run_task("BuildDepthMaps", filter_mode="mild")
        doc.run_task("BuildPointCloud")
        doc.run_task("BuildModel", volume_resolution=32, face_count="custom",
                     face_count_custom=2000)
        cls.doc, cls.chunk = doc, chunk

    def test_smoothness_keyword_sets_lambda(self):
        self.chunk.refineModel(quality="low", smoothness=0.25)
        self.assertAlmostEqual(float(self.chunk.meta["RefineModel/lambda"]), 0.25)

    def test_lambda_keyword_still_works(self):
        self.chunk.refineModel(quality="low", **{"lambda": 0.75})
        self.assertAlmostEqual(float(self.chunk.meta["RefineModel/lambda"]), 0.75)

    def test_both_keywords_rejected(self):
        with self.assertRaises(alphashape.ValueError):
            self.chunk.refineModel(quality="low", smoothness=0.5, **{"lambda": 0.5})


class TestLifetime(unittest.TestCase):
    """A Chunk handed to Python must outlive the Document it came from."""

    def test_chunk_survives_document_deletion(self):
        doc, chunk = make_document_with_images(FIXTURE_A)
        chunk.label = "kept"
        del doc
        gc.collect()
        # Would be a use-after-free if Chunk did not co-own its storage.
        self.assertEqual(chunk.label, "kept")
        self.assertEqual(chunk.frame_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
