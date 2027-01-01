"""Smoke test run by cibuildwheel against each freshly repaired wheel.

Needs no dataset: it imports the module, checks the version against the wheel's own
metadata, builds an empty project in memory, lists the tasks, and resolves a coordinate
system (which opens PROJ's database, so a wheel that lost proj.db or a native library
fails here and not on a user's machine).
"""

import importlib.metadata
import sys

import alphashape

print("python", sys.version.split()[0])
print("alphashape", alphashape.__version__, "from", alphashape.__file__)

dist_version = importlib.metadata.version("alphashape-photogrammetry")
# A release-candidate tag stamps "0.9.0-rc.1" into the module while the wheel says 0.9.0.
assert alphashape.__version__.split("-")[0] == dist_version, (
    alphashape.__version__, dist_version)

doc = alphashape.Document()
chunk = doc.add_chunk("Smoke")
doc.active_chunk = chunk
assert chunk.camera_count == 0

tasks = alphashape.list_tasks()
assert "AddPhotos" in tasks and "AlignCameras" in tasks, tasks[:10]
print(len(tasks), "tasks")

crs = alphashape.CoordinateSystem("EPSG:32632")
assert "32632" in str(crs.epsg) or crs.epsg == 32632, crs.epsg
assert "UTM" in crs.name, crs.name
assert len(crs.wkt) > 100
print("crs:", crs.name)
print("ok")
