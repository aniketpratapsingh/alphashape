"""Run by the packaged GUI (`alphashape-gui -r smoke-script.py`) on a clean machine.

Proves the private Python runtime is the one in use and that the engine works in it. The
install smoke jobs set ALPHASHAPE_SMOKE_MARKER (a file this script writes on success) and
ALPHASHAPE_SMOKE_PREFIX (a path fragment sys.prefix must contain, so a runner's own Python
cannot satisfy the check).
"""
import json
import os
import sqlite3
import ssl
import sys

import alphashape  # the engine module is built into the GUI

marker = os.environ["ALPHASHAPE_SMOKE_MARKER"]
fragment = os.environ["ALPHASHAPE_SMOKE_PREFIX"].replace("\\", "/").lower()
prefix = sys.prefix.replace("\\", "/")

print("python", sys.version.replace("\n", " "))
print("prefix", prefix)
print("sqlite", sqlite3.sqlite_version, "ssl", ssl.OPENSSL_VERSION)

assert sys.version_info[:2] == (3, 12), sys.version
assert fragment in prefix.lower(), "sys.prefix %s is outside the install (%s)" % (prefix, fragment)
tasks = alphashape.list_tasks()
assert "AddPhotos" in tasks, tasks
connection = sqlite3.connect(":memory:")
assert connection.execute("select 1").fetchone() == (1,)

with open(marker, "w", encoding="utf-8") as handle:
    json.dump({"version": sys.version.split()[0], "prefix": prefix, "tasks": len(tasks)}, handle)
print("bundled python smoke ok:", len(tasks), "tasks")
