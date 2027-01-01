#!/usr/bin/env python3
"""Order-independent SHA-256 of a PLY file's vertices.

A fused point cloud can be written in a different order by two runs that produce the
same points. Hashing the sorted vertex records tells "same file bytes" (``file``) from
"same points, different order" (``points``). Binary little-endian and ASCII PLY files
are read; anything else is hashed as a whole file only.

    python3 tools/bench/ply_digest.py cloud.ply
"""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

_SIZES = {"char": 1, "int8": 1, "uchar": 1, "uint8": 1, "short": 2, "int16": 2,
          "ushort": 2, "uint16": 2, "int": 4, "int32": 4, "uint": 4, "uint32": 4,
          "float": 4, "float32": 4, "double": 8, "float64": 8}


def digests(path: Path) -> dict:
    data = path.read_bytes()
    out = {"file": hashlib.sha256(data).hexdigest(), "points": None, "vertices": None}
    end = data.find(b"end_header")
    if end < 0:
        return out
    newline = data.find(b"\n", end)
    header = data[:newline].decode("ascii", errors="replace").splitlines()
    body = data[newline + 1:]
    fmt = ""
    vertices = 0
    in_vertex = False
    record = 0
    for line in header:
        words = line.split()
        if words[:1] == ["format"]:
            fmt = words[1]
        elif words[:2] == ["element", "vertex"]:
            vertices = int(words[2])
            in_vertex = True
        elif words[:1] == ["element"]:
            if in_vertex:
                        in_vertex = False
        elif words[:1] == ["property"] and in_vertex:
            if words[1] == "list" or words[1] not in _SIZES:
                return out
            record += _SIZES[words[1]]
    out["vertices"] = vertices
    if fmt == "binary_little_endian" and record and len(body) >= vertices * record:
        records = [body[i * record:(i + 1) * record] for i in range(vertices)]
    elif fmt == "ascii":
        records = body.splitlines()[:vertices]
    else:
        return out
    records.sort()
    digest = hashlib.sha256()
    for item in records:
        digest.update(item)
    out["points"] = digest.hexdigest()
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.splitlines()[0], file=sys.stderr)
        return 2
    result = digests(Path(argv[1]))
    print(f"{result['points'] or 'n/a'}  points ({result['vertices']} vertices) {argv[1]}")
    print(f"{result['file']}  file {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
