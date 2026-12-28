#!/usr/bin/env python3
"""Download the scale-run photographs and verify every file.

The photographs are the ``images/`` directory of the OpenDroneMap ``odm_data_zoo``
repository at one pinned commit (CC0-1.0). The commit's source tarball is streamed
and only the photographs are written, so no multi-gigabyte archive ever sits on the
runner's disk. Each file is checked against ``odm_zoo_images.txt`` (byte count and
git blob SHA-1, which GitHub publishes for every file of a commit) and a file that
is already present and verifies is not fetched again.

With ``--max-images N`` the N photographs nearest the first manifest photograph
by EXIF GPS position are selected by default (``--selection nearest``), so a small
run is a compact, overlapping patch of the block rather than a single flight line.
``--selection first`` selects the first N photographs in manifest (filename) order
instead, which is one flight line of the block; it skips the GPS scan.

    fetch_images.py --out DIR [--manifest FILE] [--max-images N]
                    [--selection nearest|first]
    fetch_images.py --verify DIR [--manifest FILE]

Exit status 0 only when every selected file is present and verified. Fetched
photographs get a fixed modification time, so a resumed task sees the same file
statistics in every job that downloads them again.
"""
import argparse
import hashlib
import os
import math
import struct
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "odm_zoo_images.txt"
REPOSITORY = "OpenDroneMap/odm_data_zoo"
# 2000-01-01T00:00:00Z: a fixed mtime keeps input hashes and depth-map
# fingerprints stable when the photographs are fetched again in another job.
FIXED_MTIME = 946684800


def read_manifest(path):
    """Return (commit, [(size, sha1, name)]) from the manifest file."""
    commit = None
    entries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                for word in line.split():
                    if len(word) == 40 and all(c in "0123456789abcdef" for c in word):
                        commit = word.rstrip(",.)")
                continue
            size, sha1, name = line.split(" ", 2)
            entries.append((int(size), sha1, name.split("/", 1)[1]))
    if commit is None:
        raise SystemExit(f"{path}: no commit id in the header comment")
    return commit, entries


def blob_sha1(path):
    """The git blob id of a file: SHA-1 over 'blob <size>\\0' followed by its bytes."""
    size = path.stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path, size, sha1):
    return path.is_file() and path.stat().st_size == size and blob_sha1(path) == sha1


def missing_or_bad(out, entries):
    return [e for e in entries if not verified(out / e[2], e[0], e[1])]


# The EXIF APP1 segment is near the start of a JPEG; this many bytes hold it.
EXIF_PREFIX_BYTES = 512 * 1024


def tiff_gps(tiff):
    """Return (longitude, latitude, altitude) from a TIFF/EXIF block, or None."""
    if len(tiff) < 8 or tiff[:2] not in (b"II", b"MM"):
        return None
    endian = "<" if tiff[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", tiff, 2)[0] != 42:
        return None

    def u16(off):
        return struct.unpack_from(endian + "H", tiff, off)[0]

    def u32(off):
        return struct.unpack_from(endian + "I", tiff, off)[0]

    def ifd(off):
        if off + 2 > len(tiff):
            return {}
        entries = {}
        count = u16(off)
        for k in range(count):
            e = off + 2 + 12 * k
            if e + 12 > len(tiff):
                break
            tag = u16(e)
            typ = u16(e + 2)
            n = u32(e + 4)
            size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}.get(typ, 1) * n
            voff = e + 8 if size <= 4 else u32(e + 8)
            entries[tag] = (typ, n, voff)
        return entries

    def rationals(entry):
        typ, n, voff = entry
        if typ not in (5, 10):
            return []
        values = []
        for i in range(n):
            o = voff + 8 * i
            if o + 8 > len(tiff):
                return []
            if typ == 5:
                num, den = struct.unpack_from(endian + "II", tiff, o)
            else:
                num, den = struct.unpack_from(endian + "ii", tiff, o)
            values.append(num / den if den else 0.0)
        return values

    def text(entry):
        typ, n, voff = entry
        if typ != 2:
            return ""
        return tiff[voff:voff + n].split(b"\0", 1)[0].decode("ascii", "replace")

    def integer(entry):
        typ, n, voff = entry
        if n < 1:
            return None
        if typ == 1:
            return tiff[voff]
        if typ == 3:
            return u16(voff)
        if typ == 4:
            return u32(voff)
        return None

    ifd0 = ifd(u32(4))
    if 0x8825 not in ifd0:
        return None
    gps_offset = integer(ifd0[0x8825])
    if gps_offset is None:
        return None
    gps = ifd(gps_offset)
    if not all(tag in gps for tag in (0x0001, 0x0002, 0x0003, 0x0004)):
        return None
    lat = rationals(gps[0x0002])
    lon = rationals(gps[0x0004])
    if len(lat) < 3 or len(lon) < 3:
        return None
    latitude = lat[0] + lat[1] / 60.0 + lat[2] / 3600.0
    longitude = lon[0] + lon[1] / 60.0 + lon[2] / 3600.0
    if text(gps[0x0001]).upper().startswith("S"):
        latitude = -latitude
    if text(gps[0x0003]).upper().startswith("W"):
        longitude = -longitude
    altitude = None
    if 0x0006 in gps:
        values = rationals(gps[0x0006])
        if values:
            altitude = values[0]
            if 0x0005 in gps and integer(gps[0x0005]) == 1:
                altitude = -altitude
    return longitude, latitude, altitude


def jpeg_gps(data):
    """Return (longitude, latitude, altitude) from the EXIF header of a JPEG."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        while i < len(data) and data[i] == 0xFF:
            i += 1
        if i >= len(data):
            return None
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xDA:
            return None
        if i + 2 > len(data):
            return None
        seglen = int.from_bytes(data[i:i + 2], "big")
        if seglen < 2:
            return None
        segment = data[i + 2:i + seglen]
        if marker == 0xE1 and segment[:6] == b"Exif\x00\x00":
            return tiff_gps(segment[6:])
        i += seglen
    return None


def scan_positions(commit, entries):
    """Stream the tarball once, reading the EXIF GPS header of every photograph."""
    url = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{commit}"
    request = urllib.request.Request(url, headers={"User-Agent": "scale-fetch"})
    wanted = {e[2] for e in entries}
    positions = {}
    with urllib.request.urlopen(request, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                parts = member.name.split("/", 2)
                if len(parts) != 3 or parts[1] != "images" or parts[2] not in wanted:
                    continue
                source = archive.extractfile(member)
                gps = jpeg_gps(source.read(EXIF_PREFIX_BYTES))
                if gps is not None:
                    positions[parts[2]] = gps
    return positions


def select_nearest(entries, positions, count):
    """Return the `count` entries nearest the first entry by GPS, in manifest order."""
    reference = positions.get(entries[0][2])
    if reference is None:
        reference = next((positions[e[2]] for e in entries if e[2] in positions), None)
    if reference is None:
        return entries[:count]
    lon0, lat0, _ = reference
    cos_lat = math.cos(math.radians(lat0))
    ranked = []
    for index, entry in enumerate(entries):
        position = positions.get(entry[2])
        if position is None:
            distance = float("inf")
        else:
            lon, lat, _ = position
            dx = math.radians(lon - lon0) * cos_lat * 111320.0
            dy = math.radians(lat - lat0) * 111320.0
            distance = math.hypot(dx, dy)
        ranked.append((distance, index))
    ranked.sort()
    chosen = sorted(ranked[:count], key=lambda item: item[1])
    return [entries[item[1]] for item in chosen]


def stream_missing(out, commit, wanted):
    """Stream the commit tarball once, writing the wanted photographs."""
    url = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{commit}"
    request = urllib.request.Request(url, headers={"User-Agent": "scale-fetch"})
    by_name = {e[2]: e for e in wanted}
    written = 0
    with urllib.request.urlopen(request, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                parts = member.name.split("/", 2)
                # <repo>-<commit>/images/<file>
                if len(parts) != 3 or parts[1] != "images" or parts[2] not in by_name:
                    continue
                destination = out / parts[2]
                partial = destination.with_suffix(destination.suffix + ".part")
                source = archive.extractfile(member)
                with open(partial, "wb") as sink:
                    while True:
                        chunk = source.read(1 << 20)
                        if not chunk:
                            break
                        sink.write(chunk)
                partial.replace(destination)
                written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="download into this directory")
    group.add_argument("--verify", type=Path, help="only verify this directory")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max-images", type=int, default=0,
                        help="use only the first N photographs (0 = all)")
    parser.add_argument("--selection", choices=("nearest", "first"), default="nearest",
                        help="how --max-images picks: nearest by GPS to the first "
                             "photograph, or first in manifest (filename) order")
    args = parser.parse_args()

    commit, entries = read_manifest(args.manifest)
    if args.max_images > 0:
        if args.selection == "first":
            entries = entries[:args.max_images]
            print(f"selected the first {len(entries)} photographs by filename")
        else:
            positions = None
            for attempt in range(1, 4):
                try:
                    positions = scan_positions(commit, entries)
                    break
                except (OSError, tarfile.TarError) as error:
                    print(f"GPS scan interrupted: {error}", file=sys.stderr)
                    time.sleep(10 * attempt)
            if positions is None:
                print("could not read the photographs' GPS positions", file=sys.stderr)
                return 1
            entries = select_nearest(entries, positions, args.max_images)
            print(f"selected {len(entries)} photographs nearest {entries[0][2]} by GPS "
                  f"({len(positions)} positions read)")
    out = args.out or args.verify

    if args.verify:
        bad = missing_or_bad(out, entries)
        for _, _, name in bad:
            print(f"bad or missing: {name}", file=sys.stderr)
        print(f"{len(entries) - len(bad)}/{len(entries)} photographs verified")
        return 1 if bad else 0

    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        pending = missing_or_bad(out, entries)
        if not pending:
            break
        print(f"attempt {attempt}: fetching {len(pending)} of {len(entries)} photographs")
        try:
            stream_missing(out, commit, pending)
        except (OSError, tarfile.TarError) as error:
            print(f"download interrupted: {error}", file=sys.stderr)
            time.sleep(10 * attempt)
    pending = missing_or_bad(out, entries)
    if pending:
        for _, _, name in pending[:10]:
            print(f"not verified: {name}", file=sys.stderr)
        print(f"{len(pending)} photographs could not be fetched and verified", file=sys.stderr)
        return 1
    total = sum(e[0] for e in entries)
    for _, _, name in entries:
        os.utime(out / name, (FIXED_MTIME, FIXED_MTIME))
    print(f"{len(entries)} photographs verified ({total / 1e9:.2f} GB) in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
