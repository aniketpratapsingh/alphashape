#!/usr/bin/env python3
"""Build alphashape-sample-brighton-beach.zip from the pinned upstream tarball.

The zip is what "Try the sample project" (GUI) and `alphashape-cli --fetch-sample` download from
the newest release. It holds the 18 unmodified drone photographs of OpenDroneMap's
drone_dataset_brighton_beach (BSD 2-Clause), the upstream licence text, and a README.txt with the
credit and the next steps.

The tarball URL and SHA-256 are read from tools/bench/datasets.json ("odm-brighton-beach"), the
same pin the benchmark and the documentation showcase use, and the tarball is verified before
anything is built. The output is deterministic (sorted entries, fixed timestamps, photographs
stored as they are), so two builds of the same pin are byte-identical.

Layout inside the zip, below one top-level folder:
    alphashape-sample-brighton-beach/images/<photographs>
    alphashape-sample-brighton-beach/LICENSE.txt     the upstream licence
    alphashape-sample-brighton-beach/README.txt

Usage:
    make_brighton_zip.py --tarball brighton.tar.gz --out alphashape-sample-brighton-beach.zip
Standard library only.
"""

import argparse
import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

FOLDER = "alphashape-sample-brighton-beach"
DATASET_KEY = "odm-brighton-beach"
EXPECTED_PHOTOS = 18
PHOTO_SUFFIXES = (".jpg", ".jpeg")
# Fixed so the archive does not depend on the build time.
TIMESTAMP = (2020, 1, 1, 0, 0, 0)
LICENSE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING")

README = """\
alphashape sample project: Brighton Beach
=========================================

{count} real drone photographs (DJI, geotagged) of a beach, ready to try alphashape on.

Credit
------
The photographs are from the OpenDroneMap sample repository
    https://github.com/OpenDroneMap/drone_dataset_brighton_beach
(commit {commit}), published under the BSD 2-Clause licence. They are included here
unmodified. The licence text is in LICENSE.txt next to this file and must stay with them if you
copy or share the photographs.

What to do
----------
In the alphashape app, Help > "Try the sample project..." downloads, unpacks and opens this set
for you. If you unpacked this zip yourself:

  * App: File > Add Photos... and choose the files in images/, then Workflow > Match
    Photos and Workflow > Align Cameras.
  * Command line:
        alphashape-cli --new brighton.psx --add-images images/*
        alphashape-cli --project brighton.psx --task MatchPhotos
        alphashape-cli --project brighton.psx --task AlignCameras

The photographs are 4000 x 2250 pixels; aligning them takes a few minutes on a laptop.
Documentation: https://aniketpratapsingh.github.io/alphashape/
"""


class BuildError(Exception):
    pass


def load_pin(datasets_json: Path) -> dict:
    data = json.loads(datasets_json.read_text(encoding="utf-8"))
    try:
        return data["datasets"][DATASET_KEY]["images_archive"]
    except KeyError as error:
        raise BuildError(f"{datasets_json} has no datasets.{DATASET_KEY}.images_archive") from error


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_commit(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1]


def collect(tarball: Path):
    """(photos, licence) from the tarball: name -> bytes. Only plain files are read."""
    photos = {}
    licence = None
    with tarfile.open(tarball, "r:*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            # <repo-commit>/images/<file> and <repo-commit>/LICENSE: no deeper, no traversal.
            if ".." in parts or member.name.startswith("/"):
                continue
            if len(parts) == 3 and parts[1] == "images" and parts[2].lower().endswith(PHOTO_SUFFIXES):
                photos[parts[2]] = archive.extractfile(member).read()
            elif len(parts) == 2 and parts[1] in LICENSE_NAMES and licence is None:
                licence = archive.extractfile(member).read()
    return photos, licence


def build(tarball: Path, out: Path, pin: dict) -> int:
    actual = sha256_file(tarball)
    if actual != pin["sha256"]:
        raise BuildError(f"{tarball} has SHA-256 {actual}, the pin says {pin['sha256']}")
    photos, licence = collect(tarball)
    if len(photos) != EXPECTED_PHOTOS:
        raise BuildError(f"expected {EXPECTED_PHOTOS} photographs, found {len(photos)}")
    if licence is None:
        raise BuildError(
            "the upstream tarball has no top-level licence file "
            f"({', '.join(LICENSE_NAMES)}); the BSD 2-Clause terms require it to travel with the photographs"
        )

    readme = README.format(count=len(photos), commit=pinned_commit(pin["url"])).encode("utf-8")

    def write(archive, name, data, method):
        info = zipfile.ZipInfo(f"{FOLDER}/{name}", date_time=TIMESTAMP)
        info.compress_type = method
        info.external_attr = 0o644 << 16
        archive.writestr(info, data)

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as archive:
        # Photographs are already compressed JPEG: storing them keeps the build fast and exact.
        for name in sorted(photos):
            write(archive, f"images/{name}", photos[name], zipfile.ZIP_STORED)
        write(archive, "LICENSE.txt", licence, zipfile.ZIP_DEFLATED)
        write(archive, "README.txt", readme, zipfile.ZIP_DEFLATED)
    return len(photos)


def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tarball", type=Path, help="the pinned upstream tar.gz")
    parser.add_argument("--out", type=Path, help="zip file to write")
    parser.add_argument("--datasets", type=Path, default=here.parent / "bench" / "datasets.json")
    parser.add_argument("--print-pin", action="store_true", help="print '<url> <sha256>' and exit")
    args = parser.parse_args(argv)
    try:
        pin = load_pin(args.datasets)
        if args.print_pin:
            print(pin["url"], pin["sha256"])
            return 0
        if args.tarball is None or args.out is None:
            parser.error("--tarball and --out are required")
        count = build(args.tarball, args.out, pin)
    except BuildError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}: {count} photographs, {args.out.stat().st_size} bytes, "
          f"sha256 {sha256_file(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
