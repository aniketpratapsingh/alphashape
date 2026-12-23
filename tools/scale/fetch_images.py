#!/usr/bin/env python3
"""Download the scale-run photographs and verify every file.

The photographs are the ``images/`` directory of the OpenDroneMap ``odm_data_zoo``
repository at one pinned commit (CC0-1.0). The commit's source tarball is streamed
and only the photographs are written, so no multi-gigabyte archive ever sits on the
runner's disk. Each file is checked against ``odm_zoo_images.txt`` (byte count and
git blob SHA-1, which GitHub publishes for every file of a commit) and a file that
is already present and verifies is not fetched again.

    fetch_images.py --out DIR [--manifest FILE] [--max-images N]
    fetch_images.py --verify DIR [--manifest FILE]

Exit status 0 only when every selected file is present and verified. Fetched
photographs get a fixed modification time, so a resumed task sees the same file
statistics in every job that downloads them again.
"""
import argparse
import hashlib
import os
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
                        help="use only the first N photographs by name (0 = all)")
    args = parser.parse_args()

    commit, entries = read_manifest(args.manifest)
    if args.max_images > 0:
        entries = entries[: args.max_images]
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
