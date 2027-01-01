#!/usr/bin/env python3
"""Rebuild the point cloud from a finished fixture project and compare the exports.

The fixture run builds depth maps, fuses a cloud and exports it once. This script
repeats the last steps on the same project and prints one row per repetition with
the file SHA-256 and the order-independent vertex hash (tools/bench/ply_digest.py):

* ``fuse``  - BuildPointCloud again on the stored depth maps, at several thread
  counts. A difference here is in the fusion or the export.
* ``depth`` - BuildDepthMaps, then BuildPointCloud, at the default thread count
  (and, with ``--depth-threads``, at other counts). A difference here that the
  ``fuse`` rows do not show is in the depth maps.

The exit status is 1 when any repetition differs from the reference export.

    ALPHASHAPE_CLI=... python3 tools/bench/determinism_check.py \
        --project build/bench/site.psx --reference build/bench/products/cloud.ply
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ply_digest import digests  # noqa: E402


def run(cli: str, project: Path, task: str, threads: int, log: Path, extra=()) -> float:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    command = [cli, "--project", str(project), "--task", task, *extra]
    started = time.monotonic()
    with open(log, "ab") as out:
        out.write(f"$ OMP_NUM_THREADS={threads} {' '.join(command)}\n".encode())
        result = subprocess.run(command, stdout=out, stderr=out, env=env)
    if result.returncode != 0:
        raise SystemExit(f"{task} failed with status {result.returncode}; see {log}")
    return time.monotonic() - started


def export(cli: str, project: Path, destination: Path, threads: int, log: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    run(cli, project, "ExportPointCloud", threads, log, ("--set", f"path={destination}"))
    return digests(destination)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="the first export")
    parser.add_argument("--work", type=Path, default=Path("build/bench/determinism"))
    parser.add_argument("--fuse-threads", default="1,2,4,4",
                        help="thread counts of the BuildPointCloud repetitions")
    parser.add_argument("--depth-threads", default="4,1",
                        help="thread counts of the BuildDepthMaps repetitions ('' = none)")
    parser.add_argument("--metrics", type=Path, default=None,
                        help="the run's metrics JSON; its parameter overrides are reused, so a "
                             "rebuilt stage runs with the settings the reference used")
    parser.add_argument("--out", type=Path, default=None, help="write the table here as well")
    args = parser.parse_args(argv)

    cli = os.environ.get("ALPHASHAPE_CLI")
    if not cli:
        raise SystemExit("ALPHASHAPE_CLI is not set")
    args.work.mkdir(parents=True, exist_ok=True)
    log = args.work / "determinism.log"
    log.write_bytes(b"")

    overrides = {}
    if args.metrics is not None:
        overrides = json.loads(args.metrics.read_text()).get("timing", {}).get("param_overrides") or {}

    def settings(task):
        return tuple(a for k, v in (overrides.get(task) or {}).items()
                     for a in ("--set", f"{k}={str(v).lower() if isinstance(v, bool) else v}"))

    reference = digests(args.reference)
    rows = [("reference", 0, reference)]
    for i, text in enumerate(t for t in args.fuse_threads.split(",") if t):
        threads = int(text)
        run(cli, args.project, "BuildPointCloud", threads, log, settings("BuildPointCloud"))
        rows.append(("fuse", threads, export(cli, args.project, args.work / f"fuse{i}.ply", threads, log)))
    for i, text in enumerate(t for t in args.depth_threads.split(",") if t):
        threads = int(text)
        run(cli, args.project, "BuildDepthMaps", threads, log, settings("BuildDepthMaps"))
        run(cli, args.project, "BuildPointCloud", threads, log, settings("BuildPointCloud"))
        rows.append(("depth", threads, export(cli, args.project, args.work / f"depth{i}.ply", threads, log)))

    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        from run_bench import pose_hash  # noqa: PLC0415
        poses = pose_hash(args.project)
    except Exception as error:  # noqa: BLE001 - the digest is evidence, not a requirement
        poses = f"unavailable ({type(error).__name__}: {error})"
    lines = ["### Point cloud determinism", "", f"CPU: {cpu}; camera pose hash: {poses}", "", "```",
             f"{'repeat':<10}{'threads':>8}  {'vertices':>9}  {'file sha256':<16}  {'points sha256':<16}  same"]
    differs = 0
    for kind, threads, d in rows:
        same_file = d["file"] == reference["file"]
        same_points = d["points"] == reference["points"]
        if kind != "reference" and not same_file:
            differs += 1
        verdict = "-" if kind == "reference" else (
            "identical" if same_file else ("same points, other order" if same_points else "DIFFERENT POINTS"))
        lines.append(f"{kind:<10}{threads:>8}  {d['vertices']!s:>9}  {d['file'][:16]:<16}  "
                     f"{(d['points'] or '-')[:16]:<16}  {verdict}")
    lines += ["```", "",
              "**Deterministic.**" if not differs else f"**NOT deterministic: {differs} repetition(s) differ.**"]
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
