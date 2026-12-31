#!/usr/bin/env python3
"""Summarise and gate a run of a small quality fixture.

The fixture is a small public dataset (see ``"fixture": true`` in datasets.json)
that runs the default pipeline in a regular CI job. This script reads the metrics
JSON that run_bench.py wrote and the engine's log, and produces:

* the gate verdict: the cameras the default alignment registered must be at least
  the dataset's ``gate.min_cameras_registered``. Timing and reprojection RMS are
  reported and never fail the job;
* a per-stage wall-time and peak-memory table;
* a MatchPhotos breakdown into detection, description, pair selection, descriptor
  matching and geometric verification, from the engine's Debug-level timing lines
  (ALPHASHAPE_LOG_LEVEL=debug).

    fixture_report.py --dataset odm-brighton-beach \\
        --metrics build/bench/metrics-odm-brighton-beach.json \\
        --log build/bench/cli.log --out report.md --profile-json profile.json \\
        [--base-manifest main-datasets.json] [--threads 4]

``--base-manifest`` is the manifest as it stands on the default branch: the floor
may be raised but never lowered, so a floor below that file's is refused.

Exit status: 0 gate met; 1 gate missed, floor lowered, or the run unreadable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "datasets.json"

# The order the pipeline runs its stages in. The metrics file is written with sorted
# keys, so the order is restated here; a stage not listed follows, alphabetically.
STAGE_ORDER = (
    "AddPhotos", "MatchPhotos", "AlignCameras", "OptimizeCameras", "BuildDepthMaps",
    "BuildPointCloud", "BuildDem", "BuildOrthomosaic", "ExportDem", "ExportOrthomosaic",
    "ExportPointCloud",
)

_NUMBER = r"([0-9][0-9.]*(?:[eE][+-]?[0-9]+)?)"

STAGE_LINE = re.compile(r"MatchPhotos timing: stage (\w+) " + _NUMBER + r" ms")
DETECT_LINE = re.compile(
    r"MatchPhotos timing: detect over (\d+) frame\(s\), thread-ms summed: "
    r"decode " + _NUMBER + r", scale_space " + _NUMBER + r", extrema " + _NUMBER
    + r", selection " + _NUMBER + r", describe " + _NUMBER
)
MATCH_LINE = re.compile(
    r"MatchPhotos timing: match (\d+) pair\(s\) descriptor-matched, (\d+) reached "
    r"geometric verification, thread-ms summed: descriptor matching " + _NUMBER
    + r", geometric verification " + _NUMBER
)
PRESELECT_LINE = re.compile(
    r"MatchPhotos: preselection (\d+) candidate pair\(s\) before the generic prematch, "
    r"(\d+) to match"
)
KEYPOINTS_LINE = re.compile(
    r"MatchPhotos: \d+ camera\(s\), keypoints per image min (\d+), median (\d+), max (\d+)"
)
DEPTH_STAGE_LINE = re.compile(r"BuildDepthMaps timing: stage (\w+) " + _NUMBER + r" ms")
DEPTH_SEARCH_LINE = re.compile(
    r"BuildDepthMaps timing: cpu search wall: total " + _NUMBER + r" ms, setup " + _NUMBER
    + r" ms, init " + _NUMBER + r" ms, sweeps " + _NUMBER + r" ms, finalise " + _NUMBER
    + r" ms; candidates costed (\d+), equal to the incumbent (\d+), repeated (\d+), kernel (\w+)"
)
REGISTERED_LINE = re.compile(r"AlignCameras: registered (\d+)/(\d+) cameras, RMS " + _NUMBER + " px")


def parse_matching_log(text: str) -> dict:
    """The MatchPhotos timing and counts found in an engine log.

    Missing lines leave their keys out: a log from a build without the timers, or
    one run without ALPHASHAPE_LOG_LEVEL=debug, yields an empty ``stages_ms``
    rather than an error, and the report says the breakdown is unavailable.
    """
    out: dict = {"stages_ms": {}}
    for line in text.splitlines():
        match = STAGE_LINE.search(line)
        if match:
            out["stages_ms"][match.group(1)] = float(match.group(2))
            continue
        match = DETECT_LINE.search(line)
        if match:
            out["detect"] = {
                "frames": int(match.group(1)),
                "decode_ms": float(match.group(2)),
                "scale_space_ms": float(match.group(3)),
                "extrema_ms": float(match.group(4)),
                "selection_ms": float(match.group(5)),
                "describe_ms": float(match.group(6)),
            }
            continue
        match = MATCH_LINE.search(line)
        if match:
            out["match"] = {
                "pairs_matched": int(match.group(1)),
                "pairs_verified": int(match.group(2)),
                "descriptor_matching_ms": float(match.group(3)),
                "verification_ms": float(match.group(4)),
            }
            continue
        match = PRESELECT_LINE.search(line)
        if match:
            out["pairs_before_prematch"] = int(match.group(1))
            out["pairs_to_match"] = int(match.group(2))
            continue
        match = KEYPOINTS_LINE.search(line)
        if match:
            out["keypoints_per_image"] = {
                "min": int(match.group(1)),
                "median": int(match.group(2)),
                "max": int(match.group(3)),
            }
            continue
        match = REGISTERED_LINE.search(line)
        if match:
            out["registered"] = int(match.group(1))
            out["offered"] = int(match.group(2))
            out["rms_px"] = float(match.group(3))
    return out


def parse_depth_log(text: str) -> dict:
    """The BuildDepthMaps timing found in an engine log (empty when there is none).

    ``stages_ms`` holds the task's own stages (select, decode, search, filter, repair,
    commit, total); ``search`` the CPU search's phases and work counters.
    """
    out: dict = {"stages_ms": {}}
    for line in text.splitlines():
        match = DEPTH_STAGE_LINE.search(line)
        if match:
            out["stages_ms"][match.group(1)] = float(match.group(2))
            continue
        match = DEPTH_SEARCH_LINE.search(line)
        if match:
            out["search"] = {
                "total_ms": float(match.group(1)),
                "setup_ms": float(match.group(2)),
                "init_ms": float(match.group(3)),
                "sweeps_ms": float(match.group(4)),
                "finalise_ms": float(match.group(5)),
                "candidates_costed": int(match.group(6)),
                "skipped_incumbent": int(match.group(7)),
                "skipped_repeat": int(match.group(8)),
                "kernel": match.group(9),
            }
    return out


def render_depth(depth: dict, stage_wall_s: float | None) -> list[str]:
    """The BuildDepthMaps part of the report, as markdown lines."""
    lines = ["### BuildDepthMaps breakdown", ""]
    stages = depth.get("stages_ms") or {}
    if not stages:
        return lines + ["No timing lines in the log (needs ALPHASHAPE_LOG_LEVEL=debug).", ""]
    total = stages.get("total")
    lines += ["| Part | Wall (s) | Share of the task |", "|---|---:|---:|"]
    for key, label in (("select", "view selection"), ("decode", "image decode + luminance"),
                       ("search", "patch-match search"), ("filter", "cross-view filter"),
                       ("repair", "hole repair"), ("commit", "commit")):
        if key in stages:
            share = stages[key] / total * 100.0 if total else None
            lines.append(f"| {label} | {_fmt(stages[key] / 1000.0, 2)} | {_fmt(share)}% |")
    if total is not None:
        lines.append(f"| **task total** | **{_fmt(total / 1000.0, 2)}** | 100% |")
    if stage_wall_s is not None:
        lines.append(f"| stage wall incl. process start, project open and save | "
                     f"{_fmt(stage_wall_s, 2)} | n/a |")
    lines.append("")
    search = depth.get("search")
    if search:
        lines += ["| Patch-match phase | Wall (s) |", "|---|---:|"]
        for key, label in (("setup_ms", "setup (bearings, window values, neighbour packing)"),
                           ("init_ms", "texture gate and first hypotheses"),
                           ("sweeps_ms", "red-black sweeps"),
                           ("finalise_ms", "finalise")):
            lines.append(f"| {label} | {_fmt(search[key] / 1000.0, 2)} |")
        lines.append(f"| **search total** (includes pyramid build) | "
                     f"**{_fmt(search['total_ms'] / 1000.0, 2)}** |")
        lines += ["", f"Kernel `{search['kernel']}`; {search['candidates_costed']} candidate planes "
                  f"costed, {search['skipped_incumbent']} skipped as equal to the incumbent, "
                  f"{search['skipped_repeat']} skipped as already costed for the pixel.", ""]
    return lines


def breakdown(parsed: dict, threads: int) -> list[dict]:
    """MatchPhotos' time by part, in wall-clock seconds.

    Detection and matching are parallel, so their parts are measured as thread
    time summed over the workers. The stage's wall time is shared out in proportion
    to those sums, which is exact when the workers stay busy (the only case that
    matters for a speed-up) and says so in the ``basis`` column otherwise. Pair
    selection and the later stages run on one thread and are taken as measured.
    """
    stages = parsed.get("stages_ms") or {}
    rows: list[dict] = []

    def add(name: str, seconds: float, basis: str, thread_s: float | None = None) -> None:
        rows.append({"part": name, "wall_s": seconds, "basis": basis, "thread_s": thread_s})

    detect_wall = stages.get("detect")
    detect = parsed.get("detect")
    if detect_wall is not None and detect:
        total = sum(detect[k] for k in (
            "decode_ms", "scale_space_ms", "extrema_ms", "selection_ms", "describe_ms"))
        for key, label in (
            ("decode_ms", "image decode + luminance"),
            ("scale_space_ms", "detection: scale space"),
            ("extrema_ms", "detection: extrema"),
            ("selection_ms", "detection: selection and cap"),
            ("describe_ms", "description (MLDB)"),
        ):
            share = detect[key] / total if total else 0.0
            add(label, detect_wall / 1000.0 * share,
                f"{threads} threads, apportioned from thread time", detect[key] / 1000.0)
    elif detect_wall is not None:
        add("detect (not split)", detect_wall / 1000.0, "measured")

    if "preselect" in stages:
        add("pair selection", stages["preselect"] / 1000.0, "measured")

    match_wall = stages.get("match")
    match = parsed.get("match")
    if match_wall is not None and match:
        total = match["descriptor_matching_ms"] + match["verification_ms"]
        for key, label in (
            ("descriptor_matching_ms", "descriptor matching"),
            ("verification_ms", "geometric verification (RANSAC)"),
        ):
            share = match[key] / total if total else 0.0
            add(label, match_wall / 1000.0 * share,
                f"{threads} threads, apportioned from thread time", match[key] / 1000.0)
    elif match_wall is not None:
        add("match (not split)", match_wall / 1000.0, "measured")

    for key, label in (
        ("match_post", "after matching (re-verification, diagnostics)"),
        ("guided", "guided matching"),
        ("tracks", "track building"),
        ("verify3d", "3-D verification"),
        ("clusters", "cluster filter"),
        ("finalize", "finalize"),
        ("initialize", "initialize"),
    ):
        if key in stages and stages[key] >= 100.0:
            add(label, stages[key] / 1000.0, "measured")
    return rows


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def ordered_stages(stages: dict) -> list[tuple[str, float]]:
    """``stages`` as (name, seconds) in pipeline order."""
    rank = {name: index for index, name in enumerate(STAGE_ORDER)}
    return sorted(stages.items(), key=lambda item: (rank.get(item[0], len(rank)), item[0]))


def check_floor(dataset_name: str, manifest: dict, base_manifest: dict | None) -> list[str]:
    """Problems with the gate's floor: negative, or lower than the default branch's."""
    problems: list[str] = []
    gate = manifest["datasets"][dataset_name].get("gate") or {}
    floor = gate.get("min_cameras_registered")
    if not isinstance(floor, int) or floor < 0:
        problems.append(f"gate.min_cameras_registered must be a non-negative integer, got {floor!r}")
        return problems
    if base_manifest is not None:
        base = (base_manifest.get("datasets") or {}).get(dataset_name) or {}
        base_floor = (base.get("gate") or {}).get("min_cameras_registered")
        if isinstance(base_floor, int) and floor < base_floor:
            problems.append(
                f"gate.min_cameras_registered is {floor}, below the default branch's "
                f"{base_floor}; the floor may be raised, never lowered"
            )
    return problems


def evaluate(dataset_name: str, manifest: dict, metrics: dict, log_text: str,
             threads: int, base_manifest: dict | None = None) -> dict:
    """Everything the report prints, as data."""
    dataset = manifest["datasets"][dataset_name]
    floor = (dataset.get("gate") or {}).get("min_cameras_registered", 0)
    cameras = (metrics.get("reference_free") or {}).get("cameras") or {}
    registered = cameras.get("cameras_aligned")
    total = cameras.get("cameras_total")
    parsed = parse_matching_log(log_text)
    reproj = cameras.get("reprojection") or {}
    timing = metrics.get("timing") or {}

    problems = check_floor(dataset_name, manifest, base_manifest)
    if registered is None:
        problems.append("the metrics file has no cameras_aligned figure")
    elif registered < floor:
        problems.append(f"registered {registered}/{total} cameras, below the floor of {floor}")
    engine = cameras.get("engine_report") or {}
    if engine.get("registered") is not None and registered is not None \
            and engine["registered"] != registered:
        problems.append(
            f"the engine reports {engine['registered']} registered cameras but the saved "
            f"project has {registered} enabled"
        )

    return {
        "dataset": dataset_name,
        "registered": registered,
        "total": total,
        "floor": floor,
        "gate_ok": not problems,
        "problems": problems,
        "rms_px_engine": engine.get("rms_px"),
        "rms_px_project": reproj.get("rms_px"),
        "stages_s": timing.get("stages_s") or {},
        "stage_peak_rss_mb": timing.get("stage_peak_rss_mb") or {},
        "total_s": timing.get("total_s"),
        "peak_rss_mb": timing.get("peak_rss_mb"),
        "matching": parsed,
        "depth": parse_depth_log(log_text),
        "breakdown": breakdown(parsed, threads),
        "threads": threads,
    }


def render(result: dict) -> str:
    lines = [f"## Fixture `{result['dataset']}`", ""]
    verdict = "PASS" if result["gate_ok"] else "FAIL"
    lines.append(
        f"**Gate: {verdict}** — registered **{result['registered']}/{result['total']}** cameras "
        f"(floor {result['floor']}). Reprojection RMS: engine {_fmt(result['rms_px_engine'], 3)} px, "
        f"re-projected from the saved project {_fmt(result['rms_px_project'], 3)} px "
        "(reported, never gated)."
    )
    lines.append("")
    for problem in result["problems"]:
        lines.append(f"- :x: {problem}")
    if result["problems"]:
        lines.append("")
    lines += ["### Stages", "", "| Stage | Wall (s) | Peak RSS so far (MB) |", "|---|---:|---:|"]
    for stage, seconds in ordered_stages(result["stages_s"]):
        lines.append(f"| {stage} | {_fmt(seconds)} | {_fmt(result['stage_peak_rss_mb'].get(stage), 0)} |")
    lines.append(f"| **total** | **{_fmt(result['total_s'])}** | **{_fmt(result['peak_rss_mb'], 0)}** |")
    lines.append("")
    lines.append("Peak RSS is the largest resident set of any CLI process up to and including "
                 "that stage, so a stage that does not raise it peaked at or below the previous figure.")
    lines.append("")

    lines += render_depth(result["depth"], result["stages_s"].get("BuildDepthMaps"))
    matching = result["matching"]
    lines += ["### MatchPhotos breakdown", ""]
    if not result["breakdown"]:
        lines.append("No timing lines in the log (needs ALPHASHAPE_LOG_LEVEL=debug).")
        return "\n".join(lines) + "\n"
    match_total = result["stages_s"].get("MatchPhotos")
    lines += ["| Part | Wall (s) | Share of MatchPhotos | Thread time (s) | Basis |",
              "|---|---:|---:|---:|---|"]
    for row in result["breakdown"]:
        share = (row["wall_s"] / match_total * 100.0) if match_total else None
        lines.append(f"| {row['part']} | {_fmt(row['wall_s'], 2)} | "
                     f"{_fmt(share)}% | {_fmt(row['thread_s'], 2)} | {row['basis']} |")
    accounted = sum(r["wall_s"] for r in result["breakdown"])
    if match_total:
        lines.append(f"| process start, project open and save | {_fmt(match_total - accounted, 2)} | "
                     f"{_fmt((match_total - accounted) / match_total * 100.0)}% | n/a | remainder |")
        lines.append(f"| **MatchPhotos total** | **{_fmt(match_total, 2)}** | 100% | n/a | measured |")
    lines.append("")
    facts = []
    if "keypoints_per_image" in matching:
        k = matching["keypoints_per_image"]
        facts.append(f"keypoints per image min/median/max {k['min']}/{k['median']}/{k['max']}")
    if "pairs_before_prematch" in matching:
        facts.append(f"{matching['pairs_before_prematch']} candidate pairs, "
                     f"{matching['pairs_to_match']} matched")
    if "match" in matching:
        m = matching["match"]
        facts.append(f"{m['pairs_matched']} pairs descriptor-matched, "
                     f"{m['pairs_verified']} reached geometric verification")
    if facts:
        lines.append("; ".join(facts) + ".")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--metrics", required=True, help="metrics JSON written by run_bench.py")
    parser.add_argument("--log", required=True, help="the engine log (cli.log)")
    parser.add_argument("--out", help="write the markdown report here")
    parser.add_argument("--profile-json", help="write the parsed result here")
    parser.add_argument("--base-manifest", help="datasets.json of the default branch")
    parser.add_argument("--threads", type=int, default=4, help="worker threads of the run")
    args = parser.parse_args(argv)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.dataset not in manifest["datasets"]:
        print(f"unknown dataset {args.dataset!r}", file=sys.stderr)
        return 1
    base = None
    if args.base_manifest and Path(args.base_manifest).is_file():
        base = json.loads(Path(args.base_manifest).read_text(encoding="utf-8"))
    try:
        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"cannot read {args.metrics}: {error}", file=sys.stderr)
        return 1
    log_path = Path(args.log)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""

    result = evaluate(args.dataset, manifest, metrics, log_text, args.threads, base)
    report = render(result)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    if args.profile_json:
        Path(args.profile_json).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
    return 0 if result["gate_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
