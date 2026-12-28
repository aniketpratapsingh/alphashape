#!/usr/bin/env python3
"""Judge a scale run: the per-stage memory budgets and the scratch rule.

    check_results.py RESULTS.csv [--budgets budgets.csv] [--compare OTHER.csv]
                     [--markdown OUT.md] [--stages ortho]

RESULTS.csv is what tools/scale_run.sh appends to, one row per stage. A stage
that runs as several chained links (the depth stage: one row per link) is judged
by its total: seconds are summed, peak memory is the largest link's, scratch is
the largest leftover of any link, and the product counts and exit code are the
last link's. The run fails (exit status 1) when a stage is missing, exited
non-zero, peaked above its budget, left anything in scratch, or when the largest
peak is above the "overall" budget. With --compare, the product counts (points,
faces, DEM cells, cameras) of the two runs must be equal stage by stage: the
check that a repeat run is deterministic.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["align", "depth", "cloud", "mesh", "dem", "ortho"]
COUNTS = ["points", "faces", "dem_cells", "cameras"]


def number(row, key):
    text = (row.get(key) or "").strip()
    return float(text) if text else 0.0


def read_rows(path):
    """Stage name -> row dict, aggregating chained links of one stage.

    A link that ends partial exits 3 and is followed by the next link; only the
    last link's exit code decides the stage, while wall seconds add up and the
    peak and scratch take the worst link.
    """
    rows = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            stage = row["stage"]
            if stage not in rows:
                merged = dict(row)
                merged["links"] = "1"
                rows[stage] = merged
                continue
            prev = rows[stage]
            merged = dict(row)
            merged["seconds"] = str(number(prev, "seconds") + number(row, "seconds"))
            merged["peak_mb"] = str(max(number(prev, "peak_mb"), number(row, "peak_mb")))
            merged["scratch_bytes_after"] = str(max(number(prev, "scratch_bytes_after"),
                                                    number(row, "scratch_bytes_after")))
            merged["scratch_files"] = str(max(number(prev, "scratch_files"),
                                              number(row, "scratch_files")))
            for key in COUNTS:
                if not (row.get(key) or "").strip():
                    merged[key] = prev.get(key, "")
            previous_code = int(number(prev, "exit_code"))
            if previous_code not in (0, 3):
                merged["exit_code"] = prev["exit_code"]  # keep an earlier failure visible
            merged["links"] = str(int(number(prev, "links")) + 1)
            rows[stage] = merged
    return rows


def read_budgets(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["stage"]: float(row["max_peak_mb"]) for row in csv.DictReader(handle)}


def judge(rows, budgets, stages=STAGES):
    """Return (table lines, problems)."""
    problems = []
    lines = [
        "| stage | seconds | peak MB | budget MB | scratch bytes | result |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    peaks = []
    for stage in stages:
        row = rows.get(stage)
        if row is None:
            problems.append(f"{stage}: no result (the stage did not run or did not finish)")
            lines.append(f"| {stage} | | | {budgets.get(stage, 0):.0f} | | missing |")
            continue
        peak = number(row, "peak_mb")
        peaks.append(peak)
        budget = budgets.get(stage)
        notes = []
        if int(number(row, "exit_code")) != 0:
            notes.append(f"exit code {int(number(row, 'exit_code'))}")
        if budget is not None and peak > budget:
            notes.append(f"peak {peak:.0f} MB over the {budget:.0f} MB budget")
        scratch = int(number(row, "scratch_bytes_after"))
        files = int(number(row, "scratch_files"))
        if scratch or files:
            notes.append(f"scratch not empty ({scratch} bytes in {files} files)")
        problems.extend(f"{stage}: {note}" for note in notes)
        lines.append(
            f"| {stage} | {number(row, 'seconds'):.0f} | {peak:.0f} | "
            f"{(budget if budget is not None else float('nan')):.0f} | {scratch} | "
            f"{'; '.join(notes) if notes else 'ok'} |"
        )
    overall = budgets.get("overall")
    if peaks and overall is not None and max(peaks) > overall:
        problems.append(f"overall: largest peak {max(peaks):.0f} MB over the {overall:.0f} MB budget")
    if peaks:
        lines.append(f"| overall | | {max(peaks):.0f} | "
                     f"{(overall if overall is not None else float('nan')):.0f} | | "
                     f"{'ok' if not (overall is not None and max(peaks) > overall) else 'over'} |")
    return lines, problems


def compare(rows, other, stages=STAGES):
    """Stage-by-stage differences of the product counts of two runs."""
    problems = []
    for stage in stages:
        a, b = rows.get(stage), other.get(stage)
        if a is None or b is None:
            continue
        for key in COUNTS:
            if (a.get(key) or "").strip() != (b.get(key) or "").strip():
                problems.append(f"{stage}: {key} differs between runs "
                                f"({a.get(key) or '-'} vs {b.get(key) or '-'})")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--budgets", type=Path, default=HERE / "budgets.csv")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--stages", help="comma-separated stages to judge (default: all of them); "
                        "for a run that started from an earlier run's project")
    args = parser.parse_args()

    stages = STAGES
    if args.stages:
        stages = [name.strip() for name in args.stages.split(",") if name.strip()]
        unknown = [name for name in stages if name not in STAGES]
        if unknown:
            parser.error(f"unknown stage(s): {', '.join(unknown)}")
    rows = read_rows(args.results)
    lines, problems = judge(rows, read_budgets(args.budgets), stages)
    if args.compare:
        problems.extend(compare(rows, read_rows(args.compare), stages))
    report = "\n".join(lines)
    if problems:
        report += "\n\nProblems:\n" + "\n".join(f"- {p}" for p in problems)
    print(report)
    if args.markdown:
        args.markdown.write_text(report + "\n", encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
