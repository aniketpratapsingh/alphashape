#!/usr/bin/env python3
"""Split the light ctest tests of the sanitizer workflow into duration-balanced shards.

Plan (inside a built tree; prints a ctest -R regex for one shard):
    plan_shards.py plan --ctest-list list.txt --lanes .github/ci/test-lanes.json \
        --timings .github/ci/sanitizer-timings.json --slow-regex "$SLOW_TESTS" --index 3 --total 8

Refresh the timings from the ctest logs of a green run (artifacts sanitizer-logs-*, or
`gh run view --job <id> --log` output):
    plan_shards.py refresh --out .github/ci/sanitizer-timings.json ctest-1.log ctest-2.log ...

Tests are assigned longest-first to the currently lightest shard; a test without a recorded
time weighs the mean of the recorded ones. Every test lands in exactly one shard (checked).
"""
import argparse
import json
import re
import sys

LIST_RE = re.compile(r"Test\s+#(\d+):\s+(\S+)")
RESULT_RE = re.compile(r"Test\s+#\d+:\s+(\S+) \.+.*?\s([\d.]+) sec")


def light_tests(list_file, lanes_file, slow_regex):
    with open(lanes_file) as f:
        heavy = {t for lane in json.load(f)["heavy"] for t in lane["tests"]}
    slow = re.compile(slow_regex) if slow_regex else None
    tests = []
    with open(list_file, errors="replace") as f:
        for line in f:
            m = LIST_RE.search(line)
            if m and m.group(2) not in heavy and not (slow and slow.search(m.group(2))):
                tests.append((int(m.group(1)), m.group(2)))
    return tests


def pack(tests, timings, total):
    known = [timings[n] for _, n in tests if n in timings]
    mean = sum(known) / len(known) if known else 1.0
    weighted = sorted(((timings.get(n, mean), n, i) for i, n in tests), key=lambda x: (-x[0], x[1]))
    shards = [[0.0, []] for _ in range(total)]
    for w, _, i in weighted:
        s = min(shards, key=lambda s: (s[0], len(s[1])))
        s[0] += w
        s[1].append(i)
    return shards


def plan(a):
    tests = light_tests(a.ctest_list, a.lanes, a.slow_regex)
    with open(a.timings) as f:
        timings = json.load(f)
    shards = pack(tests, timings, a.total)
    flat = sorted(i for _, ids in shards for i in ids)
    assert flat == sorted(i for i, _ in tests), "a test is missing from or repeated across the shards"
    for k, (w, ids) in enumerate(shards, 1):
        print(f"shard {k}/{a.total}: {len(ids)} tests, weight {w / 60:.1f} min", file=sys.stderr)
    names = {i: n for i, n in tests}
    mine = sorted(names[i] for i in shards[a.index - 1][1])
    print("^(" + "|".join(re.escape(n) for n in mine) + ")$")


def refresh(a):
    timings = {}
    for path in a.logs:
        with open(path, errors="replace") as f:
            for line in f:
                m = RESULT_RE.search(line)
                if m:
                    timings[m.group(1)] = round(float(m.group(2)), 1)
    with open(a.out, "w") as f:
        json.dump(dict(sorted(timings.items())), f, indent=0)
        f.write("\n")
    print(f"{len(timings)} timings written to {a.out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--ctest-list", required=True)
    pl.add_argument("--lanes", required=True)
    pl.add_argument("--timings", required=True)
    pl.add_argument("--slow-regex", default="")
    pl.add_argument("--index", type=int, required=True)
    pl.add_argument("--total", type=int, required=True)
    pl.set_defaults(fn=plan)
    rf = sub.add_parser("refresh")
    rf.add_argument("--out", required=True)
    rf.add_argument("logs", nargs="+")
    rf.set_defaults(fn=refresh)
    a = p.parse_args()
    a.fn(a)


main()
