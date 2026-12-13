#!/usr/bin/env bash
# Run a command and record the resident memory of its whole process tree.
#
#   tools/measure_rss.sh <csv> -- <command> [args...]
#
# Every 200 ms the resident set of the command and all its descendants is summed
# and a "t,rss_mb" row is appended to <csv> (t in seconds since the start). On
# Linux the command's own high-water mark (VmHWM from /proc/<pid>/status) is read
# on every sample too, so a spike shorter than the interval inside the main process
# is not missed; elsewhere (macOS) only the sampled tree sum is available.
#
# The peak, in MB, is printed to stdout as "peak_rss_mb <n>" after the command
# ends and is also written to <csv minus .csv>.peak. The exit status is the
# command's own.
set -u

if [ "$#" -lt 3 ] || [ "$2" != "--" ]; then
    echo "usage: $0 <csv> -- <command> [args...]" >&2
    exit 64
fi
csv=$1
shift 2
peak_file="${csv%.csv}.peak"
interval=0.2

# Resident KB of a process and its descendants. `ps -eo pid=,ppid=,rss=` is the
# same on Linux and macOS; awk walks the parent links from the root pid.
tree_rss_kb() {
    ps -eo pid=,ppid=,rss= 2>/dev/null | awk -v root="$1" '
        { rss[$1] = $3; parent[$1] = $2 }
        END {
            alive[root] = 1
            changed = 1
            while (changed) {
                changed = 0
                for (p in parent) {
                    if (!(p in alive) && (parent[p] in alive)) { alive[p] = 1; changed = 1 }
                }
            }
            total = 0
            for (p in alive) total += rss[p]
            print total + 0
        }'
}

hwm_kb() {
    if [ -r "/proc/$1/status" ]; then
        awk '/^VmHWM:/ { print $2; exit }' "/proc/$1/status" 2>/dev/null
    fi
}

mkdir -p "$(dirname "$csv")"
echo "t,rss_mb" > "$csv"

start=$(date +%s.%N 2>/dev/null || date +%s)
case "$start" in *N*) start=$(date +%s) ;; esac

"$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' INT TERM

peak_kb=0
while kill -0 "$pid" 2>/dev/null; do
    now=$(date +%s.%N 2>/dev/null || date +%s)
    case "$now" in *N*) now=$(date +%s) ;; esac
    rss=$(tree_rss_kb "$pid")
    rss=${rss:-0}
    hwm=$(hwm_kb "$pid")
    hwm=${hwm:-0}
    printf '%s,%s\n' "$(awk -v a="$now" -v b="$start" 'BEGIN { printf "%.1f", a - b }')" \
        "$(awk -v k="$rss" 'BEGIN { printf "%.1f", k / 1024 }')" >> "$csv"
    [ "$rss" -gt "$peak_kb" ] && peak_kb=$rss
    [ "$hwm" -gt "$peak_kb" ] && peak_kb=$hwm
    sleep "$interval"
done

wait "$pid"
status=$?
trap - INT TERM

peak_mb=$(awk -v k="$peak_kb" 'BEGIN { printf "%.1f", k / 1024 }')
echo "$peak_mb" > "$peak_file"
echo "peak_rss_mb $peak_mb"
exit "$status"
