#!/usr/bin/env bash
# Scale-validation driver: fetch the 524-photograph block and run one pipeline
# stage of it under a memory limit, measuring time, memory and scratch.
#
#   tools/scale_run.sh --fetch <dir> [--max-images N]
#   tools/scale_run.sh --stage <name> --project <file.psx> [--images <dir>]
#                      [--results <csv>] [--logs <dir>] [--max-images N]
#                      [--time-budget <seconds>] [--save-on-cancel]
#
# Stages, in pipeline order (each runs on the project the previous one saved):
#   align   create the project from the photographs, MatchPhotos, AlignCameras
#   depth   BuildDepthMaps
#   cloud   BuildPointCloud
#   mesh    BuildModel
#   dem     BuildDem
#   ortho   BuildOrthomosaic
#
# Parameters. Every task runs at its defaults except:
#   MatchPhotos     keypoint_limit_per_mpx = $SCALE_KEYPOINTS (default 250): the
#                   density the quality benchmark uses on a 16 GB runner; 18 MP
#                   frames at the task default of 1000 do not fit beside the
#                   12 GB limit when 524 of them are matched.
#   BuildDepthMaps  downscale = 4: the "medium" depth quality, which is what a
#                   user running a block of this size picks (and the task default).
#   BuildModel      out_of_core = on: the stage's budget is the out-of-core one.
# Extra settings for any task come from SCALE_SET_<Task> (space-separated
# key=value pairs), e.g. SCALE_SET_BuildDem="resolution=0.1".
#
# Environment:
#   ALPHASHAPE_CLI         the alphashape-cli binary (default build/src/apps/cli/alphashape-cli)
#   SCALE_MEMORY_LIMIT_MB  ALPHASHAPE_MEMORY_LIMIT_MB for the run (default 12288)
#   SCALE_KEYPOINTS        see above (default 250)
#   SCALE_SELECTION        how --max-images picks: nearest (GPS, default) or first
#                          (manifest/filename order, one flight line)
#
# A row is appended to the results CSV:
#   stage,seconds,peak_mb,project_bytes,scratch_bytes_after,scratch_files,
#   points,faces,dem_cells,cameras,exit_code
# Scratch is measured in the project's own scratch directory and in the
# temporary directory the run was given (TMPDIR is pointed beside the project).
# --time-budget and --save-on-cancel are passed to the CLI task: a task stopped
# by its budget saves its resumable state and exits 3. On that partial result
# the kept resume-* folder in the project scratch is expected and not counted
# as leftover scratch. The script exits with the stage's exit status.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cli=${ALPHASHAPE_CLI:-build/src/apps/cli/alphashape-cli}
memory_mb=${SCALE_MEMORY_LIMIT_MB:-12288}
keypoints=${SCALE_KEYPOINTS:-250}
time_budget=${SCALE_TIME_BUDGET:-}
save_on_cancel=${SCALE_SAVE_ON_CANCEL:-0}
selection=${SCALE_SELECTION:-nearest}

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//' >&2
    exit 64
}

# Total bytes and file count under the given directories (missing ones count as 0).
# With --ignore-resume, top-level resume-* folders (a resumable task's checkpoint
# tree, carried on to the next chained run) are skipped.
tree_stats() {
    python3 -I - "$@" <<'PY'
import os, sys
size = files = 0
ignore_resume = False
roots = []
for arg in sys.argv[1:]:
    if arg == "--ignore-resume":
        ignore_resume = True
    else:
        roots.append(arg)
for root in roots:
    for base, dirs, names in os.walk(root):
        if ignore_resume and base == root:
            dirs[:] = [d for d in dirs if not d.startswith("resume-")]
        for name in names:
            path = os.path.join(base, name)
            if not os.path.islink(path):
                size += os.path.getsize(path)
                files += 1
print(size, files)
PY
}

# Last capture of a regular expression (first group) in a log, or empty.
last_match() {
    local pattern=$1 file=$2
    sed -nE "s#.*${pattern}.*#\\1#p" "$file" | tail -n 1
}

# Run one task of the project with its settings; extra args are --set values.
run_task() {
    local project=$1 task=$2
    shift 2
    local args=(--project "$project" --task "$task")
    if [ -n "$time_budget" ]; then
        args+=(--time-budget "$time_budget")
    fi
    if [ "$save_on_cancel" -eq 1 ]; then
        args+=(--save-on-cancel)
    fi
    local setting
    for setting in "$@"; do
        args+=(--set "$setting")
    done
    local extra_var="SCALE_SET_${task}"
    # Intentional word splitting: the variable holds space-separated key=value pairs.
    # shellcheck disable=SC2086
    for setting in ${!extra_var:-}; do
        args+=(--set "$setting")
    done
    echo "== $task ${args[*]:4}" >&2
    "$cli" "${args[@]}"
}

# The commands of one stage. Runs inside measure_rss.sh, so one stage is one
# measurement however many tasks it holds.
stage_commands() {
    local stage=$1 project=$2 images=$3 max_images=$4
    case "$stage" in
        align)
            local photos=()
            while IFS= read -r photo; do
                photos+=("$photo")
            done < <(find "$images" -maxdepth 1 -type f -name '*.JPG' | LC_ALL=C sort)
            if [ "$max_images" -gt 0 ]; then
                photos=("${photos[@]:0:$max_images}")
            fi
            if [ "${#photos[@]}" -eq 0 ]; then
                echo "no photographs in $images" >&2
                return 1
            fi
            rm -rf "$project" "${project%.*}.files"
            echo "== new project from ${#photos[@]} photographs" >&2
            "$cli" --new "$project" --add-images "${photos[@]}"
            run_task "$project" MatchPhotos "keypoint_limit_per_mpx=$keypoints"
            run_task "$project" AlignCameras
            ;;
        depth) run_task "$project" BuildDepthMaps downscale=4 ;;
        cloud) run_task "$project" BuildPointCloud ;;
        mesh) run_task "$project" BuildModel out_of_core=on ;;
        dem) run_task "$project" BuildDem ;;
        ortho) run_task "$project" BuildOrthomosaic ;;
        *)
            echo "unknown stage: $stage" >&2
            return 64
            ;;
    esac
}

do_fetch() {
    local dir=$1 max_images=$2
    exec python3 -I "$here/scale/fetch_images.py" --out "$dir" --max-images "$max_images" \
        --selection "$selection"
}

do_stage() {
    local stage=$1 project=$2 images=$3 results=$4 logs=$5 max_images=$6
    [ -x "$cli" ] || { echo "alphashape-cli not found at $cli (set ALPHASHAPE_CLI)" >&2; exit 2; }
    mkdir -p "$logs" "$(dirname "$results")"
    mkdir -p "$(dirname "$project")"
    project=$(cd "$(dirname "$project")" && pwd)/$(basename "$project")
    local files_dir="${project%.*}.files"
    local tmp_dir
    tmp_dir="$(dirname "$project")/tmp"
    mkdir -p "$tmp_dir"
    export TMPDIR=$tmp_dir
    export ALPHASHAPE_MEMORY_LIMIT_MB=$memory_mb
    export SCALE_TIME_BUDGET=$time_budget
    export SCALE_SAVE_ON_CANCEL=$save_on_cancel

    local log="$logs/$stage.log"
    local started status
    started=$(date +%s)
    # The inner call re-enters this script so that the whole stage is one measurement.
    set +e
    "$here/measure_rss.sh" "$logs/$stage-rss.csv" -- \
        "${BASH_SOURCE[0]}" --inner "$stage" "$project" "$images" "$max_images" 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}
    set -e
    local seconds=$(( $(date +%s) - started ))

    local peak=0
    [ -f "$logs/$stage-rss.peak" ] && peak=$(cat "$logs/$stage-rss.peak")
    local project_bytes scratch_bytes scratch_files
    project_bytes=$(tree_stats "$files_dir" "$project" | cut -d' ' -f1)
    local scratch_args=("$files_dir/scratch" "$tmp_dir")
    if [ "$status" -eq 3 ] && [ "$save_on_cancel" -eq 1 ]; then
        scratch_args=(--ignore-resume "${scratch_args[@]}")
    fi
    read -r scratch_bytes scratch_files < <(tree_stats "${scratch_args[@]}")

    local points faces cells_w cells_h cells cameras
    points=$(last_match 'BuildPointCloud: ([0-9]+) points from' "$log")
    faces=$(last_match 'BuildModel: ([0-9]+) faces,' "$log")
    cells_w=$(last_match 'BuildDem: ([0-9]+)x[0-9]+ cells' "$log")
    cells_h=$(last_match 'BuildDem: [0-9]+x([0-9]+) cells' "$log")
    cells=""
    [ -n "$cells_w" ] && [ -n "$cells_h" ] && cells="${cells_w}x${cells_h}"
    cameras=$(last_match 'AlignCameras: registered ([0-9]+)/[0-9]+ cameras' "$log")

    if [ ! -f "$results" ]; then
        echo "stage,seconds,peak_mb,project_bytes,scratch_bytes_after,scratch_files,points,faces,dem_cells,cameras,exit_code" > "$results"
    fi
    echo "$stage,$seconds,$peak,$project_bytes,$scratch_bytes,$scratch_files,$points,$faces,$cells,$cameras,$status" >> "$results"
    echo "stage $stage: ${seconds}s, peak ${peak} MB, scratch ${scratch_bytes} bytes in ${scratch_files} files, exit $status" >&2
    exit "$status"
}

mode=""
dir="" stage="" project="" images="scale-data/images" results="scale-results/results.csv"
logs="scale-results/logs" max_images=0
if [ "${1:-}" = "--inner" ]; then
    shift
    stage_commands "$@"
    exit $?
fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        --fetch) mode=fetch; dir=${2:?}; shift 2 ;;
        --stage) mode=stage; stage=${2:?}; shift 2 ;;
        --project) project=${2:?}; shift 2 ;;
        --images) images=${2:?}; shift 2 ;;
        --results) results=${2:?}; shift 2 ;;
        --logs) logs=${2:?}; shift 2 ;;
        --max-images) max_images=${2:?}; shift 2 ;;
        --time-budget) time_budget=${2:?}; shift 2 ;;
        --save-on-cancel) save_on_cancel=1; shift 1 ;;
        -h | --help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done
case "$mode" in
    fetch) do_fetch "$dir" "$max_images" ;;
    stage)
        [ -n "$project" ] || usage
        do_stage "$stage" "$project" "$images" "$results" "$logs" "$max_images"
        ;;
    *) usage ;;
esac
