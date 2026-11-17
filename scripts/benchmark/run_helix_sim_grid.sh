#!/usr/bin/env bash
# =============================================================================
# Run a grid of `helix_sim_benchmark run` episodes in parallel.
#
# Grid = scans x start indices x seeds x policies x semantic models. Every
# episode gets its own directory under the output root:
#
#   <root>/<scan>__<policy>__<model>__st<start>__s<seed>[__<label>]/
#       <scan>_<policy>_<model>_st<start>_s<seed>[_<label>].json   the result
#       ... .steps.jsonl, .cycles.jsonl                             the logs
#       episode.log                                                 stdout + stderr
#       exit_code                                                   of the binary
#
# An episode whose result JSON already exists is skipped, so an interrupted
# grid resumes where it stopped. Every expected episode is appended (once) to
# <root>/grid_manifest.tsv; helix_sim_summarize.py reads it and lists the
# episodes that have no result.
#
# Every episode runs with OMP_NUM_THREADS=1; parallelism comes from xargs -P.
#
# Usage:
#   run_helix_sim_grid.sh --root <dir> --scans "<scan> ..." --policies "<name> ..."
#       [--starts "0 1 2 3 4"] [--seeds "1 2"] [--semantics "oracle bank"]
#       [--protocol path|time] [--jobs <n>] [--label <text>] [--dry-run]
#       [-- <extra arguments of run>]
#
# Paths (argument, else environment variable):
#   --root          HELIX_SIM_RUNS_ROOT      output root
#   --binary        HELIX_SIM_BINARY         helix_sim_benchmark
#   --config        HELIX_SIM_CONFIG         config/helix_sim_scannet.yaml
#                   HELIX_SIM_CONFIG_TIME    config/helix_sim_scannet_time.yaml
#   --scannet-root  HELIX_SIM_SCANNET_ROOT   dataset root
#   --cache-root    HELIX_SIM_CACHE_ROOT     cache written by `prepare`
#   --bank-dir      HELIX_SIM_BANK_ROOT      <scan>.bank files (model "bank")
#
# --protocol picks the protocol file when --config is not given: path (the
# default) is HELIX_SIM_CONFIG, the first protocol with its path budget; time
# is HELIX_SIM_CONFIG_TIME, the mission-time protocol (120 s, the measured
# clock). --config <yaml> names a file directly and wins.
#
# --label names a variant of the grid (for example a drift level or one
# configuration of a method): it is part of the directory and file names
# (through `run --tag`) and of the result ("tag"), so two variants that differ
# only in the extra arguments do not collide and the summarizer groups them
# apart (four configurations of one method can share one root).
#
# Every call appends one record to <root>/grid_info.json (a JSON list): the
# git hash the results will carry (HELIX_SIM_GIT_HASH if set, else the git
# tree of the config), the SHA-256 of the binary and of the config, the
# protocol switches as the config file sets them (budget.max_steps,
# budget.path_length_m, budget.time_s, the clock motion.goal_overhead_s,
# speed_m_s, yaw_rate_rad_s and plan_time_s, episode.start_panorama_frames,
# episode.no_goal_stop, sim.free_space.carve_max_range,
# sim.free_space.carve_no_return; "" for a key the file does not set: the
# built-in value of the first protocol) and the extra arguments, which
# override them.
#
# Example:
#   run_helix_sim_grid.sh --root "$RUNS/random_m2" --scans "scene0019_00" \
#       --starts "0 1" --seeds "1 2" --policies "random" --semantics "bank" --jobs 4
#
# Exit code: 0 if every episode of the grid has a result, else 1.
# =============================================================================
set -u

ROOT="${HELIX_SIM_RUNS_ROOT:-}"
BINARY="${HELIX_SIM_BINARY:-}"
CONFIG=""
PROTOCOL="path"
SCANNET_ROOT="${HELIX_SIM_SCANNET_ROOT:-}"
CACHE_ROOT="${HELIX_SIM_CACHE_ROOT:-}"
BANK_DIR="${HELIX_SIM_BANK_ROOT:-}"
SCANS=""
STARTS="0 1 2 3 4"
SEEDS="1 2"
POLICIES=""
SEMANTICS="oracle"
JOBS=4
LABEL=""
DRY_RUN=0
EXTRA=()

usage() {
    sed -n '2,63p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOT="$2"; shift 2 ;;
        --binary) BINARY="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --protocol) PROTOCOL="$2"; shift 2 ;;
        --scannet-root) SCANNET_ROOT="$2"; shift 2 ;;
        --cache-root) CACHE_ROOT="$2"; shift 2 ;;
        --bank-dir) BANK_DIR="$2"; shift 2 ;;
        --scans) SCANS="$2"; shift 2 ;;
        --starts) STARTS="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --policies) POLICIES="$2"; shift 2 ;;
        --semantics) SEMANTICS="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --label) LABEL="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "error: unknown option $1" >&2; usage ;;
    esac
done

fail() { echo "error: $*" >&2; exit 2; }
case "$PROTOCOL" in
    path) CONFIG_VARIABLE="HELIX_SIM_CONFIG" ;;
    time) CONFIG_VARIABLE="HELIX_SIM_CONFIG_TIME" ;;
    *) fail "--protocol wants path or time" ;;
esac
if [ -z "$CONFIG" ]; then
    CONFIG="${!CONFIG_VARIABLE:-}"
fi
[ -n "$ROOT" ] || fail "--root (or HELIX_SIM_RUNS_ROOT) is required"
[ -n "$BINARY" ] || fail "--binary (or HELIX_SIM_BINARY) is required"
[ -n "$CONFIG" ] || fail "--config (or $CONFIG_VARIABLE, for --protocol $PROTOCOL) is required"
[ -n "$SCANNET_ROOT" ] || fail "--scannet-root (or HELIX_SIM_SCANNET_ROOT) is required"
[ -n "$CACHE_ROOT" ] || fail "--cache-root (or HELIX_SIM_CACHE_ROOT) is required"
[ -n "$SCANS" ] || fail "--scans is required"
[ -n "$POLICIES" ] || fail "--policies is required"
[ -x "$BINARY" ] || fail "$BINARY is not an executable"
[ -f "$CONFIG" ] || fail "$CONFIG does not exist"
# A frozen copy (helix_sim_freeze.sh: <dest>/bin, <dest>/lib, <dest>/FREEZE.txt)
# must load its own libraries; without its env.sh it would load the live ones.
FROZEN_DIR="$(cd "$(dirname "$BINARY")/.." && pwd)"
if [ -f "$FROZEN_DIR/FREEZE.txt" ] && [ -d "$FROZEN_DIR/lib" ]; then
    for frozen_lib in "$FROZEN_DIR"/lib/*.so*; do
        [ -e "$frozen_lib" ] || continue
        loaded="$(ldd "$BINARY" 2>/dev/null |
                  awk -v n="$(basename "$frozen_lib")" '$1 == n { print $3 }')"
        [ "$loaded" = "$frozen_lib" ] || fail "the frozen binary loads $(basename "$frozen_lib") \
from '${loaded:-nowhere}', not $frozen_lib: source $FROZEN_DIR/env.sh first"
    done
fi
case "$JOBS" in ''|*[!0-9]*|0) fail "--jobs wants a positive integer" ;; esac
case "$LABEL" in *[!A-Za-z0-9.-]*) fail "--label may hold letters, digits, '.' and '-' only" ;; esac
for model in $SEMANTICS; do
    if [ "$model" = "bank" ] && [ -z "$BANK_DIR" ]; then
        fail "the bank model needs --bank-dir (or HELIX_SIM_BANK_ROOT)"
    fi
done

mkdir -p "$ROOT" || fail "cannot create $ROOT"
MANIFEST="$ROOT/grid_manifest.tsv"
if [ ! -f "$MANIFEST" ]; then
    printf 'episode\tscan\tstart\tseed\tpolicy\tsemantic\tlabel\n' > "$MANIFEST"
fi

# ---- provenance of this call: <root>/grid_info.json ----
json_str() {  # a JSON string (backslash, quote and control characters escaped)
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\t'/\\t}"
    s="${s//$'\n'/\\n}"
    printf '"%s"' "$s"
}
sha256_of() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
yaml_value() {  # the value of a unique "key:" line of the config, comment cut
    awk -v k="$1:" '$1 == k { sub(/#.*/, ""); print $2; exit }' "$CONFIG"
}
grid_info_record() {
    local hash source dirty="false" config_dir
    if [ -n "${HELIX_SIM_GIT_HASH:-}" ]; then
        hash="$HELIX_SIM_GIT_HASH"
        source="environment"
        case "$hash" in *+dirty) hash="${hash%+dirty}"; dirty="true" ;; esac
    else
        config_dir="$(cd "$(dirname "$CONFIG")" && pwd)"
        hash="$(git -C "$config_dir" rev-parse HEAD 2>/dev/null)"
        if [ -n "$hash" ]; then
            source="git"
            [ -n "$(git -C "$config_dir" status --porcelain --untracked-files=no 2>/dev/null)" ] \
                && dirty="true"
        else
            hash="unknown"
            source="unknown"
        fi
    fi
    local extra_json="" a
    for a in "${EXTRA[@]+"${EXTRA[@]}"}"; do
        extra_json="${extra_json:+$extra_json, }$(json_str "$a")"
    done
    printf '{"written_utc": %s, "git_hash": %s, "git_dirty": %s, "git_hash_source": %s,\n' \
        "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")" "$(json_str "$hash")" "$dirty" \
        "$(json_str "$source")"
    printf '  "binary": %s, "binary_sha256": %s,\n' "$(json_str "$BINARY")" \
        "$(json_str "$(sha256_of "$BINARY")")"
    printf '  "config": %s, "config_sha256": %s,\n' "$(json_str "$CONFIG")" \
        "$(json_str "$(sha256_of "$CONFIG")")"
    printf '  "config_protocol": {"max_steps": %s, "path_length_m": %s, ' \
        "$(json_str "$(yaml_value max_steps)")" "$(json_str "$(yaml_value path_length_m)")"
    printf '"time_s": %s, "goal_overhead_s": %s, "speed_m_s": %s, ' \
        "$(json_str "$(yaml_value time_s)")" "$(json_str "$(yaml_value goal_overhead_s)")" \
        "$(json_str "$(yaml_value speed_m_s)")"
    printf '"yaw_rate_rad_s": %s, "plan_time_s": %s, ' \
        "$(json_str "$(yaml_value yaw_rate_rad_s)")" "$(json_str "$(yaml_value plan_time_s)")"
    printf '"start_panorama_frames": %s, "no_goal_stop": %s, "carve_max_range": %s, ' \
        "$(json_str "$(yaml_value start_panorama_frames)")" \
        "$(json_str "$(yaml_value no_goal_stop)")" "$(json_str "$(yaml_value carve_max_range)")"
    printf '"carve_no_return": %s},\n' "$(json_str "$(yaml_value carve_no_return)")"
    printf '  "extra_arguments": [%s], "label": %s,\n' "$extra_json" "$(json_str "$LABEL")"
    printf '  "scans": %s, "starts": %s, "seeds": %s, "policies": %s, "semantics": %s, ' \
        "$(json_str "$SCANS")" "$(json_str "$STARTS")" "$(json_str "$SEEDS")" \
        "$(json_str "$POLICIES")" "$(json_str "$SEMANTICS")"
    printf '"jobs": %s}' "$JOBS"
}
append_grid_info() {
    local info="$ROOT/grid_info.json" tmp
    tmp="$(mktemp "$ROOT/.grid_info.XXXXXX")" || return 1
    if [ -s "$info" ]; then
        # A JSON list: drop the closing bracket, append the record.
        sed '$d' "$info" > "$tmp"
        printf ',\n%s\n]\n' "$(grid_info_record)" >> "$tmp"
    else
        printf '[\n%s\n]\n' "$(grid_info_record)" > "$tmp"
    fi
    mv "$tmp" "$info"
}
if [ "$DRY_RUN" -eq 0 ]; then
    append_grid_info || fail "cannot write $ROOT/grid_info.json"
fi

# One finished episode = one result JSON in its directory.
has_result() {
    local f
    for f in "$1"/*.json; do
        [ -f "$f" ] && return 0
    done
    return 1
}
export -f has_result

# Extra arguments, shell-quoted so that the workers can rebuild them.
EXTRA_QUOTED=""
if [ ${#EXTRA[@]} -gt 0 ]; then
    EXTRA_QUOTED="$(printf '%q ' "${EXTRA[@]}")"
fi
export HELIX_GRID_ROOT="$ROOT" HELIX_GRID_BINARY="$BINARY" HELIX_GRID_CONFIG="$CONFIG"
export HELIX_GRID_SCANNET="$SCANNET_ROOT" HELIX_GRID_CACHE="$CACHE_ROOT"
export HELIX_GRID_BANK="$BANK_DIR" HELIX_GRID_LABEL="$LABEL" HELIX_GRID_EXTRA="$EXTRA_QUOTED"

# One episode. Arguments: name scan start seed policy semantic.
run_one() {
    local name="$1" scan="$2" start="$3" seed="$4" policy="$5" semantic="$6"
    local dir="$HELIX_GRID_ROOT/$name"
    mkdir -p "$dir" || return 1
    local -a cmd=("$HELIX_GRID_BINARY" run --scan "$scan" --start-index "$start" --seed "$seed"
                  --policy "$policy" --semantic "$semantic" --out "$dir"
                  --config "$HELIX_GRID_CONFIG" --scannet-root "$HELIX_GRID_SCANNET"
                  --cache-root "$HELIX_GRID_CACHE")
    if [ "$semantic" = "bank" ]; then
        cmd+=(--bank-dir "$HELIX_GRID_BANK")
    fi
    if [ -n "$HELIX_GRID_LABEL" ]; then
        cmd+=(--tag "$HELIX_GRID_LABEL")
    fi
    local -a extra=()
    eval "extra=($HELIX_GRID_EXTRA)"
    cmd+=("${extra[@]}")
    local t0 t1 code
    t0=$(date +%s.%N)
    {
        echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ) OMP_NUM_THREADS=1"
        printf '# command:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
    } > "$dir/episode.log"
    OMP_NUM_THREADS=1 "${cmd[@]}" >> "$dir/episode.log" 2>&1
    code=$?
    t1=$(date +%s.%N)
    echo "$code" > "$dir/exit_code"
    local seconds
    seconds=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", b - a }')
    echo "# exit $code after $seconds s" >> "$dir/episode.log"
    if has_result "$dir"; then
        echo "done   $name  ${seconds}s  exit $code"
    else
        echo "FAILED $name  ${seconds}s  exit $code  (see $dir/episode.log)"
    fi
    return 0
}
export -f run_one

# ---- the grid ----
TODO="$(mktemp)"
trap 'rm -f "$TODO"' EXIT
total=0
skipped=0
NAMES=()
for scan in $SCANS; do
    for policy in $POLICIES; do
        for semantic in $SEMANTICS; do
            for start in $STARTS; do
                for seed in $SEEDS; do
                    name="${scan}__${policy}__${semantic}__st${start}__s${seed}"
                    if [ -n "$LABEL" ]; then
                        name="${name}__${LABEL}"
                    fi
                    NAMES+=("$name")
                    total=$((total + 1))
                    if ! cut -f1 "$MANIFEST" | grep -qxF "$name"; then
                        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$scan" "$start" "$seed" \
                            "$policy" "$semantic" "$LABEL" >> "$MANIFEST"
                    fi
                    if has_result "$ROOT/$name"; then
                        skipped=$((skipped + 1))
                    else
                        printf '%s %s %s %s %s %s\n' "$name" "$scan" "$start" "$seed" \
                            "$policy" "$semantic" >> "$TODO"
                    fi
                done
            done
        done
    done
done

todo=$((total - skipped))
echo "grid: $total episodes, $skipped already finished, $todo to run, $JOBS jobs, root $ROOT"
if [ "$DRY_RUN" -eq 1 ]; then
    cat "$TODO"
    exit 0
fi

wall0=$(date +%s)
if [ "$todo" -gt 0 ]; then
    xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ < "$TODO"
fi
wall1=$(date +%s)

finished=0
failed=0
for name in "${NAMES[@]}"; do
    if has_result "$ROOT/$name"; then
        finished=$((finished + 1))
    else
        failed=$((failed + 1))
        echo "no result: $name"
    fi
done
echo "grid: finished $finished / $total (ran $todo, skipped $skipped), failed $failed," \
     "wall $((wall1 - wall0)) s"
[ "$failed" -eq 0 ]
