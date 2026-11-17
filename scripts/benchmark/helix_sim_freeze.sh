#!/usr/bin/env bash
# =============================================================================
# Freeze the HELIX simulator for a long grid: copy everything a grid and its
# summary need into one directory, so that a rebuild or an edit of the source
# tree cannot change a grid that is running.
#
#   <dest>/bin/helix_sim_benchmark       the built binary
#   <dest>/lib/*.so                      the workspace libraries it links
#                                        (libhesfm_core.so)
#   <dest>/config/                       config/ of the repository (the two
#                                        protocol files helix_sim_scannet.yaml
#                                        and helix_sim_scannet_time.yaml, the
#                                        mapper and planner files, the starts)
#   <dest>/scripts/                      run_helix_sim_grid.sh,
#                                        helix_sim_summarize.py,
#                                        helix_sim_results.py, pool_folds.py and
#                                        every other module of scripts/benchmark
#                                        they import
#   <dest>/env.sh                        HELIX_SIM_* paths into <dest>, the data
#                                        roots, LD_LIBRARY_PATH=<dest>/lib and the
#                                        directories of the other non-system
#                                        libraries (ROS), OMP_NUM_THREADS=1 and
#                                        HELIX_SIM_GIT_HASH; it needs no sourced
#                                        workspace. HELIX_SIM_CONFIG is the
#                                        first protocol (path budget) and
#                                        HELIX_SIM_CONFIG_TIME the mission-time
#                                        protocol: the grid driver takes the
#                                        second one with --protocol time
#   <dest>/FREEZE.txt                    where it came from, the SHA-256 of
#                                        every file, the binary's mtime and the
#                                        newest source (a source newer than the
#                                        binary stops the freeze: rebuild first)
#
# run_helix_sim_grid.sh refuses a frozen binary that would not load the
# libraries of <dest>/lib (its env.sh not sourced).
#
# HELIX_SIM_GIT_HASH = HEAD of the repository, with "+dirty" appended when a
# tracked file is modified; files given with --ignore-dirty (default: the two
# files with unrelated uncommitted work, scripts/benchmark/scannet_precompute.py
# and scripts/benchmark/tests/test_scannet_precompute.py) do not count. The
# binary records it in every result (provenance.git_hash) instead of asking
# git, which a frozen copy outside the tree cannot.
#
# The data roots come from --scannet-root / --cache-root / --bank-dir, else
# from HELIX_SIM_SCANNET_ROOT / HELIX_SIM_CACHE_ROOT / HELIX_SIM_BANK_ROOT.
#
# Usage:
#   helix_sim_freeze.sh <dest_dir> [--binary <path>] [--scannet-root <dir>]
#       [--cache-root <dir>] [--bank-dir <dir>] [--ignore-dirty <path> ...] [--force]
#   source <dest_dir>/env.sh
#   "$HELIX_SIM_GRID" --root ... --scans ... --policies ...                  (first protocol)
#   "$HELIX_SIM_GRID" --protocol time --root ... --scans ... --policies ...  (time protocol)
#   ~/.venvs/edl-train/bin/python "$HELIX_SIM_SUMMARIZE" <root>
#
# Exit code: 0 on success, 2 on a usage error, 1 when a copy or a check fails.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
WS="$(cd "$REPO/../.." && pwd)"
BINARY="$WS/devel/lib/hesfm/helix_sim_benchmark"
SCANNET_ROOT="${HELIX_SIM_SCANNET_ROOT:-}"
CACHE_ROOT="${HELIX_SIM_CACHE_ROOT:-}"
BANK_DIR="${HELIX_SIM_BANK_ROOT:-}"
IGNORE_DIRTY=()
FORCE=0
DEST=""

usage() {
    sed -n '2,58p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --binary) BINARY="$2"; shift 2 ;;
        --scannet-root) SCANNET_ROOT="$2"; shift 2 ;;
        --cache-root) CACHE_ROOT="$2"; shift 2 ;;
        --bank-dir) BANK_DIR="$2"; shift 2 ;;
        --ignore-dirty) IGNORE_DIRTY+=("$2"); shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage ;;
        --*) echo "error: unknown option $1" >&2; usage ;;
        *) [ -z "$DEST" ] || { echo "error: one destination only" >&2; usage; }
           DEST="$1"; shift ;;
    esac
done
[ -n "$DEST" ] || { echo "error: the destination directory is required" >&2; usage; }
if [ ${#IGNORE_DIRTY[@]} -eq 0 ]; then
    IGNORE_DIRTY=(scripts/benchmark/scannet_precompute.py
                  scripts/benchmark/tests/test_scannet_precompute.py)
fi
die() { echo "error: $*" >&2; exit 1; }
[ -x "$BINARY" ] || die "$BINARY is not an executable (build it first)"
# The binary must be built from the sources as they are: no compiled source
# may be newer than it.
NEWER="$(find "$REPO/src" "$REPO/include" "$REPO/CMakeLists.txt" -type f -newer "$BINARY" \
         2>/dev/null | sed "s|^$REPO/||" | sort)"
[ -z "$NEWER" ] || die "sources newer than $BINARY (rebuild first): $(echo $NEWER)"
if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ] && [ "$FORCE" -ne 1 ]; then
    die "$DEST exists and is not empty (--force replaces it)"
fi
# Never inside the sources, never a home or the root directory.
DEST_ABS="$(mkdir -p "$DEST" && cd "$DEST" && pwd)"
case "$DEST_ABS/" in
    "$WS"/*|/|"$HOME"/) die "refusing to freeze into $DEST_ABS" ;;
esac

# ---- the git state of the sources ----
HASH="$(git -C "$REPO" rev-parse HEAD 2>/dev/null)" || die "$REPO is not a git tree"
DIRTY_FILES="$(git -C "$REPO" status --porcelain --untracked-files=no | cut -c4-)"
for path in "${IGNORE_DIRTY[@]}"; do
    DIRTY_FILES="$(printf '%s\n' "$DIRTY_FILES" | grep -v -x -F -- "$path" || true)"
done
DIRTY_FILES="$(printf '%s\n' "$DIRTY_FILES" | sed '/^$/d')"
GIT_HASH="$HASH"
[ -z "$DIRTY_FILES" ] || GIT_HASH="$HASH+dirty"

# ---- copy ----
DEST="$DEST_ABS"
if [ "$FORCE" -eq 1 ]; then
    rm -rf "${DEST:?}/bin" "${DEST:?}/lib" "${DEST:?}/scripts" "${DEST:?}/config" \
           "${DEST:?}/env.sh" "${DEST:?}/FREEZE.txt"
fi
mkdir -p "$DEST/bin" "$DEST/lib" "$DEST/scripts"
cp -p "$BINARY" "$DEST/bin/helix_sim_benchmark"
# Every shared library of the workspace the binary links (the rest is the
# system's and ROS's).
LIBS="$(ldd "$BINARY" | awk -v ws="$WS/" 'index($3, ws) == 1 { print $3 }')"
[ -n "$LIBS" ] || die "no workspace library found in ldd $BINARY"
for lib in $LIBS; do
    cp -p "$lib" "$DEST/lib/"
done
# The other libraries outside the system directories (ROS) stay where they
# are; their directories go into env.sh after <dest>/lib, so the frozen copy
# runs without a sourced workspace.
OTHER_DIRS="$(ldd "$BINARY" | awk -v ws="$WS/" '$2 == "=>" && substr($3, 1, 1) == "/" &&
                                                 index($3, ws) != 1 { print $3 }' |
              xargs -r -n1 dirname | sort -u |
              grep -v -x -E '/(usr/)?lib(64)?(/x86_64-linux-gnu)?' || true)"
LIB_PATH="$DEST/lib"
for d in $OTHER_DIRS; do
    LIB_PATH="$LIB_PATH:$d"
done
cp -rp "$REPO/config" "$DEST/config"
# Both protocol files travel with the copy.
for protocol in helix_sim_scannet.yaml helix_sim_scannet_time.yaml; do
    [ -f "$DEST/config/$protocol" ] || die "config/$protocol is missing in $REPO"
done
SCRIPTS=(run_helix_sim_grid.sh helix_sim_summarize.py helix_sim_results.py pool_folds.py)
for s in "${SCRIPTS[@]}"; do
    cp -p "$HERE/$s" "$DEST/scripts/$s"
done
# Local modules the Python scripts import, transitively.
changed=1
while [ "$changed" -eq 1 ]; do
    changed=0
    for py in "$DEST"/scripts/*.py; do
        for mod in $(sed -n -E 's/^(from|import)[[:space:]]+([A-Za-z_][A-Za-z0-9_]*).*/\2/p' "$py"); do
            if [ -f "$HERE/$mod.py" ] && [ ! -f "$DEST/scripts/$mod.py" ]; then
                cp -p "$HERE/$mod.py" "$DEST/scripts/$mod.py"
                changed=1
            fi
        done
    done
done

# ---- env.sh ----
{
    echo "# Frozen HELIX simulator: source this file before a grid (helix_sim_freeze.sh)."
    echo "export HELIX_SIM_BINARY=$DEST/bin/helix_sim_benchmark"
    echo "export HELIX_SIM_CONFIG=$DEST/config/helix_sim_scannet.yaml"
    echo "export HELIX_SIM_CONFIG_TIME=$DEST/config/helix_sim_scannet_time.yaml"
    [ -z "$SCANNET_ROOT" ] || echo "export HELIX_SIM_SCANNET_ROOT=$SCANNET_ROOT"
    [ -z "$CACHE_ROOT" ] || echo "export HELIX_SIM_CACHE_ROOT=$CACHE_ROOT"
    [ -z "$BANK_DIR" ] || echo "export HELIX_SIM_BANK_ROOT=$BANK_DIR"
    echo "export LD_LIBRARY_PATH=$LIB_PATH\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
    echo "export OMP_NUM_THREADS=1"
    echo "export HELIX_SIM_GIT_HASH=$GIT_HASH"
    echo "export HELIX_SIM_GRID=$DEST/scripts/run_helix_sim_grid.sh"
    echo "export HELIX_SIM_SUMMARIZE=$DEST/scripts/helix_sim_summarize.py"
    echo "export HELIX_SIM_RESULTS=$DEST/scripts/helix_sim_results.py"
} > "$DEST/env.sh"

# ---- checks, in a clean environment (no sourced workspace): every library
# is found, and the frozen ones are the ones the frozen binary loads ----
CLEAN_LDD="$(env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$LIB_PATH" ldd "$DEST/bin/helix_sim_benchmark")"
if printf '%s\n' "$CLEAN_LDD" | grep -q "not found"; then
    die "the frozen binary misses libraries: $(printf '%s\n' "$CLEAN_LDD" | grep "not found" | tr '\n' ' ')"
fi
for lib in $LIBS; do
    name="$(basename "$lib")"
    got="$(printf '%s\n' "$CLEAN_LDD" | awk -v n="$name" '$1 == n { print $3 }')"
    [ "$got" = "$DEST/lib/$name" ] || die "the frozen binary loads $name from '$got'"
done

# ---- FREEZE.txt ----
{
    echo "frozen_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git_hash $GIT_HASH"
    echo "repository $REPO"
    echo "binary_source $BINARY"
    echo "binary_mtime $(date -u -r "$BINARY" +%Y-%m-%dT%H:%M:%SZ)"
    echo "newest_source $(find "$REPO/src" "$REPO/include" "$REPO/CMakeLists.txt" -type f \
        -printf '%T@ %p\n' | sort -n | tail -1 | sed "s|$REPO/||" |
        awk '{ cmd = "date -u -d @" $1 " +%Y-%m-%dT%H:%M:%SZ"; cmd | getline t; close(cmd);
               print t, $2 }') (not newer than the binary)"
    if [ -n "$DIRTY_FILES" ]; then
        echo "modified tracked files:"
        printf '  %s\n' $DIRTY_FILES
    fi
    echo "ignored for +dirty: ${IGNORE_DIRTY[*]}"
    echo "sha256:"
    (cd "$DEST" && find . -type f ! -name FREEZE.txt ! -path './config/*' -print0 | sort -z |
         xargs -0 sha256sum | sed 's/^/  /')
    echo "config sha256 (all files): $(cd "$DEST/config" && find . -type f -print0 | sort -z |
         xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
} > "$DEST/FREEZE.txt"

echo "frozen $GIT_HASH into $DEST"
echo "  source $DEST/env.sh"
