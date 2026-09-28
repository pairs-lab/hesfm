#!/usr/bin/env bash
# =============================================================================
# End-to-end RELLIS-3D mapping benchmark:
#   precompute frames (if missing) -> hesfm_benchmark -> summarize_benchmark.py
#
# Usage:
#   scripts/benchmark/run_rellis_benchmark.sh [options]
#     --seq 00004            RELLIS sequence (default 00004)
#     --lidar vel|os1        LiDAR for the precompute step (default: benchmark.lidar
#                            of config/benchmark_rellis.yaml)
#     --checkpoint PATH      EDL checkpoint (default: benchmark.checkpoint of the
#                            config, per sequence via benchmark.checkpoint_of_sequence)
#     --gt-source NAME       lidar_label | image_projection (default: benchmark.gt_source)
#     --seed N               deterministic clustering (PrimitiveConfig::random_seed)
#     --preset NAME          FULL | AVERAGING | NO_SPLIT | NO_FA | ALL (default FULL)
#     --bin-size N           frames per map (default 30)
#     --max-frames N         truncate the playback
#     --frames-dir DIR       where the .hbf frames live / are written
#     --out-dir DIR          where result JSONs go (default $BENCH_ROOT/results)
#     --tag NAME             run-name prefix in the summary (default <seq>_<lidar>)
#     --ignore-unobserved    primary metrics over observed points only
#     --set k=v              extra hesfm_benchmark override (repeatable)
#     --bench-arg ARG        extra hesfm_benchmark flag passed verbatim (repeatable),
#                            e.g. --bench-arg --accumulate, --bench-arg --query-voxel --bench-arg 0.05
#     --summary-out DIR      where the CSV/LaTeX go (default paper/results)
#     --no-summary           skip the summarizer
#
# Environment: BENCH_ROOT (default $HOME/hesfm_benchmark), RELLIS_ROOT
# (default $HOME/hesfm_dataset/Rellis-3D), PY (python interpreter, default
# $HOME/.venvs/edl-train/bin/python if present), HESFM_WS (catkin workspace,
# default two levels above the package), PRECOMPUTE_EXTRA (extra args passed
# verbatim to rellis_precompute.py).
# =============================================================================
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HESFM_WS="${HESFM_WS:-$(cd "$PKG_DIR/../.." && pwd)}"
BENCH_ROOT="${BENCH_ROOT:-$HOME/hesfm_benchmark}"
RELLIS_ROOT="${RELLIS_ROOT:-$HOME/hesfm_dataset/Rellis-3D}"
if [[ -z "${PY:-}" ]]; then
  if [[ -x "$HOME/.venvs/edl-train/bin/python" ]]; then PY="$HOME/.venvs/edl-train/bin/python"; else PY="python3"; fi
fi

# ---- config first: it supplies the protocol defaults ------------------------
# The config is passed to hesfm_benchmark as THE protocol, so the LiDAR,
# checkpoint and GT the frames are built with have to come from the same file;
# hard-coded defaults here used to contradict it silently (a run labelled with
# benchmark_rellis.yaml built from a different model and sensor).
CONFIG="$PKG_DIR/config/benchmark_rellis.yaml"; USE_FALLBACK_CONFIG=0
[[ -f "$CONFIG" ]] || USE_FALLBACK_CONFIG=1

cfg_get() {   # cfg_get <key> [sequence] -> value of benchmark.<key>, "" if absent
  [[ "$USE_FALLBACK_CONFIG" == 1 ]] && { echo ""; return 0; }
  "$PY" - "$CONFIG" "$1" "${2:-}" <<'PYCFG'
import sys
try:
    import yaml
except ImportError:
    sys.exit(0)
cfg, key, seq = sys.argv[1], sys.argv[2], sys.argv[3]
with open(cfg) as fh:
    b = (yaml.safe_load(fh) or {}).get("benchmark") or {}
per = b.get(key + "_of_sequence") or {}
v = per.get(seq, b.get(key)) if seq else b.get(key)
if v is None:
    sys.exit(0)
print(v if not isinstance(v, bool) else str(v).lower())
PYCFG
}

SEQ="00004"; PRESET="FULL"; BIN_SIZE=30; MAX_FRAMES=""
LIDAR=""; CKPT=""; GT_SOURCE=""; SEED=""
FRAMES_DIR=""; OUT_DIR=""; TAG=""; IGNORE_UNOBS=0; SUMMARY_OUT=""; DO_SUMMARY=1
EXTRA_SETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seq) SEQ="$2"; shift 2;;
    --lidar) LIDAR="$2"; shift 2;;
    --checkpoint) CKPT="$2"; shift 2;;
    --gt-source) GT_SOURCE="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --preset) PRESET="$2"; shift 2;;
    --bin-size) BIN_SIZE="$2"; shift 2;;
    --max-frames) MAX_FRAMES="$2"; shift 2;;
    --frames-dir) FRAMES_DIR="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --tag) TAG="$2"; shift 2;;
    --ignore-unobserved) IGNORE_UNOBS=1; shift;;
    --set) EXTRA_SETS+=("--set" "$2"); shift 2;;
    --bench-arg) EXTRA_SETS+=("$2"); shift 2;;
    --summary-out) SUMMARY_OUT="$2"; shift 2;;
    --no-summary) DO_SUMMARY=0; shift;;
    -h|--help) sed -n '2,30p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

case "$PRESET" in
  FULL|AVERAGING|NO_SPLIT|NO_FA|ALL) ;;
  *) echo "unknown preset: $PRESET (expected FULL|AVERAGING|NO_SPLIT|NO_FA|ALL)" >&2; exit 2;;
esac

# Defaults from the config (an explicit flag wins but is reported, so a run can
# never quietly disagree with the preset it cites).
CFG_LIDAR="$(cfg_get lidar)"; CFG_CKPT="$(cfg_get checkpoint "$SEQ")"; CFG_GT="$(cfg_get gt_source)"
CFG_SCALE="$(cfg_get inference_scale)"; CFG_FRAMES="$(cfg_get frame_source)"
CFG_FP16="$(cfg_get inference_fp16)"
if [[ -z "$LIDAR" ]]; then LIDAR="${CFG_LIDAR:-os1}"
elif [[ -n "$CFG_LIDAR" && "$LIDAR" != "$CFG_LIDAR" ]]; then
  echo "[run_rellis_benchmark] NOTE: --lidar $LIDAR overrides benchmark.lidar=$CFG_LIDAR" >&2
fi
if [[ -z "$GT_SOURCE" ]]; then GT_SOURCE="${CFG_GT:-lidar_label}"
elif [[ -n "$CFG_GT" && "$GT_SOURCE" != "$CFG_GT" ]]; then
  echo "[run_rellis_benchmark] NOTE: --gt-source $GT_SOURCE overrides benchmark.gt_source=$CFG_GT" \
       "-- hesfm_benchmark will refuse to score these frames against this config" >&2
fi
if [[ -z "$CKPT" ]]; then
  CKPT="${CFG_CKPT:-checkpoints/segformer_b2_rellis7/last.pth}"
  [[ "$CKPT" = /* ]] || CKPT="$PKG_DIR/$CKPT"
elif [[ -n "$CFG_CKPT" && "$(basename "$(dirname "$CKPT")")/$(basename "$CKPT")" != \
        "$(basename "$(dirname "$CFG_CKPT")")/$(basename "$CFG_CKPT")" ]]; then
  echo "[run_rellis_benchmark] NOTE: --checkpoint overrides benchmark.checkpoint=$CFG_CKPT" >&2
fi
if [[ ! -f "$CKPT" ]]; then
  echo "checkpoint not found: $CKPT" >&2; exit 2
fi
case "$(basename "$CKPT")" in
  best.pth) echo "[run_rellis_benchmark] WARNING: best.pth is selected on the validation split, "\
                 "which for these folds IS the held-out sequence; use last.pth for table numbers." >&2;;
esac

CKPT_NAME="$(basename "$(dirname "$CKPT")")"
CKPT_STEM="$(basename "$CKPT" .pth)"
[[ -n "$FRAMES_DIR" ]] || FRAMES_DIR="$BENCH_ROOT/frames/rellis_${SEQ}_${LIDAR}_${CKPT_NAME}_${CKPT_STEM}_${GT_SOURCE}"
[[ -n "$OUT_DIR" ]] || OUT_DIR="$BENCH_ROOT/results"
[[ -n "$TAG" ]] || TAG="${SEQ}_${LIDAR}"
mkdir -p "$OUT_DIR"

# ROS + workspace (needed for the C++ tool's shared libs and for cv_bridge in precompute).
if [[ -f /opt/ros/noetic/setup.bash ]]; then
  # shellcheck disable=SC1091
  set +u; source /opt/ros/noetic/setup.bash; set -u
fi
if [[ -f "$HESFM_WS/devel/setup.bash" ]]; then
  # shellcheck disable=SC1091
  set +u; source "$HESFM_WS/devel/setup.bash"; set -u
fi

BENCH_BIN="$HESFM_WS/devel/lib/hesfm/hesfm_benchmark"
if [[ ! -x "$BENCH_BIN" ]]; then
  BENCH_BIN="$(command -v hesfm_benchmark || true)"
fi
if [[ -z "$BENCH_BIN" || ! -x "$BENCH_BIN" ]]; then
  echo "hesfm_benchmark not built. Run:" >&2
  echo "  cd $HESFM_WS && catkin_make -DCATKIN_WHITELIST_PACKAGES=hesfm -DCMAKE_BUILD_TYPE=Release hesfm_benchmark" >&2
  exit 1
fi

# ---- 1. precompute frames --------------------------------------------------
# All annotated frames are written; the runner applies the protocol's input
# stride (benchmark.input_frame_stride) and queries every frame.
# The frames directory name cannot encode every setting (--max-frames,
# PRECOMPUTE_EXTRA, --scale), so an existing one is VALIDATED against the
# requested settings instead of being trusted because index.json exists:
# rellis_precompute.py --check-only compares its fingerprint and the selected
# frame list and exits 3 when they disagree.
PRE_ARGS=(--data-root "$RELLIS_ROOT" --seq "$SEQ" --checkpoint "$CKPT" --out "$FRAMES_DIR"
          --lidar "$LIDAR" --gt-source "$GT_SOURCE"
          --frames "$([[ "$CFG_FRAMES" == "all_scans" ]] && echo all || echo annotated)")
[[ -n "$CFG_SCALE" ]] && PRE_ARGS+=(--scale "$CFG_SCALE")
[[ "$CFG_FP16" == "true" ]] && PRE_ARGS+=(--fp16)
[[ -n "$MAX_FRAMES" ]] && PRE_ARGS+=(--max-frames "$MAX_FRAMES")
# shellcheck disable=SC2206
PRE_ARGS+=(${PRECOMPUTE_EXTRA:-})
if [[ -f "$FRAMES_DIR/index.json" ]]; then
  echo "[run_rellis_benchmark] frames present, validating: $FRAMES_DIR"
  if ! (cd "$PKG_DIR/scripts" && RELLIS_ROOT="$RELLIS_ROOT" "$PY" benchmark/rellis_precompute.py \
          "${PRE_ARGS[@]}" --check-only); then
    echo "[run_rellis_benchmark] existing frames do not match this run; pass --frames-dir DIR " \
         "for a fresh directory, or add --overwrite via PRECOMPUTE_EXTRA to recompute them." >&2
    exit 3
  fi
else
  echo "[run_rellis_benchmark] precomputing frames -> $FRAMES_DIR"
  (cd "$PKG_DIR/scripts" && RELLIS_ROOT="$RELLIS_ROOT" "$PY" benchmark/rellis_precompute.py "${PRE_ARGS[@]}")
fi

# ---- 2. presets --------------------------------------------------------------
BASE_SETS=()
if [[ "$USE_FALLBACK_CONFIG" == 1 ]]; then
  echo "[run_rellis_benchmark] $CONFIG missing -> falling back to hesfm_params.yaml + outdoor overrides" >&2
  CONFIG="$PKG_DIR/config/hesfm_params.yaml"
  BASE_SETS=(
    --set functional.environment=outdoor
    --set functional.traversable_classes=2,3,4,5
    --set functional.obstacle_classes=0,1,6
    --set map.resolution=0.2
    --set kernel.length_scale_min=1.0
    --set kernel.length_scale_max=4.0
    --set primitives.target_primitives=1024
    --set primitives.regularization=0.01
    --set primitives.incremental_max_distance=0.5
    --set uncertainty.spatial_radius=0.5
    --set uncertainty.coherence_sigma=0.25
    --set uncertainty.geo_range_sigma=30.0
    --set sensor.max_range=50.0
  )
fi

# Fills PSETS with the overrides of one preset; returns non-zero for an unknown
# name. It must not `exit`: it is called from the main shell precisely so that a
# typo cannot be swallowed by a command substitution (an unknown preset used to
# run the FULL configuration under the mistyped name).
PSETS=()
preset_sets() {
  PSETS=()
  case "$1" in
    FULL) ;;
    AVERAGING) PSETS=(--set uncertainty.fusion_mode=averaging);;
    # The ablation is "no conflict-driven split", i.e. the legacy behaviour where
    # a conflicted cluster is DROPPED instead of split (PrimitiveConfig::
    # split_on_conflict=false). Raising conflict_threshold does the opposite:
    # it keeps the high-conflict clusters FULL discards, which is why the row
    # used to read as an improvement.
    NO_SPLIT)  PSETS=(--set primitives.split_on_conflict=false);;
    NO_FA)     PSETS=(--set kernel.use_fa_gating=false);;
    *) echo "unknown preset: $1" >&2; return 2;;
  esac
  return 0
}

run_one() {
  local preset="$1"
  local name="${TAG}_$(echo "$preset" | tr '[:upper:]' '[:lower:]')"
  local out="$OUT_DIR/${name}.json"
  local args=(--frames "$FRAMES_DIR" --config "$CONFIG" --out "$out" --bin-size "$BIN_SIZE" --quiet)
  [[ -n "$MAX_FRAMES" ]] && args+=(--max-frames "$MAX_FRAMES")
  [[ -n "$SEED" ]] && args+=(--seed "$SEED")
  [[ "$IGNORE_UNOBS" == 1 ]] && args+=(--eval-ignore-unobserved)
  preset_sets "$preset"            # sets PSETS in this shell; aborts on a typo
  echo "[run_rellis_benchmark] preset $preset -> $out"
  "$BENCH_BIN" "${args[@]}" "${BASE_SETS[@]}" "${PSETS[@]+"${PSETS[@]}"}" "${EXTRA_SETS[@]+"${EXTRA_SETS[@]}"}"
  RESULTS+=("${name}=${out}")
}

RESULTS=()
if [[ "$PRESET" == "ALL" ]]; then
  for p in FULL AVERAGING NO_SPLIT NO_FA; do run_one "$p"; done
else
  run_one "$PRESET"
fi

# ---- 3. summary -------------------------------------------------------------
if [[ "$DO_SUMMARY" == 1 ]]; then
  SUM_ARGS=(--prefix "rellis_${TAG}" --percent)
  [[ "$IGNORE_UNOBS" == 1 ]] && SUM_ARGS+=(--convention observed)
  [[ -n "$SUMMARY_OUT" ]] && SUM_ARGS+=(--out "$SUMMARY_OUT")
  "$PY" "$PKG_DIR/scripts/benchmark/summarize_benchmark.py" "${RESULTS[@]}" "${SUM_ARGS[@]}"
fi
echo "[run_rellis_benchmark] done: ${RESULTS[*]}"
