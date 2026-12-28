#!/usr/bin/env bash
# Reproduces the mapping results of the paper.
#
#   scripts/benchmark/reproduce.sh <rellis|rellis_3d|rellis_2026|rellis_3d_2026|kitti360|scannet|stone> [method ...]
#
# A method is one row of a table, see method_flags. Without a method the rows of the main table run,
# and the word "frames" stops after the network outputs. rellis_3d scores the RELLIS-3D maps against
# the 3D point annotation instead of the image annotation. The two sets ending in _2026 use the calibration
# and the scan poses that the authors of RELLIS-3D published in December 2026, the others those of 2021 as in
# the published protocol. The cell size and the test sequences come from config/benchmark_<dataset>.yaml.
# Network outputs and finished maps are kept, so an interrupted run continues where it stopped. A map is built
# again when its settings have changed.
#
# Environment
#   DATA     folder with the datasets            (default ~/hesfm_dataset)
#   RELEASE  the two unpacked archives of 2026   (default DATA/Rellis-3D/release_2026)
#   RUNS     network outputs, maps and results   (default ~/hesfm_runs/paper)
#   SEQS     subset of the test sequences        (default all)
#   STRIDE   insert every STRIDE-th frame        (default from the config; the sparsity study varies it)
#   JOBS     maps built at the same time         (default 2)
#   THREADS  threads per map                     (default 4)
#   PY, BIN  python interpreter and hesfm_benchmark binary
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); PKG=$(cd "$HERE/../.." && pwd)
DATA=${DATA:-$HOME/hesfm_dataset}; RUNS=${RUNS:-$HOME/hesfm_runs/paper}; STRIDE=${STRIDE:-}
JOBS=${JOBS:-2}; THREADS=${THREADS:-4}; PY=${PY:-python3}
BIN=${BIN:-$PKG/../../devel/lib/hesfm/hesfm_benchmark}; RELEASE=${RELEASE:-$DATA/Rellis-3D/release_2026}

[ $# -ge 1 ] || { sed -n '2,21p' "$0"; exit 2; }
SET=$1; shift
METHODS=${*:-no_kernel s_bki s_bki_tuned ebs ebs_tuned hesfm}
case $SET in rellis | rellis_3d | rellis_2026 | rellis_3d_2026 | kitti360 | scannet | stone) ;; *) echo "unknown dataset: $SET" >&2; exit 2 ;; esac
CONFIG=config/benchmark_${SET%%_*}.yaml; REFERENCE=image_projection
[[ $SET == rellis_3d* ]] && REFERENCE=lidar_label
RULE=; [[ $SET == rellis* ]] && RULE=--average             # mean over the five folds, as published
NEW=(); [[ $SET == *_2026 ]] && NEW=(--release "$RELEASE")
# Best constant radius of S-BKI and of EBS in cells, tuned on folds 0 and 2 (RELLIS-3D) or on recordings outside the
# test set. The released radii are 1.5 and 4.0775 cells. EBS_RISK is the share of the vacuity that counts as risk, the
# best of 0, 0.5 and 1 on the same recordings, and it is 0.5 where nothing else is set.
case $SET in
  rellis | rellis_3d) R_SBKI=2.5 R_EBS=3 ;;
  kitti360)           R_SBKI=3 R_EBS=3 EBS_RISK=1 ;;
  scannet)            R_SBKI=8 R_EBS=8 ;;
  stone)              R_SBKI=1.5 R_EBS=1.5 ;;
  *)                  R_SBKI=3 R_EBS=3 ;;
esac
FRAMES=$RUNS/$SET/frames; OUT=$RUNS/$SET${STRIDE:+/stride$STRIDE}; mkdir -p "$FRAMES" "$OUT"; cd "$PKG"
read -r CELL ALL < <("$PY" -c 'import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); print(c["map"]["resolution"], *c["benchmark"]["sequences"])' "$CONFIG")
SEQS=${SEQS:-$ALL}

# Flags of one row. The config holds HESFM, so a row lists only what it changes. Kernel radii are
# given in cells, because the datasets use different cell sizes.
method_flags() {
  cells() { awk -v c="$CELL" -v n="$1" 'BEGIN { printf "%.4f", c * n }'; }
  constant() { echo "map.reach_slope=0 map.reach_min=$(cells "$1") map.reach_max=$(cells "$1")"; }
  local classic="kernel.use_paper_sparse_kernel=false"           # kernel shape of S-BKI and EBS
  local plain="map.view_correlation=1 map.base_rate=uniform"     # confidence and risk without the parts of HESFM
  local votes="$plain map.fusion=counts map.one_hot=true map.dirichlet_prior=0.001"
  # STONE scores occupied space, so a map leaves out the cells that too little evidence has reached.
  # Every method has the threshold that is best for it on eight other scenes (HESFM: in the config).
  local occupied=
  if [ "${SET:-}" = stone ]; then
    case $1 in
      no_kernel) occupied=1 ;; s_bki) occupied=1 ;; s_bki_tuned) occupied=1 ;;
      ebs | ebs_all) occupied=40 ;; ebs_tuned) occupied=1 ;;
      no_dilution) occupied=5 ;; fixed_reach) occupied=1 ;;
    esac
    occupied=${occupied:+map.occupied_weight=$occupied}
  fi
  case $1 in
    hesfm)            ;;
    # Baselines, written from the code their authors released
    no_kernel)        echo "map.reach_min=-1 $plain $occupied" ;;
    s_bki)            echo "$(constant 1.5) $classic $votes $occupied" ;;       # released radius
    s_bki_tuned)      echo "$(constant "$R_SBKI") $classic $votes $occupied" ;;
    ebs)              echo "$(constant 4.0775) $classic $plain drop=0.1 $occupied" ;;  # leaves out the 10 % most uncertain points
    ebs_tuned)        echo "$(constant "$R_EBS") $classic $plain functional.risk_aversion=${EBS_RISK:-0.5} drop=0.1 $occupied" ;;
    ebs_all)          echo "$(constant 4.0775) $classic $plain $occupied" ;;           # keeps them
    # HESFM with one part changed
    fixed_reach)      echo "$(constant "$R_SBKI") $occupied" ;;
    cell_reach)       echo "map.reach_min=0" ;;                                # 1.5 cells, without the limit of 0.3 m
    no_dilution)      echo "map.reach_dilution=0 $occupied" ;;
    one_view)         echo "map.view_correlation=1" ;;                         # all views count as one
    uniform_rate)     echo "map.base_rate=uniform" ;;                          # 1/K, and half of the vacuity is risk
    class_rate)       echo "map.base_rate=class" ;;                            # without the shape of the surface
    log_odds)         echo "map.fusion=log_odds $plain" ;;
    evidence)         echo "map.fusion=evidence" ;;
    counts)           echo "map.fusion=counts map.dirichlet_prior=0.001" ;;    # prior of S-BKI
    # A map of primitives alone has no points to take the shape of a surface from
    spheres)          echo "map.evidence=primitives map.base_rate=class kernel.shape=sphere" ;;
    ellipsoids)       echo "map.evidence=primitives map.base_rate=class kernel.shape=raw" ;;
    gated_ellipsoids) echo "map.evidence=primitives map.base_rate=class kernel.shape=gated" ;;
    points_and_ellipsoids) echo "map.evidence=both kernel.shape=gated" ;;
    *) echo "unknown method: $1" >&2; return 2 ;;
  esac
}

failed() { echo "FAILED, see $1" >&2; tail -n 3 "$1" >&2; exit 1; }

# Network output of one sequence, written once and shared by all methods.
make_frames() {
  local s=$1 f=$FRAMES/$1
  [ -f "$f/precompute_stats.json" ] && return 0            # written last, index.json grows with the frames
  echo "[$SET] network output of $s"
  case $SET in
    rellis*)  "$PY" scripts/benchmark/rellis_precompute.py --data-root "$DATA/Rellis-3D" --seq "$s" --lidar os1 \
                --checkpoint "checkpoints/edl_ff_f${s: -1}/last.pth" --gt-source $REFERENCE \
                --frames annotated --scale 0.5 --fp16 ${NEW[@]+"${NEW[@]}"} --out "$f" ;;
    kitti360) "$PY" scripts/benchmark/kitti360_precompute.py --data-root "$DATA/KITTI-360" --seq "$s" \
                --checkpoint checkpoints/kitti360_urban11_b2/best.pth --out "$f" ;;
    scannet)  "$PY" scripts/benchmark/scannet_precompute.py --data-root "$DATA/ScanNet" --scene "$s" --step 10 \
                --depth-stride 4 --checkpoint checkpoints/segformer_b2_sunrgbd37/last.pth --out "$f" ;;
    stone)    "$PY" scripts/benchmark/stone_precompute.py --data-root "$DATA/STONE" --scene "$s" --split val \
                --alpha-source checkpoint --checkpoint checkpoints/stone_trav4_b2/best.pth \
                --world-frame first_ego --max-frames 20 --out "$f" ;;
  esac > "$FRAMES/$s.log" 2>&1 || failed "$FRAMES/$s.log"
}

# One map of one method. STONE is scored on its released voxel grid, so its map is written out first.
make_map() {
  local r=$OUT/$1/$2 s=$2; mkdir -p "$OUT/$1"; shift 2
  local id; id="$(md5sum < "$CONFIG") $* $STRIDE"           # a finished map counts only with the same settings
  [ -f "$r.json" ] && [ "$(cat "$r.settings" 2> /dev/null)" = "$id" ] && return 0
  local args=(--frames "$FRAMES/$s" --config "$CONFIG" --accumulate --out "$r.tmp")
  for kv in "$@"; do case $kv in drop=*) args+=(--drop-top-uncertain-pct "${kv#drop=}") ;; *) args+=(--set "$kv") ;; esac; done
  [ -n "$STRIDE" ] && args+=(--input-stride "$STRIDE")
  [[ $SET == rellis_3d* ]] && args+=(--gt-source "$REFERENCE")
  [ "$SET" = stone ] && mkdir -p "$r.map" && args+=(--dump-map "$r.map")
  OMP_NUM_THREADS=$THREADS "$BIN" "${args[@]}" > "$r.log" 2>&1 || failed "$r.log"
  if [ "$SET" = stone ]; then
    "$PY" scripts/benchmark/stone_eval.py eval --root "$DATA/STONE" --map "$r.map/map_final.csv" --map-frame ego --frames "$FRAMES/$s" \
      --scene "$s" --split val --max-keyframes 20 --predict label --json "$r.eval.json" >> "$r.log" 2>&1 || failed "$r.log"
    rm -r "$r.map"
  fi
  echo "$id" > "$r.settings"; mv "$r.tmp" "$r.json"
}

for s in $SEQS; do make_frames "$s"; done
[ "$METHODS" = frames ] && exit 0
for m in $METHODS; do
  flags=$(method_flags "$m"); echo "[$SET${STRIDE:+, stride $STRIDE}] $m  $flags"
  for s in $SEQS; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    make_map "$m" "$s" $flags &
  done
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n; done
  if [ "$SET" = stone ]; then
    "$PY" scripts/benchmark/stone_eval.py merge $(for s in $SEQS; do echo "$OUT/$m/$s.eval.json"; done) --json "$OUT/$m.json" > "$OUT/$m.txt"
  else
    "$PY" scripts/benchmark/pool_folds.py $(for s in $SEQS; do echo "$s=$OUT/$m/$s.json"; done) \
      --config "$CONFIG" $RULE --json "$OUT/$m.json" > "$OUT/$m.txt"
  fi
done
"$PY" scripts/benchmark/pool_folds.py --table "$OUT"/*.json
