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
# Network outputs and finished maps are kept, so an interrupted run continues where it stopped.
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
METHODS=${*:-no_kernel s_bki s_bki_tuned ebs hesfm}
case $SET in rellis | rellis_3d | rellis_2026 | rellis_3d_2026 | kitti360 | scannet | stone) ;; *) echo "unknown dataset: $SET" >&2; exit 2 ;; esac
CONFIG=config/benchmark_${SET%%_*}.yaml; REFERENCE=image_projection
[[ $SET == rellis_3d* ]] && REFERENCE=lidar_label
RULE=; [[ $SET == rellis* ]] && RULE=--average             # mean over the five folds, as published
NEW=(); TUNED=2.5                                          # best constant radius of S-BKI on folds 0 and 2, in cells
if [[ $SET == *_2026 ]]; then NEW=(--release "$RELEASE"); TUNED=3; fi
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
  local votes="map.fusion=counts map.one_hot=true map.dirichlet_prior=0.001"
  # STONE scores occupied space, so a map leaves out the cells that too little evidence has reached.
  # Every method has the threshold that is best for it on eight other scenes (HESFM: in the config).
  local occupied=
  if [ "${SET:-}" = stone ]; then
    case $1 in no_kernel | s_bki) occupied=1 ;; s_bki_tuned) occupied=10 ;; ebs) occupied=40 ;; no_dilution) occupied=5 ;; fixed_reach) occupied=20 ;; esac
    occupied=${occupied:+map.occupied_weight=$occupied}
  fi
  case $1 in
    hesfm)            ;;
    # Baselines, written from the code their authors released
    no_kernel)        echo "map.reach_min=-1 $occupied" ;;
    s_bki)            echo "$(constant 1.5) $classic $votes $occupied" ;;       # released radius
    s_bki_tuned)      echo "$(constant "$TUNED") $classic $votes $occupied" ;;
    ebs)              echo "$(constant 4.0775) $classic drop=0.1 $occupied" ;;  # leaves out the 10 % most uncertain points
    ebs_all)          echo "$(constant 4.0775) $classic $occupied" ;;           # keeps them
    # HESFM with one part changed
    fixed_reach)      echo "$(constant 2.5) $occupied" ;;
    no_dilution)      echo "map.reach_dilution=0 $occupied" ;;
    log_odds)         echo "map.fusion=log_odds" ;;
    evidence)         echo "map.fusion=evidence" ;;
    counts)           echo "map.fusion=counts map.dirichlet_prior=0.001" ;;    # prior of S-BKI
    spheres)          echo "map.evidence=primitives kernel.shape=sphere" ;;
    ellipsoids)       echo "map.evidence=primitives kernel.shape=raw" ;;
    gated_ellipsoids) echo "map.evidence=primitives kernel.shape=gated" ;;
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
  [ -f "$r.json" ] && return 0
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
  mv "$r.tmp" "$r.json"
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
