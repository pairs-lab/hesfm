#!/usr/bin/env bash
# Regenerate every HESFM map figure from a dumped map CSV.
#
# Why these crops: a 0.2 m map cell printed at W inches is (0.2/crop_m)*W*72 pt
# wide.  Below about 1 pt it is a sub-hairline and the map reads as white with
# scan-line streaks, which is what the full 129 x 268 m extent produces
# (0.39 pt at \columnwidth).  Each crop below is sized for the slot it goes in.
#
#   teaser_*   25 m crop  -> 0.98 pt/cell at 0.485\columnwidth  (Fig 1)
#   hesfm_map_ 60 m crop  -> 1.72 pt/cell at \textwidth          (Fig 10)
#
# Usage: make_map_figures.sh [map_final.csv] [out_dir]
set -euo pipefail
PY="${PY:-$HOME/.venvs/edl-train/bin/python}"
CSV="${1:-$HOME/hesfm_benchmark/mapdump/map_final.csv}"
OUT="${2:-$(dirname "$0")/../../paper/figures/maps}"
R="$(dirname "$0")/render_map_dense.py"
mkdir -p "$OUT"

# --- Fig 10: wide overview, semantic + vacuity + conflict, shared legend below
"$PY" "$R" "$CSV" --out-dir "$OUT" --prefix hesfm_map \
    --modes semantic,vacuity,conflict \
    --crop=-35,25,-115,-85 --res 0.2 --fill nn --fill-radius 0.6 \
    --width 7.16 --dpi 400 --legend --legend-loc below --scalebar 10 \
    --font 8 --colorbar

# --- Fig 1: two square panels that must stay the same size, so the class key
#     is written once as its own strip instead of inside panel (a).
"$PY" "$R" "$CSV" --out-dir "$OUT" --prefix teaser --modes semantic \
    --crop=-12.5,12.5,-80,-55 --res 0.2 --fill nn --fill-radius 0.6 \
    --width 1.7 --dpi 600 --scalebar 5 --font 5 --label "(a)"
"$PY" "$R" "$CSV" --out-dir "$OUT" --prefix teaser --modes vacuity \
    --crop=-12.5,12.5,-80,-55 --res 0.2 --fill nn --fill-radius 0.6 \
    --width 1.7 --dpi 600 --scalebar 5 --font 5 --label "(b)"
# legend strip last: it is written beside a throwaway panel, so re-render (a)
"$PY" "$R" "$CSV" --out-dir "$OUT" --prefix key --modes semantic \
    --crop=-12.5,12.5,-80,-55 --res 0.2 --fill nn --fill-radius 0.6 \
    --width 3.5 --dpi 600 --font 6 --legend-only --legend-ncol 6
rm -f "$OUT/key_semantic.png"
mv -f "$OUT/key_legend.png" "$OUT/teaser_legend.png"
echo "figures written to $OUT"
