#!/usr/bin/env bash
# Stores the pictures of a figure as JPEG, while text and lines stay vectors. A venue limits the size of a
# submission, and the point renders of map_grid.py and make_teaser3d.py are several megabytes as PNG.
#
#   shrink_pdf.sh <in.pdf> <out.pdf> [factor]     factor 0.15 is close to lossless, 0.35 suits large maps
#
# Pictures that are JPEG already pass unchanged. Needs ghostscript.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,7p' "$0"; exit 2; }
gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -sOutputFile="$2" -dCompatibilityLevel=1.7 \
  -dEmbedAllFonts=true -dSubsetFonts=true -dAutoRotatePages=/None \
  -dDownsampleColorImages=false -dAutoFilterColorImages=false -dColorImageFilter=/DCTEncode \
  -c "<< /ColorImageDict << /QFactor ${3:-0.15} /Blend 1 /HSamples [1 1 1 1] /VSamples [1 1 1 1] >> >> setdistillerparams" \
  -f "$1"
echo "$1 $(stat -c %s "$1") bytes -> $2 $(stat -c %s "$2") bytes"
