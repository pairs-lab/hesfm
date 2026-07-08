#!/usr/bin/env bash
# =============================================================================
# Reproduce the HESFM EDL-training dataset tree on a fresh machine.
#
#   ~/hesfm_dataset/
#     Rellis-3D/Rellis-3D/0000X/pylon_camera_node{,_label_color}/   (outdoor, 7-cls)
#     RUGD/RUGD_frames-with-annotations/ + RUGD_annotations/        (outdoor, 7-cls)
#     SUNRGBD/prepared/{train,test}/{rgb,label37}/                  (indoor, 37-cls)
#     combined/{Rellis-3D,RUGD}                                     (symlinks for --dataset rellis_rugd)
#
# Usage:
#   ./scripts/datasets/download_datasets.sh [DATASET_ROOT]     # default ~/hesfm_dataset
#   KEEP_ZIPS=1 ...        keep archives after extraction (default: delete, saves ~25 GB)
#   SKIP_SUNRGBD=1 ...     outdoor only;  SKIP_OUTDOOR=1 ... indoor only
#
# Sizes / time (≈10 MB/s): RELLIS-3D 11.7 GB, RUGD 5.8 GB, SUN RGB-D 7.5 GB
# → ~40 GB peak disk during extraction, ~24 GB after zip cleanup, ~1–2 h total.
# KITTI-360 and ScanNet are registration-gated and NOT covered here.
# =============================================================================
set -euo pipefail

ROOT="${1:-$HOME/hesfm_dataset}"
HESFM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$ROOT"
cd "$ROOT"

# ── 0. tools venv (system pip is PEP-668-locked on Ubuntu 24.04) ─────────────
if [ ! -x "$ROOT/.tools/bin/gdown" ]; then
  echo "== creating tools venv (gdown + prep deps) =="
  python3 -m venv "$ROOT/.tools"
  "$ROOT/.tools/bin/pip" install --quiet gdown numpy scipy pillow
fi
GDOWN="$ROOT/.tools/bin/gdown"
PY="$ROOT/.tools/bin/python"

fetch_gdrive() {  # fetch_gdrive <file_id> <out_path>   (gdown 6.x CLI, resumable)
  [ -s "$2" ] && { echo "  have $2"; return; }
  "$GDOWN" -c "$1" -O "$2"
}

if [ -z "${SKIP_OUTDOOR:-}" ]; then
# ── 1. RELLIS-3D (Google Drive IDs from github.com/unmannedlab/RELLIS-3D) ────
echo "== RELLIS-3D =="
mkdir -p Rellis-3D && cd Rellis-3D
fetch_gdrive 1F3Leu0H_m6aPVpZITragfreO_SGtL2yV full_images.zip        # 11.6 GB
fetch_gdrive 1HJl8Fi5nAjOr41DPUFmkeKWtDXhCZDke annotations_color.zip  # 119 MB
fetch_gdrive 1zHmnVaItcYJAWat3Yti1W_5Nfux194WQ split.zip
fetch_gdrive 1K8Zf0ju_xI5lnx3NTDLJpVTs59wmGPI6 ontology.zip
[ -d Rellis-3D/00000/pylon_camera_node ] || unzip -q -o full_images.zip
[ -d Rellis-3D/00000/pylon_camera_node_label_color ] || unzip -q -o annotations_color.zip
unzip -q -o split.zip -d split && unzip -q -o ontology.zip -d ontology || true
# verify (images/labels per sequence as of the Nov-2020 release)
for s in 00000:2847:1200 00001:2319:1161 00002:4147:2074 00003:2184:900 00004:2059:899; do
  IFS=: read -r seq want_img want_lbl <<< "$s"
  img=$(ls "Rellis-3D/$seq/pylon_camera_node" | wc -l)
  lbl=$(ls "Rellis-3D/$seq/pylon_camera_node_label_color" | wc -l)
  echo "  $seq: $img images (expect $want_img) / $lbl labels (expect $want_lbl)"
done
cd "$ROOT"

# ── 2. RUGD (direct HTTP from rugd.vision, S3-backed) ────────────────────────
echo "== RUGD =="
mkdir -p RUGD && cd RUGD
wget -q -c http://rugd.vision/data/RUGD_frames-with-annotations.zip   # 5.7 GB
wget -q -c http://rugd.vision/data/RUGD_annotations.zip               # 119 MB
[ -d RUGD_frames-with-annotations ] || unzip -q -o RUGD_frames-with-annotations.zip
[ -d RUGD_annotations ] || unzip -q -o RUGD_annotations.zip
[ -f RUGD_annotations/RUGD_annotation-colormap.txt ] \
  && echo "  colormap OK; scenes: $(ls RUGD_frames-with-annotations | wc -l) (expect 18)"
cd "$ROOT"

# ── combined/ symlink root for --dataset rellis_rugd ─────────────────────────
mkdir -p combined
ln -sfn "$ROOT/Rellis-3D/Rellis-3D" combined/Rellis-3D
ln -sfn "$ROOT/RUGD" combined/RUGD
fi  # SKIP_OUTDOOR

if [ -z "${SKIP_SUNRGBD:-}" ]; then
# ── 3. SUN RGB-D (direct HTTP from Princeton) ────────────────────────────────
echo "== SUN RGB-D =="
mkdir -p SUNRGBD && cd SUNRGBD
wget -q -c https://rgbd.cs.princeton.edu/data/SUNRGBD.zip             # 6.9 GB
wget -q -c https://rgbd.cs.princeton.edu/data/SUNRGBDtoolbox.zip      # 0.6 GB
[ -d SUNRGBD ] || unzip -q -o SUNRGBD.zip
[ -d SUNRGBDtoolbox ] || unzip -q -o SUNRGBDtoolbox.zip
# one-time conversion -> flat 37-class 2D segmentation set (official split)
if [ ! -d prepared/train/rgb ]; then
  "$PY" "$HESFM_DIR/scripts/datasets/prepare_sunrgbd.py" \
      --raw "$ROOT/SUNRGBD" --out "$ROOT/SUNRGBD/prepared"
fi
echo "  prepared: $(ls prepared/train/rgb | wc -l) train (expect 5285) / $(ls prepared/test/rgb | wc -l) test (expect 5050)"
cd "$ROOT"
fi  # SKIP_SUNRGBD

# ── 4. cleanup ────────────────────────────────────────────────────────────────
if [ -z "${KEEP_ZIPS:-}" ]; then
  echo "== deleting archives (set KEEP_ZIPS=1 to keep) =="
  rm -f Rellis-3D/*.zip RUGD/*.zip SUNRGBD/*.zip
fi

echo
echo "== done. dataset root: $ROOT =="
du -sh "$ROOT"/*/ 2>/dev/null
cat <<EOF

Train (see document.md §5.5 for full configs):
  --dataset rellis      --data-root $ROOT/Rellis-3D/Rellis-3D
  --dataset rugd        --data-root $ROOT/RUGD
  --dataset rellis_rugd --data-root $ROOT/combined
  --dataset sunrgbd     --data-root $ROOT/SUNRGBD/prepared
EOF
