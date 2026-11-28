#!/usr/bin/env bash
# SIFT cost sweep on one photo pair: feature cap (--sift-features) and photo
# width (--max-width). Shows what each setting saves in time and costs in
# matches / inliers / reprojection error, to choose the demo settings.
#
# Note (measured): the feature cap mainly shrinks MATCHING (O(M*N)); OpenCV
# SIFT still detects every keypoint before keeping the best N, so SIFT time
# barely changes. SIFT time scales with image area -> use --max-width.
#
# Usage: bash scripts/sift_sweep.sh <img1> <img2> [versions="V0 V3"]
#            [caps="250 500 1000 2000 4000 0"] [widths="1600"]
# Output: results/sift_sweep.csv (one row per version x width x cap, medians of 5 runs)
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
IMG1="${1:?usage: sift_sweep.sh <img1> <img2> [versions] [caps] [widths]}"; IMG2="${2:?}"
VERSIONS="${3:-V0 V3}"
CAPS="${4:-250 500 1000 2000 4000 0}"
WIDTHS="${5:-1600}"
BIN=build-wsl/uav_stitch; [ -x "$BIN" ] || BIN=build/uav_stitch; [ -f "$BIN.exe" ] && BIN="$BIN.exe"
OUT=results/sift_sweep.csv
rm -f "$OUT"
for v in $VERSIONS; do
  for w in $WIDTHS; do
    for c in $CAPS; do
      echo "--- $v, width $w, sift cap $c"
      "$BIN" --mode static --img1 "$IMG1" --img2 "$IMG2" --version "$v" --sift-features "$c" \
        --max-width "$w" --repeat 5 --out /tmp/sift_sweep_pano.jpg --append-summary "$OUT" \
        --no-display | grep -E 'features|sift'
    done
  done
done
echo; column -t -s, "$OUT" | cut -c1-220
echo "written: $OUT"
