#!/usr/bin/env bash
# Repeatable demonstration scenario for the UAV live-stitching system.
# Run from an MSYS2 UCRT64 shell:  bash scripts/run_demo.sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PATH=/ucrt64/bin:$PATH

echo "=== 1. Configure + build ==="
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/ucrt64 >/dev/null
cmake --build build

echo "=== 2. Unit/integration tests ==="
ctest --test-dir build --output-on-failure

echo "=== 3. GEMM benchmark (V0-V3) -> results/benchmark.csv ==="
./build/benchmark_gemm

echo "=== 4. Static stitch with optimized matcher (V3) ==="
./build/uav_stitch --mode static --img1 data/left.jpg --img2 data/right.jpg \
  --out results/pano_v3.jpg --version V3 --no-display

echo "=== 5. Live demo (V3, local file sources). Press q to quit. ==="
./build/uav_stitch --mode live \
  --cam1 "file:data/left.avi" --cam2 "file:data/right.avi" --version V3

# --- To use two real smartphone streams over Wi-Fi (e.g. the "IP Webcam"
#     Android app streaming MJPEG), point cam1/cam2 at the phones' URLs: ---
# ./build/uav_stitch --mode live \
#   --cam1 "http://PHONE1_IP:8080/video" --cam2 "http://PHONE2_IP:8080/video" \
#   --version V3

echo "=== 6. Performance charts (requires Python with pandas+Pillow) ==="
python3 scripts/make_charts.py 2>/dev/null || \
  echo "(skipped: python3 with pandas/Pillow not on PATH)"
