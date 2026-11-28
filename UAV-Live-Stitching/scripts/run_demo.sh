#!/usr/bin/env bash
# Repeatable demonstration scenario for the UAV photo-stitching system.
# Works in an MSYS2 UCRT64 shell (Windows) and in WSL / Linux:
#     bash scripts/run_demo.sh [photo_set_dir]
# photo_set_dir defaults to data/sets/demo (falls back to a synthetic set).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# --- Toolchain / build directory per environment ---------------------------
CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release)
if [ -n "$MSYSTEM_PREFIX" ]; then                 # MSYS2 (UCRT64/MINGW64)
  export PATH="$MSYSTEM_PREFIX/bin:$PATH"
  CMAKE_ARGS+=(-DCMAKE_PREFIX_PATH="$MSYSTEM_PREFIX")
  BUILD="${BUILD:-build}"
else                                              # WSL / Linux
  BUILD="${BUILD:-build-wsl}"
fi
if command -v ninja >/dev/null 2>&1 && [ ! -f "$BUILD/CMakeCache.txt" ]; then
  CMAKE_ARGS+=(-G Ninja)
fi
case "$BUILD" in /*) BIN="$BUILD" ;; *) BIN="./$BUILD" ;; esac
EXE=""

echo "=== 1. Configure + build ($BUILD) ==="
cmake -S . -B "$BUILD" "${CMAKE_ARGS[@]}" >/dev/null
cmake --build "$BUILD" -j
[ -f "$BUILD/uav_stitch.exe" ] && EXE=".exe"

echo "=== 2. Unit/integration tests ==="
ctest --test-dir "$BUILD" --output-on-failure

echo "=== 3. GEMM benchmark (V0-V3) -> results/benchmark.csv ==="
"$BIN/benchmark_gemm$EXE"

echo "=== 4. Static pair: V0 vs V3, median of 10 runs ==="
for v in V0 V3; do
  "$BIN/uav_stitch$EXE" --mode static --img1 data/left.jpg --img2 data/right.jpg \
    --out "results/pano_$v.jpg" --version "$v" --repeat 10 \
    --csv "results/static_$v.csv" --no-display
done

echo "=== 5. Photo set -> mosaic (V0 and V3) ==="
SET="${1:-data/sets/demo}"
if [ ! -d "$SET" ]; then
  SET="results/synthetic_set"
  echo "(no photo set at ${1:-data/sets/demo}; generating a synthetic one in $SET)"
  "$BIN/mosaic_test$EXE" "$SET" >/dev/null
fi
for v in V0 V3; do
  "$BIN/uav_stitch$EXE" --mode photos --dir "$SET" --version "$v" \
    --out "results/mosaic_$v.jpg" --csv "results/photos_$v.csv" --no-display
done

echo "=== 6. Performance charts (requires Python with pandas + Pillow) ==="
PY=$(command -v python3 || command -v python || true)
if [ -n "$PY" ]; then
  "$PY" scripts/make_charts.py || echo "(skipped: pandas/Pillow missing)"
else
  echo "(skipped: no python on PATH)"
fi
