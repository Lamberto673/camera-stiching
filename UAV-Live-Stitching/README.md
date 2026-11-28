# UAV Live Stitching — Real-Time Image Stitching with CPU Optimization

Real-time image stitching pipeline for two UAV-simulated cameras, with a custom
GEMM-based descriptor matcher optimized via loop reordering (i-k-j), AVX2 SIMD,
and OpenMP — running entirely on the CPU.

## Status (Checkpoint 2 — CPU Optimization Implementation)

- SIFT feature extraction (128-dim float descriptors).
- Custom GEMM descriptor matcher (`S = A·Bᵀ` → squared-L2 → NN + ratio test).
- **V0** i-j-k · **V1** i-k-j · **V2** AVX2+FMA · **V3** AVX2+FMA+OpenMP.
- Runtime AVX2/FMA detection with scalar fallback.
- RANSAC homography + panorama warping/blending.
- Independent dual video acquisition + latest-frame buffers.
- Benchmark framework + `benchmark_gemm` (CSV, GFLOP/s, speedup, thread scaling).

Checkpoint 3 adds the live demonstration and the full performance evaluation.

## Toolchain (Windows, MSYS2 MinGW-w64 UCRT64)

The recommended environment is GCC (13 or compatible) + CMake + OpenCV + OpenMP.

1. Install MSYS2 (to a user directory if not admin):
   ```powershell
   curl.exe -L -o "$env:USERPROFILE\Downloads\msys2-installer.exe" `
     "https://github.com/msys2/msys2-installer/releases/latest/download/msys2-x86_64-latest.exe"
   # run installer with root = C:\Users\USER\msys64
   ```
2. Install the UCRT64 toolchain, CMake, Ninja, OpenCV and Qt6 (highgui backend):
   ```bash
   C:/Users/USER/msys64/usr/bin/bash.exe -lc "
     pacman -Syu --noconfirm
     pacman -S --noconfirm --needed \
       mingw-w64-ucrt-x86_64-toolchain \
       mingw-w64-ucrt-x86_64-cmake \
       mingw-w64-ucrt-x86_64-ninja \
       mingw-w64-ucrt-x86_64-opencv \
       mingw-w64-ucrt-x86_64-qt6-base"
   ```

   Note: this environment ships **OpenCV 5.0**, whose CMake modules are renamed
   (`features2d` -> `features`, `calib3d` -> `calib`/`geometry`) and whose
   `highgui` is built against Qt6 (hence `qt6-base`).

## Build

```bash
C:/Users/USER/msys64/usr/bin/bash.exe -lc "
  export PATH=/ucrt64/bin:\$PATH
  cd /c/Users/USER/Documents/UAV-Live-Stitching
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/ucrt64
  cmake --build build"
```

## Test

```bash
# run both unit tests
ctest --test-dir build --output-on-failure
```

## Run

Static image stitch (offline validation):
```bash
./build/uav_stitch --mode static --img1 data/a.jpg --img2 data/b.jpg --out results/pano.jpg
```

Live dual-stream stitching (select the GEMM optimization version):
```bash
./build/uav_stitch --mode live --cam1 "http://192.168.1.10:8080/video" --cam2 "http://192.168.1.11:8080/video" --version V3
# or local files / webcams:
./build/uav_stitch --mode live --cam1 "0" --cam2 "file:C:/videos/uav2.mp4" --version V3
# use --matcher baseline to fall back to OpenCV BFMatcher (reference)
```

Benchmark the GEMM kernels (V0–V3, sizes 64/128/256/500, threads 1/2/4/8):
```bash
./build/benchmark_gemm   # writes results/benchmark.csv
```

## Project layout

```
UAV-Live-Stitching/
├─ CMakeLists.txt
├─ README.md
├─ config/            configuration defaults
├─ include/           public headers (camera/ vision/ optimization/ evaluation/)
├─ src/               implementation + main.cpp
├─ tests/             unit tests (gemm_test, stitch_test)
├─ data/              sample / captured images
├─ results/           panoramas, benchmark CSV, graphs
└─ docs/              technical notes and reports
```

## Troubleshooting

- **App exits with code `0xC0000135` (DLL not found):** an antivirus (e.g. Avira)
  may have quarantined MSYS2 or Qt6 DLLs. Restore them from quarantine and add
  exclusions for `C:\Users\USER\msys64` and this project directory.
- **`imshow`/`waitKey` require a desktop session.** Use `--no-display` for
  headless runs (tests, CI).
