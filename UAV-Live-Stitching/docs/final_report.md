# Final Report — Real-Time UAV Image Stitching with CPU Optimization

GEMM loop reordering + AVX2 SIMD + OpenMP, running entirely on the CPU.

> **OUTDATED — do not cite these numbers (2026-11-28).**
> 1. The V0–V3 ablation below was methodologically wrong: B was not transposed,
>    so V0 was already the cache-friendly dot product, V1 read B with stride 128,
>    and V2 changed the loop order *and* added AVX2 in one step. The kernels now
>    transpose B once and change exactly one technique per version
>    (see `docs/architecture.md`).
> 2. The efficiency column was `speedup_vs_V0 / P` (values up to 1021%); it is
>    now `T(V3,1t) / T(V3,Pt) / P`.
> 3. The static panorama was composed with the homography in the wrong
>    direction (B placed on the wrong side, overlap ghosted). Fixed; the
>    reprojection-error figures were not affected.
> 4. Results came from an i7-10700 with looped video of one synthetic image pair.
>    The reference machine is now the i7-10750H laptop and the input is photos.
>
> Current preliminary measurements: `results/benchmark.csv`, `results/benchmark_env.txt`,
> `results/chart_*.png`. This report must be rewritten in Checkpoint 3.

## 1. System summary

- **Language/toolchain:** C++17 · GCC 16.2 (MSYS2 UCRT64) · CMake 4.5 · OpenCV 5.0 · OpenMP 5.2.
- **Hardware:** Intel Core i7-10700 (8 cores / 16 threads, AVX2 + FMA).
- **Pipeline:** dual video acquisition → grayscale → SIFT (OpenCV) → custom GEMM
  matcher (`S = A·Bᵀ` → `D² = ‖A‖²+‖B‖²−2S` → NN + ratio test) → RANSAC homography
  → warp + linear blend → live panorama.
- **Optimization versions:** V0 (i-j-k), V1 (i-k-j), V2 (AVX2+FMA), V3 (AVX2+FMA+OpenMP).

## 2. Kernel-level results (GEMM, K=128, 20 reps, median)

| M=N | V0 ms | V1 | V2 | V3@1t | @2t | @4t | @8t |
|---|---|---|---|---|---|---|---|
| 64 | 0.366 | 1.59× | 10.5× | 7.8× | 6.3× | 5.1× | 4.8× |
| 128 | 1.466 | 1.20× | 8.8× | 8.2× | 8.5× | 11.8× | 14.0× |
| 256 | 5.871 | 1.14× | 10.4× | 10.2× | 11.9× | 20.1× | 27.0× |
| 500 | 22.46 | 1.19× | 10.3× | 10.2× | 12.4× | 23.8× | **41.8×** |

- GFLOP/s: V0 ≈ 2.85 → V1 ≈ 3.38 → V2 ≈ 29.4 → V3@8t ≈ 119.
- V3 thread scaling (M=500): 1t=2.20ms → 2t=1.81ms (1.21×, 61%) → 4t=0.94ms
  (2.33×, 58%) → 8t=0.54ms (4.09×, 51%).

## 3. Pipeline-level results (live, ~4000 descriptors per frame pair)

| Version | Latency/panorama | Output FPS | Speedup vs V0 |
|---|---|---|---|
| V0 (i-j-k) | 2872 ms | 0.3 | 1.0× |
| V1 (i-k-j) | 5655 ms | 0.2 | 0.51× |
| V2 (AVX2) | 600 ms | 1.5 | 4.8× |
| V3 (AVX2+OMP) | 284 ms | 3.1 | **10.1×** |

- CPU utilization (V3 live): ≈ 71 % of 16 logical cores.
- Frame handling: latest-frame buffer; superseded frames are dropped by design
  (bounded latency).

## 4. Correctness and image quality

- **Numerical equivalence:** V0–V3 agree with a double-precision reference within
  1e-3 (AVX2/FMA versions within ~2e-6).
- **Matching quality:** the custom GEMM matcher reproduces OpenCV BFMatcher's
  matches with **100 % overlap** (2953/2953) across all versions.
- **Reprojection error:** 0.041 px (static), identical for V0 and V3 → no visual
  degradation from the optimization; ≈ 0.2–0.5 px on MJPG-compressed live input.
- **Vectorization verified** via disassembly: V0/V1 `ymm=0` (auto-vectorization
  disabled), V2 `ymm=8 vfmadd=4`, V3 `ymm=6 vfmadd=4 GOMP=1`.

## 5. Real-time analysis

Processing model: **one panorama per corresponding frame pair** (two 15 FPS
streams → target 15 panoramas/s → deadline **Tmax = 66.7 ms**).

- The deadline is **not met** at ~4000 descriptors/panorama (V3 ≈ 284 ms).
- **Bottleneck: SIFT feature extraction** (~240 ms, OpenCV-provided and *not*
  the optimized component), not the GEMM matcher (V3 ≈ 40 ms at 4000 descriptors).
- The GEMM/SIMD/OpenMP contribution is therefore measured at the **kernel level**
  (V3 = 41.8× speedup, 119 GFLOP/s) and at the **pipeline level** (V3 = 10.1× vs V0),
  not masked by a cached homography.

## 6. Conclusions

1. **Loop reordering alone is not sufficient.** V1 (i-k-j) helps at small sizes
   (≤500: +14–59 %) but *degrades* large-N performance (−49 %) because the inner
   `j` loop reads `B[j,k]` with stride K (cache-hostile for `S = A·Bᵀ`).
2. **AVX2+FMA gives the dominant single-thread gain** (~10× kernel, 30 GFLOP/s).
3. **OpenMP gives the additional multi-core gain** (V3@8t = 41.8× kernel,
   ~4× over V2 at 8 threads), with ~51–61 % parallel efficiency at M=500.
4. **Matching correctness is preserved exactly** (100 % overlap, identical
   reprojection error).
5. The optimization succeeds at its stated goal (accelerating the matcher), but
   the **end-to-end real-time target is bounded by OpenCV SIFT**, not the matcher.

## 7. Limitations

- CPU utilization and cache-miss counts were not measured with hardware
  performance counters (needs `perf`/`VTune`/`PCM`; not available here).
- Live tests used file sources; real phone streams over Wi-Fi were not exercised
  (needs physical devices).
- Per-pixel panorama blending is functional but not optimized (not the research
  focus).

## 8. Recommendations for a real UAV implementation

1. **Cap/reduce SIFT features** (e.g. `SIFT_MAX_FEATURES` ~ 500–1000) to hit the
   66.7 ms deadline, or use a faster detector for live tracking.
2. **Reuse the homography** for stationary cameras (allowed by the spec) and run
   the GEMM benchmark separately to report the matcher's true speedup.
3. **Tune OpenMP threads** to ≤ physical cores (8) to avoid oversubscription with
   OpenCV's own internal parallelism.
4. **Tile the GEMM** (blocked i-k-j over 8-wide j-tiles) to improve V1's large-N
   cache behaviour, if matching large descriptor sets remains necessary.
5. Consider OpenMP `dynamic`/guided scheduling only if descriptor counts vary
   widely between frames; static scheduling is fine for uniform GEMM workloads.
