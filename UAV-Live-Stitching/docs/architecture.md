# Architecture — UAV Photo Stitching

## Pipeline

```
Input layer        Photo input                  Computer vision (per photo)                Output
-----------        -----------                  ---------------------------                ------
Phone 1 (UAV 1) \                              grayscale -> SIFT (once per photo)
                 > photo set / folder -------> GEMM matcher vs last accepted photo -----> mosaic
Phone 2 (UAV 2) /   imread (EXIF) + downscale    (Bt, S=A*Bt, D2, NN + ratio test)          (+ CSV per photo)
                    to max width 1600 px       RANSAC homography (photo -> previous)
                                               chain: H_i->ref = H_prev->ref * H_i->prev
                                               warp + average blend into growing canvas
```

The legacy video path (`--mode live`: VideoStream threads -> latest-frame
buffers -> stitchPair) still works but is not used for the report.

## Module interfaces

| Module | Header | Responsibility |
|---|---|---|
| Photo input | `camera/photo_source.h` | `loadPhoto`, `listPhotos`; `PhotoSource`: folder watcher (one thread per phone, or one shared folder routed by EXIF model) and fixed-interval playback; completeness check (stable size + JPEG EOI / PNG IEND), corrupt/HEIC/duplicate counters, STALE status |
| PhotoQueue | `camera/photo_queue.h` | bounded per-phone FIFO, drops the oldest when full (counted) |
| EXIF | `camera/exif.h` | make/model + DateTimeOriginal/SubSec/OffsetTime -> capture time (ordering across phones, capture->mosaic latency) |
| Dashboard | `evaluation/dashboard.h` | GCS view: mosaic, per-phone thumbnail + status, metrics |
| VideoStream / FrameBuffer | `camera/video_stream.h`, `camera/frame_buffer.h` | legacy video acquisition (one thread per source) |
| SiftExtractor | `vision/sift_extractor.h` | keypoints + 128-d float descriptors |
| FeatureMatcher | `vision/feature_matcher.h` | `match` (BFMatcher reference) and `matchGemm` (custom), per-stage `MatchTiming` |
| HomographyEstimator | `vision/homography.h` | RANSAC homography, inliers, reprojection error |
| Mosaic / PanoramaStitcher | `vision/panorama.h` | growing canvas, warp + running-average blend; pair = Mosaic of two |
| StitchPipeline | `vision/stitch_pipeline.h` | `detect`, `align` (H maps B -> A), `stitchPair`; SIFT created once |
| MosaicBuilder | `vision/stitch_pipeline.h` | photo sequence -> mosaic with chained homographies, skip on failure |
| gemm | `optimization/gemm.h` | `transpose`, `gemm` V0-V3, `squared_l2_distance` (+ `DistanceTiming`) |
| Benchmark | `evaluation/benchmark.h` | warm-up + median timing |
| sysinfo | `evaluation/sysinfo.h` | CPU model, physical/logical cores, compiler, kernel flags |

### Homography convention

`AlignResult::H` and `PanoramaStitcher::stitch(A, B, H)` both use **H maps B
pixels to A pixels** (`findHomography(ptsB, ptsA)`). The old code estimated
A -> B but warped B with it, which placed B on the wrong side and blended
unrelated content. `stitch_test` now checks H (+300 px translation) and the
panorama pixels against ground truth, so this cannot regress silently.

## Matching math (custom GEMM path)

For descriptor matrices `A (M x 128)` and `B (N x 128)`:

```
Bt     = B^T                                (128 x N, once, timed separately)
S      = A * Bt                             (GEMM, version V0..V3)
D2(i,j)= ||A_i||^2 + ||B_j||^2 - 2*S(i,j)   (epilogue, scalar, same for all versions)
```

`D2` feeds best/second-best selection and the ratio test (squared distances vs
squared threshold). The D2 buffer (M x N floats, ~250 MB at 8000 x 8000) is
reused across calls; growing it is reported as `alloc_ms`.

| Version | Loop | Inner-loop access | Change vs previous |
|---|---|---|---|
| V0 | i-j-k | `Bt[k*N+j]`, stride N | baseline |
| V1 | i-k-j | `Bt[k*N+j]`, `S[i*N+j]`, stride 1 | loop order only |
| V2 | i-k-j | same, 8-wide AVX2 FMA over j | SIMD only |
| V3 | i-k-j | same, rows i split over OpenMP threads, `schedule(static)` | threads only |

V0/V1 are compiled with `-fno-tree-vectorize`; only `gemm_v2.cpp` and
`gemm_v3.cpp` get `-mavx2 -mfma` (plus `-fno-tree-vectorize` for their scalar
tails). Everything else is baseline x86-64, and `gemm()` checks
`__builtin_cpu_supports("avx2"/"fma")` at runtime before calling V2/V3.

## Concurrency model

- Watch/playback: one acquisition thread per phone (poll, wait for complete
  file, decode, downscale, push to that phone's bounded queue). One processing
  thread pops the queued photo with the earliest capture time (EXIF; arrival
  time as fallback) across both queues.
- Per-photo timeline: detected -> ready (acquire) -> processing start (queue)
  -> mosaic updated (process). e2e = detected -> mosaic updated;
  capture->mosaic uses the EXIF time and needs synced clocks.
- Processing: OpenMP parallelism only inside the V3 kernel, over independent
  output rows. Default thread count = physical cores.
- Legacy video mode: frames are paired only if their capture timestamps are
  within --max-skew-ms; files are paced at their native FPS; "superseded"
  counts frames replaced in the latest-frame buffer before being read.
- No nested parallelism: called inside another parallel region, V3 runs with
  one thread.
- OpenCV's own parallelism (SIFT, warp) is left at its default.

## Fair benchmarking rules

- Identical input matrices across versions; every result is compared with V0
  (`max_abs_diff_vs_v0` column).
- Allocation, initialization and the transpose are outside the timed kernel.
- 3 warm-up runs discarded; median of 20 repetitions.
- Thread counts never exceed physical cores.
- CPU, core counts, compiler and kernel flags are written to
  `results/benchmark_env.txt`.
