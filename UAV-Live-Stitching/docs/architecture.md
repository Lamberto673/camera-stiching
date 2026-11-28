# Architecture — UAV Live Stitching

## Pipeline

```
Input layer          Video acquisition           Computer vision            Output layer
-------------        -------------------          -----------------          -------------
Cam 1 (UAV 1)  -->   VideoStream thread 1  -->    grayscale  -->  SIFT  -->  live panorama
Cam 2 (UAV 2)  -->   VideoStream thread 2  -->    descriptor matching (ratio test)
       |                    |                       RANSAC homography
       v                    v                       warp + blend
   latest-frame buffers (FrameBuffer)               panorama
```

## Module interfaces

| Module | Header | Responsibility |
|---|---|---|
| SiftExtractor | `vision/sift_extractor.h` | keypoints + 128-dim float descriptors |
| FeatureMatcher | `vision/feature_matcher.h` | baseline BF-L2 + ratio test (CP1) |
| HomographyEstimator | `vision/homography.h` | RANSAC homography + inlier mask |
| PanoramaStitcher | `vision/panorama.h` | warp + linear blend |
| gemm | `optimization/gemm.h` | `gemm_nt_v0` + `squared_l2_distance` (CP1) |
| BenchmarkResult | `evaluation/benchmark.h` | warm-up + median benchmarking |
| FrameBuffer | `camera/frame_buffer.h` | thread-safe latest-frame buffer |
| VideoStream | `camera/video_stream.h` | independent acquisition thread + stats |

## Matching math (custom GEMM path, Checkpoint 2)

For descriptor matrices `A (M x 128)` and `B (N x 128)`:

```
S      = A * B^T
D2(i,j)= ||A_i||^2 + ||B_j||^2 - 2*S(i,j)
```

`D2` feeds nearest-neighbour selection and the ratio test. The four versions
(V0 i-j-k, V1 i-k-j, V2 AVX2, V3 AVX2+OpenMP) are numerically equivalent within
a documented tolerance. SIFT itself is OpenCV-provided; the custom GEMM matcher
is the optimized component.

## Concurrency model

- One acquisition thread per camera (independent frame buffers).
- Consumer thread runs the CV pipeline on the latest available frame pair.
- The latest-frame buffer drops superseded frames by design (bounded latency).
- OpenMP parallelism (Checkpoint 3) is applied only inside the GEMM kernel on
  independent output rows; nested parallelism is avoided.

## Fair benchmarking rules

- Identical input matrices / descriptor datasets across versions.
- Allocation and preprocessing are outside the timed region.
- Warm-up runs discarded; median reported over >= 20 repetitions.
- Baseline build disables unintended auto-vectorization where it would mask
  the contribution of V1/V2.
