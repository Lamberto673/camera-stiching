#pragma once

// Global default configuration for the UAV photo-stitching pipeline.
// Values here are compile-time defaults; CLI arguments (see main.cpp) can
// override the most important ones at runtime.

namespace config {

// --- Feature matching (Lowe's ratio test) --------------------------------
constexpr float RATIO_THRESHOLD = 0.75f;   // ratio test threshold
constexpr int   KNN             = 2;        // number of neighbours per query

// --- RANSAC homography ----------------------------------------------------
constexpr double RANSAC_REPROJ_THRESHOLD = 3.0;   // pixels
constexpr int    RANSAC_MAX_ITERS         = 2000;
constexpr double RANSAC_CONFIDENCE        = 0.995;
constexpr int    MIN_INLIERS              = 10;    // reject weaker alignments

// --- SIFT -----------------------------------------------------------------
// 0 = unlimited (OpenCV default). M and N then vary per photo; benchmarks
// sweep a fixed cap instead, and the demo should pick a cap and report it
// (CLI: --sift-features N).
constexpr int SIFT_MAX_FEATURES = 0;

// --- Photo input ----------------------------------------------------------
// Phone photos are ~12 MP; downscale to this width before SIFT (0 = off).
constexpr int MAX_PHOTO_WIDTH = 1600;

// --- Real-time requirement (photo version, CLAUDE.md A6) ------------------
// n phones, each sending f photos per second -> arrival rate lambda = n*f.
// Per-photo model (DEFAULT): each arriving photo is stitched into the mosaic,
//     Tmax = 1 / (n*f).   n = 2, f = 0.5 (one photo every 2 s) -> 1.0 s/photo.
// (Per-pair model would be Tmax = 1/f = 2.0 s per pair; not used here.)
constexpr int    NUM_PHONES               = 2;
constexpr double PHOTOS_PER_SEC_PER_PHONE = 0.5;
constexpr double ARRIVAL_RATE             = NUM_PHONES * PHOTOS_PER_SEC_PER_PHONE; // photos/s
constexpr double TARGET_PHOTO_MS          = 1000.0 / ARRIVAL_RATE;                 // 1000 ms

// --- Benchmark defaults ---------------------------------------------------
constexpr int BENCH_WARMUP      = 3;
constexpr int BENCH_REPETITIONS = 20;

// --- Display --------------------------------------------------------------
constexpr int    DISPLAY_WIDTH  = 1280;      // display window width (fit)
constexpr bool   DEFAULT_DISPLAY = true;     // show live windows

} // namespace config
