#pragma once

// Global default configuration for the UAV live-stitching pipeline.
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

// --- SIFT -----------------------------------------------------------------
constexpr int SIFT_MAX_FEATURES = 0;        // 0 = OpenCV default

// --- Real-time target (used from Checkpoint 3) ----------------------------
// Two 15 FPS streams -> one panorama per frame pair -> 15 panoramas/s.
constexpr double TARGET_FPS = 15.0;          // panoramas per second
constexpr double TARGET_PROCESS_MS = 1000.0 / TARGET_FPS;  // 66.7 ms

// --- Benchmark defaults ---------------------------------------------------
constexpr int BENCH_WARMUP      = 3;
constexpr int BENCH_REPETITIONS = 20;

// --- Live pipeline --------------------------------------------------------
constexpr int    DISPLAY_WIDTH  = 1280;      // display window width (fit)
constexpr bool   DEFAULT_DISPLAY = true;     // show live windows

} // namespace config
