cmake_minimum_required(VERSION 3.20)
project(uav_live_stitching LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4 /O2)
else()
  # Baseline x86-64 for everything; only the V2/V3 kernel files get AVX2 (below).
  # Never use -march=native here: the runtime AVX2 fallback would be unsafe.
  add_compile_options(-Wall -Wextra -O3 -fno-math-errno)
endif()

# --- OpenCV: works with 4.x (Ubuntu/WSL ships 4.6) and 5.x (MSYS2) -----------
# OpenCV 5 renamed modules: features2d -> features, calib3d -> geometry.
find_package(OpenCV REQUIRED)
if(OpenCV_VERSION VERSION_LESS 4.4)
  message(FATAL_ERROR "OpenCV >= 4.4 required (cv::SIFT in the main module), found ${OpenCV_VERSION}")
endif()
if(OpenCV_VERSION_MAJOR GREATER_EQUAL 5)
  set(UAV_CV_MODULES core imgproc features geometry highgui videoio imgcodecs)
else()
  set(UAV_CV_MODULES core imgproc features2d calib3d highgui videoio imgcodecs)
endif()
find_package(OpenCV REQUIRED COMPONENTS ${UAV_CV_MODULES})
message(STATUS "OpenCV ${OpenCV_VERSION}: ${UAV_CV_MODULES}")

# OpenMP (libgomp via GCC) for the V3 kernel.
find_package(OpenMP REQUIRED)

# --- Kernel flags (CLAUDE.md A5: one technique per version) -----------------
set(UAV_SCALAR_KERNEL_FLAGS "-fno-tree-vectorize")
set(UAV_SIMD_KERNEL_FLAGS   "-mavx2;-mfma;-fno-tree-vectorize")

add_library(uav_core
  src/vision/sift_extractor.cpp
  src/vision/feature_matcher.cpp
  src/vision/homography.cpp
  src/vision/panorama.cpp
  src/vision/stitch_pipeline.cpp
  src/optimization/gemm_v0.cpp
  src/optimization/gemm_v1.cpp
  src/optimization/gemm_v2.cpp
  src/optimization/gemm_v3.cpp
  src/optimization/gemm_common.cpp
  src/evaluation/benchmark.cpp
  src/evaluation/sysinfo.cpp
  src/evaluation/dashboard.cpp
  src/camera/frame_buffer.cpp
  src/camera/video_stream.cpp
  src/camera/exif.cpp
  src/camera/photo_queue.cpp
  src/camera/photo_source.cpp
)
target_include_directories(uav_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(uav_core PUBLIC ${OpenCV_LIBS} OpenMP::OpenMP_CXX)

if(NOT MSVC)
  # V0/V1: scalar. Auto-vectorization off so V1's gain is loop order only.
  set_source_files_properties(
    src/optimization/gemm_v0.cpp
    src/optimization/gemm_v1.cpp
    PROPERTIES COMPILE_OPTIONS "${UAV_SCALAR_KERNEL_FLAGS}")
  # V2/V3: AVX2 + FMA intrinsics (called only after the runtime check).
  # -fno-tree-vectorize keeps the scalar tail loops scalar, as in V1.
  set_source_files_properties(
    src/optimization/gemm_v2.cpp
    src/optimization/gemm_v3.cpp
    PROPERTIES COMPILE_OPTIONS "${UAV_SIMD_KERNEL_FLAGS}")
endif()

# Record the flags in the binary so benchmarks can print them.
string(REPLACE ";" " " _simd_flags "${UAV_SIMD_KERNEL_FLAGS}")
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}}" _base_flags)
set(_flags_desc "all: ${_base_flags} -O3 -fno-math-errno ${OpenMP_CXX_FLAGS}, V0/V1: ${UAV_SCALAR_KERNEL_FLAGS}, V2/V3: ${_simd_flags}, OpenCV ${OpenCV_VERSION}")
set_source_files_properties(src/evaluation/sysinfo.cpp PROPERTIES
  COMPILE_DEFINITIONS "UAV_KERNEL_FLAGS=\"${_flags_desc}\"")

add_executable(uav_stitch src/main.cpp)
target_link_libraries(uav_stitch PRIVATE uav_core)

enable_testing()

add_executable(gemm_test tests/gemm_test.cpp)
target_link_libraries(gemm_test PRIVATE uav_core)
add_test(NAME gemm_test COMMAND gemm_test)
# Same test on a simulated CPU without AVX2: V2/V3 must fall back and stay correct.
add_test(NAME gemm_test_no_avx2 COMMAND gemm_test)
set_tests_properties(gemm_test_no_avx2 PROPERTIES ENVIRONMENT "UAV_DISABLE_AVX2=1")

add_executable(matcher_test tests/matcher_test.cpp)
target_link_libraries(matcher_test PRIVATE uav_core)
add_test(NAME matcher_test COMMAND matcher_test)

add_executable(stitch_test tests/test_stitch.cpp)
target_link_libraries(stitch_test PRIVATE uav_core)
add_test(NAME stitch_test COMMAND stitch_test)

add_executable(mosaic_test tests/test_mosaic.cpp)
target_link_libraries(mosaic_test PRIVATE uav_core)
add_test(NAME mosaic_test COMMAND mosaic_test)

add_executable(photo_source_test tests/test_photo_source.cpp)
target_link_libraries(photo_source_test PRIVATE uav_core)
add_test(NAME photo_source_test COMMAND photo_source_test)

add_executable(benchmark_gemm tests/benchmark_gemm.cpp)
target_link_libraries(benchmark_gemm PRIVATE uav_core)
