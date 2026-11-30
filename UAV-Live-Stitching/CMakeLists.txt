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
  add_compile_options(-Wall -Wextra -O3 -fno-math-errno)
endif()

# OpenCV 5.0 module names: features2d -> features, calib3d -> calib/geometry.
find_package(OpenCV REQUIRED
  COMPONENTS core imgproc features geometry highgui videoio imgcodecs)

# OpenMP (libgomp via GCC) for the V3 kernel.
find_package(OpenMP REQUIRED)

add_library(uav_core
  src/vision/sift_extractor.cpp
  src/vision/feature_matcher.cpp
  src/vision/homography.cpp
  src/vision/panorama.cpp
  src/optimization/gemm_v0.cpp
  src/optimization/gemm_v1.cpp
  src/optimization/gemm_v2.cpp
  src/optimization/gemm_v3.cpp
  src/optimization/gemm_common.cpp
  src/evaluation/benchmark.cpp
  src/camera/frame_buffer.cpp
  src/camera/video_stream.cpp
)
target_include_directories(uav_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(uav_core PUBLIC ${OpenCV_LIBS} ${OpenMP_CXX_LIBRARIES})

# Per-source optimization flags (GCC/Clang).
if(NOT MSVC)
  # Baseline kernels: disable auto-vectorization so V1/V2 gains are measurable.
  set_source_files_properties(
    src/optimization/gemm_v0.cpp
    src/optimization/gemm_v1.cpp
    PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize")
  # V2: AVX2 SIMD + FMA only.
  set_source_files_properties(
    src/optimization/gemm_v2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  # V3: AVX2 SIMD + FMA + OpenMP.
  set_source_files_properties(
    src/optimization/gemm_v3.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-fopenmp")
endif()

add_executable(uav_stitch src/main.cpp)
target_link_libraries(uav_stitch PRIVATE uav_core)

enable_testing()

add_executable(gemm_test tests/gemm_test.cpp)
target_link_libraries(gemm_test PRIVATE uav_core)
add_test(NAME gemm_test COMMAND gemm_test)

add_executable(matcher_test tests/matcher_test.cpp)
target_link_libraries(matcher_test PRIVATE uav_core)
add_test(NAME matcher_test COMMAND matcher_test)

add_executable(stitch_test tests/test_stitch.cpp)
target_link_libraries(stitch_test PRIVATE uav_core)
add_test(NAME stitch_test COMMAND stitch_test)

add_executable(benchmark_gemm tests/benchmark_gemm.cpp)
target_link_libraries(benchmark_gemm PRIVATE uav_core)
