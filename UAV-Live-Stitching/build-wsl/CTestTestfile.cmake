# CMake generated Testfile for 
# Source directory: /mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching
# Build directory: /mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[gemm_test]=] "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl/gemm_test")
set_tests_properties([=[gemm_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;94;add_test;/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;0;")
add_test([=[gemm_test_no_avx2]=] "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl/gemm_test")
set_tests_properties([=[gemm_test_no_avx2]=] PROPERTIES  ENVIRONMENT "UAV_DISABLE_AVX2=1" _BACKTRACE_TRIPLES "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;96;add_test;/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;0;")
add_test([=[matcher_test]=] "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl/matcher_test")
set_tests_properties([=[matcher_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;101;add_test;/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;0;")
add_test([=[stitch_test]=] "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl/stitch_test")
set_tests_properties([=[stitch_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;105;add_test;/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;0;")
add_test([=[mosaic_test]=] "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl/mosaic_test")
set_tests_properties([=[mosaic_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;109;add_test;/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;0;")
add_test([=[photo_source_test]=] "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/build-wsl/photo_source_test")
set_tests_properties([=[photo_source_test]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;113;add_test;/mnt/c/Users/Donny/Documents/Stitching/camera-stiching/UAV-Live-Stitching/CMakeLists.txt;0;")
