#pragma once

#include <string>

// Host/build information recorded next to every benchmark (CLAUDE.md A5:
// "record compiler flags and CPU info").
namespace evaluation {

// Number of physical cores (not hyper-threads). Falls back to the logical
// count if the topology cannot be read.
int physical_core_count();

// Number of logical processors.
int logical_core_count();

// CPU model string, e.g. "Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz".
std::string cpu_model();

// Compiler id + version, e.g. "GCC 13.3.0".
std::string compiler_info();

// Kernel compile flags as configured by CMake (V0/V1 vs V2/V3).
std::string kernel_flags();

// Multi-line human-readable summary of all of the above (+ AVX2 status).
std::string summary();

} // namespace evaluation
