#include "evaluation/sysinfo.h"

#include <set>
#include <sstream>
#include <thread>
#include <utility>

#include "optimization/gemm.h"

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fstream>
#endif

#if defined(__GNUC__) || defined(__clang__)
#  include <cpuid.h>
#endif

#ifndef UAV_KERNEL_FLAGS
#define UAV_KERNEL_FLAGS "unknown"
#endif

namespace evaluation {

int logical_core_count() {
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? static_cast<int>(n) : 1;
}

int physical_core_count() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return logical_core_count();
    std::string buf(len, '\0');
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(&buf[0]);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len))
        return logical_core_count();
    int cores = 0;
    for (DWORD off = 0; off < len;) {
        auto* p = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(&buf[off]);
        if (p->Relationship == RelationProcessorCore) ++cores;
        off += p->Size;
    }
    return cores > 0 ? cores : logical_core_count();
#else
    // Unique (physical id, core id) pairs in /proc/cpuinfo.
    std::ifstream f("/proc/cpuinfo");
    std::set<std::pair<int, int>> cores;
    int phys = 0, core = -1;
    std::string line;
    auto value = [](const std::string& l) {
        const auto c = l.find(':');
        return c == std::string::npos ? -1 : std::stoi(l.substr(c + 1));
    };
    while (std::getline(f, line)) {
        if (line.rfind("physical id", 0) == 0) phys = value(line);
        else if (line.rfind("core id", 0) == 0) core = value(line);
        else if (line.empty() && core >= 0) {
            cores.insert({phys, core});
            core = -1;
        }
    }
    if (core >= 0) cores.insert({phys, core});
    return cores.empty() ? logical_core_count() : static_cast<int>(cores.size());
#endif
}

std::string cpu_model() {
#if defined(__GNUC__) || defined(__clang__)
    unsigned int regs[12] = {0};
    unsigned int maxExt = __get_cpuid_max(0x80000000u, nullptr);
    if (maxExt >= 0x80000004u) {
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &regs[i * 4 + 0], &regs[i * 4 + 1],
                        &regs[i * 4 + 2], &regs[i * 4 + 3]);
        }
        std::string s(reinterpret_cast<const char*>(regs), sizeof(regs));
        s = s.c_str();  // stop at first NUL
        const auto b = s.find_first_not_of(' ');
        const auto e = s.find_last_not_of(' ');
        return b == std::string::npos ? s : s.substr(b, e - b + 1);
    }
#endif
    return "unknown";
}

std::string compiler_info() {
    std::ostringstream os;
#if defined(__clang__)
    os << "Clang " << __clang_major__ << '.' << __clang_minor__ << '.' << __clang_patchlevel__;
#elif defined(__GNUC__)
    os << "GCC " << __GNUC__ << '.' << __GNUC_MINOR__ << '.' << __GNUC_PATCHLEVEL__;
#elif defined(_MSC_VER)
    os << "MSVC " << _MSC_VER;
#else
    os << "unknown";
#endif
    return os.str();
}

std::string kernel_flags() { return UAV_KERNEL_FLAGS; }

std::string summary() {
    std::ostringstream os;
    os << "cpu=" << cpu_model() << '\n'
       << "physical_cores=" << physical_core_count() << '\n'
       << "logical_cores=" << logical_core_count() << '\n'
       << "avx2_fma=" << (gemm::cpu_has_avx2_fma() ? "yes" : "no")
       << (gemm::avx2_disabled_by_env() ? " (DISABLED by UAV_DISABLE_AVX2 -> V2/V3 use the V1 fallback)" : "")
       << '\n'
       << "compiler=" << compiler_info() << '\n'
       << "kernel_flags=" << kernel_flags() << '\n';
    return os.str();
}

} // namespace evaluation
