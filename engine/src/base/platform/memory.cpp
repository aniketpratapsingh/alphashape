#include "base/platform/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "base/platform/env.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace alphashape::platform {
namespace {

constexpr double kBytesPerGb = 1024.0 * 1024.0 * 1024.0;

/// The ALPHASHAPE_MEMORY_BUDGET_MB override, or 0 when unset/unparseable.
std::uint64_t budget_override_bytes() {
    const std::string text = get_env("ALPHASHAPE_MEMORY_BUDGET_MB");
    if (text.empty()) {
        return 0;
    }
    // std::strtod rather than std::stod: a malformed value must read as "unset",
    // not throw out of a task's setup.
    char* end = nullptr;
    const double megabytes = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || !std::isfinite(megabytes) || !(megabytes > 0.0)) {
        return 0;
    }
    return static_cast<std::uint64_t>(megabytes * 1024.0 * 1024.0);
}

}  // namespace

std::uint64_t total_physical_memory_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (::GlobalMemoryStatusEx(&status) == 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(status.ullTotalPhys);
#elif defined(__APPLE__)
    std::uint64_t bytes = 0;
    std::size_t length = sizeof(bytes);
    if (::sysctlbyname("hw.memsize", &bytes, &length, nullptr, 0) != 0) {
        return 0;
    }
    return bytes;
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || page_size <= 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page_size);
#endif
}

std::uint64_t available_physical_memory_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (::GlobalMemoryStatusEx(&status) == 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(status.ullAvailPhys);
#elif defined(__APPLE__)
    // What the OS can hand out without real memory pressure is more than the
    // free list: the kernel also reclaims the inactive queue (pages not touched
    // recently, compressed or written out on demand), the file cache and
    // purgeable pages. Counting only free + file cache made a 16 GB machine that
    // the OS itself reported as 50% free look like it had 2.8 GB. See
    // reclaimable_memory_bytes() for the exact rule. Compressed pages are not
    // counted: they are memory already in use.
    ::vm_size_t page_size = 0;
    if (::host_page_size(::mach_host_self(), &page_size) != KERN_SUCCESS) {
        return 0;
    }
    ::mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    ::vm_statistics64_data_t stats{};
    if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                             reinterpret_cast<::host_info64_t>(&stats), &count) != KERN_SUCCESS) {
        return 0;
    }
    VmPageCounts counts;
    counts.page_size = static_cast<std::uint64_t>(page_size);
    counts.free_pages = stats.free_count;  // already includes speculative pages
    counts.inactive_pages = stats.inactive_count;
    counts.external_pages = stats.external_page_count;
    counts.purgeable_pages = stats.purgeable_count;
    int level = 0;
    std::size_t level_length = sizeof(level);
    if (::sysctlbyname("kern.memorystatus_level", &level, &level_length, nullptr, 0) != 0) {
        level = 0;
    }
    return reclaimable_memory_bytes(counts, total_physical_memory_bytes(), level);
#else
    // MemAvailable is the kernel's own estimate of what a new allocation can
    // get without swapping; it is absent on very old kernels, in which case the
    // answer is "unknown" rather than a guess.
    std::FILE* file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) {
        return 0;
    }
    unsigned long long kilobytes = 0;
    bool found = false;
    char line[256];
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &kilobytes) == 1) {
            found = true;
            break;
        }
    }
    std::fclose(file);
    if (!found) {
        return 0;
    }
    return static_cast<std::uint64_t>(kilobytes) * 1024ULL;
#endif
}

std::uint64_t reclaimable_memory_bytes(const VmPageCounts& counts, std::uint64_t total_bytes,
                                       int memorystatus_level_percent) {
    if (counts.page_size == 0) {
        return 0;
    }
    // External (file-backed) and purgeable pages live inside the active and
    // inactive queues, so they overlap `inactive_pages`: take the larger view
    // rather than the sum.
    const std::uint64_t reclaimable_pages =
        counts.free_pages + std::max(counts.inactive_pages,
                                     counts.external_pages + counts.purgeable_pages);
    std::uint64_t bytes = reclaimable_pages * counts.page_size;
    // The kernel's own free percentage is what `memory_pressure` reports; never
    // claim less than it does.
    if (total_bytes != 0 && memorystatus_level_percent > 0 && memorystatus_level_percent <= 100) {
        const std::uint64_t by_level = static_cast<std::uint64_t>(
            static_cast<double>(total_bytes) * static_cast<double>(memorystatus_level_percent) /
            100.0);
        bytes = std::max(bytes, by_level);
    }
    return total_bytes != 0 ? std::min(bytes, total_bytes) : bytes;
}

std::uint64_t current_footprint_bytes() {
#if defined(__APPLE__)
    ::task_vm_info_data_t info{};
    ::mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(::mach_task_self(), TASK_VM_INFO, reinterpret_cast<::task_info_t>(&info),
                    &count) == KERN_SUCCESS &&
        count >= TASK_VM_INFO_REV1_COUNT) {
        return static_cast<std::uint64_t>(info.phys_footprint);
    }
#endif
    return current_resident_set_bytes();
}

void release_free_memory() {
#if defined(__APPLE__)
    malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
}

std::uint64_t current_resident_set_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &counters,
                               static_cast<DWORD>(sizeof(counters))) == 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(counters.WorkingSetSize);
#elif defined(__APPLE__)
    ::mach_task_basic_info_data_t info{};
    ::mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(::mach_task_self(), MACH_TASK_BASIC_INFO,
                    reinterpret_cast<::task_info_t>(&info), &count) != KERN_SUCCESS) {
        return 0;
    }
    return static_cast<std::uint64_t>(info.resident_size);
#else
    // /proc/self/statm: "size resident shared text lib data dt" in pages. Only
    // the resident field is wanted; the virtual size is read and discarded
    // because an assignment-suppressing conversion cannot carry a length
    // modifier under -Wformat=.
    std::FILE* file = std::fopen("/proc/self/statm", "r");
    if (file == nullptr) {
        return 0;
    }
    unsigned long long virtual_pages = 0;
    unsigned long long resident_pages = 0;
    const int read = std::fscanf(file, "%llu %llu", &virtual_pages, &resident_pages);
    std::fclose(file);
    (void)virtual_pages;
    if (read != 2) {
        return 0;
    }
    const long page_size = ::sysconf(_SC_PAGE_SIZE);
    if (page_size <= 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(resident_pages) *
           static_cast<std::uint64_t>(page_size);
#endif
}

std::uint64_t memory_budget_floor_bytes(std::uint64_t total) {
    constexpr std::uint64_t kOneGib = 1024ULL * 1024ULL * 1024ULL;
    const std::uint64_t fraction_of_total =
        static_cast<std::uint64_t>(static_cast<double>(total) * kTaskMemoryBudgetFraction);
    return std::min(kOneGib, fraction_of_total);
}

std::uint64_t combine_memory_budget(std::uint64_t total, std::uint64_t available,
                                    std::uint64_t own_resident) {
    if (total == 0) {
        return 0;
    }
    const std::uint64_t fraction_of_total =
        static_cast<std::uint64_t>(static_cast<double>(total) * kTaskMemoryBudgetFraction);
    if (available == 0) {
        // Availability unknown: keep the old rule, a fraction of total.
        return fraction_of_total;
    }
    const std::uint64_t free_for_us = available + own_resident;
    const std::uint64_t fraction_of_free =
        static_cast<std::uint64_t>(static_cast<double>(free_for_us) *
                                   kAvailableMemoryBudgetFraction);
    const std::uint64_t budget = std::min(fraction_of_total, fraction_of_free);
    return std::max(budget, memory_budget_floor_bytes(total));
}

std::uint64_t memory_budget_bytes() {
    const std::uint64_t override_bytes = budget_override_bytes();
    if (override_bytes != 0) {
        return override_bytes;
    }
    return combine_memory_budget(total_physical_memory_bytes(),
                                 available_physical_memory_bytes(),
                                 current_resident_set_bytes());
}

std::string describe_memory_budget() {
    const std::uint64_t override_bytes = budget_override_bytes();
    if (override_bytes != 0) {
        return "memory budget " + format_gb(static_cast<double>(override_bytes)) +
               " (ALPHASHAPE_MEMORY_BUDGET_MB override)";
    }
    const std::uint64_t total = total_physical_memory_bytes();
    const std::uint64_t available = available_physical_memory_bytes();
    const std::uint64_t own = current_resident_set_bytes();
    const std::uint64_t budget = combine_memory_budget(total, available, own);
    if (total == 0) {
        return "memory budget unknown";
    }
    if (available == 0) {
        return "memory budget " + format_gb(static_cast<double>(budget)) + " of " +
               format_gb(static_cast<double>(total));
    }
    const std::uint64_t fraction_of_total =
        static_cast<std::uint64_t>(static_cast<double>(total) * kTaskMemoryBudgetFraction);
    const std::uint64_t fraction_of_free = static_cast<std::uint64_t>(
        static_cast<double>(available + own) * kAvailableMemoryBudgetFraction);
    if (fraction_of_free < fraction_of_total) {
        return "memory budget " + format_gb(static_cast<double>(budget)) +
               " (limited by available memory: " + format_gb(static_cast<double>(available)) +
               " free of " + format_gb(static_cast<double>(total)) + ")";
    }
    return "memory budget " + format_gb(static_cast<double>(budget)) + " of " +
           format_gb(static_cast<double>(total));
}

std::string format_gb(double bytes) {
    const double gb = bytes / kBytesPerGb;
    // One decimal: "7.9 GB". Round to the nearest tenth first so a value like
    // 7.95 prints 8.0 rather than 7.9.
    const double tenths = std::round(gb * 10.0) / 10.0;
    std::string text = std::to_string(tenths);
    // std::to_string gives 6 decimals; trim to the one we want.
    const std::size_t dot = text.find('.');
    if (dot != std::string::npos) {
        text.resize(dot + 2);
    }
    return text + " GB";
}

std::uint64_t peak_resident_set_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &counters,
                               static_cast<DWORD>(sizeof(counters))) == 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(counters.PeakWorkingSetSize);
#else
    ::rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
#if defined(__APPLE__)
    // macOS reports ru_maxrss in bytes.
    return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
    // Linux and the BSDs report ru_maxrss in kilobytes.
    return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024ULL;
#endif
#endif
}

}  // namespace alphashape::platform
