#pragma once

// The memory and scratch preferences, turned into process state.
//
// The memory limit preference is in megabytes, 0 meaning "automatic" (the platform's task budget).
// The ALPHASHAPE_MEMORY_LIMIT_MB environment variable always wins over the preference, so a
// machine that pins the limit from outside keeps it whatever the dialog says. The scratch soft
// limit is the size at which a job's scratch directory logs its one warning.
//
// No Qt types in this header.

#include <cstdint>
#include <string>

namespace alphashape::gui {

constexpr int kMinMemoryLimitMb = 0;              ///< 0 = automatic
constexpr int kMaxMemoryLimitMb = 16 * 1024 * 1024;  ///< 16 TiB, far above any real machine
constexpr int kMinScratchSoftLimitMb = 64;
constexpr int kMaxScratchSoftLimitMb = 64 * 1024 * 1024;
constexpr int kDefaultScratchSoftLimitMb = 20 * 1024;  ///< the engine's 20 GiB default

/// The limit, in bytes, the global memory budget gets for `memory_limit_mb`:
/// the environment override when it is set, otherwise the preference, otherwise the platform
/// default. Never 0 unless the platform cannot report a budget at all (then enforcement is off).
std::uint64_t effective_memory_limit_bytes(int memory_limit_mb);

/// True when ALPHASHAPE_MEMORY_LIMIT_MB is set to a usable value (and so overrides the
/// preference).
bool memory_limit_overridden_by_environment();

/// The override in megabytes (0 when there is none), for the dialog's note.
std::uint64_t memory_limit_environment_mb();

/// The status text of a job that failed on its memory budget:
/// "memory budget exceeded: need 12.4 GB, budget 8.0 GB". When the failure carried no figures
/// (`need_bytes` of 0) the engine's own `detail` follows the prefix instead.
std::string budget_exceeded_message(std::uint64_t need_bytes, std::uint64_t budget_bytes,
                                    const std::string& detail);

/// Put both values in effect: the global MemoryBudget's limit, and the soft limit every
/// ScratchDir created from now on starts with.
void apply_memory_settings(int memory_limit_mb, int scratch_soft_limit_mb);

}  // namespace alphashape::gui
