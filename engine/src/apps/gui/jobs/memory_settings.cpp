#include "apps/gui/jobs/memory_settings.hpp"

#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "common/core/memory_budget.hpp"

namespace alphashape::gui {

namespace {
constexpr std::uint64_t kMegabyte = 1024ULL * 1024ULL;
/// True once apply_memory_settings() has moved the global limit away from the platform default,
/// so a later "automatic" knows it has something to undo. While false and automatic is asked
/// for, the budget is left exactly as the engine created it.
bool g_limit_pinned = false;
}  // namespace

bool memory_limit_overridden_by_environment() {
    return core::memory_limit_override_bytes() != 0;
}

std::uint64_t memory_limit_environment_mb() {
    return core::memory_limit_override_bytes() / kMegabyte;
}

std::uint64_t effective_memory_limit_bytes(int memory_limit_mb) {
    if (const std::uint64_t forced = core::memory_limit_override_bytes(); forced != 0) {
        return forced;
    }
    if (memory_limit_mb > 0) {
        return static_cast<std::uint64_t>(memory_limit_mb) * kMegabyte;
    }
    return core::default_limit_bytes();
}

std::string budget_exceeded_message(std::uint64_t need_bytes, std::uint64_t budget_bytes,
                                    const std::string& detail) {
    const std::string prefix = "memory budget exceeded: ";
    if (need_bytes == 0) {
        return prefix + detail;
    }
    return prefix + "need " + platform::format_gb(static_cast<double>(need_bytes)) +
           ", budget " + platform::format_gb(static_cast<double>(budget_bytes));
}

void apply_memory_settings(int memory_limit_mb, int scratch_soft_limit_mb) {
    const bool automatic = memory_limit_mb <= 0 && !memory_limit_overridden_by_environment();
    if (!automatic || g_limit_pinned) {
        core::MemoryBudget::set_global_limit(effective_memory_limit_bytes(memory_limit_mb));
        g_limit_pinned = !automatic;
    }
    const int soft_mb = scratch_soft_limit_mb > 0 ? scratch_soft_limit_mb : kDefaultScratchSoftLimitMb;
    ScratchDir::set_default_soft_limit(static_cast<std::uint64_t>(soft_mb) * kMegabyte);
}

}  // namespace alphashape::gui
