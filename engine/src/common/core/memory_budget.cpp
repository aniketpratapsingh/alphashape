#include "common/core/memory_budget.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

#include "base/platform/env.hpp"
#include "base/platform/memory.hpp"

namespace alphashape::core {
namespace {

/// How often a blocked reserve() wakes to poll Progress for cancellation.
constexpr std::chrono::milliseconds kPollInterval{50};

/// The ALPHASHAPE_MEMORY_LIMIT_MB override, or 0 when unset/unparseable. A
/// malformed value reads as "unset" rather than throwing out of a constructor.
std::uint64_t limit_override_bytes() {
    const std::string text = platform::get_env("ALPHASHAPE_MEMORY_LIMIT_MB");
    if (text.empty()) {
        return 0;
    }
    char* end = nullptr;
    const long long megabytes = std::strtoll(text.c_str(), &end, 10);
    if (end == text.c_str() || megabytes <= 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(megabytes) * 1024ULL * 1024ULL;
}

}  // namespace

std::uint64_t memory_limit_override_bytes() { return limit_override_bytes(); }

std::uint64_t default_limit_bytes() {
    const std::uint64_t override_bytes = limit_override_bytes();
    if (override_bytes != 0) {
        return override_bytes;
    }
    return platform::memory_budget_bytes();
}

std::string describe_memory_limit() {
    const std::uint64_t override_bytes = limit_override_bytes();
    if (override_bytes != 0) {
        return "memory limit " + platform::format_gb(static_cast<double>(override_bytes)) +
               " (ALPHASHAPE_MEMORY_LIMIT_MB override)";
    }
    return platform::describe_memory_budget();
}

MemoryStats process_memory() {
    MemoryStats stats;
    stats.rss_bytes = platform::current_resident_set_bytes();
    stats.peak_rss_bytes = platform::peak_resident_set_bytes();
    stats.total_bytes = platform::total_physical_memory_bytes();
    return stats;
}

// --- BudgetPermit -----------------------------------------------------------

BudgetPermit::BudgetPermit(BudgetPermit&& other) noexcept
    : budget_(other.budget_), bytes_(other.bytes_) {
    other.budget_ = nullptr;
    other.bytes_ = 0;
}

BudgetPermit& BudgetPermit::operator=(BudgetPermit&& other) noexcept {
    if (this != &other) {
        release();
        budget_ = other.budget_;
        bytes_ = other.bytes_;
        other.budget_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

BudgetPermit::~BudgetPermit() { release(); }

void BudgetPermit::release() {
    if (budget_ != nullptr) {
        budget_->release(bytes_);
        budget_ = nullptr;
        bytes_ = 0;
    }
}

// --- MemoryBudget -----------------------------------------------------------

MemoryBudget::MemoryBudget(std::uint64_t limit_bytes, std::string name)
    : limit_(limit_bytes == 0 ? default_limit_bytes() : limit_bytes),
      name_(std::move(name)) {}

std::uint64_t MemoryBudget::limit() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return limit_;
}

std::uint64_t MemoryBudget::in_use() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return in_use_;
}

std::uint64_t MemoryBudget::available_bytes() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return limit_ > in_use_ ? limit_ - in_use_ : 0;
}

BudgetPermit MemoryBudget::reserve(std::uint64_t bytes, const Progress& progress,
                                   std::chrono::milliseconds timeout) {
    // A zero-byte request is trivially satisfied and holds nothing.
    if (bytes == 0) {
        return BudgetPermit(this, 0);
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock<std::mutex> lock(mutex_);

    // A request larger than the whole limit can never fit, even when empty.
    if (limit_ != 0 && bytes > limit_) {
        throw BudgetError("memory budget exhausted: need " +
                              platform::format_gb(static_cast<double>(bytes)) + ", have " +
                              platform::format_gb(static_cast<double>(available_bytes_locked())),
                          bytes, limit_);
    }

    while (true) {
        if (progress.is_cancelled()) {
            throw CancelledError("memory reservation cancelled");
        }
        // limit_ == 0 means "unknown, do not enforce": grant immediately.
        if (limit_ == 0 || bytes <= limit_ - in_use_) {
            in_use_ += bytes;
            return BudgetPermit(this, bytes);
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw BudgetError("memory budget exhausted: need " +
                                  platform::format_gb(static_cast<double>(bytes)) + ", have " +
                                  platform::format_gb(
                                      static_cast<double>(available_bytes_locked())),
                              bytes, limit_);
        }
        // Wake at least every kPollInterval to re-check cancellation, and
        // sooner when a release notifies us.
        const auto now = std::chrono::steady_clock::now();
        auto wait_for = deadline - now;
        if (wait_for > kPollInterval) {
            wait_for = kPollInterval;
        }
        cv_.wait_for(lock, wait_for);
    }
}

void MemoryBudget::release(std::uint64_t bytes) {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        in_use_ = bytes <= in_use_ ? in_use_ - bytes : 0;
    }
    cv_.notify_all();
}

MemoryBudget& MemoryBudget::global() {
    // Never destroyed. Stores and volumes hold permits on this budget and give them
    // back from their destructors; a document that outlives main() (a static fixture,
    // an application singleton) is torn down during static destruction, after a
    // function-local static first used later than that document would already be gone,
    // and releasing a permit then locked a destroyed mutex ("mutex lock failed: Invalid
    // argument"). The process reclaims the few bytes at exit.
    static MemoryBudget* const instance = new MemoryBudget();
    return *instance;
}

void MemoryBudget::set_global_limit(std::uint64_t bytes) {
    MemoryBudget& budget = global();
    {
        const std::lock_guard<std::mutex> lock(budget.mutex_);
        budget.limit_ = bytes;
    }
    budget.cv_.notify_all();
}

// --- current_budget ---------------------------------------------------------

namespace {
thread_local MemoryBudget* tls_current_budget = nullptr;
}  // namespace

MemoryBudget* current_budget() { return tls_current_budget; }

ScopedCurrentBudget::ScopedCurrentBudget(MemoryBudget* budget)
    : previous_(tls_current_budget) {
    tls_current_budget = budget;
}

ScopedCurrentBudget::~ScopedCurrentBudget() { tls_current_budget = previous_; }

}  // namespace alphashape::core
