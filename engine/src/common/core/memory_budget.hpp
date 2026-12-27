#pragma once

// Reservation-based memory budgeting.
//
// A task that knows how much memory it is about to allocate can reserve that
// amount up front instead of discovering the machine is full halfway through an
// allocation and being killed by the OS. Reservations are counted, not
// allocated: the budget tracks how many bytes are promised to live permits and
// refuses (or waits for) a request that would push the total past the limit.
//
// The limit defaults to the platform's task budget (see
// base/platform/memory.hpp) and can be overridden with ALPHASHAPE_MEMORY_LIMIT_MB.
// A limit of zero means "unknown, do not enforce": every request is granted.
//
// This layer is purely additive. Nothing here changes an existing task's
// behaviour; a task opts in by calling reserve() and holding the permit for as
// long as the memory is live.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>

#include "base/utils/error.hpp"
#include "common/tasks/task.hpp"

namespace alphashape::core {

/// A snapshot of this process's memory, built on the platform layer.
struct MemoryStats {
    std::uint64_t rss_bytes = 0;       ///< resident set size now
    std::uint64_t peak_rss_bytes = 0;  ///< process-wide high-water mark
    std::uint64_t total_bytes = 0;     ///< physical memory of the machine
};

/// Read the three figures above. Any field is 0 when the platform cannot
/// report it.
MemoryStats process_memory();

/// A reservation could not be satisfied within the timeout, or the request was
/// larger than the whole budget.
class BudgetError : public alphashape::BudgetError {
public:
    explicit BudgetError(const std::string& what) : alphashape::BudgetError(what) {}
    BudgetError(const std::string& what, std::uint64_t need_bytes, std::uint64_t budget_bytes)
        : alphashape::BudgetError(what, need_bytes, budget_bytes) {}
};

class MemoryBudget;

/// An RAII claim on a number of bytes. Move-only: the permit that owns the
/// claim releases it on destruction, and a moved-from permit owns nothing.
class BudgetPermit {
public:
    BudgetPermit() = default;
    BudgetPermit(BudgetPermit&& other) noexcept;
    BudgetPermit& operator=(BudgetPermit&& other) noexcept;
    BudgetPermit(const BudgetPermit&) = delete;
    BudgetPermit& operator=(const BudgetPermit&) = delete;
    ~BudgetPermit();

    /// The number of bytes this permit holds (0 when invalid).
    std::uint64_t bytes() const { return bytes_; }

    /// True while this permit owns a claim.
    bool valid() const { return budget_ != nullptr; }

    explicit operator bool() const { return valid(); }

private:
    friend class MemoryBudget;
    BudgetPermit(MemoryBudget* budget, std::uint64_t bytes)
        : budget_(budget), bytes_(bytes) {}

    void release();

    MemoryBudget* budget_ = nullptr;
    std::uint64_t bytes_ = 0;
};

/// A counted byte budget shared by the tasks that reserve from it.
///
/// Thread-safe: one mutex guards the counters and one condition variable wakes
/// waiters when a permit is released.
class MemoryBudget {
public:
    /// `limit_bytes` of 0 means "use the default": ALPHASHAPE_MEMORY_LIMIT_MB
    /// when it parses as a positive integer, otherwise the platform's task
    /// budget. A resolved limit of 0 disables enforcement.
    explicit MemoryBudget(std::uint64_t limit_bytes = 0, std::string name = {});
    ~MemoryBudget() = default;
    MemoryBudget(const MemoryBudget&) = delete;
    MemoryBudget& operator=(const MemoryBudget&) = delete;

    std::uint64_t limit() const;
    std::uint64_t in_use() const;

    /// Bytes still reservable: limit() - in_use(), never negative.
    std::uint64_t available_bytes() const;

    /// Alias for available_bytes().
    std::uint64_t available() const { return available_bytes(); }

    const std::string& name() const { return name_; }

    /// Reserve `bytes`, blocking until they fit or `timeout` elapses.
    ///
    /// While blocked the call wakes at least every 50 ms to poll `progress`; a
    /// cancellation request throws CancelledError. A request larger than the
    /// whole limit throws BudgetError immediately. On timeout the call throws
    /// BudgetError naming the shortfall.
    BudgetPermit reserve(std::uint64_t bytes, const Progress& progress = {},
                         std::chrono::milliseconds timeout = std::chrono::seconds(120));

    /// The process-wide budget the task runner publishes to tasks.
    static MemoryBudget& global();

    /// Replace the global budget's limit. 0 disables enforcement.
    static void set_global_limit(std::uint64_t bytes);

private:
    friend class BudgetPermit;
    void release(std::uint64_t bytes);

    /// available_bytes() without taking the lock; the caller already holds it.
    std::uint64_t available_bytes_locked() const {
        return limit_ > in_use_ ? limit_ - in_use_ : 0;
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::uint64_t limit_;
    std::uint64_t in_use_ = 0;
    std::string name_;
};

/// The ALPHASHAPE_MEMORY_LIMIT_MB override in bytes, or 0 when the variable is unset or does
/// not parse as a positive integer. Read fresh on every call.
std::uint64_t memory_limit_override_bytes();

/// The default limit: ALPHASHAPE_MEMORY_LIMIT_MB when it parses as a positive
/// integer, otherwise platform::memory_budget_bytes(). Read fresh on every call
/// so tests can set and clear the variable; exposed for that reason.
std::uint64_t default_limit_bytes();

/// A human-readable description of the effective task memory limit: the
/// ALPHASHAPE_MEMORY_LIMIT_MB override when set, otherwise the platform's budget
/// description (which reports ALPHASHAPE_MEMORY_BUDGET_MB when that is set).
std::string describe_memory_limit();

/// The budget published to the current thread by the task runner, or nullptr
/// outside a run_task() call.
MemoryBudget* current_budget();

/// Publishes a budget for the lifetime of the object and restores the previous
/// one on destruction, so nested run_task() calls unwind correctly.
class ScopedCurrentBudget {
public:
    explicit ScopedCurrentBudget(MemoryBudget* budget);
    ~ScopedCurrentBudget();
    ScopedCurrentBudget(const ScopedCurrentBudget&) = delete;
    ScopedCurrentBudget& operator=(const ScopedCurrentBudget&) = delete;

private:
    MemoryBudget* previous_;
};

}  // namespace alphashape::core
